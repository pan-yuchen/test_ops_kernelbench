#!/usr/bin/env python3
"""Run agents to generate Triton kernels for KernelBench problems."""

import argparse
import json
import logging
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from collections import deque

try:
    import yaml
except ImportError:
    yaml = None

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
KERNELBENCH_ROOT = REPO_ROOT.parent / "KernelBench"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(KERNELBENCH_ROOT / "src"))

logger = logging.getLogger(__name__)


def load_dotenv(env_path: str = None):
    """Load .env file into os.environ."""
    if env_path is None:
        env_path = SCRIPT_DIR / ".env"
    if not os.path.exists(env_path):
        return
    with open(env_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                key, _, val = line.partition("=")
                key, val = key.strip(), val.strip()
                if val and val[0] in ('"', "'") and val[-1] == val[0]:
                    val = val[1:-1]
                if key:
                    os.environ[key] = val


def load_config(config_path: Path) -> dict:
    """Load YAML config file."""
    if yaml is None:
        print("Error: 'pyyaml' required. Install: pip install pyyaml")
        sys.exit(1)
    with open(config_path) as f:
        return yaml.safe_load(f)


def load_problems_from_prompts(prompts_dir: Path) -> list[int]:
    """Load problem IDs by scanning prompt files in directory.

    Args:
        prompts_dir: Directory containing prompt .md files

    Returns:
        List of problem IDs
    """
    problems = []
    for f in sorted(prompts_dir.glob("problem_*.md")):
        # Extract problem ID from filename, e.g., "problem_1.md" -> 1
        stem = f.stem  # "problem_1"
        if stem.startswith("problem_"):
            try:
                pid = int(stem.split("_")[1])
                problems.append(pid)
            except (IndexError, ValueError):
                continue
    return problems


class Progress:
    """Manages progress.json with real-time updates."""

    def __init__(self, path: Path, level: int):
        self.path = path
        self.data = {
            "level": level,
            "start_time": datetime.now(timezone.utc).isoformat(),
            "end_time": None,
            "summary": {
                "total": 0,
                "completed": 0,
                "running": 0,
                "failed": 0,
                "pending": 0,
            },
            "problems": {},
        }
        self._save()

    def add_problem(self, problem_id: int, gpu_id: int, attempt: int):
        """Record problem task started."""
        self.data["problems"][str(problem_id)] = {
            "status": "running",
            "gpu_id": gpu_id,
            "attempt": attempt,
            "start_time": datetime.now(timezone.utc).isoformat(),
            "end_time": None,
            "duration_seconds": None,
            "code_generated": False,
            "error": None,
        }
        self._recount()
        self._save()

    def update_problem(self, problem_id: int, **kwargs):
        """Update problem fields."""
        key = str(problem_id)
        if key in self.data["problems"]:
            self.data["problems"][key].update(kwargs)
            self._recount()
            self._save()

    def finalize(self):
        """Mark run as complete."""
        self.data["end_time"] = datetime.now(timezone.utc).isoformat()
        self._save()

    def _recount(self):
        """Recount summary statistics."""
        problems = self.data["problems"]
        self.data["summary"]["total"] = len(problems)
        self.data["summary"]["completed"] = sum(1 for v in problems.values() if v["status"] == "completed")
        self.data["summary"]["failed"] = sum(1 for v in problems.values() if v["status"] in ("failed", "timeout"))
        self.data["summary"]["running"] = sum(1 for v in problems.values() if v["status"] == "running")
        self.data["summary"]["pending"] = (
            self.data["summary"]["total"]
            - self.data["summary"]["completed"]
            - self.data["summary"]["failed"]
            - self.data["summary"]["running"]
        )

    def _save(self):
        """Write progress to disk."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w") as f:
            json.dump(self.data, f, indent=2, ensure_ascii=False)


def get_method(method_name: str):
    """Import and return the method class."""
    if method_name == "naive_cc":
        from methods_kb.naive_cc import KernelBenchNaiveCC
        return KernelBenchNaiveCC()
    elif method_name == "iterative_optimizer":
        from methods_kb.iterative_optimizer import KernelBenchIterativeOptimizer
        return KernelBenchIterativeOptimizer()
    else:
        raise ValueError(f"Unknown method: {method_name}")


def list_methods():
    """List available methods."""
    return ["naive_cc", "iterative_optimizer"]


def run(args):
    """Main orchestration loop."""
    # Load config
    config_path = args.config or (REPO_ROOT / "configs" / "config.yaml")
    config = load_config(config_path)

    # Store level in config for methods to access
    config["level"] = args.level
    config["backend"] = args.backend

    # Override config with command line args for iterative_optimizer
    if args.max_optimize_calls is not None:
        config.setdefault("agent", {})["max_optimize_calls"] = args.max_optimize_calls
    if args.target_speedup is not None:
        config.setdefault("agent", {})["target_speedup"] = args.target_speedup

    # Get method
    method = get_method(args.method)
    logger.info(f"Using method: {method.name}")

    # Paths
    prompts_dir = REPO_ROOT / config.get("paths", {}).get("prompts_kb", "prompts_kb")
    runs_dir = REPO_ROOT / config.get("paths", {}).get("runs_kb", "runs")

    # Level
    level = args.level
    level_prompts_dir = prompts_dir / f"level{level}"

    # Load problems from prompt files
    problem_ids = load_problems_from_prompts(level_prompts_dir)
    if not problem_ids:
        print(f"Error: No prompt files found in {level_prompts_dir}")
        sys.exit(1)

    # Filter problems if specified
    if args.problem:
        filter_problems = set(int(p.strip()) for p in args.problem.split(","))
        problem_ids = [pid for pid in problem_ids if pid in filter_problems]

    logger.info(f"Loaded {len(problem_ids)} problems for level {level}")

    # Create run directory
    if args.resume:
        run_name = args.resume
        run_dir = runs_dir / run_name
        if not run_dir.exists():
            print(f"Error: Run directory {run_dir} not found")
            sys.exit(1)
    else:
        run_name = f"{method.name}_kb_{level}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        run_dir = runs_dir / run_name
        run_dir.mkdir(parents=True, exist_ok=True)

    workspaces_dir = run_dir / "workspaces"
    workspaces_dir.mkdir(parents=True, exist_ok=True)

    # Save config snapshot with level and method
    config_snapshot_path = run_dir / "config.yaml"
    if not config_snapshot_path.exists():
        config_snapshot = config.copy()
        config_snapshot["level"] = level
        config_snapshot["method"] = method.name
        config_snapshot["backend"] = args.backend
        with open(config_snapshot_path, "w") as f:
            yaml.dump(config_snapshot, f, default_flow_style=False)

    # Initialize device manager
    device_cfg = config.get("device", {}) or {}
    device_mgr = DeviceManager(
        lock_dir=device_cfg.get("lock_dir", "/tmp/agent_bench_kb_gpu_locks"),
        gpu_ids=device_cfg.get("gpu_ids", [0]),
    )

    # Initialize progress
    progress = Progress(run_dir / "progress.json", level)

    # Check existing kernels (for resume)
    existing_kernels = set()
    if args.resume:
        force_rerun = set()
        if args.problem:
            force_rerun = set(int(p.strip()) for p in args.problem.split(","))

        import re
        pattern = re.compile(r"level_\d+_problem_(\d+)_sample_\d+_kernel\.py")
        for f in run_dir.glob("level_*_problem_*_sample_*_kernel.py"):
            m = pattern.match(f.name)
            if m:
                pid = m.group(1)
                if int(pid) not in force_rerun:
                    existing_kernels.add(pid)
        logger.info(f"Found {len(existing_kernels)} existing kernels (skipping)")
        if force_rerun:
            logger.info(f"Force re-run: {', '.join(map(str, force_rerun))}")

    # Build task queue
    queue = deque()
    for problem_id in problem_ids:
        if str(problem_id) not in existing_kernels:
            queue.append((problem_id, 0))

    logger.info(f"Queue: {len(queue)} problems to process")

    # Agent config
    timeout = method.get_timeout(config)
    max_retries = config.get("agent", {}).get("max_retries", 3)
    poll_interval = config.get("poll_interval", 10)

    # Running tasks: {problem_id: (handle, gpu_id, attempt, start_time)}
    running: dict[int, tuple] = {}

    # Graceful shutdown
    shutdown_requested = False

    def signal_handler(sig, frame):
        nonlocal shutdown_requested
        if shutdown_requested:
            logger.warning("Force shutdown, exiting immediately")
            os._exit(1)
        shutdown_requested = True
        logger.warning(f"Shutdown requested, killing {len(running)} tasks...")

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    logger.info(f"Starting: {len(queue)} problems, {len(device_mgr.gpu_ids)} GPUs")

    while (queue or running) and not shutdown_requested:
        # Launch new tasks
        while queue and not shutdown_requested:
            gpu_id = device_mgr.acquire()
            if gpu_id is None:
                break

            problem_id, attempt = queue.popleft()
            prompt_path = level_prompts_dir / f"problem_{problem_id}.md"

            if not prompt_path.exists():
                logger.warning(f"Prompt not found: {prompt_path}")
                device_mgr.release(gpu_id)
                continue

            workspace_dir = workspaces_dir / str(problem_id)

            try:
                handle = method.launch(
                    problem_id=problem_id,
                    prompt_path=prompt_path,
                    workspace_dir=workspace_dir,
                    gpu_id=gpu_id,
                    config=config,
                )
                running[problem_id] = (handle, gpu_id, attempt, time.time(), workspace_dir)
                progress.add_problem(problem_id, gpu_id, attempt + 1)
                logger.info(f"Launched {method.name} for problem {problem_id} (GPU={gpu_id})")
            except Exception as e:
                logger.error(f"Failed to launch agent for problem {problem_id}: {e}")
                device_mgr.release(gpu_id)
                if attempt + 1 < max_retries:
                    queue.append((problem_id, attempt + 1))

        # Check running tasks
        for problem_id in list(running.keys()):
            handle, gpu_id, attempt, start_time, workspace_dir = running[problem_id]
            elapsed = time.time() - start_time
            proc = method.get_process(handle)

            # Handle sync completion (proc is None for OpenAI API calls)
            if proc is None:
                # Synchronous call completed, directly process result
                device_mgr.release(gpu_id)
                del running[problem_id]

                # Finish and extract result
                result = method.finish(
                    problem_id=problem_id,
                    handle=handle,
                    workspace_dir=workspace_dir,
                    config=config,
                )

                if result.code:
                    kernel_path = run_dir / f"level_{level}_problem_{problem_id}_sample_0_kernel.py"
                    kernel_path.write_text(result.code)
                    logger.info(f"[SUCCESS] Problem {problem_id} ({elapsed:.0f}s)")
                    progress.update_problem(
                        problem_id,
                        status="completed",
                        duration_seconds=round(elapsed),
                        end_time=datetime.now(timezone.utc).isoformat(),
                        code_generated=True,
                    )
                else:
                    logger.error(f"[FAILED] Problem {problem_id} - no code extracted")
                    progress.update_problem(
                        problem_id,
                        status="failed",
                        duration_seconds=round(elapsed),
                        end_time=datetime.now(timezone.utc).isoformat(),
                        error="Failed to extract code from output",
                    )
                continue

            # Check timeout
            if timeout and proc.poll() is None and elapsed > timeout:
                logger.error(f"[TIMEOUT] Problem {problem_id} after {timeout}s")
                kill_process(handle)
                device_mgr.release(gpu_id)
                del running[problem_id]

                if attempt + 1 < max_retries:
                    logger.warning(f"[RETRY] Problem {problem_id} after timeout (attempt {attempt + 1})")
                    queue.append((problem_id, attempt + 1))
                    progress.update_problem(
                        problem_id,
                        status="retrying",
                        duration_seconds=round(elapsed),
                        error=f"Timeout after {timeout}s, retrying...",
                    )
                else:
                    progress.update_problem(
                        problem_id,
                        status="timeout",
                        duration_seconds=round(elapsed),
                        end_time=datetime.now(timezone.utc).isoformat(),
                        error=f"Timeout after {timeout}s (max retries reached)",
                    )
                continue

            # Check if completed
            if proc.poll() is not None:
                device_mgr.release(gpu_id)
                del running[problem_id]

                # Finish and extract result
                result = method.finish(
                    problem_id=problem_id,
                    handle=handle,
                    workspace_dir=workspace_dir,
                    config=config,
                )

                if result.code:
                    # Save kernel with KernelBench naming convention
                    kernel_path = run_dir / f"level_{level}_problem_{problem_id}_sample_0_kernel.py"
                    kernel_path.write_text(result.code)

                    logger.info(f"[SUCCESS] Problem {problem_id} ({elapsed:.0f}s)")
                    progress.update_problem(
                        problem_id,
                        status="completed",
                        duration_seconds=round(elapsed),
                        end_time=datetime.now(timezone.utc).isoformat(),
                        code_generated=True,
                    )
                else:
                    if attempt + 1 < max_retries:
                        logger.warning(f"[RETRY] Problem {problem_id} (attempt {attempt + 1})")
                        queue.append((problem_id, attempt + 1))
                        progress.update_problem(problem_id, status="retrying")
                    else:
                        logger.error(f"[FAILED] Problem {problem_id} - no code extracted")
                        progress.update_problem(
                            problem_id,
                            status="failed",
                            duration_seconds=round(elapsed),
                            end_time=datetime.now(timezone.utc).isoformat(),
                            error="Failed to extract code from output",
                        )

        if running:
            time.sleep(poll_interval)

    # Handle shutdown
    if shutdown_requested:
        for problem_id, (handle, gpu_id, attempt, start_time, workspace_dir) in running.items():
            kill_process(handle)
            device_mgr.release(gpu_id)
            progress.update_problem(
                problem_id,
                status="cancelled",
                end_time=datetime.now(timezone.utc).isoformat(),
                duration_seconds=round(time.time() - start_time),
            )

    device_mgr.release_all()
    progress.finalize()

    # Restore terminal
    os.system("stty sane 2>/dev/null")

    # Print summary
    s = progress.data["summary"]
    print(f"\n{'='*50}")
    print(f"Run completed: {run_name}")
    print(f"Method: {method.name}")
    print(f"Level: {level}")
    print(f"Total: {s['total']}, Completed: {s['completed']}, Failed: {s['failed']}")
    print(f"Results: {run_dir}")
    print(f"{'='*50}")


def kill_process(handle: dict):
    """Kill a process and its process group."""
    proc = handle.get("proc")
    if proc is None:
        return

    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, OSError):
        try:
            proc.kill()
        except OSError:
            pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        logger.warning(f"Process {proc.pid} did not exit after SIGKILL")


class DeviceManager:
    """Simple GPU device manager."""

    def __init__(self, lock_dir: str = "/tmp/agent_bench_gpu_locks", gpu_ids: list[int] = None):
        if gpu_ids is None:
            gpu_ids = list(range(1))  # Default: 1 GPU
        self.gpu_ids = gpu_ids
        self.available = set(gpu_ids)
        self.lock_dir = Path(lock_dir)
        self.lock_dir.mkdir(parents=True, exist_ok=True)

    def acquire(self) -> int | None:
        """Acquire a GPU device."""
        if not self.available:
            return None
        gpu_id = sorted(self.available)[0]
        self.available.discard(gpu_id)
        return gpu_id

    def release(self, gpu_id: int):
        """Release a GPU device."""
        self.available.add(gpu_id)

    def release_all(self):
        """Release all GPUs."""
        # This is a simplified version
        pass


def main():
    parser = argparse.ArgumentParser(description="Run agents to generate Triton kernels for KernelBench")
    parser.add_argument(
        "--level", "-l",
        type=int,
        default=1,
        choices=[1, 2, 3, 4],
        help="Level to run (default: 1)"
    )
    parser.add_argument(
        "-p", "--problem",
        type=str,
        default=None,
        help="Specific problem ID(s) to run, comma-separated"
    )
    parser.add_argument(
        "--method", "-m",
        type=str,
        default="naive_cc",
        choices=list_methods(),
        help=f"Agent method to use (default: naive_cc)"
    )
    parser.add_argument(
        "--backend", "-b",
        type=str,
        default="triton",
        choices=["triton", "cuda"],
        help=f"Backend to use (default: triton)"
    )
    parser.add_argument(
        "--resume", "-r",
        type=str,
        default=None,
        help="Resume from existing run directory name"
    )
    parser.add_argument(
        "--config", "-c",
        type=Path,
        default=None,
        help="Path to config.yaml"
    )
    parser.add_argument(
        "--max-optimize-calls",
        type=int,
        default=None,
        help="Max CC calls for iterative_optimizer (default: from config or 10)"
    )
    parser.add_argument(
        "--target-speedup",
        type=float,
        default=None,
        help="Target speedup for iterative_optimizer (default: from config or 1.0)"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable debug logging"
    )

    args = parser.parse_args()

    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    load_dotenv()
    run(args)


if __name__ == "__main__":
    main()
