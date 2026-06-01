#!/usr/bin/env python3
"""Worker script for iterative optimizer method in KernelBench.

This script runs in a subprocess and manages the iterative optimization loop.
It handles CC calls, version detection, verification, and error feedback.

Key workflow:
1. Call CC to generate kernel
2. Verify kernel using KernelBench eval logic
3. If verification fails, capture error and feed back to CC for fixing
4. Repeat until success or max iterations
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

# Constants
ERROR_DISPLAY_LENGTH = 500
NOTE_TRUNCATE_LENGTH = 50

# Resolve paths
SCRIPT_DIR = Path(__file__).resolve().parent
AGENT_BENCH_KB_DIR = SCRIPT_DIR.parent.parent
TEMPLATES_DIR = SCRIPT_DIR / "templates"


def list_versions(workspace_dir: Path) -> list[str]:
    """List all version directories (v1, v2, ...) in workspace."""
    versions = []
    if not workspace_dir.exists():
        return versions
    for d in workspace_dir.iterdir():
        if d.is_dir() and d.name.startswith("v") and d.name[1:].isdigit():
            versions.append(d.name)
    return sorted(versions, key=lambda x: int(x[1:]))


def detect_new_version(before: list[str], after: list[str]) -> str | None:
    """Detect newly created version directory."""
    new = set(after) - set(before)
    if new:
        return sorted(new, key=lambda x: int(x[1:]))[-1]
    return None


def load_optimize_prompt(
    gpu_id: int,
    problem_id: int,
    level: int,
    backend: str,
    error_context: str = "",
    previous_code: str = "",
) -> str:
    """Load and prepare the optimization prompt template with error context.

    Args:
        gpu_id: GPU ID for CUDA_VISIBLE_DEVICES
        problem_id: Problem ID
        level: KernelBench level
        backend: Backend (triton/cuda)
        error_context: Previous error messages to feed back
        previous_code: Previous generated code (for reference)

    Returns:
        Prepared prompt string with placeholders replaced
    """
    template_path = TEMPLATES_DIR / "optimize_kb.md"
    with open(template_path) as f:
        prompt = f.read()

    prompt = prompt.replace("{{GPU_ID}}", str(gpu_id))
    prompt = prompt.replace("{{PROBLEM_ID}}", str(problem_id))
    prompt = prompt.replace("{{LEVEL}}", str(level))
    prompt = prompt.replace("{{BACKEND}}", backend)
    prompt = prompt.replace("{{ERROR_CONTEXT}}", error_context)
    prompt = prompt.replace("{{PREVIOUS_CODE}}", previous_code)

    return prompt


def call_cc(prompt: str, working_dir: Path, config: dict, output_suffix: str = "") -> bool:
    """Call Claude Code with the given prompt.

    Args:
        prompt: The prompt to send to CC
        working_dir: Working directory for CC
        config: Configuration dict with agent settings
        output_suffix: Optional suffix for output files

    Returns:
        True if CC completed successfully (returncode 0)
    """
    suffix = f"_{output_suffix}" if output_suffix else ""
    base_output = working_dir / f"cc_output{suffix}.jsonl"
    base_log = working_dir / f"cc{suffix}.log"

    # Avoid overwriting existing logs
    output_path = base_output
    log_path = base_log
    counter = 1
    while output_path.exists() or log_path.exists():
        output_path = working_dir / f"cc_output{suffix}_{counter}.jsonl"
        log_path = working_dir / f"cc{suffix}_{counter}.log"
        counter += 1

    # Environment
    env = os.environ.copy()
    env.pop("CLAUDECODE", None)
    env["IS_SANDBOX"] = "1"
    node_options = config.get("agent", {}).get("node_options")
    if node_options:
        env["NODE_OPTIONS"] = str(node_options)

    # Build command
    agent_config = config.get("agent", {})
    claude_bin = agent_config.get("bin", "claude")
    budget = agent_config.get("budget")
    cc_timeout = agent_config.get("cc_timeout", 1800)
    model = agent_config.get("model")

    cmd = [
        claude_bin,
        "-p", prompt,
        "--dangerously-skip-permissions",
        "--output-format", "stream-json",
        "--verbose",
    ]

    if model:
        cmd.extend(["--model", model])

    if budget:
        cmd.extend(["--max-budget-usd", str(budget)])

    try:
        with open(output_path, "w") as stdout_f, open(log_path, "w") as stderr_f:
            proc = subprocess.Popen(
                cmd,
                cwd=str(working_dir),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=stdout_f,
                stderr=stderr_f,
                start_new_session=True,
            )
            try:
                returncode = proc.wait(timeout=cc_timeout)
            except subprocess.TimeoutExpired:
                print(f"CC call timed out after {cc_timeout}s")
                # Kill the entire process group to avoid orphan processes
                import signal
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    proc.kill()
                proc.wait()
                return False
        return returncode == 0
    except Exception as e:
        print(f"CC call failed: {e}")
        return False


def verify_kernel(
    kernel_path: Path,
    problem_id: int,
    level: int,
    backend: str,
    gpu_id: int,
    timeout: int = 600,
) -> dict:
    """Verify a single kernel for correctness using KernelBench eval logic.

    Args:
        kernel_path: Path to the kernel Python file
        problem_id: Problem ID
        level: KernelBench level
        backend: Backend (triton/cuda)
        gpu_id: GPU ID for verification
        timeout: Timeout in seconds

    Returns:
        Dict with: passed, correctness_trials, error, speedup
    """
    if not kernel_path.exists():
        return {
            "passed": False,
            "error": f"Kernel file not found: {kernel_path}",
            "correctness_trials": "(0/0)",
            "speedup": None,
        }

    # Validate gpu_id
    if not isinstance(gpu_id, int) or gpu_id < 0:
        return {
            "passed": False,
            "error": f"Invalid GPU ID: {gpu_id}",
            "correctness_trials": "(0/0)",
            "speedup": None,
        }

    # Set environment for verification
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    # Add KernelBench to path
    kernelbench_root = AGENT_BENCH_KB_DIR.parent / "KernelBench"
    env["PYTHONPATH"] = f"{kernelbench_root}/src:{os.environ.get('PYTHONPATH', '')}"

    # Call verify_single_kb.py with JSON output
    verify_script = AGENT_BENCH_KB_DIR / "tools" / "verify_single_kb.py"

    output_dir = kernel_path.parent

    cmd = [
        sys.executable,
        str(verify_script),
        "--code", str(kernel_path),
        "--problem-id", str(problem_id),
        "--level", str(level),
        "--backend", backend,
        "--output-dir", str(output_dir),
        "--output-json",
    ]

    try:
        import signal
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            # Kill entire process group
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                proc.kill()
            proc.wait()
            return {
                "passed": False,
                "error": f"Verification timed out after {timeout}s",
                "correctness_trials": "(0/0)",
                "speedup": None,
            }

        class _Result:
            pass
        result = _Result()
        result.stdout = stdout
        result.stderr = stderr
        result.returncode = proc.returncode

        # Parse JSON output - stdout may contain profiling/debug output before the JSON
        try:
            # Try parsing full stdout first
            output = json.loads(result.stdout)
        except json.JSONDecodeError:
            # Extract JSON from end of stdout (skip profiling output)
            output = None
            # Look for the last JSON object in stdout
            stdout = result.stdout.strip()
            # Find the last '{' that starts a top-level JSON object
            for i in range(len(stdout) - 1, -1, -1):
                if stdout[i] == '}':
                    # Find matching opening brace
                    depth = 0
                    for j in range(i, -1, -1):
                        if stdout[j] == '}':
                            depth += 1
                        elif stdout[j] == '{':
                            depth -= 1
                        if depth == 0:
                            try:
                                output = json.loads(stdout[j:i+1])
                            except json.JSONDecodeError:
                                pass
                            break
                    break

        if output is not None:
            return {
                "passed": output.get("passed", False),
                "correctness_trials": output.get("correctness_trials", "(0/0)"),
                "error": output.get("error"),
                "speedup": output.get("speedup"),
                "metadata": output.get("metadata", {}),
            }
        else:
            # JSON parsing failed completely
            error_msg = f"Failed to parse verification output. stdout: {result.stdout[:200]}, stderr: {result.stderr[:200]}"
            return {
                "passed": False,
                "error": error_msg,
                "correctness_trials": "(0/0)",
                "speedup": None,
            }

    except Exception as e:
        return {
            "passed": False,
            "error": str(e),
            "correctness_trials": "(0/0)",
            "speedup": None,
        }


def get_latest_unverified_version(workspace_dir: Path) -> str | None:
    """Find the latest version that needs verification."""
    versions = list_versions(workspace_dir)
    if not versions:
        return None

    for v in reversed(versions):
        version_dir = workspace_dir / v
        kernel_path = version_dir / "kernel.py"
        verify_path = version_dir / "verify.json"

        if not kernel_path.exists():
            continue

        if not verify_path.exists():
            return v

        if kernel_path.stat().st_mtime > verify_path.stat().st_mtime:
            return v

    return None


def load_existing_verify_result(version_dir: Path) -> dict | None:
    """Load existing verification result from version directory."""
    verify_path = version_dir / "verify.json"
    if not verify_path.exists():
        return None

    try:
        with open(verify_path) as f:
            result = json.load(f)
        required_fields = ["passed", "correctness_trials"]
        if all(field in result for field in required_fields):
            return result
        return None
    except (json.JSONDecodeError, IOError):
        return None


def save_verify_result(version_dir: Path, result: dict):
    """Save verification result to version directory."""
    verify_path = version_dir / "verify.json"
    with open(verify_path, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)


def update_performance_md(
    workspace_dir: Path,
    problem_id: int,
    target_speedup: float,
    max_calls: int,
    current_call: int,
):
    """Update PERFORMANCE.md with all version results."""
    versions = list_versions(workspace_dir)
    rows = []
    best_version = None
    best_speedup = 0.0

    for v in versions:
        verify_path = workspace_dir / v / "verify.json"

        if verify_path.exists():
            with open(verify_path) as f:
                data = json.load(f)

            passed = data.get("passed", False)
            passed_str = "Y" if passed else "N"
            speedup = data.get("speedup")
            speedup_str = f"{speedup:.2f}x" if speedup else "-"
            trials = data.get("correctness_trials", "-")

            if passed and speedup and speedup > best_speedup:
                best_speedup = speedup
                best_version = v

            rows.append(f"| {v} | {passed_str} | {speedup_str} | {trials} |")

    best_str = f"{best_version} ({best_speedup:.2f}x)" if best_version else "None"

    content = f"""# Problem {problem_id} Optimization History

| Version | Passed | Speedup | Correctness |
|---------|--------|---------|-------------|
{chr(10).join(rows) if rows else "| - | - | - | No versions yet |"}

**Best**: {best_str}
**Target**: {target_speedup}x
**Calls**: {current_call} / {max_calls}
"""
    (workspace_dir / "PERFORMANCE.md").write_text(content)


def run_iteration_loop(
    workspace_dir: Path,
    problem_id: int,
    prompt_path: Path,
    level: int,
    backend: str,
    gpu_id: int,
    config: dict,
    max_cc_calls: int,
    target_speedup: float,
    verify_timeout: int,
) -> tuple[str | None, str | None, float, int]:
    """Run the iterative optimization loop with error feedback.

    Args:
        workspace_dir: Working directory for this problem
        problem_id: Problem ID
        prompt_path: Path to problem context/prompt file
        level: KernelBench level
        backend: Backend (triton/cuda)
        gpu_id: GPU ID for verification
        config: Configuration dict
        max_cc_calls: Maximum number of CC calls
        target_speedup: Target speedup to achieve
        verify_timeout: Timeout for verification in seconds

    Returns:
        Tuple of (best_code, best_version, best_speedup, total_cc_calls)
    """
    # Initialize workspace
    workspace_dir.mkdir(parents=True, exist_ok=True)

    # Copy context file
    context_dest = workspace_dir / "context.md"
    if not context_dest.exists():
        shutil.copy(prompt_path, context_dest)

    # Initialize tracking
    best_code = None
    best_speedup = 0.0
    best_version = None
    total_cc_calls = 0
    error_context = ""  # Accumulated errors for feedback
    previous_code = ""  # Previous generated code

    # Check for existing passing versions from previous runs
    existing_versions = list_versions(workspace_dir)
    for v in existing_versions:
        version_dir = workspace_dir / v
        kernel_path = version_dir / "kernel.py"
        existing_result = load_existing_verify_result(version_dir)

        if existing_result and existing_result.get("passed") and kernel_path.exists():
            speedup = existing_result.get("speedup") or 0.0
            if best_version is None or speedup > best_speedup:
                best_speedup = speedup
                best_code = kernel_path.read_text()
                best_version = v
                print(f"Found existing passing version: {v} (speedup: {speedup:.2f}x)")

    # If we already have a passing version meeting target, return early
    if best_version and best_speedup >= target_speedup:
        print(f"Existing version {best_version} already meets target speedup {target_speedup}x")
        return best_code, best_version, best_speedup, 0

    # Initialize PERFORMANCE.md
    update_performance_md(workspace_dir, problem_id, target_speedup, max_cc_calls, 0)

    for call_num in range(1, max_cc_calls + 1):
        print(f"\n=== CC Call {call_num}/{max_cc_calls} ===")
        total_cc_calls = call_num

        before = list_versions(workspace_dir)

        # Build prompt with error context if this is not the first call
        if call_num > 1 and error_context:
            print(f"Feeding back error context to CC...")
            optimize_prompt = load_optimize_prompt(
                gpu_id=gpu_id,
                problem_id=problem_id,
                level=level,
                backend=backend,
                error_context=error_context,
                previous_code=previous_code,
            )
        else:
            # First call: use base prompt
            optimize_prompt = load_optimize_prompt(
                gpu_id=gpu_id,
                problem_id=problem_id,
                level=level,
                backend=backend,
            )

        # Call CC
        success = call_cc(optimize_prompt, workspace_dir, config, str(call_num))
        if not success:
            print(f"CC call {call_num} failed")
            update_performance_md(workspace_dir, problem_id, target_speedup, max_cc_calls, call_num)
            continue

        # Detect new or modified version
        after = list_versions(workspace_dir)
        target_version = detect_new_version(before, after)

        if target_version:
            print(f"New version detected: {target_version}")
        else:
            target_version = get_latest_unverified_version(workspace_dir)
            if target_version:
                print(f"Modified version detected: {target_version}")
            else:
                print(f"No new or modified version detected after CC call {call_num}")
                update_performance_md(workspace_dir, problem_id, target_speedup, max_cc_calls, call_num)
                continue

        # Read kernel code
        kernel_path = workspace_dir / target_version / "kernel.py"
        if not kernel_path.exists():
            print(f"Kernel file not found: {kernel_path}")
            update_performance_md(workspace_dir, problem_id, target_speedup, max_cc_calls, call_num)
            continue

        # Store previous code for next iteration's feedback
        previous_code = kernel_path.read_text()

        # Check if CC already verified this version
        version_dir = workspace_dir / target_version
        existing_result = load_existing_verify_result(version_dir)

        if existing_result:
            print(f"Reusing existing verification result for {target_version}")
            result = existing_result
        else:
            # Verify kernel
            print(f"Verifying {target_version}...")
            result = verify_kernel(
                kernel_path,
                problem_id,
                level,
                backend,
                gpu_id,
                verify_timeout,
            )

            # Save verification result
            save_verify_result(version_dir, result)

        # Update error context if verification failed
        if not result.get("passed", False):
            error = result.get("error", "Unknown error")
            error_context += f"\n\n=== Iteration {call_num} Error ===\n{error}\n"
            # Keep error context manageable - keep last 3 errors
            error_lines = error_context.strip().split("\n")
            if len(error_lines) > 150:  # ~50 lines per error * 3
                error_context = "\n".join(error_lines[-100:])

        # Update PERFORMANCE.md
        update_performance_md(workspace_dir, problem_id, target_speedup, max_cc_calls, call_num)

        if result.get("passed", False):
            print(f"{target_version} passed verification!")
            speedup = result.get("speedup") or 0.0

            if speedup > best_speedup:
                best_speedup = speedup
                best_code = previous_code
                best_version = target_version
                print(f"New best: {best_version} with speedup {best_speedup:.2f}x")

            # For KernelBench, we consider success if kernel passes correctness
            # even if we don't have speedup (target_speedup defaults to 1.0)
            if best_speedup >= target_speedup:
                print(f"Target speedup {target_speedup}x achieved!")
                break
        else:
            error_display = (result.get("error") or "Unknown error")[:ERROR_DISPLAY_LENGTH]
            print(f"{target_version} failed verification: {error_display}")

    return best_code, best_version, best_speedup, total_cc_calls


def main():
    parser = argparse.ArgumentParser(description="Iterative optimizer worker for KernelBench")
    parser.add_argument("--workspace", required=True, help="Workspace directory")
    parser.add_argument("--problem-id", type=int, required=True, help="Problem ID")
    parser.add_argument("--prompt-path", required=True, help="Path to problem prompt")
    parser.add_argument("--level", type=int, required=True, help="KernelBench level")
    parser.add_argument("--backend", required=True, help="Backend (triton/cuda)")
    parser.add_argument("--gpu-id", type=int, required=True, help="GPU ID (must be >= 0)")
    parser.add_argument("--config-path", required=True, help="Path to config.yaml")
    parser.add_argument("--max-cc-calls", type=int, default=10, help="Maximum CC calls")
    parser.add_argument("--target-speedup", type=float, default=1.0, help="Target speedup")
    parser.add_argument("--verify-timeout", type=int, default=600, help="Verification timeout")

    args = parser.parse_args()

    # Validate gpu_id
    if args.gpu_id < 0:
        print(f"Error: GPU ID must be >= 0, got {args.gpu_id}")
        sys.exit(1)

    # Load config
    try:
        import yaml
        with open(args.config_path) as f:
            config = yaml.safe_load(f)
    except ImportError:
        print("Error: pyyaml required. Install: pip install pyyaml")
        sys.exit(1)
    except Exception as e:
        print(f"Error loading config: {e}")
        sys.exit(1)

    workspace_dir = Path(args.workspace)
    prompt_path = Path(args.prompt_path)

    # Run iteration loop
    best_code, best_version, best_speedup, total_cc_calls = run_iteration_loop(
        workspace_dir=workspace_dir,
        problem_id=args.problem_id,
        prompt_path=prompt_path,
        level=args.level,
        backend=args.backend,
        gpu_id=args.gpu_id,
        config=config,
        max_cc_calls=args.max_cc_calls,
        target_speedup=args.target_speedup,
        verify_timeout=args.verify_timeout,
    )

    # Write final result
    result = {
        "best_code": best_code,
        "best_version": best_version,
        "best_speedup": best_speedup,
        "passed": best_version is not None,
        "cc_calls": total_cc_calls,
    }

    result_path = workspace_dir / "_result.json"
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"\n=== Final Result ===")
    print(f"Best version: {best_version}")
    if best_speedup:
        print(f"Best speedup: {best_speedup:.2f}x")
    else:
        print("No passing version")
    print(f"Total CC calls: {total_cc_calls}")
    print(f"Result saved to: {result_path}")

    # Exit with success if we have a passing version
    sys.exit(0 if best_version else 1)


if __name__ == "__main__":
    main()
