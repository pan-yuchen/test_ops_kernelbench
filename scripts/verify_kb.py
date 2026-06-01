#!/usr/bin/env python3
"""Batch verify generated KernelBench kernels."""

import argparse
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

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


def load_config(config_path: Path) -> dict:
    """Load YAML config file."""
    if yaml is None:
        print("Error: 'pyyaml' required. Install: pip install pyyaml")
        sys.exit(1)
    with open(config_path) as f:
        return yaml.safe_load(f)


def verify_kernels(
    run_dir: Path,
    level: int,
    backend: str,
    config: dict,
    device_count: int = 1,
    problems: list[int] | None = None,
    timeout: int = 600,
) -> dict:
    """Verify generated kernels using KernelBench eval logic.

    Args:
        run_dir: Run directory containing kernels/
        level: KernelBench level
        backend: Backend (triton/cuda)
        config: Config dict
        device_count: Number of GPUs
        problems: Optional specific problems to verify
        timeout: Timeout per problem

    Returns:
        Results dict
    """
    from tools.verify_single_kb import verify_single_kernel

    import re

    # Collect kernels to verify (KernelBench naming: level_{l}_problem_{id}_sample_{s}_kernel.py)
    pattern = re.compile(r"level_(\d+)_problem_(\d+)_sample_(\d+)_kernel\.py")
    kernel_files = []
    for f in sorted(run_dir.glob("level_*_problem_*_sample_*_kernel.py")):
        m = pattern.match(f.name)
        if m:
            kernel_files.append((int(m.group(2)), f))  # (problem_id, path)

    if not kernel_files:
        raise ValueError(f"No kernel files found in {run_dir}")

    # Filter to specific problems if specified
    if problems:
        filter_problems = set(problems)
        kernel_files = [(pid, f) for pid, f in kernel_files if pid in filter_problems]

    logger.info(f"Found {len(kernel_files)} kernels to verify")

    # Prepare verification requests
    results = {}
    passed = 0
    failed = 0

    # Simple single-GPU verification (expand for multi-GPU later)
    gpu_id = 0

    for problem_id, kernel_file in kernel_files:
        print(f"\nVerifying problem {problem_id}...")
        result = verify_single_kernel(
            code_path=kernel_file,
            problem_id=problem_id,
            level=level,
            backend=backend,
            gpu_id=gpu_id,
            num_correct_trials=5,
            num_perf_trials=10,
            precision="fp32",
            measure_performance=True,
            verbose=False,
        )

        results[problem_id] = result

        if result["passed"]:
            passed += 1
            print(f"  PASSED - Correctness: {result['correctness_trials']}")
            if result.get("speedup"):
                print(f"  Speedup: {result['speedup']:.2f}x")
        else:
            failed += 1
            error = result.get("error", "Unknown error")[:100]
            print(f"  FAILED - {error}")

    total = len(results)
    pass_rate = f"{passed / total * 100:.1f}%" if total > 0 else "0%"

    return {
        "run_name": run_dir.name,
        "level": level,
        "backend": backend,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "summary": {
            "total": total,
            "passed": passed,
            "failed": failed,
            "pass_rate": pass_rate,
        },
        "problems": results,
    }


def main():
    parser = argparse.ArgumentParser(description="Batch verify generated KernelBench kernels")
    parser.add_argument(
        "--run", "-r",
        type=str,
        required=True,
        help="Run directory name to verify"
    )
    parser.add_argument(
        "-p", "--problem",
        type=str,
        default=None,
        help="Specific problem ID(s) to verify, comma-separated"
    )
    parser.add_argument(
        "-d", "--device-count",
        type=int,
        default=1,
        help="Number of GPUs for verification (default: 1)"
    )
    parser.add_argument(
        "--timeout", "-t",
        type=int,
        default=600,
        help="Timeout per problem in seconds (default: 600)"
    )
    parser.add_argument(
        "--config", "-c",
        type=Path,
        default=None,
        help="Path to config.yaml"
    )
    parser.add_argument(
        "--level",
        type=int,
        default=None,
        help="Override level (auto-detected from run if not specified)"
    )
    parser.add_argument(
        "--backend",
        type=str,
        default=None,
        help="Override backend (auto-detected from run if not specified)"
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

    # Load config
    config_path = args.config or (REPO_ROOT / "configs" / "config.yaml")
    config = load_config(config_path)

    # Find run directory
    runs_dir = REPO_ROOT / config.get("paths", {}).get("runs_kb", "runs")
    run_dir = runs_dir / args.run

    if not run_dir.exists():
        print(f"Error: Run directory not found: {run_dir}")
        sys.exit(1)

    # Load run config to get level and backend
    level = args.level
    backend = args.backend or "triton"

    run_config_path = run_dir / "config.yaml"
    if run_config_path.exists():
        run_config = load_config(run_config_path)
        if not level:
            level = run_config.get("level", 1)
        if not backend:
            backend = run_config.get("backend", "triton")

    if not level:
        # Infer from run name
        run_name = args.run
        for l in [1, 2, 3, 4]:
            if f"_level{l}_" in run_name or f"_l{l}_" in run_name:
                level = l
                break
        if not level:
            level = 1  # Default

    # Parse problems
    problem_ids = None
    if args.problem:
        problem_ids = [int(p.strip()) for p in args.problem.split(",")]

    # Run verification
    logger.info(f"Verifying run: {args.run}")
    logger.info(f"Level: {level}, Backend: {backend}")

    try:
        results = verify_kernels(
            run_dir=run_dir,
            level=level,
            backend=backend,
            config=config,
            device_count=args.device_count,
            problems=problem_ids,
            timeout=args.timeout,
        )

        # Save results
        results_path = run_dir / "results.json"
        with open(results_path, "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

        # Print summary
        s = results["summary"]
        print(f"\n{'='*50}")
        print(f"Verification Results: {args.run}")
        print(f"Level: {level}, Backend: {backend}")
        print(f"Total: {s['total']}, Passed: {s['passed']}, Failed: {s['failed']}")
        print(f"Pass Rate: {s['pass_rate']}")
        print(f"Results saved to: {results_path}")
        print(f"{'='*50}")

        # Print failed problems
        if s["failed"] > 0:
            print("\nFailed problems:")
            for prob_id, info in results["problems"].items():
                if not info.get("passed", False):
                    error = info.get("error", "Unknown error")[:100]
                    print(f"  - Problem {prob_id}: {error}")

    except Exception as e:
        logger.error(f"Verification failed: {e}")
        import traceback
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
