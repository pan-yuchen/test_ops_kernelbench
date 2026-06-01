#!/usr/bin/env python3
"""Verify a single KernelBench kernel for correctness and performance.

This script uses KernelBench's eval logic to verify generated kernels.
It supports Triton backend and Ascend NPU through torch_npu.
"""

import argparse
import json
import os
import sys
from pathlib import Path

# Add KernelBench to path
SCRIPT_DIR = Path(__file__).resolve().parent
AGENT_BENCH_DIR = SCRIPT_DIR.parent
KERNELBENCH_ROOT = AGENT_BENCH_DIR.parent.parent / "KernelBench"
sys.path.insert(0, str(KERNELBENCH_ROOT / "src"))

from kernelbench.dataset import construct_kernelbench_dataset
from kernelbench.eval import eval_kernel_against_ref, get_tolerance_for_precision
import torch


def verify_single_kernel(
    code_path: Path,
    problem_id: int,
    level: int,
    backend: str,
    gpu_id: int = 0,
    num_correct_trials: int = 5,
    num_perf_trials: int = 10,
    precision: str = "fp32",
    measure_performance: bool = True,
    verbose: bool = False,
) -> dict:
    """Verify a single kernel against the reference implementation.

    Args:
        code_path: Path to the generated kernel Python file
        problem_id: Problem ID in KernelBench
        level: KernelBench level (1-4)
        backend: Backend (triton/cuda)
        gpu_id: GPU ID for execution
        num_correct_trials: Number of correctness trials
        num_perf_trials: Number of performance trials
        precision: Precision (fp32/fp16/bf16)
        measure_performance: Whether to measure performance
        verbose: Verbose output

    Returns:
        Dict with: passed, correctness_trials, error, speedup, metadata
    """
    if not code_path.exists():
        return {
            "passed": False,
            "error": f"Kernel file not found: {code_path}",
            "correctness_trials": "(0/0)",
            "speedup": None,
            "metadata": {},
        }

    # Load dataset and get problem
    try:
        dataset = construct_kernelbench_dataset(level=level, source="local")
        problem = dataset.get_problem_by_id(problem_id)
        ref_code = problem.code
    except Exception as e:
        return {
            "passed": False,
            "error": f"Failed to load problem {problem_id}: {e}",
            "correctness_trials": "(0/0)",
            "speedup": None,
            "metadata": {},
        }

    # Load generated code
    try:
        with open(code_path) as f:
            generated_code = f.read()
    except Exception as e:
        return {
            "passed": False,
            "error": f"Failed to read generated code: {e}",
            "correctness_trials": "(0/0)",
            "speedup": None,
            "metadata": {},
        }

    # Get precision dtype
    precision_map = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}
    dtype = precision_map.get(precision, torch.float32)

    # Set device
    # For Ascend NPU, we use NPU device instead of CUDA
    # Check if NPU is available
    try:
        import torch_npu
        device = torch.device(f"npu:{gpu_id}")
        # Test if NPU is actually available
        _ = torch.zeros(1, device=device)
        print(f"Using NPU device: {device}")
    except (ImportError, AssertionError, RuntimeError):
        # Fall back to CUDA if available, otherwise CPU (will fail)
        if torch.cuda.is_available():
            device = torch.device(f"cuda:{gpu_id}")
            print(f"Using CUDA device: {device}")
        else:
            device = torch.device("cpu")
            print(f"Warning: Using CPU device (will likely fail)")

    # Run evaluation
    try:
        # Set environment for NPU
        if "npu" in str(device):
            os.environ["NPU_VISIBLE_DEVICES"] = str(gpu_id)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

        result = eval_kernel_against_ref(
            original_model_src=ref_code,
            custom_model_src=generated_code,
            seed_num=42,
            num_correct_trials=num_correct_trials,
            num_perf_trials=num_perf_trials,
            measure_performance=measure_performance,
            timing_method="cuda_event" if "cuda" in str(device) else "host_time",
            verbose=verbose,
            build_dir=None,
            device=device,
            backend=backend,
            precision=dtype,
            check_for_excessive_speedup=True,
        )

        if result is None:
            return {
                "passed": False,
                "error": "Evaluation returned None (possible lock file error)",
                "correctness_trials": f"({num_correct_trials}/{num_correct_trials})",
                "speedup": None,
                "metadata": {},
            }

        # Extract results
        passed = result.compiled and result.correctness

        # Get correctness trials info from metadata
        correctness_trials = result.metadata.get("correctness_trials", f"(0/{num_correct_trials})")

        # Calculate speedup if available
        speedup = None
        if measure_performance and result.runtime > 0 and result.ref_runtime > 0:
            speedup = result.ref_runtime / result.runtime

        # Build error message if failed
        error = None
        if not passed:
            errors = []
            if not result.compiled:
                errors.append(f"Compilation failed: {result.metadata.get('compilation_error', 'Unknown')}")
            if result.compiled and not result.correctness:
                errors.append(f"Correctness failed: {result.metadata.get('correctness_issue', 'Output mismatch')}")
            error = "; ".join(errors)

        return {
            "passed": passed,
            "correctness_trials": correctness_trials,
            "error": error,
            "speedup": speedup,
            "metadata": {
                "compiled": result.compiled,
                "correctness": result.correctness,
                "runtime_us": result.runtime,
                "ref_runtime_us": result.ref_runtime,
                "hardware": result.metadata.get("hardware", "Unknown"),
            },
        }

    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        return {
            "passed": False,
            "error": f"Evaluation exception: {str(e)}\n{tb}",
            "correctness_trials": f"({num_correct_trials}/{num_correct_trials})",
            "speedup": None,
            "metadata": {},
        }


def main():
    parser = argparse.ArgumentParser(description="Verify a single KernelBench kernel")
    parser.add_argument("--code", required=True, help="Path to kernel Python file")
    parser.add_argument("--problem-id", type=int, required=True, help="Problem ID")
    parser.add_argument("--level", type=int, required=True, help="KernelBench level (1-4)")
    parser.add_argument("--backend", default="triton", help="Backend (triton/cuda)")
    parser.add_argument("--gpu-id", type=int, default=0, help="GPU/NPU ID")
    parser.add_argument("--num-correct-trials", type=int, default=5, help="Number of correctness trials")
    parser.add_argument("--num-perf-trials", type=int, default=10, help="Number of performance trials")
    parser.add_argument("--precision", default="fp32", choices=["fp32", "fp16", "bf16"], help="Precision")
    parser.add_argument("--no-performance", action="store_true", help="Skip performance measurement")
    parser.add_argument("--output-dir", help="Output directory for verification results")
    parser.add_argument("--output-json", action="store_true", help="Output JSON to stdout")
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose output")

    args = parser.parse_args()

    # Run verification
    result = verify_single_kernel(
        code_path=Path(args.code),
        problem_id=args.problem_id,
        level=args.level,
        backend=args.backend,
        gpu_id=args.gpu_id,
        num_correct_trials=args.num_correct_trials,
        num_perf_trials=args.num_perf_trials,
        precision=args.precision,
        measure_performance=not args.no_performance,
        verbose=args.verbose,
    )

    # Output to stdout if requested
    if args.output_json:
        print(json.dumps(result, indent=2, ensure_ascii=False))

    # Save to output directory if specified
    if args.output_dir:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / "verify.json"
        with open(output_path, "w") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)

    # Print summary
    status = "PASSED" if result["passed"] else "FAILED"
    print(f"\nVerification Result: {status}")
    print(f"Correctness: {result['correctness_trials']}")
    if result.get("speedup"):
        print(f"Speedup: {result['speedup']:.2f}x")
    if result.get("error"):
        print(f"Error: {result['error'][:200]}...")

    # Exit with appropriate code
    sys.exit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()