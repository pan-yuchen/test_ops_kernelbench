#!/usr/bin/env python3
"""Verify a single FlashInfer-Bench solution for correctness and performance.

Self-contained verifier that directly executes the reference and solution code
without depending on the flashinfer-bench CLI (avoids torch version issues).
"""

import argparse
import importlib.util
import json
import logging
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
AGENT_BENCH_DIR = SCRIPT_DIR.parent
FLASHINFER_BENCH_ROOT = AGENT_BENCH_DIR.parent.parent / "flashinfer-bench-main"
FLASHINFER_TRACE_ROOT = FLASHINFER_BENCH_ROOT / "flashinfer_trace"
WORKLOADS_ROOT = FLASHINFER_TRACE_ROOT / "workloads"

logger = logging.getLogger(__name__)

# dtype string -> torch dtype
DTYPE_MAP = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float8_e4m3fn": torch.float8_e4m3fn,
    "float8_e5m2": torch.float8_e5m2,
    "int64": torch.int64,
    "int32": torch.int32,
    "int16": torch.int16,
    "int8": torch.int8,
    "bool": torch.bool,
}

# dtype -> whether it's integer-like (use randint instead of randn)
INTEGER_DTYPES = {torch.int64, torch.int32, torch.int16, torch.int8, torch.bool}


def find_definition_json(definition_name: str, definitions_root: Path = None) -> Path | None:
    """Find the definition JSON file for a given definition name."""
    if definitions_root is None:
        definitions_root = FLASHINFER_BENCH_ROOT / "flashinfer_trace" / "definitions"
    for json_file in definitions_root.rglob(f"{definition_name}.json"):
        return json_file
    return None


_temp_files = []  # Keep temp files alive for Triton JIT source access


def load_module_from_code(code: str, module_name: str = "solution_module") -> Any:
    """Load a Python module from source code string.

    Note: temp files are NOT deleted immediately because Triton's @triton.jit
    needs to read source code at kernel launch time. Files are cleaned up at exit.
    """
    f = tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=False)
    f.write(code)
    f.flush()
    f.close()
    _temp_files.append(f.name)
    spec = importlib.util.spec_from_file_location(module_name, f.name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


import atexit

def _cleanup_temp_files():
    for path in _temp_files:
        try:
            os.unlink(path)
        except OSError:
            pass

atexit.register(_cleanup_temp_files)


def resolve_axes(axes_spec: dict, batch_size: int = 4) -> dict:
    """Resolve axis values: fill in var axes with given batch_size."""
    resolved = {}
    for name, info in axes_spec.items():
        if info.get("type") == "const":
            resolved[name] = info["value"]
        else:
            # Variable axis — use batch_size for 'batch_size', or a reasonable default
            if name == "batch_size":
                resolved[name] = batch_size
            elif name in ("num_pages", "num_kv_indices"):
                resolved[name] = batch_size * 4
            elif name == "len_indptr":
                resolved[name] = batch_size + 1
            else:
                resolved[name] = batch_size
    return resolved


def generate_tensor(shape_spec: list, dtype_str: str, axes: dict, device: str) -> torch.Tensor:
    """Generate a random tensor based on shape specification and dtype."""
    # Resolve shape dimensions
    shape = []
    for dim in shape_spec:
        if isinstance(dim, int):
            shape.append(dim)
        elif isinstance(dim, str):
            if dim in axes:
                shape.append(axes[dim])
            else:
                shape.append(4)  # fallback
        else:
            shape.append(4)

    dtype = DTYPE_MAP.get(dtype_str, torch.float32)

    if dtype in INTEGER_DTYPES:
        if dtype == torch.bool:
            return torch.randint(0, 2, shape, dtype=dtype, device=device)
        return torch.randint(0, 10, shape, dtype=dtype, device=device)
    else:
        # For float types, generate in float32 then cast
        t = torch.randn(shape, dtype=torch.float32, device=device)
        if dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            # Scale down to avoid overflow in fp8
            t = t * 0.1
        return t.to(dtype)


def generate_scalar(dtype_str: str) -> float | int:
    """Generate a scalar value based on dtype."""
    if "int" in dtype_str:
        return 1
    return 1.0 / (128 ** 0.5)  # common sm_scale


def generate_paged_attention_inputs(definition: dict, axes: dict, device: str) -> dict | None:
    """Generate constraint-aware inputs for paged attention definitions.

    Handles the special constraints:
    - kv_indptr must be monotonically non-decreasing, starting at 0
    - kv_indptr[-1] == num_kv_indices
    - kv_indices values must be valid page indices in [0, num_pages)

    Returns None if this definition is not a paged attention type.
    """
    input_names = set(definition.get("inputs", {}).keys())
    # Detect paged attention by checking for characteristic input names
    if not {"kv_indptr", "kv_indices"}.issubset(input_names):
        return None

    batch_size = axes.get("batch_size", 4)
    num_pages = axes.get("num_pages", batch_size * 4)

    # Generate kv_indptr: monotonically non-decreasing, starting at 0
    # Each batch element gets a random number of KV tokens
    import numpy as np
    rng = np.random.RandomState(42 + batch_size)
    kv_lens = rng.randint(1, max(2, num_pages // max(batch_size, 1)), size=batch_size)
    kv_indptr_np = np.zeros(batch_size + 1, dtype=np.int32)
    kv_indptr_np[1:] = np.cumsum(kv_lens)
    total_kv = int(kv_indptr_np[-1])

    # Update axes to reflect actual num_kv_indices
    axes["num_kv_indices"] = total_kv
    axes["len_indptr"] = batch_size + 1

    # Generate kv_indices: valid page indices in [0, num_pages)
    # Make sure num_pages is large enough
    if num_pages < total_kv:
        num_pages = total_kv + 1
        axes["num_pages"] = num_pages
    kv_indices_np = rng.randint(0, num_pages, size=total_kv).astype(np.int32)

    # Now generate all inputs
    inputs = {}
    for name, spec in definition.get("inputs", {}).items():
        shape = spec.get("shape")
        dtype_str = spec.get("dtype", "float32")
        if shape is None:
            inputs[name] = generate_scalar(dtype_str)
        elif name == "kv_indptr":
            inputs[name] = torch.from_numpy(kv_indptr_np).to(device)
        elif name == "kv_indices":
            inputs[name] = torch.from_numpy(kv_indices_np).to(device)
        else:
            inputs[name] = generate_tensor(shape, dtype_str, axes, device)

    return inputs


def generate_inputs(definition: dict, axes: dict, device: str) -> dict:
    """Generate input tensors based on definition spec."""
    # Try constraint-aware generation for paged attention
    paged_inputs = generate_paged_attention_inputs(definition, axes, device)
    if paged_inputs is not None:
        return paged_inputs

    inputs = {}
    for name, spec in definition.get("inputs", {}).items():
        shape = spec.get("shape")
        dtype_str = spec.get("dtype", "float32")
        if shape is None:
            # Scalar input
            inputs[name] = generate_scalar(dtype_str)
        else:
            inputs[name] = generate_tensor(shape, dtype_str, axes, device)
    return inputs


# ============================================================
# Workload mode functions
# ============================================================


def find_workload_jsonl(definition_name: str) -> Path | None:
    """Find the workload jsonl file for a given definition name."""
    for jsonl_file in WORKLOADS_ROOT.rglob(f"{definition_name}.jsonl"):
        return jsonl_file
    return None


def load_workloads(jsonl_path: Path) -> list[dict]:
    """Parse a workload jsonl file and return a list of workload entries."""
    workloads = []
    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
                workload = entry.get("workload")
                if workload:
                    workloads.append(workload)
            except json.JSONDecodeError:
                continue
    return workloads


def generate_inputs_from_workload(
    definition: dict,
    workload: dict,
    device: str,
) -> dict:
    """Generate inputs based on workload spec.

    Each input can be:
    - "random": generate random tensor using definition shape + workload axes
    - "scalar": use the literal value
    - "safetensors": load tensor from a safetensors file
    """
    axes = workload.get("axes", {})
    input_specs = workload.get("inputs", {})
    definition_inputs = definition.get("inputs", {})

    inputs = {}
    for name, wl_spec in input_specs.items():
        input_type = wl_spec.get("type", "random")

        if input_type == "scalar":
            inputs[name] = wl_spec.get("value")

        elif input_type == "safetensors":
            rel_path = wl_spec.get("path", "").lstrip("./")
            tensor_key = wl_spec.get("tensor_key", name)
            abs_path = FLASHINFER_TRACE_ROOT / rel_path

            if not abs_path.exists():
                raise FileNotFoundError(
                    f"Safetensors file not found: {abs_path}\n"
                    f"Run 'python tools/download_workload_data.py' to download workload data."
                )

            from safetensors.torch import load_file
            tensors = load_file(str(abs_path))
            if tensor_key not in tensors:
                raise KeyError(f"Tensor key '{tensor_key}' not found in {abs_path}. Available: {list(tensors.keys())}")
            inputs[name] = tensors[tensor_key].to(device)

        else:
            # "random" type — use definition shape + workload axes
            def_spec = definition_inputs.get(name, {})
            shape_spec = def_spec.get("shape")
            dtype_str = def_spec.get("dtype", "float32")

            if shape_spec is None:
                inputs[name] = generate_scalar(dtype_str)
            else:
                # Merge workload axes with definition const axes
                resolved_axes = {}
                for ax_name, ax_info in definition.get("axes", {}).items():
                    if ax_info.get("type") == "const":
                        resolved_axes[ax_name] = ax_info["value"]
                    elif ax_name in axes:
                        resolved_axes[ax_name] = axes[ax_name]
                    else:
                        resolved_axes[ax_name] = 4  # fallback
                inputs[name] = generate_tensor(shape_spec, dtype_str, resolved_axes, device)

    return inputs


def _normalize_outputs(outputs, definition=None) -> tuple:
    """Normalize kernel outputs (dict, tuple, list, or single tensor) to a tuple of tensors.

    If definition is provided, dict outputs are ordered by definition's output key order.
    Otherwise, dict outputs are ordered by sorted keys.
    """
    if isinstance(outputs, dict):
        if definition is not None:
            # Use definition's output key order
            output_keys = list(definition.get("outputs", {}).keys())
            return tuple(outputs[k] for k in output_keys if k in outputs)
        # Fallback: sorted key order
        return tuple(outputs[k] for k in sorted(outputs.keys()))
    if isinstance(outputs, torch.Tensor):
        return (outputs,)
    if isinstance(outputs, (tuple, list)):
        return tuple(outputs)
    return (outputs,)


def compare_outputs(ref_outputs, sol_outputs, rtol: float = 1e-2, atol: float = 1e-2, definition=None) -> dict:
    """Compare reference and solution outputs."""
    # Normalize to tuples (handles dict, tuple, list, single tensor)
    ref_outputs = _normalize_outputs(ref_outputs, definition)
    sol_outputs = _normalize_outputs(sol_outputs, definition)

    if len(ref_outputs) != len(sol_outputs):
        return {
            "match": False,
            "error": f"Output count mismatch: ref={len(ref_outputs)}, sol={len(sol_outputs)}",
            "max_abs_error": float("inf"),
            "max_rel_error": float("inf"),
        }

    max_abs = 0.0
    max_rel = 0.0
    for i, (r, s) in enumerate(zip(ref_outputs, sol_outputs)):
        if not isinstance(r, torch.Tensor) or not isinstance(s, torch.Tensor):
            continue
        r_f32 = r.to(torch.float32)
        s_f32 = s.to(torch.float32)

        if r_f32.shape != s_f32.shape:
            return {
                "match": False,
                "error": f"Shape mismatch at output {i}: ref={r_f32.shape}, sol={s_f32.shape}",
                "max_abs_error": float("inf"),
                "max_rel_error": float("inf"),
            }

        abs_diff = (r_f32 - s_f32).abs()
        abs_err = abs_diff.max().item()
        max_abs = max(max_abs, abs_err)

        denom = r_f32.abs().clamp(min=1e-12)
        rel_err = (abs_diff / denom).max().item()
        max_rel = max(max_rel, rel_err)

    match = max_abs <= atol or max_rel <= rtol
    return {
        "match": match,
        "error": None if match else f"Tolerance exceeded: abs={max_abs:.6e} (tol={atol}), rel={max_rel:.6e} (tol={rtol})",
        "max_abs_error": max_abs,
        "max_rel_error": max_rel,
    }


def time_function(fn, inputs: dict, warmup: int = 3, repeat: int = 10) -> float:
    """Time a function in milliseconds using CUDA events."""
    device = None
    for v in inputs.values():
        if isinstance(v, torch.Tensor) and v.is_cuda:
            device = v.device
            break

    # Warmup
    for _ in range(warmup):
        fn(**inputs)

    if device is not None:
        torch.cuda.synchronize(device)

    start_events = [torch.cuda.Event(enable_timing=True) for _ in range(repeat)]
    end_events = [torch.cuda.Event(enable_timing=True) for _ in range(repeat)]

    for i in range(repeat):
        start_events[i].record()
        fn(**inputs)
        end_events[i].record()

    torch.cuda.synchronize(device)

    times = [s.elapsed_time(e) for s, e in zip(start_events, end_events)]
    return sum(sorted(times)[1:-1]) / max(len(times) - 2, 1)  # trimmed mean


def verify_single_kernel(
    code_path: Path,
    definition_name: str,
    gpu_id: int = 0,
    timeout: int = 300,
    num_trials: int = 5,
    measure_performance: bool = True,
    verbose: bool = False,
    use_workloads: bool = False,
) -> dict:
    """Verify a single generated kernel by comparing with the reference.

    Args:
        code_path: Path to the generated Python file
        definition_name: Name of the FlashInfer-Bench definition
        gpu_id: GPU ID for execution
        timeout: Timeout in seconds
        num_trials: Number of correctness trials with different random inputs
        measure_performance: Whether to measure performance
        verbose: Verbose output
        use_workloads: If True, use real workload data from jsonl files

    Returns:
        Dict with: passed, error, speedup, metadata
    """
    if not code_path.exists():
        return {
            "passed": False,
            "error": f"Solution file not found: {code_path}",
            "speedup": None,
            "metadata": {},
        }

    # Find and load definition JSON
    def_json_path = find_definition_json(definition_name)
    if def_json_path is None:
        return {
            "passed": False,
            "error": f"Definition JSON not found for: {definition_name}",
            "speedup": None,
            "metadata": {},
        }

    with open(def_json_path) as f:
        definition = json.load(f)

    reference_code = definition.get("reference")
    if not reference_code:
        return {
            "passed": False,
            "error": "No reference code in definition",
            "speedup": None,
            "metadata": {},
        }

    # Read solution code
    try:
        solution_code = code_path.read_text()
    except Exception as e:
        return {
            "passed": False,
            "error": f"Failed to read solution code: {e}",
            "speedup": None,
            "metadata": {},
        }

    # Set device
    device = f"cuda:{gpu_id}"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    # Load modules
    try:
        ref_module = load_module_from_code(reference_code, "ref_module")
        ref_fn = ref_module.run
    except Exception as e:
        return {
            "passed": False,
            "error": f"Failed to load reference module: {e}\n{traceback.format_exc()}",
            "speedup": None,
            "metadata": {},
        }

    try:
        sol_module = load_module_from_code(solution_code, "sol_module")
        sol_fn = sol_module.run
    except Exception as e:
        return {
            "passed": False,
            "error": f"Failed to load solution module: {e}\n{traceback.format_exc()}",
            "speedup": None,
            "metadata": {"compilation_failed": True},
        }

    axes_spec = definition.get("axes", {})

    # Branch: workload mode vs simulated mode
    if use_workloads:
        return _verify_with_workloads(
            definition=definition,
            definition_name=definition_name,
            ref_fn=ref_fn,
            sol_fn=sol_fn,
            device=device,
            num_trials=num_trials,
            measure_performance=measure_performance,
            verbose=verbose,
        )

    # --- Simulated mode (default, existing behavior) ---

    # Run correctness trials with different batch sizes
    batch_sizes = [1, 4, 16, 64, 128][:num_trials]
    passed_trials = 0
    trial_results = []

    for batch_size in batch_sizes:
        axes = resolve_axes(axes_spec, batch_size=batch_size)

        try:
            inputs = generate_inputs(definition, axes, device)
        except Exception as e:
            trial_results.append({"batch_size": batch_size, "passed": False, "error": f"Input gen failed: {e}"})
            continue

        # Run reference
        try:
            with torch.no_grad():
                ref_out = ref_fn(**inputs)
        except Exception as e:
            trial_results.append({"batch_size": batch_size, "passed": False, "error": f"Reference failed: {e}"})
            continue

        # Run solution
        try:
            with torch.no_grad():
                sol_out = sol_fn(**inputs)
        except Exception as e:
            trial_results.append({"batch_size": batch_size, "passed": False, "error": f"Solution failed: {e}"})
            continue

        # Compare - use relaxed tolerances for bfloat16 outputs (512-dim dot product accumulation)
        # Determine tolerances based on output dtypes
        out_dtypes = set()
        ref_list = ref_out if isinstance(ref_out, (tuple, list)) else (ref_out,)
        for r in ref_list:
            if isinstance(r, torch.Tensor):
                out_dtypes.add(r.dtype)
        if torch.bfloat16 in out_dtypes or torch.float16 in out_dtypes:
            trial_rtol, trial_atol = 5e-2, 5e-2
        else:
            trial_rtol, trial_atol = 1e-3, 1e-3
        cmp = compare_outputs(ref_out, sol_out, rtol=trial_rtol, atol=trial_atol, definition=definition)
        trial_passed = cmp["match"]
        if trial_passed:
            passed_trials += 1

        trial_results.append({
            "batch_size": batch_size,
            "passed": trial_passed,
            "max_abs_error": cmp.get("max_abs_error"),
            "max_rel_error": cmp.get("max_rel_error"),
            "error": cmp.get("error"),
        })

        if verbose:
            status = "PASS" if trial_passed else "FAIL"
            logger.debug(f"  Trial batch_size={batch_size}: {status} abs={cmp.get('max_abs_error', 'N/A'):.6e}")

    total_trials = len(batch_sizes)
    all_passed = passed_trials == total_trials

    # Measure performance if all correctness trials passed
    speedup = None
    ref_time_ms = None
    sol_time_ms = None
    if all_passed and measure_performance:
        try:
            perf_axes = resolve_axes(axes_spec, batch_size=64)
            perf_inputs = generate_inputs(definition, perf_axes, device)
            ref_time_ms = time_function(ref_fn, perf_inputs)
            sol_time_ms = time_function(sol_fn, perf_inputs)
            if ref_time_ms > 0 and sol_time_ms > 0:
                speedup = ref_time_ms / sol_time_ms
        except Exception as e:
            logger.warning(f"Performance measurement failed: {e}")

    return {
        "passed": all_passed,
        "error": None if all_passed else f"{total_trials - passed_trials}/{total_trials} trials failed",
        "speedup": speedup,
        "correctness_trials": f"({passed_trials}/{total_trials})",
        "metadata": {
            "trials": trial_results,
            "ref_time_ms": ref_time_ms,
            "sol_time_ms": sol_time_ms,
        },
    }


def _verify_with_workloads(
    definition: dict,
    definition_name: str,
    ref_fn,
    sol_fn,
    device: str,
    num_trials: int,
    measure_performance: bool,
    verbose: bool,
) -> dict:
    """Verify using real workload data from jsonl files."""
    # Find workload jsonl
    jsonl_path = find_workload_jsonl(definition_name)
    if jsonl_path is None:
        return {
            "passed": False,
            "error": f"No workload jsonl found for: {definition_name}",
            "speedup": None,
            "metadata": {},
        }

    # Load workloads
    workloads = load_workloads(jsonl_path)
    if not workloads:
        return {
            "passed": False,
            "error": f"No workloads in jsonl: {jsonl_path}",
            "speedup": None,
            "metadata": {},
        }

    # Select trials: uniformly sample if more workloads than num_trials
    total_workloads = len(workloads)
    if total_workloads <= num_trials:
        selected = workloads
    else:
        step = total_workloads / num_trials
        selected = [workloads[int(i * step)] for i in range(num_trials)]

    passed_trials = 0
    trial_results = []

    for i, workload in enumerate(selected):
        wl_axes = workload.get("axes", {})
        trial_label = f"workload[{i}] axes={wl_axes}"

        try:
            inputs = generate_inputs_from_workload(definition, workload, device)
        except Exception as e:
            trial_results.append({"workload_idx": i, "axes": wl_axes, "passed": False, "error": f"Input gen failed: {e}"})
            continue

        # Run reference
        try:
            with torch.no_grad():
                ref_out = ref_fn(**inputs)
        except Exception as e:
            trial_results.append({"workload_idx": i, "axes": wl_axes, "passed": False, "error": f"Reference failed: {e}"})
            continue

        # Run solution
        try:
            with torch.no_grad():
                sol_out = sol_fn(**inputs)
        except Exception as e:
            trial_results.append({"workload_idx": i, "axes": wl_axes, "passed": False, "error": f"Solution failed: {e}"})
            continue

        # Compare - determine tolerances based on output dtypes
        out_dtypes = set()
        ref_list = ref_out if isinstance(ref_out, (tuple, list)) else (ref_out,)
        for r in ref_list:
            if isinstance(r, torch.Tensor):
                out_dtypes.add(r.dtype)
        if torch.bfloat16 in out_dtypes or torch.float16 in out_dtypes:
            trial_rtol, trial_atol = 5e-2, 5e-2
        else:
            trial_rtol, trial_atol = 1e-3, 1e-3

        cmp = compare_outputs(ref_out, sol_out, rtol=trial_rtol, atol=trial_atol, definition=definition)
        trial_passed = cmp["match"]
        if trial_passed:
            passed_trials += 1

        trial_results.append({
            "workload_idx": i,
            "axes": wl_axes,
            "passed": trial_passed,
            "max_abs_error": cmp.get("max_abs_error"),
            "max_rel_error": cmp.get("max_rel_error"),
            "error": cmp.get("error"),
        })

        if verbose:
            status = "PASS" if trial_passed else "FAIL"
            logger.debug(f"  Trial {trial_label}: {status} abs={cmp.get('max_abs_error', 'N/A'):.6e}")

    num_selected = len(selected)
    all_passed = passed_trials == num_selected

    # Measure performance: pick a medium-sized workload
    speedup = None
    ref_time_ms = None
    sol_time_ms = None
    if all_passed and measure_performance:
        try:
            # Sort workloads by total axes product, pick median
            def _workload_size(wl):
                axes = wl.get("axes", {})
                size = 1
                for v in axes.values():
                    if isinstance(v, (int, float)):
                        size *= max(v, 1)
                return size

            sorted_wls = sorted(workloads, key=_workload_size)
            perf_wl = sorted_wls[len(sorted_wls) // 2]
            perf_inputs = generate_inputs_from_workload(definition, perf_wl, device)
            ref_time_ms = time_function(ref_fn, perf_inputs)
            sol_time_ms = time_function(sol_fn, perf_inputs)
            if ref_time_ms > 0 and sol_time_ms > 0:
                speedup = ref_time_ms / sol_time_ms
        except Exception as e:
            logger.warning(f"Performance measurement failed: {e}")

    return {
        "passed": all_passed,
        "error": None if all_passed else f"{num_selected - passed_trials}/{num_selected} workload trials failed",
        "speedup": speedup,
        "correctness_trials": f"({passed_trials}/{num_selected})",
        "metadata": {
            "trials": trial_results,
            "ref_time_ms": ref_time_ms,
            "sol_time_ms": sol_time_ms,
            "total_workloads": total_workloads,
            "passed_workloads": passed_trials,
            "mode": "workload",
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Verify a single FlashInfer-Bench solution")
    parser.add_argument("--code", required=True, help="Path to solution Python file")
    parser.add_argument("--definition", required=True, help="Definition name")
    parser.add_argument("--gpu-id", type=int, default=0, help="GPU ID")
    parser.add_argument("--timeout", type=int, default=300, help="Timeout in seconds")
    parser.add_argument("--num-trials", type=int, default=5, help="Number of correctness trials")
    parser.add_argument("--no-performance", action="store_true", help="Skip performance measurement")
    parser.add_argument("--use-workloads", action="store_true", help="Use real workload data for verification")
    parser.add_argument("--output-json", action="store_true", help="Output JSON to stdout")
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose output")

    args = parser.parse_args()

    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(level=log_level, format="%(asctime)s [%(levelname)s] %(message)s")

    result = verify_single_kernel(
        code_path=Path(args.code),
        definition_name=args.definition,
        gpu_id=args.gpu_id,
        timeout=args.timeout,
        num_trials=args.num_trials,
        measure_performance=not args.no_performance,
        verbose=args.verbose,
        use_workloads=args.use_workloads,
    )

    if args.output_json:
        print(json.dumps(result, indent=2, ensure_ascii=False, default=str))

    status = "PASSED" if result["passed"] else "FAILED"
    print(f"\nVerification: {status}")
    print(f"Correctness: {result.get('correctness_trials', 'N/A')}")
    if result.get("speedup"):
        print(f"Speedup: {result['speedup']:.2f}x")
    if result.get("error"):
        print(f"Error: {result['error'][:200]}")

    sys.exit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
