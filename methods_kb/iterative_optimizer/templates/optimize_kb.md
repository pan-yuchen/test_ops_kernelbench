# Kernel Generation Task - Iterative Optimization

## Problem Information
- **Problem ID**: {{PROBLEM_ID}}
- **Level**: {{LEVEL}}
- **Backend**: {{BACKEND}}
- **GPU ID**: {{GPU_ID}}

## Context
You need to generate a {{BACKEND}} kernel implementation that replicates the functionality of the reference PyTorch code. This is an ITERATIVE OPTIMIZATION task where you may need to fix errors based on verification feedback.

## Previous Errors (for Fixing)
{{ERROR_CONTEXT}}

## Previous Code Reference
```python
{{PREVIOUS_CODE}}
```

## Reference PyTorch Implementation
(See the attached context.md file for the full reference implementation)

## Task Requirements

### 1. Kernel Implementation
- Implement the kernel using {{BACKEND}} (Triton DSL or CUDA)
- The kernel must run on NVIDIA GPU
- Handle all edge cases properly

### 2. Required Functions
Your implementation MUST provide:
- `get_init_inputs()`: Return a list of arguments for model `__init__` (excluding `self`). Return `[]` if `__init__` takes no extra arguments.
- `get_inputs()`: Return a list of tensors/arguments for the model's `forward` method (excluding `self`). Tensors should be on CPU — the evaluation harness will move them to GPU.
- `ModelNew`: A `torch.nn.Module` class that uses your custom kernel in its `forward` method. It must accept the same constructor arguments and have the same `forward` signature as the reference `Model` class.

### 3. Accuracy Requirements
- Output must match reference within tolerance:
  - FP32: atol=rtol=1e-4
  - FP16/BF16: atol=rtol=1e-2
- Must pass correctness checks across multiple random inputs
- **Critical**: When using `tl.dot()` with FP32 inputs, you MUST set `input_precision="ieee"` to disable TF32 and ensure full FP32 precision. TF32 only has ~10 bits of mantissa and WILL cause correctness failures at 1e-4 tolerance. Example: `tl.dot(a, b, input_precision="ieee")`

### 4. Error Fixing
If there are previous errors:
1. Analyze the error message carefully
2. Fix the issue in your code
3. Ensure the fix addresses the root cause, not just symptoms

### 5. Output
Save your implementation using a versioned directory structure:
1. Check if version directories (`v1/`, `v2/`, ...) already exist
2. If no versions exist: create `v1/` directory
3. If the latest version **passed** verification: create `v{N+1}/` directory
4. If the latest version **failed** verification: **overwrite** it (same directory)
5. Write your complete implementation to `v{N}/kernel.py`

The file should contain:
1. All necessary imports
2. {{BACKEND}} kernel code
3. `ModelNew` class using the kernel
4. `get_init_inputs()` and `get_inputs()` functions

**Version numbering**: Only increment the version number when the previous version PASSED. Failed versions should be overwritten, not create new directories.

## Important Notes
- Tensors returned by `get_inputs()` and `get_init_inputs()` should be on CPU
- `ModelNew` must be a drop-in replacement for the reference `Model` class
- Handle dtype conversions properly
- Do NOT include a `if __name__ == "__main__"` block — the evaluation harness will import your file directly
- Pay special attention to fixing the errors listed above