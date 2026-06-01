# Kernel Generation Task

## Problem Information
- **Level**: {{LEVEL}}
- **Problem ID**: {{PROBLEM_ID}}
- **Problem Name**: {{PROBLEM_NAME}}
- **Backend**: {{BACKEND}}

## Task Description
You need to generate a {{BACKEND}} kernel implementation that replicates the functionality of the reference PyTorch code below.

The kernel must:
1. Produce mathematically equivalent outputs to the reference implementation
2. Run correctly on NVIDIA GPU with CUDA
3. Be optimized for performance

## Reference PyTorch Implementation
```python
{{REFERENCE_CODE}}
```

## Requirements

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

### 4. Performance
- Aim for good performance on NVIDIA GPU
- Avoid unnecessary memory copies
- Use appropriate tiling and blocking strategies

## Output Format
Provide a single Python file with your complete implementation including:
1. All necessary imports
2. {{BACKEND}} kernel code
3. `ModelNew` class using the kernel
4. `get_init_inputs()` and `get_inputs()` functions

## Important Notes
- Tensors returned by `get_inputs()` and `get_init_inputs()` should be on CPU
- `ModelNew` must be a drop-in replacement for the reference `Model` class
- Handle dtype conversions properly
- Do NOT include a `if __name__ == "__main__"` block — the evaluation harness will import your file directly