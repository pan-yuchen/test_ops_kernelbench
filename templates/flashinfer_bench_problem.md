# FlashInfer-Bench Kernel Generation Task

## Definition Information
- **Name**: {{DEFINITION_NAME}}
- **Op Type**: {{OP_TYPE}}
- **Description**: {{DESCRIPTION}}

## Task Description
You need to generate a high-performance Triton kernel implementation for the operation defined below. Your implementation must produce a Python file containing a `run()` function that is functionally equivalent to the reference implementation.

## Axes (Dimensions)
{{AXES_INFO}}

## Constraints
{{CONSTRAINTS}}

## Inputs
{{INPUTS_INFO}}

## Outputs
{{OUTPUTS_INFO}}

## Reference Implementation
```python
{{REFERENCE_CODE}}
```

## Requirements

### 1. Function Signature
Your implementation MUST provide a `run()` function with the **exact same signature** as the reference implementation above. The function should:
- Accept the same input arguments (names must match exactly)
- Return the same output(s) in the same order
- Handle all dtypes correctly (bfloat16, float16, float32, int32, etc.)

### 2. Kernel Implementation
- Implement the kernel using Triton (Triton DSL)
- The kernel must run on NVIDIA GPU with CUDA
- Handle all edge cases and variable-length dimensions properly
- Use appropriate tiling, blocking, and memory access strategies

### 3. Accuracy Requirements
- Output must match the reference implementation within reasonable tolerance
- For float16/bfloat16: rtol=1e-2, atol=1e-2
- For float32: rtol=1e-3, atol=1e-3
- **Critical**: When using `tl.dot()` with FP32 inputs, set `input_precision="ieee"` to disable TF32

### 4. Performance
- Aim for high performance on NVIDIA GPU (H100/A100)
- Use Triton autotuning where beneficial
- Minimize unnecessary memory copies
- Use appropriate tiling and blocking strategies

## Output Format
Provide a single Python file with:
1. All necessary imports (torch, triton, triton.language, etc.)
2. Triton kernel function(s) with `@triton.jit` decorator
3. A `run()` launcher function matching the reference signature exactly

## Important Notes
- The `run()` function name and parameter names MUST match the reference exactly
- Do NOT include a `if __name__ == "__main__"` block
- Ensure all tensors are created on the correct device
- Handle edge cases like empty batches gracefully
