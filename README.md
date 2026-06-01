# KernelBench LLM Evaluation Framework

This repository contains the evaluation framework for testing LLM-generated kernels on the KernelBench benchmark suite.

## Overview

This framework enables automated evaluation of Large Language Models (LLMs) for generating high-performance CUDA/Triton kernels. It integrates with the KernelBench benchmark suite to provide standardized testing and validation.

## Key Components

### 1. Prompt Generation
- `generate_prompts_kb.py`: Generates standardized prompts for KernelBench problems
- Supports multiple levels (1-4) of KernelBench problems
- Template-based prompt generation for consistency

### 2. LLM Agent Methods
- **naive_cc**: Single-pass LLM kernel generation
- **iterative_optimizer**: Multi-round optimization with external validation feedback

### 3. Automated Testing
- `test_ops_kb.sh`: One-click testing script
- Parallel execution across multiple GPUs
- Progress tracking and checkpointing

### 4. Validation
- `verify_kb.py`: Batch verification of generated kernels
- Integration with KernelBench's official evaluation logic
- Correctness and performance metrics

## Usage

### Prerequisites
- Python dependencies from `requirements.txt`
- A local KernelBench checkout next to this repository:
  `../KernelBench`
- An API key provided through the environment, for example:
  `OPENAI_API_KEY=...`

Recommended directory layout:
```text
workspace/
  KernelBench/
  test_ops_kernelbench/
```

Install KernelBench next to this repository:
```bash
cd workspace
git clone https://github.com/ScalingIntelligence/KernelBench.git
git clone <your-repo-url> test_ops_kernelbench
cd test_ops_kernelbench
pip install -r requirements.txt
```

### Quick Start
```bash
# Test a specific problem
./scripts/test_ops_kb.sh -l 1 -p 1

# Test entire level 1
./scripts/test_ops_kb.sh -l 1

# Use iterative optimizer method
./scripts/test_ops_kb.sh -l 1 -m iterative_optimizer
```

### Configuration
- `configs/config.yaml`: Main configuration file
- `configs/config.example.yaml`: Example configuration
- Put private overrides in `configs/config.local.yaml` or environment variables.

## Results
Evaluation results and reports are stored in the `results/` directory.

## License
This project is licensed under the MIT License - see the LICENSE file for details.
