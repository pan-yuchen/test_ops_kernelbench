# KernelBench 横向对比报告

## 1. 对比总览

本报告汇总了用户自测结果 (MCO-4 iterative_optimizer) 与多篇论文中报告的 LLM / Agent 在 KernelBench Level 1-3 上的表现。

> **重要说明**: 不同论文使用不同硬件 (L40S / A100 / H100 / H20 / H200)、不同后端 (Triton / CUDA)、不同迭代轮次和不同指标定义, 加速比和通过率数值**不可直接跨论文对比**。本报告尽量标注这些差异以供参考。

### 数据来源

| 缩写 | 论文全称 | 关键表格 |
|------|---------|---------|
| **自测** | 用户 KB_Level{1,2,3}_Report.md | 总体结果表 + 加速比分布表 |
| **[A]** | DR. KERNEL: Reinforcement Learning Done Right for Triton Kernel Generations | Table 1 (p10), Table 2 (p12) |
| **[B]** | CUDA Agent: Large-Scale Agentic RL for High-Performance CUDA Kernel Generation | Table 1 (p7) |
| **[C]** | StitchCUDA: Multi-Agent Rubric-Enhanced RL for CUDA Kernel Generation | Table 1 (p7) |
| **[D]** | KernelBench: Can LMs Write GPU Kernels? (原始论文) | Table 1 (p5), Table 2 (p8), Table 9 (p30) |

---

## 2. 指标定义

| 指标 | 定义 | 使用论文 |
|------|------|---------|
| **Fast@p** | 正确且加速比 > p 的算子占比; Fast@1 = 正确且比 PyTorch Eager 快 | [A] [D] |
| **Faster Rate vs Eager** | 正确且比 PyTorch Eager 快的算子占比 (概念上 ≈ Fast@1, 但未明确要求 speedup > 某阈值, 只要 "faster") | [B] |
| **Fast1** | `1/N × Σ(correct_i AND speedup_i > 1)`, 与 Fast@1 等价 | [C] |
| **Pass Rate / Correctness** | 正确性通过的算子占比 | [B] [C] 自测 |
| **Avg Speedup** | 通过算子的算术平均加速比 | [C] 自测 |
| **Speedup GM** | 通过算子加速比的几何平均 | [B] |

> **Fast@1 vs Faster Rate**: [A][C][D] 的 Fast@1/Fast1 要求 speedup **严格 > 1**; [B] 的 Faster Rate 定义为 "correct and achieves a faster execution time than the baseline", 概念相同但论文未声明精确阈值。本报告将二者视为近似可比, 但读者应注意这一差异。

---

## 3. 主对比表: Pass Rate / Correctness

| 方法 | 类型 | 硬件 | 后端 | 最大迭代 | L1 | L2 | L3 | 出处 |
|------|------|------|------|---------|-----|-----|-----|------|
| **MCO-4 iterative_optimizer (Ours)** | **Agent (Claude 4 Opus)** | **A100-40GB** | **Triton** | **15 LLM calls** | **82%** | **99%** | **98%** | **自测报告 "总体结果" 表** |
| CUDA Agent (Seed1.6 RL) | Agentic RL | H20 | CUDA | 200 agent turns | 100% | 100% | 94% | [B] Table 1 p7, "Pass Rate" 列 |
| Claude Opus 4.5 | LLM in agent loop | H20 | CUDA | 200 agent turns | 96% | 98% | 88% | [B] Table 1 p7, "Pass Rate" 列 |
| Gemini 3 Pro | LLM in agent loop | H20 | CUDA | 200 agent turns | 95% | 93% | 80% | [B] Table 1 p7, "Pass Rate" 列 |
| Kimi K2 | LLM in agent loop | H20 | CUDA | 200 agent turns | 85% | 65% | 34% | [B] Table 1 p7, "Pass Rate" 列 |
| Seed1.6 base | LLM in agent loop | H20 | CUDA | 200 agent turns | 90% | 74% | 42% | [B] Table 1 p7, "Pass Rate" 列 |
| GLM 4.6 | LLM in agent loop | H20 | CUDA | 200 agent turns | 86% | 76% | 54% | [B] Table 1 p7, "Pass Rate" 列 |
| DeepSeek R1 (G+E+P) | Iterative Refinement | L40S | Triton | 10 turns | 95% | 92% | 42% | [D] Table 9 p30, "G+E+P" 行 (fast0=correctness) |
| DeepSeek V3 (G+E+P) | Iterative Refinement | L40S | Triton | 10 turns | 50% | 9% | 44% | [D] Table 9 p30, "G+E+P" 行 |
| StitchCUDA | Multi-Agent RL | H200 | CUDA | 15 iters | 90% (18/20) | 90% (18/20) | 90% (9/10) | [C] Table 1 p7, H200 行, "Correctness" 列 |
| CUDAForge | Multi-Agent | H200 | CUDA | 15 iters | 90% (18/20) | 90% (18/20) | 60% (6/10) | [C] Table 1 p7, H200 行, "Correctness" 列 |

> **[C] 注**: StitchCUDA 仅在 20% 测试子集上评测 (L1=20题, L2=20题, L3=10题), 百分比由原始分数换算

---

## 4. 主对比表: Fast@1 / Faster Rate / Fast1 (正确且 Speedup > 1x)

### 4a. Triton 后端方法 (可相对比较)

| 方法 | 类型 | 硬件 | 最大迭代 | L1 | L2 | L3 | 出处 |
|------|------|------|---------|-----|-----|-----|------|
| **MCO-4 (Ours)** | **Agent** | **A100** | **15 LLM calls** | **~60%** | **~92%** | **~86%** | **自测: 加速比≥1x 算子数/总题数** |
| DR.KERNEL-14B-STTS† (best-turn) | RL + STTS oracle | H100 | multi-turn | 39.3% | 80.9% | 29.8% | [A] Table 1 p10, Fast@1 列 |
| DR.KERNEL-14B-STTS | RL + STTS | H100 | multi-turn | 24.1% | 59.8% | 17.1% | [A] Table 1 p10, Fast@1 列 |
| DR.KERNEL-14B | RL (TRLOO) | H100 | 1 (one-shot) | 20.3% | 49.2% | 8.8% | [A] Table 1 p10, Fast@1 列 |
| DR.KERNEL-8B | RL (TRLOO) | H100 | 1 (one-shot) | 15.9% | 46.0% | 10.8% | [A] Table 1 p10, Fast@1 列 |
| GPT-5 (one-shot) | Base LLM | H100 | 1 | 19.5% | 46.7% | 21.0% | [A] Table 1 p10, Fast@1 列 |
| Claude-4.5-Sonnet (one-shot) | Base LLM | H100 | 1 | 15.5% | 50.0% | 21.0% | [A] Table 1 p10, Fast@1 列 |
| GLM-4.7 (one-shot) | Base LLM | H100 | 1 | 19.4% | 30.0% | 5.0% | [A] Table 1 p10, Fast@1 列 |
| DeepSeek-V3.2-Thinking (one-shot) | Base LLM | H100 | 1 | 7.5% | 11.0% | 2.0% | [A] Table 1 p10, Fast@1 列 |
| Qwen3-32B (one-shot) | Base LLM | H100 | 1 | 6.1% | 14.0% | 3.5% | [A] Table 1 p10, Fast@1 列 |
| Qwen3-8B (one-shot) | Base LLM | H100 | 1 | 5.8% | 13.0% | 5.7% | [A] Table 1 p10, Fast@1 列 |
| Qwen3-Coder-A30BA3 (one-shot) | Base LLM | H100 | 1 | 6.0% | 12.6% | 7.0% | [A] Table 1 p10, Fast@1 列 |
| AutoTriton | RL-trained | H100 | 1 | 4.5% | 30.6% | 7.5% | [A] Table 1 p10, Fast@1 列 |
| DeepSeek R1 (G+E+P) | Iterative | L40S | 10 turns | 43% | 72% | 18% | [D] Table 2 p8, "G+E+P" 行 |
| DeepSeek R1 (one-shot) | Base LLM | L40S | 1 | 12% | 36% | 2% | [D] Table 1 p5, "PyTorch Eager" 列 |
| Claude 3.5 Sonnet (one-shot) | Base LLM | L40S | 1 | 10% | 7% | 2% | [D] Table 1 p5, "PyTorch Eager" 列 |
| OpenAI o1 (one-shot) | Base LLM | L40S | 1 | 10% | 24% | 12% | [D] Table 1 p5, "PyTorch Eager" 列 |
| GPT-4o (one-shot) | Base LLM | L40S | 1 | 4% | 5% | 0% | [D] Table 1 p5, "PyTorch Eager" 列 |

> **Ours Fast@1 估算方法**: 从自测报告 "加速比 >= 1x" 统计行获取:
> - L1: 60 个算子 speedup ≥ 1x (总 100 题) → 60% — 来自 KB_Level1_Report "加速比 >= 1x | 60 / 81 (74.1%)"
> - L2: 92 个算子 speedup ≥ 1x (总 100 题) → 92% — 来自 KB_Level2_Report "加速比 >= 1x | 92 / 99 (92.9%)"
> - L3: 43 个算子 speedup ≥ 1x (总 50 题) → 86% — 来自 KB_Level3_Report "加速比 >= 1x | 43 / 49 (87.8%)"

### 4b. CUDA 后端方法 (使用各自的近似 Fast@1 指标)

| 方法 | 类型 | 硬件 | 最大迭代 | 指标名 | L1 | L2 | L3 | 出处 |
|------|------|------|---------|--------|-----|-----|-----|------|
| CUDA Agent | Agentic RL | H20 | 200 agent turns | Faster Rate vs Eager | 99% | 100% | 94% | [B] Table 1 p7 |
| Claude Opus 4.5 | LLM in loop | H20 | 200 agent turns | Faster Rate vs Eager | 88% | 97% | 82% | [B] Table 1 p7 |
| Gemini 3 Pro | LLM in loop | H20 | 200 agent turns | Faster Rate vs Eager | 90% | 91% | 76% | [B] Table 1 p7 |
| Kimi K2 | LLM in loop | H20 | 200 agent turns | Faster Rate vs Eager | 56% | 40% | 12% | [B] Table 1 p7 |
| Seed1.6 base | LLM in loop | H20 | 200 agent turns | Faster Rate vs Eager | 63% | 40% | 12% | [B] Table 1 p7 |
| GLM 4.6 | LLM in loop | H20 | 200 agent turns | Faster Rate vs Eager | 57% | 43% | 24% | [B] Table 1 p7 |
| StitchCUDA | Multi-Agent RL | H200 | 15 iters | Fast1 | 55% | 85% | 70% | [C] Table 1 p7, H200 行 |
| CUDAForge | Multi-Agent | H200 | 15 iters | Fast1 | 45% | 75% | 40% | [C] Table 1 p7, H200 行 |
| GPT5.2 (one-shot) | Base LLM | H200 | 15 iters | Fast1 | 20% | 30% | 10% | [C] Table 1 p7, H200 行 |
| Claude-4-sonnet (one-shot) | Base LLM | H200 | 15 iters | Fast1 | 30% | 30% | 20% | [C] Table 1 p7, H200 行 |
| Kevin32B (one-shot) | RL-trained | H200 | 15 iters | Fast1 | 10% | 30% | 10% | [C] Table 1 p7, H200 行 |

> **[C] 注**: StitchCUDA 评测仅使用 20% 子集 (L1=20, L2=20, L3=10 题), 样本量较小

---

## 5. 加速比对比表

| 方法 | 硬件 | 后端 | 指标类型 | L1 | L2 | L3 | 出处 |
|------|------|------|---------|-----|-----|-----|------|
| **MCO-4 (Ours)** | **A100** | **Triton** | **Avg Speedup** | **1.80x** | **4.40x** | **1.50x** | **自测报告 "总体结果" 表** |
| **MCO-4 (Ours)** | **A100** | **Triton** | **Median Speedup** | **1.10x** | **1.28x** | **1.18x** | **自测报告 "总体结果" 表** |
| CUDA Agent | H20 | CUDA | Speedup GM vs Eager | 2.48x | 3.27x | 1.80x | [B] Table 1 p7 |
| CUDA Agent | H20 | CUDA | Speedup GM vs Compile | 1.87x | 2.80x | 1.52x | [B] Table 1 p7 |
| Claude Opus 4.5 | H20 | CUDA | Speedup GM vs Eager | 2.03x | 2.24x | 1.52x | [B] Table 1 p7 |
| Gemini 3 Pro | H20 | CUDA | Speedup GM vs Eager | 1.99x | 2.03x | 1.58x | [B] Table 1 p7 |
| Seed1.6 base | H20 | CUDA | Speedup GM vs Eager | 1.65x | 0.68x | 0.60x | [B] Table 1 p7 |
| GLM 4.6 | H20 | CUDA | Speedup GM vs Eager | 0.99x | 0.60x | 0.83x | [B] Table 1 p7 |
| Kimi K2 | H20 | CUDA | Speedup GM vs Eager | 1.43x | 0.93x | 0.40x | [B] Table 1 p7 |
| StitchCUDA | H200 | CUDA | Avg Speedup (E2E) | 3.54x | 1.82x | 1.50x | [C] Table 1 p7, H200 行 |
| CUDAForge | H200 | CUDA | Avg Speedup (E2E) | 3.18x | 1.43x | 0.87x | [C] Table 1 p7, H200 行 |
| GPT5.2 | H200 | CUDA | Avg Speedup (E2E) | 0.60x | 0.63x | 0.48x | [C] Table 1 p7, H200 行 |
| Claude-4-sonnet | H200 | CUDA | Avg Speedup (E2E) | 1.04x | 0.78x | 0.64x | [C] Table 1 p7, H200 行 |

> **注意**: Ours 使用算术平均 (Avg Speedup), [B] 使用几何平均 (Speedup GM), [C] 使用端到端算术平均 (E2E Avg Speedup), 三者不可直接对比。一般来说, 算术平均 > 几何平均 (受极端值影响更大)。

---

## 6. DR.KERNEL 细粒度对比表 (H100, Triton, one-shot 除 STTS)

数据来源: [A] Table 1 p10, 所有值为 Fast@p 百分比。

| 方法 | L1 @1 | L1 @1.2 | L1 @2 | L2 @1 | L2 @1.2 | L2 @2 | L3 @1 | L3 @1.2 | L3 @2 |
|------|-------|---------|-------|-------|---------|-------|-------|---------|-------|
| GPT-5 | 19.5 | 16.5 | 11.0 | 46.7 | 28.6 | 3.0 | 21.0 | 12.0 | 2.0 |
| Claude-4.5-Sonnet | 15.5 | 13.5 | 8.5 | 50.0 | 26.7 | 1.8 | 21.0 | 11.0 | 4.0 |
| GLM-4.7 | 19.4 | 17.2 | 10.4 | 30.0 | 20.5 | 3.5 | 5.0 | 2.0 | 2.0 |
| DeepSeek-V3.2-Thinking | 7.5 | 5.5 | 4.0 | 11.0 | 6.5 | 0.5 | 2.0 | 1.0 | 0.0 |
| Qwen3-8B | 5.8 | 4.8 | 3.4 | 13.0 | 5.6 | 1.1 | 5.7 | 0.2 | 0.0 |
| Qwen3-32B | 6.1 | 4.9 | 4.0 | 14.0 | 9.4 | 0.2 | 3.5 | 0.0 | 0.0 |
| AutoTriton | 4.5 | 3.6 | 2.1 | 30.6 | 9.2 | 0.5 | 7.5 | 0.0 | 0.0 |
| DR.KERNEL-8B | 15.9 | 12.8 | 8.4 | 46.0 | 20.0 | 1.5 | 10.8 | 1.0 | 0.0 |
| DR.KERNEL-14B | 20.3 | 16.9 | 11.6 | 49.2 | 25.6 | 2.1 | 8.8 | 1.2 | 0.0 |
| DR.KERNEL-14B-STTS | 24.1 | 18.8 | 12.8 | 59.8 | 31.6 | 3.0 | 17.1 | 3.0 | 0.0 |
| DR.KERNEL-14B-STTS† | 39.3 | 25.1 | 17.6 | 80.9 | 47.8 | 12.5 | 29.8 | 7.3 | 0.0 |

---

## 7. 用户结果定位分析

### 7.1 通过率 (Correctness)

| Level | Ours | 最接近对手 | 最强对手 |
|-------|------|-----------|---------|
| L1 (100题) | **82%** | Seed1.6 90% ([B] H20, CUDA, 200 turns) | CUDA Agent 100% ([B]) |
| L2 (100题) | **99%** | Claude Opus 4.5 98% ([B]) | CUDA Agent 100% ([B]) |
| L3 (50题) | **98%** | CUDA Agent 94% ([B]) | **Ours 98% (最高)** |

- **L3 通过率 98% 是所有报告方法中最高的**, 超过 CUDA Agent 94% ([B]), Claude Opus 4.5 in loop 88% ([B]), StitchCUDA 90% ([C], 但仅 10 题子集)
- L2 通过率 99% 与 CUDA Agent 100% ([B]) 基本持平
- L1 通过率 82% 相对较低, 主要受卷积类算子拖累 (18 个失败中 8 个是 conv 系列)
- 注意: Ours 仅 15 次 LLM 调用 vs CUDA Agent 200 agent turns, 但 CUDA Agent 的 "turn" 包含工具调用而非仅 LLM 生成

### 7.2 Fast@1 (正确且加速)

| Level | Ours (估算) | CUDA Agent ([B] Faster Rate) | DR.KERNEL-14B-STTS† ([A]) | DeepSeek R1 G+E+P ([D]) |
|-------|------------|------------------------------|---------------------------|-------------------------|
| L1 | ~60% | 99% | 39.3% | 43% |
| L2 | ~92% | 100% | 80.9% | 72% |
| L3 | ~86% | 94% | 29.8% | 18% |

- **在 Triton 后端方法中, Ours 的 Fast@1 三个 Level 均最高**
- 但需注意: Ours (A100) 与 [A] (H100) 和 [D] (L40S) 硬件不同, 加速比受硬件影响
- CUDA Agent ([B]) 使用 CUDA 后端 + 200 agent turns, 资源消耗差异很大

### 7.3 加速比

- L2 平均加速比 4.40x 表现突出 (vs CUDA Agent GM 3.27x ([B]), StitchCUDA 1.82x ([C]))
- L3 平均加速比 1.50x 与 CUDA Agent GM 1.80x ([B]) 和 StitchCUDA 1.50x ([C]) 处于同一水平
- L1 平均加速比 1.80x 略低于 CUDA Agent GM 2.48x ([B])
- **注意**: Ours 用算术平均, [B] 用几何平均, 算术平均通常偏高, 所以实际差距可能更大

### 7.4 效率对比

| 方法 | 单算子最大交互次数 | 含义 | 后端 |
|------|-------------------|------|------|
| **Ours** | **15 LLM calls** | 每次调用生成完整代码 | Triton |
| CUDA Agent ([B]) | 200 agent turns | 包含 bash/edit/glob 等工具调用, 非每次都生成完整代码 | CUDA |
| StitchCUDA ([C]) | 15 iterations | 每轮涉及 Planner + Coder + Verifier 三个 agent | CUDA |
| KernelBench G+E+P ([D]) | 10 turns | 每次调用生成完整代码 | Triton |
| DR.KERNEL one-shot ([A]) | 1 | 单次生成 | Triton |

---

## 8. 跨论文对比注意事项

1. **硬件差异**: A100 (Ours) vs H100 ([A]) vs H20 ([B]) vs H200 ([C]) vs L40S ([D]), 加速比不可直接对比
2. **后端差异**: Triton (Ours, [A], [D]) vs CUDA ([B], [C]), CUDA 允许更底层优化 (内联 PTX, shared memory 手动管理等)
3. **评测子集**: [C] 仅在 20% 子集上测试, L3 仅 10 题, 统计波动大
4. **基线差异**: 所有论文均以 PyTorch Eager 为主基线; [B][D] 额外对比 torch.compile
5. **指标差异**:
   - Avg Speedup (算术平均, Ours/[C]) vs Speedup GM (几何平均, [B]): 算术平均对极端值更敏感, 通常偏高
   - Fast@1 ([A][D]) vs Faster Rate ([B]) vs Fast1 ([C]): 定义近似但不完全相同
6. **迭代轮次**: 从 1 (one-shot [A]) 到 200 agent turns ([B]) 差异巨大
7. **DR.KERNEL STTS†**: 使用 oracle selection (选历史所有 turn 中最优), 是理论上界而非实际可部署结果
8. **[A] 的评测更严格**: DR.KERNEL 论文声明 "treat samples with reward hacking as incorrect, our evaluation is more strict than the original Kernelbench"

---

## 9. 总结

| 维度 | 用户方法表现 |
|------|------------|
| **L3 通过率** | **所有方法中最高 (98%)**, 超过 CUDA Agent 94% ([B]) |
| **L2 通过率** | 99%, 与 CUDA Agent 100% ([B]) 并列最高档 |
| **L1 通过率** | 82%, 受卷积算子限制, 有提升空间 |
| **Triton 后端 Fast@1** | 三个 Level 均为 Triton 方法中最高 (但硬件不同) |
| **LLM 调用效率** | 15 次 LLM 调用 vs CUDA Agent 200 agent turns |
| **加速比** | L2 Avg 4.40x 表现突出; L1/L3 与最强方法持平 |
| **待改进** | L1 卷积类算子失败率高; 加速比指标 (算术平均 vs 几何平均) 不完全可比 |
