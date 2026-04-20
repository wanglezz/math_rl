# Math RL: GRPO-based Reinforcement Learning for Mathematical Reasoning

基于 GRPO 与课程强化学习的 7B 数学推理增强研究。

## 项目概述

本项目在 Qwen2.5-Math-7B 基座模型上，采用 GRPO（Group Relative Policy Optimization）算法进行强化学习训练，在不依赖人工标注的条件下提升模型数学推理能力。

### 创新点

1. **多路径投票伪过程奖励** — 结合结果奖励与步骤一致性奖励，通过多条推理路径的中间步骤投票机制构建伪过程奖励信号，缓解稀疏奖励问题。

2. **基于 pass rate 的动态课程训练** — 根据模型当前能力动态调整训练题目难度，只保留 pass@G 介于 20%-80% 的题目，最大化学习信号有效性。

3. **RL-SFT 交替自迭代蒸馏** — 利用模型自生成的最短正确推理路径进行自我蒸馏，构成自我进化训练循环。

### 硬件要求

- **GPU**: 4× NVIDIA V100 32GB
- **CUDA**: 11.8
- **训练框架**: DeepSpeed ZeRO-3 + fp16

## 快速开始

### 环境搭建

```bash
# 安装 uv（如果没有）
curl -LsSf https://astral.sh/uv/install.sh | sh

# 一键安装
bash scripts/setup.sh
```

### 手动安装

```bash
uv python install 3.10
uv sync
uv run python scripts/verify_env.py
```

### 完整训练流程

```bash
# Step 1: 下载基座模型
uv run huggingface-cli download Qwen/Qwen2.5-Math-7B --local-dir ./models/qwen-math-7b

# Step 2: 准备数据
uv run python scripts/prepare_data.py

# Step 3: SFT Baseline 训练
uv run deepspeed --num_gpus 4 scripts/train_sft.py --config configs/sft_config.yaml

# Step 4: GRPO 强化学习训练（含课程调度 + 自迭代蒸馏）
uv run deepspeed --num_gpus 4 scripts/train_grpo.py --config configs/grpo_config.yaml

# Step 5: 评测
uv run python scripts/evaluate.py --model ./outputs/grpo/final_hf --full

# Step 6: 消融实验
uv run python scripts/run_ablations.py
bash scripts/run_all_ablations.sh
```

## 项目结构

```
math_rl/
├── pyproject.toml                 # 项目依赖（uv 管理）
├── configs/
│   ├── ds_z3_config.json          # DeepSpeed ZeRO-3 配置
│   ├── grpo_config.yaml           # GRPO 训练超参数
│   └── sft_config.yaml            # SFT 训练超参数
├── reward/
│   └── reward_functions.py        # 多粒度奖励函数（创新点 1）
├── training/
│   ├── curriculum.py              # 课程难度调度器（创新点 2）
│   ├── grpo_trainer.py            # GRPO 训练器核心
│   └── self_distill.py            # 自迭代蒸馏（创新点 3）
├── utils/
│   ├── math_utils.py              # 数学答案提取与比较
│   └── prompt_utils.py            # Prompt 格式化
└── scripts/
    ├── setup.sh                   # 一键环境搭建
    ├── verify_env.py              # 环境验证
    ├── prepare_data.py            # 数据准备
    ├── train_sft.py               # SFT 训练
    ├── train_grpo.py              # GRPO 训练入口
    ├── evaluate.py                # 模型评测
    ├── run_ablations.py           # 消融实验生成
    └── collect_results.py         # 结果收集与可视化
```

## 消融实验

| 实验 | 配置 | 说明 |
|------|------|------|
| E0 | SFT baseline | 基准线，无 RL |
| E1 | GRPO + outcome reward | 最基本的 RL |
| E2 | E1 + format + consistency reward | 验证创新点 1 |
| E3 | E2 + curriculum scheduling | 验证创新点 2 |
| E4 | E3 + self-distillation (3 iter) | 验证创新点 3（完整流程） |
| E5 | E4 但不用 curriculum | curriculum 消融对照 |
| E6 | E4 但 consistency weight=0 | consistency reward 消融对照 |

## 核心算法

### GRPO (Group Relative Policy Optimization)

对每道题采样 G 条回答，用组内相对排名代替 Critic 模型估计优势函数：

$$A_i = \frac{r_i - \text{mean}(\mathbf{r})}{\text{std}(\mathbf{r})}$$

不需要额外的 Critic/Value 网络，显存占用减半，4×V100 可训练 7B 模型。

### 多粒度奖励

$$R = R_{\text{outcome}} + \alpha \cdot R_{\text{format}} + \beta \cdot R_{\text{consistency}}$$

其中 consistency reward 通过多路径投票计算，无需额外标注。

## 参考

- [DeepSeek-R1](https://arxiv.org/abs/2401.02954) — GRPO 算法来源
- [Qwen2.5-Math](https://arxiv.org/abs/2409.12122) — 基座模型
- [veRL](https://github.com/volcengine/verl) — 可选训练框架

## License

MIT
