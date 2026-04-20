#!/bin/bash
# Quick setup script for math_rl project
# Usage: bash scripts/setup.sh

set -e

echo "=================================="
echo "  Math RL Project Setup"
echo "=================================="

# Step 1: Check uv
if ! command -v uv &> /dev/null; then
    echo "Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    source $HOME/.local/bin/env
fi
echo "✓ uv $(uv --version)"

# Step 2: Install Python and dependencies
echo ""
echo "Installing dependencies..."
uv python install 3.10
uv sync

# Step 3: Install vLLM for CUDA 11.8 (not in pyproject.toml due to special wheel)
echo ""
echo "Installing vLLM (CUDA 11.8)..."
uv pip install https://github.com/vllm-project/vllm/releases/download/v0.4.0/vllm-0.4.0+cu118-cp310-cp310-manylinux1_x86_64.whl 2>/dev/null || \
    echo "⚠ vLLM installation failed. You may need to install it manually."

# Step 4: Verify environment
echo ""
echo "Verifying environment..."
uv run python scripts/verify_env.py

# Step 5: Create directories
echo ""
echo "Creating project directories..."
mkdir -p data models outputs

echo ""
echo "=================================="
echo "  Setup complete!"
echo "=================================="
echo ""
echo "Next steps:"
echo "  1. Download base model:"
echo "     uv run huggingface-cli download Qwen/Qwen2.5-Math-7B --local-dir ./models/qwen-math-7b"
echo ""
echo "  2. Prepare data:"
echo "     uv run python scripts/prepare_data.py"
echo ""
echo "  3. Train SFT baseline:"
echo "     uv run deepspeed --num_gpus 4 scripts/train_sft.py --config configs/sft_config.yaml"
echo ""
echo "  4. Train GRPO:"
echo "     uv run deepspeed --num_gpus 4 scripts/train_grpo.py --config configs/grpo_config.yaml"
echo ""
echo "  5. Run ablation experiments:"
echo "     uv run python scripts/run_ablations.py"
echo "     bash scripts/run_all_ablations.sh"
