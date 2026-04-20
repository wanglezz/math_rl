"""
Ablation Study Runner.
Runs all ablation experiments and collects results for comparison.

Usage:
    uv run python scripts/run_ablations.py
"""
import copy
import json
import logging
import os
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# ================================================================
# Ablation Experiment Definitions
# ================================================================
# Each experiment overrides specific fields in the base config.
# The base config is configs/grpo_config.yaml

ABLATIONS = {
    "E1_grpo_outcome_only": {
        "description": "GRPO with outcome reward only (no format/consistency)",
        "overrides": {
            "reward": {
                "outcome_weight": 1.0,
                "format_weight": 0.0,
                "consistency_weight": 0.0,
            },
            "curriculum": {"enabled": False},
            "self_distill": {"enabled": False},
        },
    },
    "E2_grpo_full_reward": {
        "description": "GRPO with full multi-granularity reward (Innovation 1)",
        "overrides": {
            "reward": {
                "outcome_weight": 1.0,
                "format_weight": 0.1,
                "consistency_weight": 0.1,
            },
            "curriculum": {"enabled": False},
            "self_distill": {"enabled": False},
        },
    },
    "E3_grpo_curriculum": {
        "description": "GRPO + full reward + curriculum scheduling (Innovation 1+2)",
        "overrides": {
            "reward": {
                "outcome_weight": 1.0,
                "format_weight": 0.1,
                "consistency_weight": 0.1,
            },
            "curriculum": {"enabled": True},
            "self_distill": {"enabled": False},
        },
    },
    "E4_grpo_full_pipeline": {
        "description": "Full pipeline: GRPO + reward + curriculum + self-distill (Innovation 1+2+3)",
        "overrides": {
            "reward": {
                "outcome_weight": 1.0,
                "format_weight": 0.1,
                "consistency_weight": 0.1,
            },
            "curriculum": {"enabled": True},
            "self_distill": {"enabled": True},
        },
    },
    "E5_no_curriculum_ablation": {
        "description": "Ablation: full pipeline WITHOUT curriculum (test curriculum contribution)",
        "overrides": {
            "reward": {
                "outcome_weight": 1.0,
                "format_weight": 0.1,
                "consistency_weight": 0.1,
            },
            "curriculum": {"enabled": False},
            "self_distill": {"enabled": True},
        },
    },
    "E6_no_consistency_ablation": {
        "description": "Ablation: full pipeline WITHOUT consistency reward",
        "overrides": {
            "reward": {
                "outcome_weight": 1.0,
                "format_weight": 0.1,
                "consistency_weight": 0.0,
            },
            "curriculum": {"enabled": True},
            "self_distill": {"enabled": True},
        },
    },
}


def deep_merge(base: dict, overrides: dict) -> dict:
    """Deep merge overrides into base config."""
    result = copy.deepcopy(base)
    for key, value in overrides.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def generate_ablation_configs(base_config_path: str, output_dir: str):
    """Generate config files for each ablation experiment."""
    with open(base_config_path) as f:
        base_config = yaml.safe_load(f)

    os.makedirs(output_dir, exist_ok=True)
    configs = {}

    for name, ablation in ABLATIONS.items():
        config = deep_merge(base_config, ablation["overrides"])
        config["logging"]["output_dir"] = f"./outputs/{name}"
        config["logging"]["project_name"] = f"math-rl-{name}"

        config_path = os.path.join(output_dir, f"{name}.yaml")
        with open(config_path, "w") as f:
            yaml.dump(config, f, default_flow_style=False)

        configs[name] = {
            "config_path": config_path,
            "description": ablation["description"],
        }
        logger.info(f"Generated config: {config_path}")

    return configs


def generate_run_script(configs: dict, output_path: str):
    """Generate a bash script to run all ablation experiments sequentially."""
    lines = [
        "#!/bin/bash",
        "# Auto-generated ablation experiment runner",
        "# Run all experiments sequentially on 4x V100 32GB",
        "",
        'set -e  # Exit on error',
        "",
        "# E0: SFT Baseline (should already be trained)",
        'echo "===== E0: SFT Baseline ====="',
        "if [ ! -d ./outputs/sft_baseline/final ]; then",
        "    uv run deepspeed --num_gpus 4 scripts/train_sft.py --config configs/sft_config.yaml",
        "fi",
        'echo "SFT Baseline: evaluating..."',
        "uv run python scripts/evaluate.py --model ./outputs/sft_baseline/final --full --output ./outputs/eval_sft_baseline.json",
        "",
    ]

    for name, info in configs.items():
        lines.extend([
            f'echo "===== {name}: {info["description"]} ====="',
            f'uv run deepspeed --num_gpus 4 scripts/train_grpo.py --config {info["config_path"]}',
            f'echo "{name}: evaluating..."',
            f"uv run python scripts/evaluate.py --model ./outputs/{name}/final_hf --full --output ./outputs/eval_{name}.json",
            "",
        ])

    # Collect all results
    lines.extend([
        'echo "===== Collecting Results ====="',
        "uv run python scripts/collect_results.py",
        'echo "All ablation experiments complete!"',
    ])

    with open(output_path, "w") as f:
        f.write("\n".join(lines))
    os.chmod(output_path, 0o755)
    logger.info(f"Run script generated: {output_path}")


def main():
    base_config = "configs/grpo_config.yaml"
    ablation_config_dir = "configs/ablations"

    if not os.path.exists(base_config):
        logger.error(f"Base config not found: {base_config}")
        sys.exit(1)

    # Generate configs
    configs = generate_ablation_configs(base_config, ablation_config_dir)

    # Generate run script
    generate_run_script(configs, "scripts/run_all_ablations.sh")

    # Print summary
    print("\n" + "=" * 60)
    print("Ablation Experiments")
    print("=" * 60)
    print(f"{'ID':<30} {'Description'}")
    print("-" * 60)
    print(f"{'E0_sft_baseline':<30} SFT baseline (no RL)")
    for name, info in configs.items():
        print(f"{name:<30} {info['description']}")
    print("=" * 60)
    print(f"\nConfigs saved to: {ablation_config_dir}/")
    print(f"Run script: scripts/run_all_ablations.sh")
    print(f"\nTo run all experiments:")
    print(f"  bash scripts/run_all_ablations.sh")


if __name__ == "__main__":
    main()
