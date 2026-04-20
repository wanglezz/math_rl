"""
Collect and visualize experiment results.
Generates comparison tables and plots for the paper/resume.

Usage:
    uv run python scripts/collect_results.py
"""
import json
import logging
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Experiment display order and labels
EXPERIMENTS = [
    ("eval_sft_baseline",       "E0: SFT Baseline"),
    ("eval_E1_grpo_outcome_only", "E1: GRPO (outcome only)"),
    ("eval_E2_grpo_full_reward",  "E2: + Multi-granularity Reward"),
    ("eval_E3_grpo_curriculum",   "E3: + Curriculum Scheduling"),
    ("eval_E4_grpo_full_pipeline","E4: + Self-Distillation (Full)"),
    ("eval_E5_no_curriculum_ablation", "E5: Ablation (no curriculum)"),
    ("eval_E6_no_consistency_ablation","E6: Ablation (no consistency)"),
]

BENCHMARKS = ["GSM8K", "MATH", "MATH-L5"]


def load_results(outputs_dir: str = "./outputs") -> dict:
    """Load all experiment results from JSON files."""
    results = {}
    for filename, label in EXPERIMENTS:
        path = os.path.join(outputs_dir, f"{filename}.json")
        if os.path.exists(path):
            with open(path) as f:
                results[label] = json.load(f)
            logger.info(f"Loaded: {filename}")
        else:
            logger.warning(f"Not found: {path}")
    return results


def print_results_table(results: dict):
    """Print a formatted comparison table."""
    print("\n" + "=" * 90)
    print("Experiment Results Comparison")
    print("=" * 90)

    # Header
    header = f"{'Experiment':<40}"
    for bench in BENCHMARKS:
        header += f"  {bench} p@1  {bench} p@8"
    print(header)
    print("-" * 90)

    # Rows
    for label, metrics in results.items():
        row = f"{label:<40}"
        for bench in BENCHMARKS:
            if bench in metrics:
                p1 = metrics[bench].get("pass@1", -1)
                p8 = metrics[bench].get("pass@8", -1)
                row += f"  {p1:>7.1f}%  {p8:>7.1f}%"
            else:
                row += f"  {'N/A':>8}  {'N/A':>8}"
        print(row)

    print("=" * 90)


def plot_main_comparison(results: dict, save_path: str = "./outputs/figures"):
    """Generate the main comparison bar chart."""
    os.makedirs(save_path, exist_ok=True)

    # Filter to main experiments (E0-E4)
    main_labels = [label for label in results if label.startswith(("E0", "E1", "E2", "E3", "E4"))]
    if not main_labels:
        logger.warning("No main experiment results found, skipping plot")
        return

    fig, axes = plt.subplots(1, len(BENCHMARKS), figsize=(5 * len(BENCHMARKS), 6))
    if len(BENCHMARKS) == 1:
        axes = [axes]

    colors = ["#95a5a6", "#3498db", "#2ecc71", "#e74c3c", "#9b59b6"]

    for ax_idx, bench in enumerate(BENCHMARKS):
        ax = axes[ax_idx]
        labels_here = []
        pass1_vals = []
        pass8_vals = []

        for i, label in enumerate(main_labels):
            if bench in results[label]:
                short_label = label.split(":")[0]  # "E0", "E1", etc.
                labels_here.append(short_label)
                pass1_vals.append(results[label][bench].get("pass@1", 0))
                pass8_vals.append(results[label][bench].get("pass@8", 0))

        if not labels_here:
            continue

        x = np.arange(len(labels_here))
        width = 0.35

        bars1 = ax.bar(x - width / 2, pass1_vals, width, label="pass@1",
                       color=[colors[i % len(colors)] for i in range(len(labels_here))],
                       alpha=0.8)
        bars2 = ax.bar(x + width / 2, pass8_vals, width, label="pass@8",
                       color=[colors[i % len(colors)] for i in range(len(labels_here))],
                       alpha=0.5)

        ax.set_xlabel("Experiment")
        ax.set_ylabel("Accuracy (%)")
        ax.set_title(bench)
        ax.set_xticks(x)
        ax.set_xticklabels(labels_here, rotation=45, ha="right")
        ax.legend()
        ax.set_ylim(0, 100)

        # Add value labels
        for bar in bars1:
            height = bar.get_height()
            if height > 0:
                ax.annotate(f'{height:.1f}',
                           xy=(bar.get_x() + bar.get_width() / 2, height),
                           xytext=(0, 3), textcoords="offset points",
                           ha='center', va='bottom', fontsize=8)

    plt.suptitle("GRPO Training Ablation Results", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, "main_comparison.png"), dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved: {os.path.join(save_path, 'main_comparison.png')}")


def plot_ablation_comparison(results: dict, save_path: str = "./outputs/figures"):
    """Generate ablation study comparison chart."""
    os.makedirs(save_path, exist_ok=True)

    ablation_groups = {
        "Curriculum Effect": ["E3", "E5"],   # E3 has curriculum, E5 doesn't
        "Consistency Reward Effect": ["E4", "E6"],  # E4 has consistency, E6 doesn't
    }

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax_idx, (title, exp_prefixes) in enumerate(ablation_groups.items()):
        ax = axes[ax_idx]

        for bench in ["MATH", "GSM8K"]:
            vals = []
            labels_here = []
            for label in results:
                prefix = label.split(":")[0]
                if prefix in exp_prefixes and bench in results[label]:
                    vals.append(results[label][bench].get("pass@1", 0))
                    labels_here.append(f"{prefix}\n({bench})")

            if vals:
                x = np.arange(len(vals))
                ax.bar(x, vals, 0.4, label=bench)

        ax.set_title(title)
        ax.set_ylabel("pass@1 Accuracy (%)")
        ax.legend()
        ax.set_ylim(0, 100)

    plt.suptitle("Ablation Study", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, "ablation_comparison.png"), dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved: {os.path.join(save_path, 'ablation_comparison.png')}")


def plot_self_distill_progress(results_path: str = "./outputs/grpo/self_distill/results.json",
                                save_path: str = "./outputs/figures"):
    """Plot self-distillation iteration progress."""
    if not os.path.exists(results_path):
        logger.warning(f"Self-distill results not found: {results_path}")
        return

    os.makedirs(save_path, exist_ok=True)

    with open(results_path) as f:
        iter_results = json.load(f)

    iterations = [r["iteration"] for r in iter_results]

    fig, ax = plt.subplots(figsize=(8, 5))

    for bench in ["math", "gsm8k"]:
        vals = [r["eval_metrics"].get(bench, 0) for r in iter_results]
        if any(v > 0 for v in vals):
            ax.plot(iterations, vals, marker="o", linewidth=2, label=bench.upper())

    ax.set_xlabel("Self-Distillation Iteration")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Self-Distillation Progress")
    ax.legend()
    ax.set_xticks(iterations)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(save_path, "self_distill_progress.png"), dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved: {os.path.join(save_path, 'self_distill_progress.png')}")


def main():
    results = load_results()

    if not results:
        logger.error("No results found in ./outputs/. Run experiments first.")
        sys.exit(1)

    print_results_table(results)
    plot_main_comparison(results)
    plot_ablation_comparison(results)
    plot_self_distill_progress()

    print("\nFigures saved to ./outputs/figures/")


if __name__ == "__main__":
    main()
