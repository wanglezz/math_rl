"""
GRPO Training Launch Script.
Runs the full GRPO + Curriculum + Self-Distillation pipeline.

Usage:
    uv run deepspeed --num_gpus 4 scripts/train_grpo.py --config configs/grpo_config.yaml
    uv run deepspeed --num_gpus 4 scripts/train_grpo.py --config configs/grpo_config.yaml --no-distill
"""
import argparse
import json
import logging
import os
import sys
import random

import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training.grpo_trainer import GRPOTrainer
from training.self_distill import iterative_self_distill
from scripts.evaluate import evaluate_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("training.log"),
    ],
)
logger = logging.getLogger(__name__)


def load_problems(path: str) -> list[dict]:
    """Load training problems from JSON."""
    with open(path) as f:
        problems = json.load(f)
    logger.info(f"Loaded {len(problems)} problems from {path}")
    return problems


def eval_fn_factory(eval_data_dir: str, tokenizer_path: str):
    """Create an evaluation function for self-distillation."""
    def eval_fn(model_path: str) -> dict:
        results = {}
        for benchmark in ["gsm8k", "math", "math_l5"]:
            eval_path = os.path.join(eval_data_dir, f"eval_{benchmark}.json")
            if os.path.exists(eval_path):
                acc = evaluate_model(
                    model_path=model_path,
                    eval_path=eval_path,
                    num_samples=1,
                    max_problems=200,  # subset for fast eval during training
                )
                results[benchmark] = acc
        return results
    return eval_fn


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/grpo_config.yaml")
    parser.add_argument("--no-distill", action="store_true", help="Skip self-distillation")
    parser.add_argument("--local_rank", type=int, default=-1)
    args = parser.parse_args()

    # Load config
    with open(args.config) as f:
        config = yaml.safe_load(f)

    # Seed
    seed = config.get("training", {}).get("seed", 42)
    random.seed(seed)
    torch.manual_seed(seed)

    # Load training problems
    problems = load_problems("./data/rl_problems.json")

    # Initialize trainer from config
    trainer = GRPOTrainer.from_yaml(args.config)
    trainer.setup(problems)

    if args.no_distill or not config.get("self_distill", {}).get("enabled", True):
        # ============ Standard GRPO Training (no self-distill) ============
        logger.info("Starting standard GRPO training (no self-distillation)")

        total_steps = trainer.config.total_steps
        for step in range(total_steps):
            # Get batch
            if trainer.curriculum:
                batch = trainer.curriculum.get_batch(
                    trainer.config.per_device_batch_size * torch.cuda.device_count()
                )
            else:
                batch = random.sample(
                    problems,
                    min(
                        trainer.config.per_device_batch_size * torch.cuda.device_count(),
                        len(problems),
                    ),
                )

            metrics = trainer.train_step(batch)

            # Log
            if step % trainer.config.log_every_steps == 0:
                logger.info(
                    f"Step {step}/{total_steps}: "
                    f"loss={metrics['loss']:.4f}, "
                    f"reward={metrics['mean_reward']:.3f}, "
                    f"acc={metrics['accuracy']:.3f}"
                )

            # Save
            if step > 0 and step % trainer.config.save_every_steps == 0:
                trainer.save_checkpoint()

            # Eval
            if step > 0 and step % trainer.config.eval_every_steps == 0:
                eval_dir = os.path.join(trainer.config.output_dir, f"eval_step_{step}")
                trainer.save_hf_model(eval_dir)
                acc = evaluate_model(
                    model_path=eval_dir,
                    eval_path="./data/eval_math.json",
                    num_samples=1,
                    max_problems=200,
                )
                logger.info(f"Step {step} MATH accuracy: {acc:.1f}%")

        trainer.save_checkpoint(tag="final")
        trainer.save_hf_model(os.path.join(trainer.config.output_dir, "final_hf"))

    else:
        # ============ Self-Distillation Pipeline ============
        distill_cfg = config.get("self_distill", {})

        eval_fn = eval_fn_factory("./data", trainer.config.model_path)

        results = iterative_self_distill(
            trainer=trainer,
            train_problems=problems,
            eval_fn=eval_fn,
            num_iterations=distill_cfg.get("num_iterations", 3),
            grpo_steps_per_iter=trainer.config.total_steps // distill_cfg.get("num_iterations", 3),
            samples_per_problem=distill_cfg.get("samples_per_problem", 16),
            sft_epochs=distill_cfg.get("sft_epochs_per_iter", 1),
            sft_lr=distill_cfg.get("sft_lr", 1e-6),
            output_dir=os.path.join(trainer.config.output_dir, "self_distill"),
        )

        logger.info("Training complete! Final results:")
        for r in results:
            logger.info(f"  Iteration {r['iteration']}: {r['eval_metrics']}")


if __name__ == "__main__":
    main()
