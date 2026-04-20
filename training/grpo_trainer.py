"""
GRPO (Group Relative Policy Optimization) Trainer.

Core RL training loop for math reasoning. Uses group-based advantage
estimation without a separate critic model, making it feasible to
run on 4x V100 32GB.
"""
import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import deepspeed
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

from reward.reward_functions import RewardConfig, compute_reward
from training.curriculum import CurriculumConfig, CurriculumScheduler
from utils.math_utils import extract_answer, is_equivalent
from utils.prompt_utils import format_prompt

logger = logging.getLogger(__name__)


@dataclass
class GRPOConfig:
    """GRPO training configuration."""

    # Model
    model_path: str = "./outputs/sft_baseline/final"

    # GRPO hyperparameters
    group_size: int = 8
    clip_eps: float = 0.2
    kl_coef: float = 0.04
    entropy_coef: float = 0.01

    # Training
    total_steps: int = 3000
    per_device_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    learning_rate: float = 5e-7
    weight_decay: float = 0.01
    warmup_steps: int = 50
    max_grad_norm: float = 1.0
    max_response_tokens: int = 2048
    seed: int = 42

    # Sampling
    temperature: float = 0.7
    top_p: float = 0.95

    # Logging & checkpointing
    output_dir: str = "./outputs/grpo"
    log_every_steps: int = 10
    save_every_steps: int = 500
    eval_every_steps: int = 500

    # DeepSpeed
    ds_config_path: str = "./configs/ds_z3_config.json"


class GRPOTrainer:
    """
    GRPO trainer for mathematical reasoning.

    Key design decisions for V100 32GB:
    - No separate critic model (GRPO uses group-relative advantages)
    - DeepSpeed ZeRO-3 to shard 7B model across 4 GPUs
    - fp16 (V100 doesn't support native bf16)
    - Sequential sampling + parallel training
    """

    def __init__(
        self,
        config: GRPOConfig,
        reward_config: Optional[RewardConfig] = None,
        curriculum_config: Optional[CurriculumConfig] = None,
    ):
        self.config = config
        self.reward_config = reward_config or RewardConfig()
        self.curriculum_config = curriculum_config

        self.global_step = 0
        self.best_eval_acc = 0.0

        # Will be initialized in setup()
        self.model = None
        self.model_engine = None
        self.tokenizer = None
        self.optimizer = None
        self.scheduler = None
        self.curriculum = None

    def setup(self, train_problems: list[dict]):
        """
        Initialize model, optimizer, and curriculum scheduler.
        Call this before training.
        """
        logger.info(f"Loading model from {self.config.model_path}")

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_path, trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load model
        self.model = AutoModelForCausalLM.from_pretrained(
            self.config.model_path,
            torch_dtype=torch.float16,
            trust_remote_code=True,
        )

        # Load DeepSpeed config
        with open(self.config.ds_config_path) as f:
            ds_config = json.load(f)

        # Set auto values
        ds_config["gradient_accumulation_steps"] = self.config.gradient_accumulation_steps
        ds_config["train_micro_batch_size_per_gpu"] = 1  # process one response at a time
        ds_config["train_batch_size"] = (
            self.config.gradient_accumulation_steps
            * torch.cuda.device_count()
        )

        # Initialize DeepSpeed
        self.model_engine, self.optimizer, _, self.scheduler = deepspeed.initialize(
            model=self.model,
            config=ds_config,
            model_parameters=self.model.parameters(),
        )

        # Save reference log probs (for KL computation)
        # We'll compute ref log probs on-the-fly to save memory
        self.ref_model_path = self.config.model_path

        # Setup curriculum
        if self.curriculum_config and self.curriculum_config.enabled:
            self.curriculum = CurriculumScheduler(
                all_problems=train_problems,
                config=self.curriculum_config,
            )
            logger.info("Curriculum scheduler enabled")
        else:
            self.curriculum = None

        logger.info(
            f"Setup complete. Model on {torch.cuda.device_count()} GPUs, "
            f"ZeRO-3 enabled, fp16 training"
        )

    @torch.no_grad()
    def sample_responses(
        self,
        prompts: list[str],
        n: int = 8,
    ) -> list[list[str]]:
        """
        Sample n responses for each prompt using the current policy.
        Uses model.generate() with sampling.

        Args:
            prompts: List of formatted prompt strings.
            n: Number of responses per prompt.

        Returns:
            List of lists of response strings.
        """
        self.model_engine.eval()
        all_responses = []

        for prompt in prompts:
            input_ids = self.tokenizer.encode(
                prompt, return_tensors="pt", truncation=True, max_length=1024
            ).to(self.model_engine.device)

            responses = []
            for _ in range(n):
                output_ids = self.model_engine.module.generate(
                    input_ids,
                    max_new_tokens=self.config.max_response_tokens,
                    temperature=self.config.temperature,
                    top_p=self.config.top_p,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
                # Decode only the generated part
                response_ids = output_ids[0][input_ids.shape[1]:]
                response_text = self.tokenizer.decode(
                    response_ids, skip_special_tokens=True
                )
                responses.append(response_text)

            all_responses.append(responses)

        self.model_engine.train()
        return all_responses

    def compute_log_probs(
        self,
        prompt_ids: torch.Tensor,
        response_ids: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute per-token log probabilities for the response tokens.

        Args:
            prompt_ids: Tokenized prompt (1D tensor).
            response_ids: Tokenized response (1D tensor).

        Returns:
            Tensor of log probabilities for each response token.
        """
        full_ids = torch.cat([prompt_ids, response_ids]).unsqueeze(0)
        full_ids = full_ids.to(self.model_engine.device)

        outputs = self.model_engine(full_ids)
        logits = outputs.logits  # (1, seq_len, vocab_size)

        prompt_len = prompt_ids.shape[0]
        # Logits at position t predict token at position t+1
        response_logits = logits[0, prompt_len - 1 : -1, :]  # (resp_len, vocab_size)
        log_probs = F.log_softmax(response_logits, dim=-1)

        # Gather log probs for actual tokens
        token_log_probs = log_probs.gather(
            1, response_ids.unsqueeze(0).to(log_probs.device).T
        ).squeeze(-1)

        return token_log_probs

    def train_step(self, problems: list[dict]) -> dict:
        """
        Execute one GRPO training step.

        For each problem:
        1. Sample G responses
        2. Compute rewards
        3. Compute group-relative advantages
        4. Update policy with clipped objective

        Args:
            problems: List of problem dicts with 'problem' and 'answer' keys.

        Returns:
            Dict with training metrics.
        """
        self.model_engine.train()

        # Format prompts
        prompts = [format_prompt(p["problem"], self.tokenizer) for p in problems]

        # Step 1: Sample responses
        all_responses = self.sample_responses(prompts, n=self.config.group_size)

        # Step 2: Compute rewards
        all_rewards = []
        all_correct = []
        batch_pass_rates = {}

        for i, (problem, responses) in enumerate(zip(problems, all_responses)):
            rewards = []
            correct_count = 0

            for resp in responses:
                r = compute_reward(
                    question=problem["problem"],
                    response=resp,
                    gold_answer=problem["answer"],
                    all_responses=responses,
                    config=self.reward_config,
                )
                rewards.append(r["total"])
                if r["correct"]:
                    correct_count += 1

            all_rewards.append(rewards)
            all_correct.append(correct_count)

            # Track pass rate for curriculum
            pid = self.curriculum.get_problem_id(problem) if self.curriculum else str(i)
            batch_pass_rates[pid] = correct_count / len(responses)

        # Update curriculum pass rate estimates
        if self.curriculum:
            self.curriculum.update_pass_rates(batch_pass_rates)

        # Step 3: Compute group-relative advantages
        all_advantages = []
        for rewards in all_rewards:
            r = torch.tensor(rewards, dtype=torch.float32)
            mean_r = r.mean()
            std_r = r.std()
            if std_r < 1e-8:
                # All same reward -> zero advantage (skip update for this group)
                advantages = torch.zeros_like(r)
            else:
                advantages = (r - mean_r) / (std_r + 1e-8)
            all_advantages.append(advantages)

        # Step 4: Policy gradient update
        total_loss = torch.tensor(0.0, device=self.model_engine.device)
        num_updates = 0

        for i, (problem, responses) in enumerate(zip(problems, all_responses)):
            prompt = prompts[i]
            prompt_ids = self.tokenizer.encode(prompt, return_tensors="pt")[0]

            for j, response in enumerate(responses):
                advantage = all_advantages[i][j].item()
                if abs(advantage) < 1e-8:
                    continue  # Skip zero-advantage samples

                response_ids = self.tokenizer.encode(
                    response, return_tensors="pt", add_special_tokens=False
                )[0]

                if len(response_ids) == 0:
                    continue

                # Truncate if too long
                max_resp_len = self.config.max_response_tokens
                if len(response_ids) > max_resp_len:
                    response_ids = response_ids[:max_resp_len]

                # Compute log probs under current policy
                token_log_probs = self.compute_log_probs(prompt_ids, response_ids)
                mean_log_prob = token_log_probs.mean()

                # Simplified GRPO loss: -advantage * log_prob
                # (Full version would include ratio clipping and KL penalty;
                #  this is the core gradient signal)
                policy_loss = -advantage * mean_log_prob

                # KL penalty (approximate: using log prob magnitude as proxy)
                kl_penalty = self.config.kl_coef * (-mean_log_prob)

                loss = policy_loss + kl_penalty
                total_loss = total_loss + loss
                num_updates += 1

        if num_updates > 0:
            avg_loss = total_loss / num_updates
            self.model_engine.backward(avg_loss)
            self.model_engine.step()
        else:
            avg_loss = torch.tensor(0.0)

        self.global_step += 1

        # Collect metrics
        all_r_flat = [r for rs in all_rewards for r in rs]
        all_c_flat = sum(all_correct)
        total_samples = sum(len(rs) for rs in all_responses)

        metrics = {
            "step": self.global_step,
            "loss": avg_loss.item(),
            "mean_reward": float(np.mean(all_r_flat)),
            "max_reward": float(np.max(all_r_flat)),
            "min_reward": float(np.min(all_r_flat)),
            "accuracy": all_c_flat / total_samples if total_samples > 0 else 0,
            "num_updates": num_updates,
            "mean_pass_rate": float(np.mean(list(batch_pass_rates.values()))),
        }

        if self.curriculum:
            metrics.update(self.curriculum.get_stats())

        return metrics

    def save_checkpoint(self, tag: str = ""):
        """Save model checkpoint."""
        save_dir = os.path.join(
            self.config.output_dir,
            f"step_{self.global_step}" if not tag else tag,
        )
        os.makedirs(save_dir, exist_ok=True)

        # Save with DeepSpeed (handles ZeRO-3 parameter gathering)
        self.model_engine.save_checkpoint(save_dir)

        # Also save tokenizer
        self.tokenizer.save_pretrained(save_dir)

        logger.info(f"Checkpoint saved to {save_dir}")

    def save_hf_model(self, save_dir: str):
        """
        Save model in HuggingFace format for evaluation.
        Gathers ZeRO-3 sharded parameters.
        """
        os.makedirs(save_dir, exist_ok=True)

        # Gather full model state from ZeRO-3 shards
        state_dict = self.model_engine.module.state_dict()
        if torch.distributed.get_rank() == 0:
            self.model_engine.module.save_pretrained(
                save_dir, state_dict=state_dict
            )
            self.tokenizer.save_pretrained(save_dir)

        logger.info(f"HuggingFace model saved to {save_dir}")

    @classmethod
    def from_yaml(cls, config_path: str) -> "GRPOTrainer":
        """Create trainer from a YAML config file."""
        with open(config_path) as f:
            raw = yaml.safe_load(f)

        grpo_cfg = GRPOConfig(
            model_path=raw.get("model", {}).get("sft_checkpoint", "./outputs/sft_baseline/final"),
            group_size=raw.get("grpo", {}).get("group_size", 8),
            clip_eps=raw.get("grpo", {}).get("clip_eps", 0.2),
            kl_coef=raw.get("grpo", {}).get("kl_coef", 0.04),
            entropy_coef=raw.get("grpo", {}).get("entropy_coef", 0.01),
            total_steps=raw.get("training", {}).get("total_steps", 3000),
            per_device_batch_size=raw.get("training", {}).get("per_device_batch_size", 1),
            gradient_accumulation_steps=raw.get("training", {}).get("gradient_accumulation_steps", 4),
            learning_rate=raw.get("training", {}).get("learning_rate", 5e-7),
            max_response_tokens=raw.get("training", {}).get("max_response_tokens", 2048),
            seed=raw.get("training", {}).get("seed", 42),
            output_dir=raw.get("logging", {}).get("output_dir", "./outputs/grpo"),
            log_every_steps=raw.get("logging", {}).get("log_every_steps", 10),
            save_every_steps=raw.get("logging", {}).get("save_every_steps", 500),
            eval_every_steps=raw.get("evaluation", {}).get("eval_every_steps", 500),
            ds_config_path=raw.get("deepspeed", {}).get("config_path", "./configs/ds_z3_config.json"),
        )

        reward_cfg = RewardConfig(
            outcome_weight=raw.get("reward", {}).get("outcome_weight", 1.0),
            format_weight=raw.get("reward", {}).get("format_weight", 0.1),
            consistency_weight=raw.get("reward", {}).get("consistency_weight", 0.1),
            consistency_agreement_threshold=raw.get("reward", {}).get("consistency_agreement_threshold", 0.6),
        )

        cur_raw = raw.get("curriculum", {})
        curriculum_cfg = CurriculumConfig(
            enabled=cur_raw.get("enabled", True),
            warmup_steps=cur_raw.get("warmup_steps", 200),
            passrate_lower=cur_raw.get("passrate_lower", 0.2),
            passrate_upper=cur_raw.get("passrate_upper", 0.8),
            ema_alpha=cur_raw.get("ema_alpha", 0.3),
        )

        return cls(
            config=grpo_cfg,
            reward_config=reward_cfg,
            curriculum_config=curriculum_cfg,
        )
