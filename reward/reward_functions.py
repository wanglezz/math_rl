"""
Multi-granularity reward functions for GRPO training.

Innovation Point 1: Combines outcome reward, format reward, and
multi-path voting consistency reward to address sparse reward signals
without requiring an additional reward model.
"""
import re
from dataclasses import dataclass, field
from typing import Optional

from utils.math_utils import extract_answer, extract_intermediate_steps, is_equivalent


@dataclass
class RewardConfig:
    """Configuration for the reward function."""

    outcome_weight: float = 1.0
    format_weight: float = 0.1
    consistency_weight: float = 0.1
    consistency_agreement_threshold: float = 0.6

    # Penalty for excessively long responses (optional)
    length_penalty: bool = False
    max_reasonable_length: int = 1500  # tokens
    length_penalty_weight: float = 0.05


def compute_reward(
    question: str,
    response: str,
    gold_answer: str,
    all_responses: Optional[list[str]] = None,
    config: Optional[RewardConfig] = None,
) -> dict[str, float]:
    """
    Compute multi-granularity reward for a single response.

    Args:
        question: The math problem text.
        response: Model-generated response.
        gold_answer: Ground truth answer.
        all_responses: All responses sampled for the same question
                       (needed for consistency reward).
        config: Reward configuration.

    Returns:
        Dict with individual reward components and total reward.
    """
    if config is None:
        config = RewardConfig()

    rewards = {}

    # ================================================================
    # 1. Outcome Reward (main signal)
    # ================================================================
    pred_answer = extract_answer(response)
    correct = is_equivalent(pred_answer, gold_answer)
    rewards["outcome"] = config.outcome_weight if correct else -config.outcome_weight
    rewards["correct"] = correct  # for logging

    # ================================================================
    # 2. Format Reward
    #    Encourages structured reasoning with <think> tags and \boxed{}
    # ================================================================
    has_think_open = "<think>" in response
    has_think_close = "</think>" in response
    has_think = has_think_open and has_think_close
    has_boxed = bool(re.search(r"\\boxed\{", response))

    format_score = 0.0
    if has_think:
        format_score += 0.5
    if has_boxed:
        format_score += 0.5
    rewards["format"] = config.format_weight * format_score

    # ================================================================
    # 3. Step Consistency Reward (Innovation Point 1)
    #    Uses multi-path voting to create pseudo process reward.
    #    If multiple sampled paths agree on an intermediate step,
    #    that step is likely correct -> bonus reward.
    # ================================================================
    rewards["consistency"] = 0.0

    if (
        all_responses is not None
        and len(all_responses) >= 4
        and config.consistency_weight > 0
    ):
        # Collect intermediate steps from all responses
        all_step_values = [extract_intermediate_steps(r) for r in all_responses]

        # Get current response's intermediate steps
        current_steps = extract_intermediate_steps(response)

        if current_steps:
            consistent_count = 0
            for step_val in current_steps:
                # Count how many other paths also produce this value
                agreement = sum(
                    1 for sv in all_step_values if step_val in sv
                ) / len(all_step_values)

                if agreement >= config.consistency_agreement_threshold:
                    consistent_count += 1

            consistency_ratio = consistent_count / len(current_steps)
            rewards["consistency"] = config.consistency_weight * consistency_ratio

    # ================================================================
    # 4. (Optional) Length Penalty
    #    Mildly penalizes excessively verbose responses
    # ================================================================
    rewards["length_penalty"] = 0.0
    if config.length_penalty:
        resp_len = len(response)
        if resp_len > config.max_reasonable_length:
            excess = (resp_len - config.max_reasonable_length) / config.max_reasonable_length
            rewards["length_penalty"] = -config.length_penalty_weight * min(excess, 1.0)

    # ================================================================
    # Total
    # ================================================================
    rewards["total"] = (
        rewards["outcome"]
        + rewards["format"]
        + rewards["consistency"]
        + rewards["length_penalty"]
    )

    return rewards
