"""
Prompt formatting utilities for SFT data preparation and RL inference.
"""
from typing import Any

from .math_utils import extract_boxed_answer

# System prompt for math reasoning
SYSTEM_PROMPT = (
    "你是一个数学推理助手。请在<think>标签中写出详细的推理过程，"
    "最后用\\boxed{}给出最终答案。"
)

# User prompt template
USER_TEMPLATE = "请解决以下数学问题：\n\n{problem}"


def format_prompt(problem: str, tokenizer=None) -> str:
    """
    Format a math problem into a chat prompt string.
    If tokenizer is provided and supports chat_template, use it.
    Otherwise use a simple template.
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(problem=problem)},
    ]

    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    # Fallback: simple concatenation
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{USER_TEMPLATE.format(problem=problem)}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def format_sft_sample(sample: dict, source: str = "math") -> dict:
    """
    Convert a raw dataset sample into SFT training format.

    Args:
        sample: Raw sample from datasets (MATH or GSM8K).
        source: "math" or "gsm8k".

    Returns:
        Dict with "messages", "level", "type" keys.
    """
    if source == "math":
        problem = sample["problem"]
        solution = sample["solution"]
        answer = extract_boxed_answer(solution)
        level = sample.get("level", "unknown")
        problem_type = sample.get("type", "unknown")

        assistant_content = f"<think>\n{solution}\n</think>\n\n答案是 \\boxed{{{answer}}}"

    elif source == "gsm8k":
        problem = sample["question"]
        full_answer = sample["answer"]
        # GSM8K format: reasoning #### final_answer
        parts = full_answer.split("####")
        reasoning = parts[0].strip()
        answer = parts[-1].strip()
        level = "gsm8k"
        problem_type = "arithmetic"

        assistant_content = f"<think>\n{reasoning}\n</think>\n\n答案是 \\boxed{{{answer}}}"

    else:
        raise ValueError(f"Unknown source: {source}")

    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_TEMPLATE.format(problem=problem)},
            {"role": "assistant", "content": assistant_content},
        ],
        "level": level,
        "type": problem_type,
        "answer": answer,
    }
