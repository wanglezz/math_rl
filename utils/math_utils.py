"""
Mathematical answer extraction and equivalence checking utilities.
"""
import re
from fractions import Fraction
from typing import Optional


def extract_boxed_answer(text: str) -> str:
    """
    Extract the answer from \\boxed{...} in LaTeX text.
    Handles nested braces correctly.
    """
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return text.strip()

    depth = 0
    start = idx + 7  # len("\\boxed{")
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            if depth == 0:
                return text[start:i].strip()
            depth -= 1

    return text[start:].strip()


def extract_answer(response: str) -> str:
    """
    Extract the final answer from a model response.
    Tries \\boxed{} first, then falls back to the last number.
    """
    # Try to find \\boxed{...}
    boxed_matches = re.findall(r"\\boxed\{([^}]+)\}", response)
    if boxed_matches:
        return boxed_matches[-1].strip()

    # Fallback: find the last number in the response
    numbers = re.findall(r"([+-]?\d+(?:\.\d+)?(?:/\d+)?)", response)
    if numbers:
        return numbers[-1]

    return ""


def extract_intermediate_steps(response: str) -> list[str]:
    """
    Extract intermediate numerical results from the reasoning chain.
    Looks for patterns like "= <number>" inside <think> tags.

    Returns:
        List of intermediate value strings.
    """
    think_match = re.search(r"<think>(.*?)</think>", response, re.DOTALL)
    if not think_match:
        return []

    think_text = think_match.group(1)
    # Match "= number" patterns (integers, decimals, fractions)
    values = re.findall(r"=\s*([+-]?\d+(?:\.\d+)?(?:/\d+)?)", think_text)
    return values


def normalize_answer(answer: str) -> str:
    """
    Normalize a math answer string for comparison.
    Strips whitespace, removes trailing periods, normalizes LaTeX.
    """
    answer = answer.strip()
    answer = answer.replace(" ", "")
    # Remove trailing period
    if answer.endswith("."):
        answer = answer[:-1]
    # Normalize some LaTeX commands
    answer = answer.replace("\\frac", "")
    answer = answer.replace("\\dfrac", "")
    answer = answer.replace("\\left", "")
    answer = answer.replace("\\right", "")
    answer = answer.replace("\\%", "%")
    return answer


def is_equivalent(pred: str, gold: str) -> bool:
    """
    Check if two math answers are equivalent.
    Handles:
    - Exact string match
    - Numeric comparison (float)
    - Fraction comparison
    - Percentage normalization
    """
    pred = normalize_answer(pred)
    gold = normalize_answer(gold)

    # Direct string match
    if pred == gold:
        return True

    # Try numeric comparison
    try:
        pred_float = float(pred)
        gold_float = float(gold)
        return abs(pred_float - gold_float) < 1e-6
    except (ValueError, OverflowError):
        pass

    # Try fraction comparison
    try:
        pred_frac = Fraction(pred)
        gold_frac = Fraction(gold)
        return pred_frac == gold_frac
    except (ValueError, ZeroDivisionError):
        pass

    # Try handling percentage (e.g., "50%" vs "0.5" or "1/2")
    if pred.endswith("%"):
        try:
            pred_val = float(pred[:-1]) / 100
            gold_val = float(gold)
            return abs(pred_val - gold_val) < 1e-6
        except ValueError:
            pass
    if gold.endswith("%"):
        try:
            gold_val = float(gold[:-1]) / 100
            pred_val = float(pred)
            return abs(pred_val - gold_val) < 1e-6
        except ValueError:
            pass

    return False
