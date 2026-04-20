"""
Evaluation script for math reasoning models.
Supports pass@1 and pass@n evaluation on MATH and GSM8K.

Usage:
    uv run python scripts/evaluate.py --model ./outputs/sft_baseline/final --data ./data/eval_math.json
    uv run python scripts/evaluate.py --model ./outputs/grpo/final_hf --data ./data/eval_gsm8k.json --pass-n 8
"""
import argparse
import json
import logging
import os
import sys
from typing import Optional

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.math_utils import extract_answer, is_equivalent
from utils.prompt_utils import format_prompt

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def evaluate_model(
    model_path: str,
    eval_path: str,
    num_samples: int = 1,
    max_problems: Optional[int] = None,
    temperature: float = 0.7,
    top_p: float = 0.95,
    max_new_tokens: int = 2048,
    batch_size: int = 1,
) -> float:
    """
    Evaluate a model on a math benchmark.

    Args:
        model_path: Path to the HuggingFace model.
        eval_path: Path to evaluation data JSON.
        num_samples: Number of samples per problem (1 for greedy, >1 for pass@n).
        max_problems: Maximum number of problems to evaluate (None for all).
        temperature: Sampling temperature (0 for greedy when num_samples=1).
        top_p: Nucleus sampling parameter.
        max_new_tokens: Maximum tokens to generate.

    Returns:
        Accuracy as a percentage.
    """
    # Load eval data
    with open(eval_path) as f:
        eval_data = json.load(f)

    if max_problems and max_problems < len(eval_data):
        eval_data = eval_data[:max_problems]

    logger.info(f"Evaluating {model_path} on {len(eval_data)} problems from {eval_path}")

    # Load model
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    # Evaluate
    correct = 0
    total = len(eval_data)
    results = []

    use_greedy = num_samples == 1

    for item in tqdm(eval_data, desc="Evaluating"):
        prompt = format_prompt(item["problem"], tokenizer)
        input_ids = tokenizer.encode(
            prompt, return_tensors="pt", truncation=True, max_length=1024
        ).to(model.device)

        any_correct = False

        for _ in range(num_samples):
            with torch.no_grad():
                if use_greedy:
                    output = model.generate(
                        input_ids,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id,
                    )
                else:
                    output = model.generate(
                        input_ids,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        do_sample=True,
                        pad_token_id=tokenizer.pad_token_id,
                    )

            response_ids = output[0][input_ids.shape[1]:]
            response = tokenizer.decode(response_ids, skip_special_tokens=True)

            pred = extract_answer(response)
            gold = item["answer"]

            if is_equivalent(pred, gold):
                any_correct = True
                break  # For pass@n, one correct is enough

        if any_correct:
            correct += 1

        results.append({
            "id": item.get("id", ""),
            "correct": any_correct,
            "gold": item["answer"],
        })

    accuracy = correct / total * 100

    logger.info(
        f"Results: {correct}/{total} = {accuracy:.1f}% "
        f"(pass@{num_samples})"
    )

    return accuracy


def run_full_evaluation(
    model_path: str,
    output_path: Optional[str] = None,
):
    """
    Run evaluation on all benchmarks and save results.
    """
    benchmarks = {
        "GSM8K": "./data/eval_gsm8k.json",
        "MATH": "./data/eval_math.json",
        "MATH-L5": "./data/eval_math_l5.json",
    }

    results = {}
    for name, path in benchmarks.items():
        if not os.path.exists(path):
            logger.warning(f"Eval data not found: {path}, skipping {name}")
            continue

        logger.info(f"\n{'=' * 40}")
        logger.info(f"Evaluating on {name}")
        logger.info(f"{'=' * 40}")

        # pass@1 (greedy)
        acc_1 = evaluate_model(
            model_path=model_path,
            eval_path=path,
            num_samples=1,
        )

        # pass@8 (sampling)
        acc_8 = evaluate_model(
            model_path=model_path,
            eval_path=path,
            num_samples=8,
        )

        results[name] = {"pass@1": acc_1, "pass@8": acc_8}

    # Print summary
    print("\n" + "=" * 60)
    print(f"Evaluation Summary: {model_path}")
    print("=" * 60)
    print(f"{'Benchmark':<12} {'pass@1':>10} {'pass@8':>10}")
    print("-" * 32)
    for name, metrics in results.items():
        print(f"{name:<12} {metrics['pass@1']:>9.1f}% {metrics['pass@8']:>9.1f}%")
    print("=" * 60)

    # Save results
    if output_path:
        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Results saved to {output_path}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, help="Model path")
    parser.add_argument("--data", type=str, default=None, help="Eval data path (single benchmark)")
    parser.add_argument("--pass-n", type=int, default=1, help="Number of samples for pass@n")
    parser.add_argument("--max-problems", type=int, default=None, help="Max problems to evaluate")
    parser.add_argument("--full", action="store_true", help="Run full evaluation on all benchmarks")
    parser.add_argument("--output", type=str, default=None, help="Output results JSON path")
    args = parser.parse_args()

    if args.full:
        run_full_evaluation(args.model, args.output)
    elif args.data:
        acc = evaluate_model(
            model_path=args.model,
            eval_path=args.data,
            num_samples=args.pass_n,
            max_problems=args.max_problems,
        )
        print(f"\nAccuracy: {acc:.1f}%")
    else:
        print("Please specify --data or --full")
