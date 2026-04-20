"""
Data preparation script.
Downloads and preprocesses MATH and GSM8K datasets for SFT and RL training.

Usage:
    uv run python scripts/prepare_data.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datasets import load_dataset
from utils.prompt_utils import format_sft_sample


def main():
    os.makedirs("./data", exist_ok=True)

    # ================================================================
    # Download datasets
    # ================================================================
    print("Downloading MATH dataset...")
    math_train = load_dataset("hendrycks/competition_math", split="train")
    math_test = load_dataset("hendrycks/competition_math", split="test")
    print(f"  MATH train: {len(math_train)}, test: {len(math_test)}")

    print("Downloading GSM8K dataset...")
    gsm8k_train = load_dataset("openai/gsm8k", "main", split="train")
    gsm8k_test = load_dataset("openai/gsm8k", "main", split="test")
    print(f"  GSM8K train: {len(gsm8k_train)}, test: {len(gsm8k_test)}")

    # ================================================================
    # Save raw datasets (for RL training)
    # ================================================================
    print("\nSaving raw datasets...")
    math_train.save_to_disk("./data/math_train")
    math_test.save_to_disk("./data/math_test")
    gsm8k_train.save_to_disk("./data/gsm8k_train")
    gsm8k_test.save_to_disk("./data/gsm8k_test")

    # ================================================================
    # Prepare SFT training data
    # ================================================================
    print("\nPreparing SFT training data...")
    sft_data = []

    # Process MATH dataset
    for sample in math_train:
        try:
            formatted = format_sft_sample(sample, source="math")
            sft_data.append(formatted)
        except Exception as e:
            print(f"  Warning: skipping MATH sample: {e}")

    print(f"  MATH samples: {len(sft_data)}")

    # Process GSM8K dataset
    gsm8k_count = 0
    for sample in gsm8k_train:
        try:
            formatted = format_sft_sample(sample, source="gsm8k")
            sft_data.append(formatted)
            gsm8k_count += 1
        except Exception as e:
            print(f"  Warning: skipping GSM8K sample: {e}")

    print(f"  GSM8K samples: {gsm8k_count}")
    print(f"  Total SFT samples: {len(sft_data)}")

    with open("./data/sft_train.json", "w", encoding="utf-8") as f:
        json.dump(sft_data, f, ensure_ascii=False, indent=2)

    # ================================================================
    # Prepare RL training data (problems + answers only)
    # ================================================================
    print("\nPreparing RL training data...")
    rl_problems = []

    for i, sample in enumerate(math_train):
        from utils.math_utils import extract_boxed_answer
        answer = extract_boxed_answer(sample["solution"])
        rl_problems.append({
            "id": f"math_{i}",
            "problem": sample["problem"],
            "answer": answer,
            "level": sample.get("level", "unknown"),
            "type": sample.get("type", "unknown"),
            "source": "math",
        })

    for i, sample in enumerate(gsm8k_train):
        answer = sample["answer"].split("####")[-1].strip()
        rl_problems.append({
            "id": f"gsm8k_{i}",
            "problem": sample["question"],
            "answer": answer,
            "level": "gsm8k",
            "type": "arithmetic",
            "source": "gsm8k",
        })

    print(f"  Total RL problems: {len(rl_problems)}")

    with open("./data/rl_problems.json", "w", encoding="utf-8") as f:
        json.dump(rl_problems, f, ensure_ascii=False, indent=2)

    # ================================================================
    # Prepare evaluation data
    # ================================================================
    print("\nPreparing evaluation data...")
    eval_data = {"math": [], "gsm8k": [], "math_l5": []}

    for i, sample in enumerate(math_test):
        from utils.math_utils import extract_boxed_answer
        answer = extract_boxed_answer(sample["solution"])
        entry = {
            "id": f"math_test_{i}",
            "problem": sample["problem"],
            "answer": answer,
            "level": sample.get("level", "unknown"),
            "type": sample.get("type", "unknown"),
        }
        eval_data["math"].append(entry)
        if sample.get("level") == "Level 5":
            eval_data["math_l5"].append(entry)

    for i, sample in enumerate(gsm8k_test):
        answer = sample["answer"].split("####")[-1].strip()
        eval_data["gsm8k"].append(entry := {
            "id": f"gsm8k_test_{i}",
            "problem": sample["question"],
            "answer": answer,
        })

    for name, data in eval_data.items():
        path = f"./data/eval_{name}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"  {name}: {len(data)} problems -> {path}")

    # ================================================================
    # Summary
    # ================================================================
    print("\n" + "=" * 50)
    print("Data preparation complete!")
    print("=" * 50)
    print(f"  SFT data:      ./data/sft_train.json ({len(sft_data)} samples)")
    print(f"  RL problems:   ./data/rl_problems.json ({len(rl_problems)} problems)")
    print(f"  Eval MATH:     ./data/eval_math.json ({len(eval_data['math'])} problems)")
    print(f"  Eval MATH-L5:  ./data/eval_math_l5.json ({len(eval_data['math_l5'])} problems)")
    print(f"  Eval GSM8K:    ./data/eval_gsm8k.json ({len(eval_data['gsm8k'])} problems)")


if __name__ == "__main__":
    main()
