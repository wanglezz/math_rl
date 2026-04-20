"""
SFT Baseline Training Script.
Trains a supervised fine-tuning baseline on math reasoning data.

Usage:
    uv run deepspeed --num_gpus 4 scripts/train_sft.py --config configs/sft_config.yaml
"""
import argparse
import json
import logging
import os
import sys

import torch
import yaml
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


class SFTDataset(Dataset):
    """SFT dataset that tokenizes chat messages."""

    def __init__(self, data_path: str, tokenizer, max_length: int = 2048):
        with open(data_path) as f:
            self.data = json.load(f)
        self.tokenizer = tokenizer
        self.max_length = max_length
        logger.info(f"Loaded {len(self.data)} SFT samples from {data_path}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        messages = item["messages"]

        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )

        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding=False,
            return_tensors=None,
        )

        encoding["labels"] = encoding["input_ids"].copy()
        return encoding


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/sft_config.yaml")
    parser.add_argument("--local_rank", type=int, default=-1)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    model_path = config["model"]["base_model"]
    train_cfg = config["training"]
    log_cfg = config["logging"]

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load model
    logger.info(f"Loading model from {model_path}")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        trust_remote_code=True,
    )

    # Load dataset
    dataset = SFTDataset(
        config["data"]["train_path"],
        tokenizer,
        max_length=train_cfg.get("max_seq_length", 2048),
    )

    # Training arguments
    training_args = TrainingArguments(
        output_dir=log_cfg["output_dir"],
        num_train_epochs=train_cfg["num_epochs"],
        per_device_train_batch_size=train_cfg["per_device_batch_size"],
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        learning_rate=train_cfg["learning_rate"],
        weight_decay=train_cfg.get("weight_decay", 0.01),
        warmup_ratio=train_cfg.get("warmup_ratio", 0.05),
        lr_scheduler_type=train_cfg.get("lr_scheduler", "cosine"),
        max_grad_norm=train_cfg.get("max_grad_norm", 1.0),
        fp16=True,
        bf16=False,  # V100 doesn't support native bf16
        logging_steps=log_cfg.get("log_every_steps", 10),
        save_steps=log_cfg.get("save_every_steps", 200),
        save_total_limit=3,
        seed=train_cfg.get("seed", 42),
        deepspeed=config["deepspeed"]["config_path"],
        report_to="wandb" if log_cfg.get("use_wandb", False) else "none",
        run_name=log_cfg.get("project_name", "math-rl-sft"),
        remove_unused_columns=False,
        dataloader_pin_memory=True,
    )

    # Data collator
    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        padding=True,
        max_length=train_cfg.get("max_seq_length", 2048),
    )

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=data_collator,
        tokenizer=tokenizer,
    )

    # Train
    logger.info("Starting SFT training...")
    trainer.train()

    # Save final model
    final_dir = os.path.join(log_cfg["output_dir"], "final")
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)
    logger.info(f"Final model saved to {final_dir}")


if __name__ == "__main__":
    main()
