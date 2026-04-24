"""
src/train.py
------------
End-to-end fine-tuning entry point.

Run with:
    python -m src.train --config config/config.yaml

Pipeline:
    1. Load 4-bit quantized LLaMA 2.
    2. Attach LoRA adapters (trainable ≈ 0.1% of params).
    3. Load + format dataset into Alpaca instruction template.
    4. Train with TRL's SFTTrainer using paged 8-bit AdamW.
    5. Save LoRA adapter (a few hundred MB) + tokenizer.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
import yaml
from trl import SFTConfig, SFTTrainer

from src.model_loader import apply_lora, load_base_model, print_gpu_memory
from src.data_preparation import load_and_prepare_dataset


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def train(config_path: str = "config/config.yaml") -> None:
    cfg = load_config(config_path)

    model_cfg = cfg["model"]
    quant_cfg = cfg["quantization"]
    lora_cfg = cfg["lora"]
    data_cfg = cfg["data"]
    train_cfg = cfg["training"]

    hf_token = os.environ.get("HF_TOKEN")

    # ------------------------------------------------------------------
    # 1. Load base model in 4-bit
    # ------------------------------------------------------------------
    print(">>> Loading base model in 4-bit …")
    model, tokenizer = load_base_model(
        model_name=model_cfg["name"],
        use_4bit=quant_cfg["load_in_4bit"],
        compute_dtype=quant_cfg["bnb_4bit_compute_dtype"],
        quant_type=quant_cfg["bnb_4bit_quant_type"],
        double_quant=quant_cfg["bnb_4bit_use_double_quant"],
        hf_token=hf_token,
    )
    print_gpu_memory("after base model load")

    # ------------------------------------------------------------------
    # 2. Attach LoRA adapters
    # ------------------------------------------------------------------
    print(">>> Applying LoRA adapters …")
    model = apply_lora(
        model,
        r=lora_cfg["r"],
        alpha=lora_cfg["alpha"],
        dropout=lora_cfg["dropout"],
        bias=lora_cfg["bias"],
        task_type=lora_cfg["task_type"],
        target_modules=lora_cfg["target_modules"],
    )
    print_gpu_memory("after LoRA wrap")

    # ------------------------------------------------------------------
    # 3. Dataset
    # ------------------------------------------------------------------
    print(">>> Preparing dataset …")
    train_dataset = load_and_prepare_dataset(
        dataset_name=data_cfg["name"],
        split=data_cfg["split"],
        max_samples=data_cfg.get("max_samples"),
    )

    # ------------------------------------------------------------------
    # 4. SFTTrainer (TRL)
    # ------------------------------------------------------------------
    output_dir = train_cfg["output_dir"]
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    sft_config = SFTConfig(
        output_dir=output_dir,
        num_train_epochs=train_cfg["num_train_epochs"],
        per_device_train_batch_size=train_cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        learning_rate=train_cfg["learning_rate"],
        lr_scheduler_type=train_cfg["lr_scheduler_type"],
        warmup_ratio=train_cfg["warmup_ratio"],
        max_grad_norm=train_cfg["max_grad_norm"],
        weight_decay=train_cfg["weight_decay"],
        optim=train_cfg["optim"],              # paged_adamw_8bit pairs with QLoRA
        logging_steps=train_cfg["logging_steps"],
        save_steps=train_cfg["save_steps"],
        save_total_limit=train_cfg["save_total_limit"],
        bf16=train_cfg["bf16"],
        fp16=train_cfg["fp16"],
        seed=train_cfg["seed"],
        max_seq_length=data_cfg["max_seq_length"],
        dataset_text_field="text",
        packing=False,                          # keep examples separate
        report_to="none",
        gradient_checkpointing=True,
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        args=sft_config,
    )

    # ------------------------------------------------------------------
    # 5. Train + save
    # ------------------------------------------------------------------
    print(">>> Starting training …")
    trainer.train()

    print(f">>> Saving LoRA adapter to {output_dir} …")
    trainer.model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    # Cleanup
    del trainer, model
    torch.cuda.empty_cache()
    print(">>> Done.")


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="QLoRA fine-tuning for LLaMA 2")
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to YAML config file",
    )
    args = parser.parse_args()
    train(args.config)
