"""
src/model_loader.py
-------------------
Loads LLaMA 2 with 4-bit quantization (bitsandbytes) and optionally wraps
it with a LoRA adapter (PEFT).

Two public entry points:
    - load_base_model(...):        raw 4-bit model + tokenizer
    - load_finetuned_model(...):   4-bit model + trained LoRA adapter merged on top
    - apply_lora(...):             attach a fresh LoRA adapter for training
"""
from __future__ import annotations

import os
from typing import Optional, List, Tuple

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedModel,
    PreTrainedTokenizer,
)
from peft import (
    LoraConfig,
    PeftModel,
    get_peft_model,
    prepare_model_for_kbit_training,
)


# ----------------------------------------------------------------------
# 4-bit quantization config
# ----------------------------------------------------------------------
def get_bnb_config(
    compute_dtype: str = "bfloat16",
    quant_type: str = "nf4",
    double_quant: bool = True,
) -> BitsAndBytesConfig:
    """
    Build a bitsandbytes 4-bit config.

    Key choices (these are the QLoRA defaults from Dettmers et al., 2023):
      - nf4: NormalFloat4 — quantile-quantization tuned for normally-distributed
        weights; strictly better than fp4 for LLM weights.
      - double quantization: quantize the quantization constants themselves
        for an extra ~0.4 bits/parameter of savings.
      - bfloat16 compute dtype: dequantize to bf16 during forward/backward,
        keeping training numerically stable.
    """
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=quant_type,
        bnb_4bit_compute_dtype=dtype_map[compute_dtype],
        bnb_4bit_use_double_quant=double_quant,
    )


# ----------------------------------------------------------------------
# Base model loader
# ----------------------------------------------------------------------
def load_base_model(
    model_name: str,
    use_4bit: bool = True,
    compute_dtype: str = "bfloat16",
    quant_type: str = "nf4",
    double_quant: bool = True,
    hf_token: Optional[str] = None,
) -> Tuple[PreTrainedModel, PreTrainedTokenizer]:
    """Load a Causal LM + tokenizer, optionally in 4-bit."""
    hf_token = hf_token or os.environ.get("HF_TOKEN")

    bnb_config = (
        get_bnb_config(compute_dtype, quant_type, double_quant) if use_4bit else None
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",        # automatically place layers on available GPUs
        token=hf_token,
        trust_remote_code=False,
    )

    # Training-friendly defaults: disable KV cache (incompatible with gradient
    # checkpointing) and disable tensor parallelism sharding assumptions.
    model.config.use_cache = False
    model.config.pretraining_tp = 1

    tokenizer = AutoTokenizer.from_pretrained(model_name, token=hf_token)
    # LLaMA 2 has no pad token by default — reuse EOS. Right-padding for causal LM.
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    return model, tokenizer


# ----------------------------------------------------------------------
# Attach a LoRA adapter (for training)
# ----------------------------------------------------------------------
def apply_lora(
    model: PreTrainedModel,
    r: int = 16,
    alpha: int = 32,
    dropout: float = 0.05,
    bias: str = "none",
    task_type: str = "CAUSAL_LM",
    target_modules: Optional[List[str]] = None,
) -> PreTrainedModel:
    """
    Wrap a (quantized) model with trainable LoRA adapters.

    `prepare_model_for_kbit_training`:
      - casts layer norms / lm_head back to fp32 (needed for stable gradients)
      - enables gradient checkpointing on supported layers
      - enables input-requires-grad on the embedding output
    """
    if target_modules is None:
        target_modules = ["q_proj", "v_proj", "k_proj", "o_proj"]

    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias=bias,
        task_type=task_type,
        target_modules=target_modules,
    )
    model = get_peft_model(model, lora_config)

    # Sanity print: trainable % should be well under 1% of total params.
    model.print_trainable_parameters()
    return model


# ----------------------------------------------------------------------
# Load fine-tuned model for inference
# ----------------------------------------------------------------------
def load_finetuned_model(
    base_model_name: str,
    adapter_path: str,
    use_4bit: bool = True,
    hf_token: Optional[str] = None,
) -> Tuple[PreTrainedModel, PreTrainedTokenizer]:
    """
    Load the 4-bit base model and attach a previously-trained LoRA adapter.
    No merging is done — adapters stay as a separate low-rank addition,
    which is the memory-efficient path.
    """
    model, tokenizer = load_base_model(
        base_model_name, use_4bit=use_4bit, hf_token=hf_token
    )
    model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    # Re-enable KV cache for faster inference.
    model.config.use_cache = True
    return model, tokenizer


# ----------------------------------------------------------------------
# Utilities
# ----------------------------------------------------------------------
def print_gpu_memory(label: str = "") -> None:
    """Quick VRAM-used report — handy for confirming the 4-bit win."""
    if not torch.cuda.is_available():
        print(f"[{label}] CUDA not available")
        return
    used_gb = torch.cuda.memory_allocated() / 1024**3
    reserved_gb = torch.cuda.memory_reserved() / 1024**3
    print(f"[{label}] GPU allocated: {used_gb:.2f} GB | reserved: {reserved_gb:.2f} GB")
