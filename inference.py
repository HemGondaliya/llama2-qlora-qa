"""
src/inference.py
----------------
Prompt construction and text generation helpers used by both the
CLI demo and the evaluation script. Matches the Alpaca template used
during training so the model sees the same input distribution.
"""
from __future__ import annotations

from typing import Optional

import torch
from transformers import PreTrainedModel, PreTrainedTokenizer


PROMPT_WITH_INPUT = (
    "Below is an instruction that describes a task, paired with an input "
    "that provides further context. Write a response that appropriately "
    "completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n"
    "### Input:\n{input}\n\n"
    "### Response:\n"
)

PROMPT_NO_INPUT = (
    "Below is an instruction that describes a task. Write a response that "
    "appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n"
    "### Response:\n"
)


def build_prompt(instruction: str, context: Optional[str] = None) -> str:
    """Build an Alpaca-style prompt, matching the training distribution."""
    if context:
        return PROMPT_WITH_INPUT.format(instruction=instruction, input=context)
    return PROMPT_NO_INPUT.format(instruction=instruction)


@torch.inference_mode()
def generate(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    prompt: str,
    max_new_tokens: int = 256,
    temperature: float = 0.1,
    top_p: float = 0.9,
) -> str:
    """
    Single-prompt generation that returns ONLY the newly generated text
    (the completion after the prompt, not the full echoed sequence).
    """
    model.eval()
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[-1]

    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        do_sample=temperature > 0,
        top_p=top_p,
        pad_token_id=tokenizer.eos_token_id,
    )
    # Slice off the prompt tokens — return only the completion.
    completion_ids = output_ids[0, input_len:]
    return tokenizer.decode(completion_ids, skip_special_tokens=True).strip()
