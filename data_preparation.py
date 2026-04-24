"""
src/data_preparation.py
-----------------------
Loads and formats a dataset into the Alpaca instruction template, which is
what we train the model to produce. The same template is used at inference
time so the model sees a consistent input distribution.
"""
from __future__ import annotations

from typing import Optional
from datasets import load_dataset, Dataset


# ----------------------------------------------------------------------
# Prompt templates
# ----------------------------------------------------------------------
PROMPT_WITH_INPUT = (
    "Below is an instruction that describes a task, paired with an input "
    "that provides further context. Write a response that appropriately "
    "completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n"
    "### Input:\n{input}\n\n"
    "### Response:\n{output}"
)

PROMPT_NO_INPUT = (
    "Below is an instruction that describes a task. Write a response that "
    "appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n"
    "### Response:\n{output}"
)


def format_alpaca(example: dict) -> dict:
    """Format one Alpaca-style example into a single training text."""
    instruction = example["instruction"].strip()
    input_text = (example.get("input") or "").strip()
    output = example["output"].strip()

    if input_text:
        text = PROMPT_WITH_INPUT.format(
            instruction=instruction, input=input_text, output=output
        )
    else:
        text = PROMPT_NO_INPUT.format(instruction=instruction, output=output)
    return {"text": text}


def format_squad(example: dict) -> dict:
    """Format a SQuAD row as an extractive-QA instruction."""
    context = example["context"].strip()
    question = example["question"].strip()
    answers = example["answers"]["text"]
    # SQuAD gives multiple gold answers; use the first for training targets.
    answer = answers[0].strip() if answers else ""
    input_text = f"Context: {context}\n\nQuestion: {question}"
    text = PROMPT_WITH_INPUT.format(
        instruction="Answer the question based only on the given context.",
        input=input_text,
        output=answer,
    )
    return {"text": text}


# ----------------------------------------------------------------------
# Public entry point
# ----------------------------------------------------------------------
def load_and_prepare_dataset(
    dataset_name: str = "tatsu-lab/alpaca",
    split: str = "train",
    max_samples: Optional[int] = None,
    seed: int = 42,
) -> Dataset:
    """
    Returns a Dataset with a single 'text' column ready for SFTTrainer.

    Supports:
      - tatsu-lab/alpaca  (default; instruction/input/output)
      - squad             (extractive QA; context/question/answers)
      - anything else must already expose 'instruction','input','output'
    """
    ds = load_dataset(dataset_name, split=split)

    key = dataset_name.lower()
    if "alpaca" in key:
        ds = ds.map(format_alpaca, remove_columns=ds.column_names)
    elif "squad" in key:
        ds = ds.map(format_squad, remove_columns=ds.column_names)
    else:
        # Fall back to Alpaca formatter if columns are compatible.
        ds = ds.map(format_alpaca, remove_columns=ds.column_names)

    # Shuffle for stable training dynamics; subset for quick iteration.
    ds = ds.shuffle(seed=seed)
    if max_samples is not None:
        ds = ds.select(range(min(max_samples, len(ds))))

    print(f"Prepared {len(ds)} examples from {dataset_name} ({split})")
    print("--- sample ---")
    print(ds[0]["text"][:500], "...")
    print("--------------")
    return ds
