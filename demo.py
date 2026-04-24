"""
src/demo.py
-----------
Quick CLI demo: load the fine-tuned model and answer questions via the
LangChain Q&A chain. Good smoke-test after training.

Example:
    python -m src.demo --context "Paris is the capital of France." \\
                      --question "What is the capital of France?"
"""
from __future__ import annotations

import argparse
import os

import yaml

from src.langchain_pipeline import answer_question, build_qa_chain
from src.model_loader import load_finetuned_model, load_base_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--context", type=str, required=True,
                        help="Context paragraph the question is about.")
    parser.add_argument("--question", type=str, required=True)
    parser.add_argument("--base_only", action="store_true",
                        help="Skip the adapter — use only the 4-bit base model.")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    hf_token = os.environ.get("HF_TOKEN")
    model_name = cfg["model"]["name"]
    adapter_path = cfg["training"]["output_dir"]

    if args.base_only:
        print(f">>> Loading BASE (4-bit) model: {model_name}")
        model, tokenizer = load_base_model(model_name, use_4bit=True, hf_token=hf_token)
    else:
        print(f">>> Loading fine-tuned model (base={model_name}, adapter={adapter_path})")
        model, tokenizer = load_finetuned_model(model_name, adapter_path, hf_token=hf_token)

    qa = build_qa_chain(
        model, tokenizer,
        max_new_tokens=cfg["evaluation"]["max_new_tokens"],
        temperature=cfg["evaluation"]["temperature"],
    )

    answer = answer_question(qa, context=args.context, question=args.question)
    print("\n--- Answer ---")
    print(answer)


if __name__ == "__main__":
    main()
