"""
src/evaluate.py
---------------
Side-by-side evaluation of the base (4-bit, no fine-tune) and
fine-tuned (4-bit + LoRA adapter) models on a SQuAD validation subset.

Metrics:
    - Exact Match (EM)
    - Token-level F1 (SQuAD-standard)
    - Mean / std wall-clock latency per generation (seconds)

Output: JSON report at config.evaluation.output_file
"""
from __future__ import annotations

import argparse
import json
import os
import re
import string
import time
from pathlib import Path
from typing import Callable, Dict, List

import numpy as np
import torch
import yaml
from datasets import load_dataset

from src.inference import build_prompt, generate
from src.model_loader import load_base_model, load_finetuned_model


# ----------------------------------------------------------------------
# SQuAD-style metric helpers
# ----------------------------------------------------------------------
def _normalize(text: str) -> str:
    """Lowercase, strip punctuation/articles/extra whitespace (SQuAD style)."""
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = " ".join(text.split())
    return text


def exact_match(pred: str, golds: List[str]) -> float:
    """Max EM across gold answers."""
    pred_n = _normalize(pred)
    return float(any(pred_n == _normalize(g) for g in golds))


def f1_score(pred: str, golds: List[str]) -> float:
    """Max token-F1 across gold answers."""
    def _f1(p: str, g: str) -> float:
        p_toks, g_toks = _normalize(p).split(), _normalize(g).split()
        if not p_toks or not g_toks:
            return float(p_toks == g_toks)
        common = set(p_toks) & set(g_toks)
        num_same = sum(min(p_toks.count(w), g_toks.count(w)) for w in common)
        if num_same == 0:
            return 0.0
        precision = num_same / len(p_toks)
        recall = num_same / len(g_toks)
        return 2 * precision * recall / (precision + recall)

    return max((_f1(pred, g) for g in golds), default=0.0)


# ----------------------------------------------------------------------
# Main eval loop
# ----------------------------------------------------------------------
def evaluate_model(
    model,
    tokenizer,
    samples: List[dict],
    label: str,
    max_new_tokens: int = 64,
    temperature: float = 0.1,
) -> Dict:
    """Run predictions over `samples` and return aggregated metrics."""
    ems, f1s, latencies, outputs = [], [], [], []

    # Warm-up generate — first call is always slow (kernel compilation, caches).
    warmup_prompt = build_prompt("Say hi.", context=None)
    _ = generate(model, tokenizer, warmup_prompt, max_new_tokens=8, temperature=0.0)

    for i, s in enumerate(samples):
        prompt = build_prompt(
            instruction="Answer the question based only on the given context. "
                        "If the answer is not in the context, say you don't know.",
            context=f"Context: {s['context']}\n\nQuestion: {s['question']}",
        )

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        pred = generate(
            model, tokenizer, prompt,
            max_new_tokens=max_new_tokens, temperature=temperature,
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        lat = time.perf_counter() - t0

        # Take first line only — discourages long rambling answers from skewing EM/F1.
        pred_clean = pred.split("\n")[0].strip()

        golds = s["answers"]["text"] or [""]
        em = exact_match(pred_clean, golds)
        f1 = f1_score(pred_clean, golds)

        ems.append(em)
        f1s.append(f1)
        latencies.append(lat)
        outputs.append({
            "question": s["question"],
            "gold": golds,
            "pred": pred_clean,
            "em": em,
            "f1": round(f1, 3),
            "latency_s": round(lat, 3),
        })

        print(f"[{label}] {i+1:>3}/{len(samples)} | "
              f"EM={em:.0f} F1={f1:.2f} | lat={lat:.2f}s | "
              f"pred={pred_clean[:60]!r}")

    return {
        "label": label,
        "n_samples": len(samples),
        "exact_match": float(np.mean(ems)),
        "f1": float(np.mean(f1s)),
        "mean_latency_s": float(np.mean(latencies)),
        "median_latency_s": float(np.median(latencies)),
        "std_latency_s": float(np.std(latencies)),
        "outputs": outputs,
    }


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Evaluate base vs fine-tuned LLaMA 2.")
    parser.add_argument("--config", type=str, default="config/config.yaml")
    parser.add_argument("--num_samples", type=int, default=None,
                        help="Overrides config.evaluation.num_samples")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    eval_cfg = cfg["evaluation"]
    model_name = cfg["model"]["name"]
    adapter_path = cfg["training"]["output_dir"]
    num_samples = args.num_samples or eval_cfg["num_samples"]
    max_new_tokens = eval_cfg["max_new_tokens"]
    temperature = eval_cfg["temperature"]

    hf_token = os.environ.get("HF_TOKEN")

    # ------------------------------------------------------------------
    # Load SQuAD validation subset
    # ------------------------------------------------------------------
    print(f">>> Loading SQuAD validation subset ({num_samples} samples) …")
    squad = load_dataset("squad", split="validation").shuffle(seed=42)
    samples = [dict(squad[i]) for i in range(min(num_samples, len(squad)))]

    # ------------------------------------------------------------------
    # Evaluate BASE model (4-bit, no adapter)
    # ------------------------------------------------------------------
    print("\n=== Evaluating BASE model (4-bit quantized, no fine-tune) ===")
    base_model, tokenizer = load_base_model(model_name, use_4bit=True, hf_token=hf_token)
    base_results = evaluate_model(
        base_model, tokenizer, samples,
        label="BASE", max_new_tokens=max_new_tokens, temperature=temperature,
    )
    del base_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Evaluate FINE-TUNED model (4-bit + LoRA adapter)
    # ------------------------------------------------------------------
    print("\n=== Evaluating FINE-TUNED model (4-bit + LoRA adapter) ===")
    ft_model, tokenizer = load_finetuned_model(model_name, adapter_path, hf_token=hf_token)
    ft_results = evaluate_model(
        ft_model, tokenizer, samples,
        label="FT", max_new_tokens=max_new_tokens, temperature=temperature,
    )

    # ------------------------------------------------------------------
    # Report
    # ------------------------------------------------------------------
    report = {
        "config": {
            "model": model_name,
            "adapter_path": adapter_path,
            "num_samples": len(samples),
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
        },
        "base": base_results,
        "finetuned": ft_results,
        "delta": {
            "exact_match": ft_results["exact_match"] - base_results["exact_match"],
            "f1": ft_results["f1"] - base_results["f1"],
            "latency_s": ft_results["mean_latency_s"] - base_results["mean_latency_s"],
        },
    }

    out_path = eval_cfg["output_file"]
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"{'Model':<15} {'EM':>8} {'F1':>8} {'Latency (s)':>14} {'Std (s)':>10}")
    print("-" * 70)
    print(f"{'Base':<15} {base_results['exact_match']:>8.3f} "
          f"{base_results['f1']:>8.3f} "
          f"{base_results['mean_latency_s']:>14.3f} "
          f"{base_results['std_latency_s']:>10.3f}")
    print(f"{'Fine-tuned':<15} {ft_results['exact_match']:>8.3f} "
          f"{ft_results['f1']:>8.3f} "
          f"{ft_results['mean_latency_s']:>14.3f} "
          f"{ft_results['std_latency_s']:>10.3f}")
    print("-" * 70)
    print(f"Δ EM:  {report['delta']['exact_match']:+.3f}")
    print(f"Δ F1:  {report['delta']['f1']:+.3f}")
    print(f"Δ lat: {report['delta']['latency_s']:+.3f} s")
    print(f"\nFull report: {out_path}")


if __name__ == "__main__":
    main()
