#!/usr/bin/env bash
# scripts/run_evaluation.sh — evaluate base vs fine-tuned on SQuAD.
# Usage:  ./scripts/run_evaluation.sh  [path/to/config.yaml]  [num_samples]
set -euo pipefail

CONFIG="${1:-config/config.yaml}"
NUM_SAMPLES="${2:-}"

if [ -n "$NUM_SAMPLES" ]; then
  python -m src.evaluate --config "$CONFIG" --num_samples "$NUM_SAMPLES"
else
  python -m src.evaluate --config "$CONFIG"
fi
