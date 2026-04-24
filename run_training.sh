#!/usr/bin/env bash
# scripts/run_training.sh — start fine-tuning with the default config.
# Usage:  ./scripts/run_training.sh  [path/to/config.yaml]
set -euo pipefail

CONFIG="${1:-config/config.yaml}"

if [ -z "${HF_TOKEN:-}" ]; then
  echo "WARNING: HF_TOKEN is not set. LLaMA 2 is a gated model — you will"
  echo "         need to 'export HF_TOKEN=hf_...' for the download to succeed."
fi

# Running as a module so absolute 'src.xxx' imports resolve.
python -m src.train --config "$CONFIG"
