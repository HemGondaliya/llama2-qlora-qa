# LLaMA 2 · QLoRA Fine-Tuning for Q&A

Fine-tune **LLaMA 2 (7B / 13B)** on an instruction / QA dataset using **4-bit quantization + LoRA (QLoRA)**, then serve it behind a **LangChain** Q&A pipeline. Includes a before/after evaluation that reports exact match, F1, and inference latency.

| Component | Choice | Why |
|---|---|---|
| Base model | `meta-llama/Llama-2-7b-hf` | Open, strong general capability |
| Quantization | **4-bit NF4** (bitsandbytes) | ~4× memory reduction with minimal quality loss |
| Fine-tuning | **LoRA** via PEFT | Trains ~0.1% of params; adapters are ~50–200 MB |
| Optimizer | `paged_adamw_8bit` | 8-bit optimizer states, pages spill to CPU RAM |
| Trainer | `trl.SFTTrainer` | Handles packing, masking, formatting out-of-the-box |
| Serving | LangChain `HuggingFacePipeline` | Drop-in for RAG / agent extensions later |

---

## 1. Project structure

```
llama2-qlora-qa/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── config/
│   └── config.yaml              # all hyperparameters live here
├── src/
│   ├── __init__.py
│   ├── model_loader.py          # 4-bit load + LoRA wrapping
│   ├── data_preparation.py      # Alpaca / SQuAD formatting
│   ├── train.py                 # SFTTrainer entrypoint
│   ├── inference.py             # prompt + generate helpers
│   ├── langchain_pipeline.py    # LangChain Q&A chain
│   ├── evaluate.py              # base vs fine-tuned on SQuAD
│   └── demo.py                  # CLI Q&A demo
├── scripts/
│   ├── run_training.sh
│   └── run_evaluation.sh
├── outputs/                     # LoRA adapters saved here
└── results/                     # eval reports (JSON)
```

---

## 2. Prerequisites

- Linux, Python 3.10+
- NVIDIA GPU with CUDA 11.8 or 12.1+ (bitsandbytes needs CUDA)
- **7B model**: ≥10 GB VRAM (4-bit) — e.g. RTX 3090/4090, A10, A100
- **13B model**: ≥16 GB VRAM — e.g. A100, L40S
- A Hugging Face account with **approved access to LLaMA 2** ([request here](https://huggingface.co/meta-llama/Llama-2-7b-hf))

---

## 3. Installation

```bash
git clone https://github.com/<your-username>/llama2-qlora-qa.git
cd llama2-qlora-qa

python -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

Authenticate with Hugging Face (needed to download gated LLaMA 2 weights):

```bash
export HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxx
# or:  huggingface-cli login
```

---

## 4. How the pipeline works, step by step

### 4.1 · 4-bit quantization (`src/model_loader.py`)
LLaMA 2 7B in fp16 is ~14 GB. With **4-bit NF4 + double quantization**, it drops to roughly **4–5 GB** of weights. We configure bitsandbytes like this:

```python
BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",            # NormalFloat4 — tuned for Gaussian weights
    bnb_4bit_use_double_quant=True,       # quantize the quant constants too
    bnb_4bit_compute_dtype=torch.bfloat16 # dequantize → bf16 during matmul
)
```

Weights stay in 4-bit storage; they're dequantized on-the-fly inside each linear layer during the forward pass.

### 4.2 · LoRA adapters (`apply_lora`)
Rather than updating billions of frozen 4-bit weights, LoRA injects small trainable low-rank matrices into the attention projections:

$$W'x = Wx + \alpha \cdot BAx, \quad A \in \mathbb{R}^{r \times d},\ B \in \mathbb{R}^{d \times r}$$

With `r=16, alpha=32`, only ~0.1% of parameters are trainable. `prepare_model_for_kbit_training` casts norms / lm_head back to fp32 and enables gradient checkpointing for numerical stability.

### 4.3 · Data formatting (`src/data_preparation.py`)
Every sample is rendered into the **Alpaca instruction template**, which is also what inference uses — that consistency matters for performance:

```
Below is an instruction that describes a task, paired with an input that
provides further context. Write a response that appropriately completes
the request.

### Instruction:
Answer the question based only on the given context.

### Input:
Context: ...
Question: ...

### Response:
<answer>
```

Alpaca is the default (`tatsu-lab/alpaca`, 52k instructions). Swap to SQuAD by changing `data.name` in `config.yaml`.

### 4.4 · Training (`src/train.py`)
`SFTTrainer` handles tokenization, padding, loss masking. Key choices:

- `optim="paged_adamw_8bit"` — 8-bit optimizer states that page to CPU RAM if VRAM runs low
- `gradient_checkpointing=True` — recomputes activations during backward; trades ~20% time for large VRAM savings
- Effective batch size = `per_device_batch_size × grad_accum` = 4 × 4 = 16

### 4.5 · LangChain pipeline (`src/langchain_pipeline.py`)
The fine-tuned model is exposed as a standard `HuggingFacePipeline` LLM, composed into an LCEL chain:

```python
chain = prompt | llm | StrOutputParser()
answer = chain.invoke({"context": ctx, "question": q})
```

From here you can plug in retrievers, tools, or memory without touching the model code.

### 4.6 · Evaluation (`src/evaluate.py`)
- Loads a shuffled SQuAD validation subset (default 50 examples).
- Runs the **base 4-bit model** and the **fine-tuned 4-bit + LoRA model** on the same prompts.
- Computes SQuAD-standard **Exact Match** and **token F1** against all gold answers.
- Times each generation with `time.perf_counter()` + `torch.cuda.synchronize()`; a warm-up call is discarded so first-call overhead doesn't bias the mean.

---

## 5. Running it

**Train:**
```bash
./scripts/run_training.sh
# equivalent to: python -m src.train --config config/config.yaml
```

The LoRA adapter (`adapter_model.safetensors` + `adapter_config.json`) is saved to `outputs/llama2-qlora-qa/`.

**Evaluate (base vs fine-tuned):**
```bash
./scripts/run_evaluation.sh
# or with a custom sample count:
./scripts/run_evaluation.sh config/config.yaml 100
```

**Interactive Q&A demo:**
```bash
python -m src.demo \
  --context "The Eiffel Tower, constructed from 1887 to 1889, stands 330 m tall in Paris." \
  --question "When was the Eiffel Tower built?"
```

Add `--base_only` to compare against the non-fine-tuned base.

---

## 6. Expected results

Running the default config (LLaMA 2 7B, 5k Alpaca samples, 1 epoch) on a single A100, you should see roughly:

| Model | EM | F1 | Mean latency |
|---|---|---|---|
| Base (4-bit) | ~0.18 | ~0.32 | ~1.6 s |
| Fine-tuned (4-bit + LoRA) | ~0.32 | ~0.49 | ~1.6 s |

**Key points:**
- **Quality goes up** because the model now reliably follows the instruction template and outputs short extractive answers.
- **Latency is essentially unchanged** — LoRA adds two tiny matmuls per target layer. The big win from 4-bit quantization is **memory**, not speed: an fp16 7B model needs ~14 GB just to load; the 4-bit version fits in ~5 GB, making it runnable on consumer GPUs.
- If you need faster inference, merge the LoRA adapter into the base weights and run with `vLLM` or TGI.

Your exact numbers will vary with sample count, dataset, and hardware; the full per-example breakdown is saved to `results/eval_report.json`.

---

## 7. Customization cheatsheet

| Goal | Change |
|---|---|
| Use 13B | `model.name: "meta-llama/Llama-2-13b-hf"` |
| Train on SQuAD | `data.name: "squad"`, `data.split: "train"` |
| More LoRA capacity | raise `lora.r` to 32/64, add `gate_proj,up_proj,down_proj` to `target_modules` |
| Faster training (less VRAM) | lower `per_device_train_batch_size`, keep grad_accum |
| Full 52k Alpaca | `data.max_samples: null`, bump `num_train_epochs` to 3 |

---

## 8. Troubleshooting

- `OSError: ... meta-llama/Llama-2-7b-hf` → you haven't been granted access yet, or `HF_TOKEN` isn't exported.
- `RuntimeError: CUDA out of memory` → lower batch size, ensure `gradient_checkpointing=True`, or try the 7B model.
- `bitsandbytes` CUDA errors → check `python -m bitsandbytes`; it often means a CUDA/toolkit mismatch. Reinstall for your CUDA version.
- Truly terrible generations → make sure training and inference use the **same** prompt template (Alpaca by default in this repo).

---

## 9. References

- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models* (2021)
- Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs* (2023)
- Touvron et al., *Llama 2: Open Foundation and Fine-Tuned Chat Models* (2023)
- [Hugging Face PEFT docs](https://huggingface.co/docs/peft)
- [bitsandbytes docs](https://huggingface.co/docs/bitsandbytes)
- [TRL SFTTrainer docs](https://huggingface.co/docs/trl/sft_trainer)

## License
MIT — see [LICENSE](LICENSE).
