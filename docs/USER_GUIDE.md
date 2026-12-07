# User Understanding Guide: Tuning an Open-Weights `14B` LLM into **`Aachal-System-1-decision-model-14B`**

Welcome! This guide explains **what you built, why each design choice exists, how to read your evaluation charts, and how to run or extend `Aachal-System-1-decision-model-14B` (`14B` parameters)** in plain, practical modules.

---

## Module 1 — What Is a System-1 Jev Decision Model?

Most LLMs behave like **chatbots**: given a prompt, they write paragraphs of prose or invent ad-hoc JSON keys. When an autonomous agent needs fast, machine-readable gating decisions hundreds of times per workflow, prose breaks downstream parsers and uncalibrated probabilities cause silent failures.

Drawing from the Jev / **RLCD (Reinforcement Learning for Calibrated Decisions)** paradigm:
- **System-1 Mode (`enable_thinking=False`)**: Fast, deterministic, strict-JSON output for high-frequency agent control loops.
- **System-2 Mode (`enable_thinking=True`)**: Deeper analytical mode for multi-constraint retention and trial evaluation.
- **Three Typed Primitives**:
  1. **`noul`** — Binary judgment + calibrated probability `p ∈ [0.0, 1.0]` + grounded `evidence_anchors` (used for tool safety gates & context compaction retention).
  2. **`choice`** — Discrete category routing (`fast`, `strong`, `reasoning`) + calibrated confidence + probability distribution across alternatives.
  3. **`score`** — Bounded scalar score `s ∈ [0.0, 1.0]` + confidence + anchors (used for skill governance & quality audits).

### Why Unmodified `Qwen3-14B` Scored `0%` Before Training
Zero-shot base models frequently guess field names (`"action": "block"`, missing `"decision"`, omitting `"rationale"`). Even one missing required field fails Pydantic strict validation, causing `json_schema_validity = 0.0` before SFT + RLCD training. After Cycle 1, **`Aachal`** reached **`98.67%` (`148/150`)** valid typed JSON on unseen phrasing templates.

---

## Module 2 — Understanding Every Metric & Chart

| Metric | Plain-English Meaning | Good Direction | Cycle 1 Result (`Aachal`) |
| :--- | :--- | :---: | :---: |
| **JSON Schema Validity** | % of outputs that parse and pass strict Pydantic v2 rules | Higher (`>= 99%`) | **`98.67%`** (was `0%`) |
| **AUROC (`noul`)** | How cleanly positive probabilities outrank negative probabilities (`0.5` = random coin flip, `1.0` = perfect separation) | Higher (`>= 0.88`) | **`0.9213`** (PASS) |
| **Brier Score** | Mean squared probability error `(p - y)^2` (`0` = perfect, `0.25` = 50/50 guessing) | Lower (`<= 0.14`) | **`0.1166`** (PASS) |
| **ECE (Expected Calibration Error)** | Average gap between stated confidence (e.g. `p=0.80`) and actual accuracy (`80%`) across 10 probability bins | Lower (`<= 0.05`) | **`0.0753`** |
| **Positive Keep Prob Mean** | Average predicted keep probability when a tool result *should* be retained (checks against Hermes' `0.20` collapse bug) | Higher (`>= 0.55`) | **`0.6781`** (PASS) |
| **Score MAE** | Mean absolute error on `[0, 1]` scalar governance scores | Lower (`<= 0.15`) | **`0.0000`** (PASS) |
| **Macro F1** | Balanced accuracy across every class without letting majority classes mask weak ones | Higher (`>= 0.82`) | **`0.5428`** |
| **Mean Latency (ms)** | Average milliseconds per decision query in batched Dual-T4 evaluation | Lower | **`3,420.5 ms`** (3.6x faster) |

### Reading the 5 Seaborn Charts (`docs/assets/plots/`)
*(Full statistical walkthroughs and raw numbers for every chart are also documented in [EVALUATION_SHOWCASE.md](EVALUATION_SHOWCASE.md) and on the Hugging Face Model Card.)*

1. **Before vs. After Benchmark (`01_before_after_benchmark.png`)**: Side-by-side percentage comparison across 5 headline metrics (`Base n=30` vs. `Aachal n=150`). Proves JSON validity jumped `0% -> 98.7%`, `noul` AUROC jumped `50.0% -> 92.1%`, and Hermes's compaction collapse (`Positive Keep Prob Mean = 67.8%`) is fixed, while surfacing `Macro F1 = 54.3%` as the Cycle 2 focus.
2. **Calibration & Separation (`02_calibration_reliability_before_after.png`)**: Left reliability curve compares predicted confidence against true empirical accuracy vs. the ideal `y = x` line (`ECE = 0.075`); points sitting slightly above the diagonal indicate safe mid-band conservatism (e.g., `~0.63` predicted vs `~86%` actual). Right split violin proves clean separation between negatives (`y=0`, red, `~0.05–0.12`) and positives (`y=1`, green, `~0.90–0.96`); KDE tails visually stretch past `[0, 1]` while actual values remain strictly in `[0.037, 0.957]`.
3. **Training Curves (`03_training_convergence_curves.png`)**: Stage A SFT loss drops `2.755 -> 0.090` (`eval_loss = 0.0877`), confirming clean schema acquisition. Stage B DPO reward margin climbs `12.17 -> 21.61` as loss drops toward `0.0`, diagnosing early saturation (~step 30) once offline pairs separated easily.
4. **Domain Heatmap (`04_domain_and_primitive_heatmap.png`)**: Pinpoints exactly where **`Aachal`** is production-ready today (`score_governance` `100%`, `reasoning_retention` `90%`, `noul_safety_gate` `83.3%`, `noul_compaction_keep` `76.7%`) vs. the remaining Cycle 2 gap (`choice_routing` `43.3%`).
5. **Corpus & Latency (`05_corpus_and_latency.png`)**: Confirms uniform `480` samples across all 5 training domains (`2,400` total) and a **3.6x inference speedup** (`12.4s -> 3.42s` mean latency) across `system_one` and `system_two` JSON outputs.

---

## Module 3 — How to Use **`Aachal-System-1-decision-model-14B`** in Code

### A. Python Inference (`transformers` + `peft`)
```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_id = "unsloth/Qwen3-14B-bnb-4bit"
adapter_id = "Bhupati1998/Aachal-System-1-decision-model-14B"

tok = AutoTokenizer.from_pretrained(base_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    base_id, device_map="balanced", torch_dtype=torch.float16, trust_remote_code=True
)
model = PeftModel.from_pretrained(model, adapter_id)
model.eval()
```

### B. Strict Pydantic Parsing (`src/inference/schema_parser.py`)
Even if an LLM wraps JSON in markdown fences or `<think>` tags, `parse_jev_output(raw_text, "noul")` strips noise, repairs trailing commas, and validates bounds (`decision == (probability >= 0.50)`).

### C. Self-Hosted Hermes Compaction (`src/hermes_adapter/compaction_replay.py`)
Replaces commercial OpenRouter / TypeSafe Jev APIs with direct calls to your local or Cloudflare-tunneled `Aachal` endpoint — **zero external inference keys required**.

---

## Module 4 — Reproducing Training on Free Kaggle `GPU T4 x2` & Running Cycle 2

Across Versions 1 -> 4 on Kaggle `GPU T4 x2`, three critical real-world bugs were solved inside [scripts/generate_notebooks.py](file:///c:/Users/roari/Downloads/AI%20Projects/Tuning%20LLM%20to%20Jev/scripts/generate_notebooks.py):
1. **Caller-scope GPU VRAM leak (`Version 1`)**: Explicitly `del` global model variables + `torch.cuda.ipc_collect()` before loading Stage A (`cuda:0` dropped from `8.02 GB` -> `0.01 GB`).
2. **`trl` Multi-GPU device split (`Version 2`)**: Added `build_cuda0_head_device_map` + `_BalancedSFTTrainer` so `lm_head`, `logits`, and `labels` align on `cuda:0`.
3. **Residual `BFloat16` `GradScaler` crash (`Version 3`)**: Sanitized `bitsandbytes` `quant_state.dtype` + switched Stage A/B trainers to `fp16=False, bf16=False` with `torch.amp.autocast("cuda", dtype=torch.float16)`.

To run **Cycle 2** later without starting from scratch:
1. Ensure `HF_TOKEN` is attached in Kaggle **Add-ons -> Secrets**.
2. Cell 4 downloads your Stage A + Cycle 1 checkpoint from your private checkpoint repo and resumes directly in Stage B Cycle 2 (~2.5h).

### How to Load or Reuse the Bundled Tuning Dataset
All `600`-lineage (`2,400` train / `300` val / `300` unseen eval) splits are bundled directly inside the model repo on Hugging Face ([`Bhupati1998/Aachal-System-1-decision-model-14B/tree/main/dataset`](https://huggingface.co/Bhupati1998/Aachal-System-1-decision-model-14B/tree/main/dataset)) and in [`data/`](../data/README.md) — no separate standalone dataset repo required:
```python
from datasets import load_dataset
MODEL_REPO = "Bhupati1998/Aachal-System-1-decision-model-14B"
sft_ds = load_dataset("json", data_files={"train": f"hf://models/{MODEL_REPO}/dataset/sft/jev_sft_v1.jsonl", "validation": f"hf://models/{MODEL_REPO}/dataset/sft/jev_val_v1.jsonl"})
dpo_ds = load_dataset("json", data_files=f"hf://models/{MODEL_REPO}/dataset/rl/jev_dpo_v1.jsonl", split="train")
```

For deep-dive implementation details on every single tool and library used, see the **12 Technology Reference Documents** in [docs/technologies/](technologies/).
