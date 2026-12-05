# Architecture Specification: Jev-LLM on Kaggle Dual-T4 (30 GB VRAM)

> **Status**: Drafted for EGM Goldfish Review  
> **Master Spec**: [Agent.md](../Agent.md) | **Roadmap**: [plan.md](../plan.md)  
> **References**: `Hermes` (`KAGGLE_DUAL_T4_32B_SETUP.md`, `jev_arm.py`, `SCORECARD-2026-09-19-jev.md`) & `Fine Tunning LLM` (`train.py`, `configs/*.yaml`)

---

## 1. Problem Statement & Design Goals

General-purpose open-weights LLMs excel at prose generation, yet fail as low-latency **System-1 decision engines**:
1. They output verbose conversational padding instead of strict typed JSON decisions.
2. Their stated confidence probabilities are poorly calibrated (often collapsing near `0.20` or clustering at `0.95+` regardless of actual error rate).
3. In `Hermes/evals/compaction/results/SCORECARD-2026-09-19-jev.md`, naive Jev compaction failed because `keep_result <= 0.20` dropped 100% of candidates at the `0.50` threshold and hit a `25K–32K` state truncation ceiling.

**Goal**: Turn the heaviest, highest-intelligence open-weights model runnable in **30 GB Dual NVIDIA Tesla T4 VRAM (`GPU T4 x2`)** into **`Jev-LLM`** through a self-contained, multi-session resumable Kaggle notebook pipeline (`Stage A SFT -> Stage B RLCD Calibration -> Convergence Gate -> GGUF/Ollama Serving`).

---

## 2. Base Model Selection & Dual-T4 VRAM Budget

Two Kaggle Tesla T4 GPUs provide $2 \times 14.6\text{–}15.0\text{ GiB} \approx 29.2\text{–}30.0\text{ GiB}$ total VRAM on Turing (`sm_75`).

| Tier | Default HF Repo ID | 4-bit Weights | VRAM Split (`device_map="balanced"`) | Training Strategy |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 1 (Default Max-Heavy)** | `unsloth/Qwen3-32B-bnb-4bit` (`Qwen/Qwen3-32B`) | `~18.5–20.0 GB` | `max_memory={0: "13.5GiB", 1: "11.0GiB"}` (`~3.6 GB` `cuda:1` `lm_head`/loss headroom) | **Stage A SFT** (`batch=1, seq<=2048, fp16, grad_ckpt`) + **Stage B Calibrated Brier-DPO** (`precompute_ref_log_probs=True`, `max_length=1024`). |
| **Tier 2 (Heavy Balanced)** | `unsloth/Mistral-Small-24B-Instruct-2501-bnb-4bit` | `~14.0–15.0 GB` | `max_memory={0: "13.5GiB", 1: "12.0GiB"}` | SFT (`seq<=3072`) + DPO or `GRPO num_generations=2`. |
| **Tier 3 (Fast Heavy GRPO)** | `unsloth/Qwen3-14B-bnb-4bit` (`Qwen/Qwen3-14B`) | `~8.5–9.0 GB` | `max_memory={0: "13.5GiB", 1: "13.5GiB"}` | Fast SFT (`seq<=4096`) + full online **RLCD `GRPOTrainer` (`num_generations=4`)**. |

### Mandatory Turing (`sm_75`) & Kaggle Runtime Guards
- Pre-import env vars (before `import torch`): `NCCL_P2P_DISABLE=1`, `NCCL_IB_DISABLE=1`, `CUDA_VISIBLE_DEVICES=0,1`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `TOKENIZERS_PARALLELISM=false`.
- Cache isolation: `HF_HOME=/kaggle/tmp/hf_cache` and `HF_DATASETS_CACHE=/kaggle/tmp/hf_datasets` so 20 GB model caches never breach Kaggle's `20 GB` `/kaggle/working` Commit output cap.
- Precision: `torch_dtype=torch.float16`, `bnb_4bit_compute_dtype=torch.float16`, `fp16=True`, `bf16=False`, `attn_implementation="sdpa"`.

---

## 3. Typed Jev Decision Contract (`noul`, `choice`, `score`)

Every decision sample validates against Pydantic v2 contracts (`src/dataset/schema.py`):
- **`noul` (Calibrated Boolean Probability)**:
  ```json
  {"primitive": "noul", "decision": true, "probability": 0.84, "evidence_anchors": ["..."], "rationale": "..."}
  ```
- **`choice` (Discrete Routing & Triage)**:
  ```json
  {"primitive": "choice", "choice": "strong", "confidence": 0.78, "alternatives_probs": {"fast": 0.14, "strong": 0.78, "reasoning": 0.08}, "rationale": "..."}
  ```
- **`score` (Scalar Quality / Blast-Radius Rating)**:
  ```json
  {"primitive": "score", "score": 0.72, "confidence": 0.81, "rationale": "..."}
  ```

System-1 tasks run under `/no_think` (direct calibrated JSON with no reasoning bloat), while complex multi-step judgment tasks optionally allow `/think` (reasoning retention).

---

## 4. RLCD Proper Scoring Rule Optimization (Stage B)

To align stated probabilities $p \in [0, 1]$ with empirical correctness $y \in \{0, 1\}$, Stage B uses strictly proper scoring rules:

1. **Schema Validity Gate**: Invalid JSON, missing fields, out-of-range $p \notin [0, 1]$, or invalid `choice` enum receives reward $R = -1.0$.
2. **Brier Proper Scoring Reward** (for `noul` and `choice` confidence):
   $$R_{\text{brier}}(p, y) = 1.0 - (p - y)^2$$
3. **Clipped Log-Score Reward** (penalizes confident mistakes severely):
   $$R_{\text{log}}(p, y) = \frac{\text{clip}\big(y \ln p_{\epsilon} + (1 - y) \ln(1 - p_{\epsilon}), -4.0, 0.0\big)}{4.0} + 1.0, \quad p_{\epsilon} = \text{clip}(p, 0.02, 0.98)$$
4. **Scalar Calibration Reward** (for `score` targets $y_s \in [0, 1]$):
   $$R_{\text{score}}(s, y_s) = 1.0 - |s - y_s| - 0.5(s - y_s)^2$$
5. **Anti-Collapse & Anchor Bonus**: Small bonus (`+0.10`) when valid verbatim `evidence_anchors` appear in source context, plus batch spread monitoring to prevent probability collapse (`p <= 0.20` on positive cases).

For **Tier 1 (32B)** on 2x T4, Stage B supports **both**:
- **Calibrated Brier-DPO (Default on Tier 1 32B)**: Generates/loads `(chosen_calibrated_json, rejected_overconfident_or_collapsed_json)` preference pairs ranked by proper scoring rules — runs comfortably in `< 28 GB` on `2x T4`.
- **Online `GRPOTrainer`** (Default on Tier 2/3, or Tier 1 with `num_generations=2, max_completion_length=256`).

---

## 5. Multi-Session Resumability & Convergence Gate

Kaggle GPU sessions time out (`9h` interactive / `12h` commit). The master notebook runs an **autonomous state machine** backed by `/kaggle/working/checkpoints/` + Hugging Face Hub (`push_to_hub=True, hub_strategy="checkpoint"`):
1. Check `training_state.json` & latest `checkpoint-*` locally or on HF Hub.
2. Run **Stage A (SFT)** until `sft_epochs` complete and `json_schema_validity >= 0.95`.
3. Run **Stage B (RLCD Calibration)** in bounded step chunks (`steps_per_session`), checking a **Session Watchdog** (`max_session_minutes = 480` = 8 hours) so checkpoints always push safely before Kaggle disconnects.
4. Evaluate **Jev Convergence Gate** on locked `jev_eval_v1`:
   - `json_schema_validity >= 0.99`
   - `ece <= 0.05`
   - `brier_score <= 0.14`
   - `macro_f1 >= 0.82`
   - `auroc >= 0.88`
   - `compaction_collapse_check == PASS` (mean positive `keep_result > 0.55`)
5. Report `CONVERGED_TO_JEV` (proceed to LoRA merge + GGUF `Q4_K_M` export) or `RESUME_NEXT_SESSION`.

---

## 6. Detailed Implementation Plan (Verification Boundary)

- **Configs**: `configs/model.yaml`, `configs/dataset.yaml`, `configs/training.yaml`, `configs/evaluation.yaml`.
- **Python Modules (`src/`)**:
  - `src/utils/config.py`: Pydantic v2 YAML config validation.
  - `src/dataset/schema.py`: Typed Jev contracts + leakage-safe `JevRecord`.
  - `src/dataset/corpus_builder.py`: Deterministic multi-task dataset generator + `lineage_id` group split + SHA-256 deduplication + Qwen3 ChatML formatting.
  - `src/calibration/rewards.py`: Proper scoring rule rewards + DPO pair generator + GRPO reward functions.
  - `src/calibration/metrics.py`: ECE, MCE, Brier, NLL, AUROC, Macro F1, Temperature Scaling, Convergence Gate check.
  - `src/inference/schema_parser.py`: Strict + resilient JSON extractor for Jev primitives.
- **Notebooks (`notebooks/`)**:
  - `notebooks/01_kaggle_t4_jev_master.ipynb` (self-contained Cells 0–10 for Kaggle `GPU T4 x2`).
  - `notebooks/02_kaggle_dual_t4_jev_server.ipynb` (Ollama `OLLAMA_SCHED_SPREAD=1` + `cloudflared` tunnel + `/v1/decisions` test).
- **Tests (`tests/`)**: Pytest suite covering configs, schemas, zero-leakage splits, calibration metrics, proper scoring rewards, and notebook structure/AST validation.
