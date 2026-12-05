# Execution Plan: Turning the Heaviest Open-Weights LLM into Jev on Kaggle Dual-T4 (30 GB VRAM)

> **Master Spec**: [Agent.md](./Agent.md)  
> **Review Protocol**: Elephant-Goldfish Model (EGM) in `.agents/plugins/egm/`  
> **Target Compute**: Kaggle `GPU T4 x2` (2x NVIDIA Tesla T4 Turing `sm_75` = ~29.2–30.0 GB combined VRAM, `20 GB` Commit output limit on `/kaggle/working` + `/kaggle/tmp` ephemeral scratch, Internet `ON`)

---

## 0. Architecture Overview & Heavy Model Strategy

```text
  [1. Data & Task Synthesis]          [2. Kaggle Dual-T4 Training Notebook]        [3. Eval & Dual-T4 Serving]
  ┌────────────────────────┐         ┌──────────────────────────────────────┐     ┌──────────────────────────┐
  │ Jev Primitives + Traces│         │ Heaviest 2x-T4 Model (4-bit NF4)     │     │ Locked Held-Out Eval     │
  │ - noul (prob p in 0..1)│         │ - Tier 1: Qwen3-32B (18-20 GB)       │     │ - ECE <= 0.05            │
  │ - choice (route/triage)│────────▶│ - Tier 2: Gemma-3-27B / Small-24B    │────▶│ - Brier Score & NLL      │
  │ - score (quality/risk) │         │ - Tier 3: Qwen3-14B (8-9 GB, GRPO)   │     │ - AUROC / Macro F1       │
  │ - Long-context anchors │         │                                      │     │ - JSON Validity >= 99%   │
  │ - Reasoning retention  │         │ Stage A: Resumable SFT (fp16, bal.)  │     │ - Hermes Jev Arm Replay  │
  └────────────────────────┘         │ Stage B: RLCD Calibration (Brier/DPO │     └────────────┬─────────────┘
                                     │          or tight GRPO num_gen=2)    │                  │
                                     │                                      │                  ▼
                                     │ Auto-Push HF Hub Checkpoints +       │     ┌──────────────────────────┐
                                     │ Convergence Gate ("Run Until Jev")   │     │ GGUF (Q4_K_M / Q8_0) +   │
                                     └──────────────────────────────────────┘     │ Ollama Dual-T4 Spread +  │
                                                                                  │ Cloudflare Quick Tunnel  │
                                                                                  └──────────────────────────┘
```

### Heavy Open-Weights Model Tiers for 30 GB Dual-T4 (`GPU T4 x2`)

| Tier | Model Candidates | 4-bit Footprint | SFT Feasibility (`2x T4`) | RL Calibration Strategy (`2x T4`) |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 1 (Default Max-Heavy)** | `Qwen/Qwen3-32B` (`unsloth/Qwen3-32B-bnb-4bit`), `Qwen/Qwen2.5-Coder-32B-Instruct`, `deepseek-ai/DeepSeek-R1-Distill-Qwen-32B` | `~18–20 GB` (`~9–10 GB/T4`) | Fits with `device_map="balanced"`, `max_seq_length <= 2048`, `batch_size=1`, `gradient_checkpointing=True`, `paged_adamw_8bit`, `fp16=True`. | **Calibrated DPO / Offline RLCD** (safest in ~10 GB remaining VRAM) or ultra-tight **`GRPOTrainer`** (`num_generations=2`, `max_prompt_length <= 768`, `max_completion_length <= 384`). |
| **Tier 2 (Heavy Balanced)** | `google/gemma-3-27b-it`, `Gemma 4 31B`, `Mistral-Small-24B`, `openai/gpt-oss-20b` | `~13–17 GB` (`~6.5–8.5 GB/T4`) | Comfortable up to `2048–4096` seq length with `device_map="balanced"`. *(Avoid MoE `Qwen3-30B-A3B` unless tuned carefully: all 30B expert weights reside in VRAM.)* | Supports **DPO + GRPO (`num_generations=2–4`)**. |
| **Tier 3 (Fast Heavy / Teacher-Distill)** | `Qwen/Qwen3-14B`, `deepseek-ai/DeepSeek-R1-Distill-Qwen-14B` | `~8–9 GB` (`~4.5 GB/T4`) | Fast throughput; supports `4096–8192` seq length. | Full **`GRPOTrainer` (`num_generations=4`)** + proper scoring rewards with zero OOM pressure; can distill from 32B teacher. |

---

## 1. Detailed Master Kaggle Notebook Blueprint (`notebooks/01_kaggle_t4_jev_master.ipynb`)

When we build the master Kaggle training notebook, it MUST be **100% self-contained, idempotent, and structured into the following exact 11 cells** so you can run it across multiple Kaggle `GPU T4 x2` sessions until the model converges into Jev:

### Cell 0 — Pre-Import Kaggle Dual-T4 Environment & Memory Guards
- **Must run BEFORE importing `torch`, `transformers`, or `unsloth`:**
  - Set `NCCL_P2P_DISABLE=1` and `NCCL_IB_DISABLE=1` (prevents Dual-T4 hypervisor hangs/segfaults).
  - Set `CUDA_VISIBLE_DEVICES=0,1`, `TOKENIZERS_PARALLELISM=false`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
  - Redirect all large caches off `/kaggle/working` (which has a **20 GB Commit output cap**):
    - `HF_HOME=/kaggle/tmp/hf_cache`
    - `HF_DATASETS_CACHE=/kaggle/tmp/hf_datasets`
    - `TORCH_HOME=/kaggle/tmp/torch_cache`
  - Keep `/kaggle/working/checkpoints/` strictly for lightweight LoRA checkpoints + `eval_reports/`.
  - Print GPU probe (`nvidia-smi`), compute capability (`sm_75`), free VRAM per card, and free disk on `/kaggle/working` and `/kaggle/tmp`. Fail fast if 2 GPUs are not detected or free disk is insufficient.

### Cell 1 — Dependencies & Secret Authentication
- Install/pin exact Kaggle-compatible stack (`transformers`, `datasets`, `accelerate`, `peft`, `trl`, `bitsandbytes`, `pydantic>=2`, `scikit-learn`, `huggingface_hub`, plus `unsloth` if compatible with current Kaggle CUDA/PyTorch without breaking `device_map="balanced"`).
- Authenticate via **Kaggle Secrets** (`from kaggle_secrets import UserSecretsClient`):
  - Read `HF_TOKEN` (optional `WANDB_API_KEY` / `OPENROUTER_API_KEY` if synthesizing online).
  - Never print or persist tokens into notebook cell outputs.

### Cell 2 — Master Configuration & Jev Convergence Gates
- Single clear configuration dataclass / YAML-synced dictionary:
  - `MODEL_TIER`: `"tier1_32b"` (`Qwen/Qwen3-32B` / `unsloth/Qwen3-32B-bnb-4bit`) with easy 1-line switch to `tier2_27b` or `tier3_14b`.
  - `STAGE_MODE`: `"auto"` (runs Stage A SFT until SFT gate passes -> transitions automatically to Stage B RLCD/GRPO/DPO until Jev calibration gate passes).
  - **Turing `sm_75` Flags**: `fp16=True`, `bf16=False`, `bnb_4bit_compute_dtype=torch.float16`, `attn_implementation="sdpa"`, `optim="paged_adamw_8bit"`.
  - **LoRA Config**: `r=32`, `lora_alpha=64`, `lora_dropout=0.05`, target all linear layers (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`).
  - **Convergence Thresholds ("Is It Jev Yet?")**:
    - `json_schema_validity >= 0.99`
    - `ece <= 0.05` (Expected Calibration Error across 10 confidence bins)
    - `brier_score <= 0.14` (on `noul` binary tasks)
    - `macro_f1 >= 0.82` and `auroc >= 0.88`
    - `hermes_compaction_calibration_check == PASS` (no `<= 0.20` collapse at `0.50` threshold).

### Cell 3 — Jev Pydantic Contracts & Multi-Task Dataset Builder (Zero Leakage)
- Define strict Pydantic v2 contracts for the 3 Jev primitives + reasoning retention:
  - **`noul`**: `{ "primitive": "noul", "decision": bool, "probability": float (0..1), "evidence_anchors": [str], "rationale": str }`
  - **`choice`**: `{ "primitive": "choice", "choice": str, "confidence": float (0..1), "alternatives_probs": dict, "rationale": str }`
  - **`score`**: `{ "primitive": "score", "score": float (0..1), "confidence": float (0..1), "rationale": str }`
- Load datasets from Hugging Face Hub / Kaggle Input Dataset (or synthesize/transform balanced mixtures across: tool safety gating `jev-judge`, context compaction `jev_arm`, model/effort routing `jev-model-router`/`jev-effort-router`, skill governance `jev-curator`, plus calibration & reasoning tasks).
- Enforce `lineage_id` / `session_id` group splitting + SHA-256 deduplication so zero eval examples leak into train/val.

### Cell 4 — Heavy Model Loading (`device_map="balanced"`) & Checkpoint Auto-Resume
- Load 4-bit NF4 quantized base model (`load_in_4bit=True`, `bnb_4bit_quant_type="nf4"`, `bnb_4bit_use_double_quant=True`, `bnb_4bit_compute_dtype=torch.float16`, `device_map="balanced"`).
- Enable gradient checkpointing (`use_reentrant=False`) and `prepare_model_for_kbit_training`.
- **Auto-Resume Detection**:
  1. Check `/kaggle/working/checkpoints/` for latest `checkpoint-*`.
  2. If empty, check attached `/kaggle/input/<checkpoint-dataset>` or download latest snapshot from `HF_HUB_REPO_ID` (`snapshot_download` / `PeftModel.from_pretrained`).
  3. Print exact resumed step, stage, and VRAM allocation per GPU (`cuda:0`, `cuda:1`).

### Cell 5 — Stage A: Resumable Supervised Fine-Tuning (`SFTTrainer`)
- Train structured JSON contract adherence, anchor preservation, and initial calibrated probability targets (`Qwen3` `/no_think` System-1 mode + `/think` System-2 mode).
- `per_device_train_batch_size=1`, `gradient_accumulation_steps=16`, `lr=1e-4` (cosine, 5% warmup), `max_seq_length=2048`, `save_steps=50`, `save_total_limit=2`, `push_to_hub=True`, `hub_strategy="checkpoint"`.
- Resumes cleanly with `trainer.train(resume_from_checkpoint=last_ckpt)`.
- Includes a Kaggle session-time watchdog callback (gracefully saves + pushes checkpoint to HF Hub at e.g. `8h 30m` before Kaggle's 9h/12h cutoff!).

### Cell 6 — Stage B: RLCD Calibration (`GRPOTrainer` / Calibrated DPO)
- **Proper Scoring Rule Reward Suite** (for online `GRPOTrainer` on Tier 2/3 or tight Tier 1 `num_generations=2`, AND offline **Brier-Weighted DPO** fallback for 32B):
  1. **Schema Reward**: `+0.25` for valid Pydantic JSON with exact enum/range bounds; `-1.0` for malformed JSON or out-of-range probability.
  2. **Brier Proper Scoring Reward** (`noul` / `choice`): $1.0 - (p - y)^2$ (uniquely maximized when stated probability matches true frequency!).
  3. **Log-Score Reward**: clipped cross-entropy bonus penalizing extreme overconfidence ($p=0.99$ when wrong) heavily.
  4. **Anti-Collapse Regularizer**: batch-level calibration spread check so probabilities don't collapse to a constant like `0.20` (the exact bug observed in `Hermes/SCORECARD-2026-09-19-jev.md`).

### Cell 7 — Jev Convergence Gate Evaluator & Reliability Diagram
- Runs deterministic greedy/sampling evaluation on the locked `jev_eval_v1` split:
  - Computes **ECE**, **Brier Score**, **NLL**, **AUROC**, **Macro F1**, **JSON Schema Validity %**, and **mean latency (ms)**.
  - Plots a **10-bin Reliability Diagram** (`confidence vs empirical accuracy`) + confidence histogram.
  - Prints clear status banner:
    - `✅ CONVERGED TO JEV` (all gates pass -> proceed to Cell 9 export), OR
    - `🔄 CONTINUE NEXT KAGGLE SESSION` (updates state JSON + pushes checkpoint to HF Hub; re-running the notebook picks up seamlessly!).

### Cell 8 — Post-Hoc Temperature Scaling & Threshold Audit
- Fits optional scalar temperature $T$ on validation logits/probabilities (only if needed) and verifies `0.50` default threshold behavior across `noul` compaction & safety-gating replay cases.

### Cell 9 — LoRA Merge, GGUF Quantization (`Q4_K_M` / `Q8_0`) & HF Hub Release
- Merges LoRA adapter into FP16 weights (using CPU RAM offloading if 32B exceeds single-GPU merge RAM!), converts to **GGUF (`Q4_K_M`, ~19.8 GB for 32B)** via `llama.cpp`, generates an Ollama `Modelfile` with Jev system templates, and uploads adapter + GGUF to Hugging Face Hub.

### Cell 10 — Instant Dual-T4 Ollama + Cloudflare Verification (Hermes Pattern)
- Optional smoke-test cell adapted from `Hermes_Omni_Kaggle_Launcher.ipynb`: installs `zstd` + Ollama + `cloudflared`, loads the exported `Jev-LLM` GGUF across `CUDA_VISIBLE_DEVICES=0,1` (`OLLAMA_SCHED_SPREAD=1`), and sends live `/v1/chat/completions` decision probes (`noul`, `choice`, `score`) to verify end-to-end latency and JSON calibration.

---

## 2. Phased Implementation Roadmap

### [x] Phase 0: Workspace Bootstrap, EGM & Skills Setup
- [x] Create `Agent.md`, `AGENTS.md`, and `plan.md` with Dual-T4 heavy-model & Kaggle notebook specs.
- [x] Install Google's Elephant-Goldfish Model (EGM) plugin into `.agents/plugins/egm/`.
- [x] Build consolidated `skills/` folder (1,095 skills: Google Workspace `gws-*`, Google official skills, Antigravity community skills, and custom T4/Jev/EGM skills) registered in `.agents/skills.json`.

---

### [x] Phase 1: EGM Brainstorm & Goldfish Spec Audit (Pre-Code Gate)
- [x] Write `docs/architecture-spec.md` locking primary heavy base model (`unsloth/Qwen3-32B-bnb-4bit`, plus `tier2_24b` and `tier3_14b`), Kaggle VRAM/RAM budgets, Jev output schema (`noul`, `choice`, `score`), and RLCD reward math.
- [x] Run isolated Goldfish fresh-context audits (`docs/goldfish_design_review.md` & `docs/goldfish_impl_review.md`) and resolve all 6 Blockers + Major findings.

---

### [x] Phase 2: Repository Scaffolding & Config Architecture
- [x] Initialize Python package skeleton (`pyproject.toml`, `requirements.txt`, `.gitignore`, `.env.example`, `configs/`, `src/`, `scripts/`, `tests/`, `notebooks/`, `docs/`).
- [x] Create YAML configs (`configs/model.yaml`, `configs/dataset.yaml`, `configs/training.yaml`, `configs/evaluation.yaml`) and Pydantic config loader (`src/utils/config.py`, `tests/test_config.py`).

---

### [x] Phase 3: Jev Data Schema, Corpus Synthesis & Zero-Leakage Splits
- [x] Implement `src/dataset/schema.py` (`NoulOutput`, `ChoiceOutput`, `ScoreOutput`, `JevRecord`) + `tests/test_schema.py`.
- [x] Implement parameterized corpus builder, SHA-256 deduplication, and `lineage_id` leakage prevention (`src/dataset/corpus_builder.py`, `scripts/build_corpus.py`).
- [x] Lock `data/evaluation/jev_eval_v1.jsonl` with SHA-256 hash verification (`data/evaluation/manifest.json`).

---

### [x] Phase 4: Calibration & Evaluation Engine + Zero-Shot Baseline Scaffold
- [x] Implement `src/calibration/rewards.py` & `src/calibration/metrics.py` (ECE, Brier Score, NLL, AUROC, Macro F1, JSON Validity, Temperature Scaling, Convergence Gate).
- [ ] Benchmark unmodified base model on Kaggle (`notebooks/01_kaggle_t4_jev_master.ipynb` with `STAGE_MODE="eval_only"`).

---

### [x] Phase 5: Build & Goldfish-Review the Complete Kaggle Dual-T4 Notebooks
- [x] Build `notebooks/01_kaggle_t4_jev_master.ipynb` (Cells 0–9) and `notebooks/02_kaggle_dual_t4_jev_server.ipynb` (Cells 0–4) via `scripts/generate_notebooks.py`.
- [x] Resolve all Goldfish audit Blockers (`NCCL_P2P_DISABLE=1`, `fp16=True`, `bf16=False`, `device_map="balanced"`, `max_memory` for `cuda:1`, `/kaggle/tmp/` cache & optimizer isolation, `ensure_fp32_trainable_lora`, cycle-scoped Stage B, disjoint eval templates, and `OLLAMA_MODELS=/kaggle/tmp/ollama_models` + `peft_4bit` serving).
- [x] Run local unit tests, schema/reward checks, and notebook AST + Cell 3 dry-run validation (`pytest`).

---

### [ ] Phase 6: Iterative Kaggle Execution ("Run Until Jev") & Post-Training Audit
- [ ] Execute Kaggle `GPU T4 x2` sessions (Stage A SFT -> Stage B RLCD Calibration) resuming automatically across sessions until Convergence Gate passes.
- [ ] Generate comparative scorecard (`Base` vs `Stage A SFT` vs `Stage B RLCD-Jev`) and error taxonomy report in `outputs/evaluation/comparison_report.md`.

---

### [ ] Phase 7: GGUF Export, Dual-T4 Ollama Tunnel & Hermes Integration
- [ ] Export final merged `Jev-LLM` GGUF (`Q4_K_M` / `Q8_0`) and Ollama `Modelfile`.
- [ ] Verify live Dual-T4 serving via `notebooks/03_kaggle_t4_gguf_ollama_serve.ipynb` (`OLLAMA_SCHED_SPREAD=1` + `cloudflared`) and test compatibility with `Hermes` (`model.provider: custom`, `jev-judge`, `jev_arm.py`).

---

### [ ] Phase 8: Final Drift Audit, Tests & Release
- [ ] Run full `pytest` suite and `/egm:egm-drift-report`.
- [ ] Publish final `README.md`, Model Card, and Dataset Card.
