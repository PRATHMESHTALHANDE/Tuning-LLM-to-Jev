# Agent Guidelines & Master Specification: Jev-LLM (Kaggle Dual-T4 + EGM)

> **Project**: `Tuning LLM to Jev`  
> **Master Roadmap**: [plan.md](./plan.md)  
> **Workflow Framework**: Elephant-Goldfish Model (EGM) — `.agents/plugins/egm/`  
> **Reference Architectures**:  
> - Dual-T4 Large Model Serving & Jev/EGM Ecosystem: `C:\Users\roari\Downloads\AI Projects\Hermes`  
> - Modular QLoRA Fine-Tuning & Eval Stack: `C:\Users\roari\Downloads\AI Projects\Fine Tunning LLM`

---

## 1. Mission & Target Model Definition

### 1.1 What We Are Building
We are turning the **heaviest, highest-intelligence open-weights LLM that fits in 30 GB Dual NVIDIA Tesla T4 VRAM (`GPU T4 x2`)** into a **Jev-style Calibrated Decision & Agentic Intelligence Model (`Jev-LLM`)**.

The entire training lifecycle is designed around **detailed, self-contained, multi-session resumable Kaggle notebooks** that you can re-run across Kaggle GPU sessions until the model passes strict calibration and decision convergence gates ("runs until the LLM turns into Jev").

### 1.2 What "Jev" Means Architecturally
Drawing from TypeSafe's Jev "System One" paradigm (Reinforcement Learning for Calibrated Decisions — **RLCD**) and the Hermes Jev ecosystem (`plugin-catalog/jev*.yaml`, `hermes-jev-routing.yaml`, `evals/compaction/jev_arm.py`, `SCORECARD-2026-09-19-jev.md`):
- **Typed Probabilistic Decisions (Not Verbose Prose)**:
  1. **`noul` (Calibrated Boolean Judgment)**: Returns `decision` (`true | false`) and a **well-calibrated probability** $p \in [0.0, 1.0]$ (e.g., keep vs. drop context, allow vs. gate tool call, approve vs. escalate, destructive/exfiltration risk).
  2. **`choice` (Discrete Routing & Triage)**: Selects exact valid category enums with calibrated confidence (model tier routing, reasoning-effort tier, skill/agent routing, error taxonomy).
  3. **`score` (Scalar Quality / Impact Scoring)**: Produces bounded calibrated continuous/ordinal scores $s \in [0.0, 1.0]$ (grounding quality, blast radius, skill governance).
- **RLCD Epistemic Honesty (Proper Scoring Rules)**:
  - Instead of RLHF verbosity or pure binary RLVR pass/fail, **Jev-LLM** is optimized with **proper scoring rule rewards** (Brier Score + Log-Score + Schema Validity Penalty) so that when the model predicts $p = 0.80$, empirical accuracy in that confidence bucket is ~80%.
- **Fixing Known Jev Weaknesses Observed in `Hermes`**:
  - `Hermes/evals/compaction/results/SCORECARD-2026-09-19-jev.md` documented that naive Jev suffered from:
    1. Severe probability miscalibration (`keep_result` peaking at `0.20` vs `0.50` threshold, dropping 100% of candidates and tying plain recency at matched token budgets), and
    2. A tight `25K–32K` state ceiling forcing harsh truncation (`[… N chars omitted …]`).
  - **`Jev-LLM` fixes both** via proper-scoring-rule calibration (verified with ECE, Brier Score, NLL, AUROC, Macro F1) and long-trace / anchor-preserving training.

### 1.3 Heavy Base Model Selection for 30 GB Dual-T4 (`GPU T4 x2`)
Two Tesla T4 GPUs provide $2 \times 14.6\text{–}15.0\text{ GiB} \approx 29.2\text{–}30.0\text{ GB}$ total VRAM. Candidate open-weights models are ranked in three hardware-validated tiers:

| Tier | Candidate Base Models | 4-bit NF4 Weights | QLoRA 2x T4 Role & Trade-offs |
| :--- | :--- | :--- | :--- |
| **Tier 1: Max-Heavy Frontier (32B)** | `Qwen/Qwen3-32B` (Apache 2.0), `unsloth/Qwen3-32B-bnb-4bit`, `Qwen/Qwen2.5-Coder-32B-Instruct`, `deepseek-ai/DeepSeek-R1-Distill-Qwen-32B` | `~18–20 GB` (`~9–10 GB/GPU`) | **Maximum intelligence in 30 GB.** Requires `device_map="balanced"`, `gradient_checkpointing=True`, `paged_adamw_8bit`, `per_device_train_batch_size=1`, `max_seq_length <= 2048`. For RL stage, use **DPO / Offline RLCD** or tight `GRPO (num_generations=2, max_completion_length <= 512)` to stay under 30 GB. |
| **Tier 2: Heavy Balanced (20B–31B)** | `google/gemma-3-27b-it` / `Gemma 4 31B`, `Mistral-Small-24B`, `openai/gpt-oss-20b` | `~13–17 GB` (`~6.5–8.5 GB/GPU`) | **Best heavy headroom.** Leaves `13–17 GB` free across 2x T4 for longer context (`2048–4096`) and safer RL rollouts. *(Note: MoE models like `Qwen3-30B-A3B` load all 30B weights into VRAM just like a 30B dense model.)* |
| **Tier 3: Fast Heavy Reasoning (14B)** | `Qwen/Qwen3-14B`, `deepseek-ai/DeepSeek-R1-Distill-Qwen-14B` | `~8–9 GB` (`~4.5 GB/GPU`) | **Fastest convergence & safest `GRPOTrainer` (`num_generations=4`) headroom**, ideal for rapid iteration or distilling from a 32B teacher. |

**Default Heavy Target**: Start with **Tier 1 (`Qwen/Qwen3-32B` / `unsloth/Qwen3-32B-bnb-4bit`)** using `device_map="balanced"` for SFT + Calibrated DPO/RLCD (with automatic config switch to Tier 2 `24B–27B` or Tier 3 `14B` if online GRPO activation memory or Kaggle 9h/12h wall-clock throughput requires it).

---

## 2. Kaggle Dual-T4 Hardware & Runtime Invariants (MANDATORY)

Every Kaggle notebook and training script MUST enforce these Turing (`sm_75`) and Kaggle runtime rules:

1. **Pre-Import Environment Guard (Cell 0 — BEFORE importing `torch` / `transformers`)**:
   - `os.environ["NCCL_P2P_DISABLE"] = "1"` and `os.environ["NCCL_IB_DISABLE"] = "1"` — Kaggle's dual-T4 hypervisor lacks NVLink/P2P; omitting this causes multi-GPU hangs, bus errors, or segfaults.
   - `os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"`
   - `os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"` — Prevents OOM from memory fragmentation on tight 15 GB T4 cards.
   - `os.environ["TOKENIZERS_PARALLELISM"] = "false"`
2. **Turing `sm_75` Precision & Attention Rules**:
   - Tesla T4 has **NO native `bf16` tensor cores** and **NO FlashAttention-2** support.
   - Always set `torch_dtype=torch.float16`, `bnb_4bit_compute_dtype=torch.float16`, `fp16=True`, `bf16=False`, `attn_implementation="sdpa"` (or `"eager"`).
   - Always use 4-bit NF4 double quantization (`load_in_4bit=True`, `bnb_4bit_quant_type="nf4"`, `bnb_4bit_use_double_quant=True`), `optim="paged_adamw_8bit"`, and `gradient_checkpointing=True` (`use_reentrant=False`).
3. **Balanced Multi-GPU Model Splitting**:
   - Never load a 14B–32B model onto `cuda:0` alone. Always pass `device_map="balanced"` (for `FastLanguageModel` / `AutoModelForCausalLM`) so layers split ~50/50 across `cuda:0` and `cuda:1`.
4. **Kaggle Disk & Output Quota Rules (`20 GB` Output Cap vs `/kaggle/tmp`)**:
   - Kaggle **Save & Run All (Commit)** enforces a strict **20 GB limit on `/kaggle/working`** (while interactive scratch holds more). Never store 18–20 GB base model caches inside `/kaggle/working`.
   - Set `HF_HOME=/kaggle/tmp/hf_cache` and `HF_DATASETS_CACHE=/kaggle/tmp/hf_datasets` (ephemeral scratch).
   - Keep `/kaggle/working/checkpoints/` strictly for lightweight LoRA adapters + `training_state.json` (storing bulky trainer `optimizer.pt` checkpoints in `/kaggle/tmp/checkpoints/` with `save_total_limit=1` or `2`).
5. **Infinite Multi-Session Resumability ("Run Until It Becomes Jev")**:
   - Every training stage MUST:
     1. Authenticate to Hugging Face via Kaggle Secrets (`UserSecretsClient().get_secret("HF_TOKEN")`),
     2. Auto-detect the latest checkpoint locally (`/kaggle/tmp/checkpoints/` or `/kaggle/working/checkpoints/`) OR pull the latest checkpoint from a **private** Hugging Face Hub repo (`private=True`, stage-scoped subfolders),
     3. Resume via `trainer.train(resume_from_checkpoint=last_checkpoint)` (with trainable LoRA weights cast to `float32` for `fp16` `GradScaler`),
     4. Run the **Jev Convergence Gate** after each stage/cycle (`ECE <= 0.05`, `Brier Score`, `Macro F1`, `AUROC`, `JSON Schema Validity >= 99%`) and clearly report `CONVERGED` vs `RESUME_NEXT_SESSION`.
6. **Dual-T4 Serving Track (from `Hermes`)**:
   - Export GGUF (`Q4_K_M`, or GGUF LoRA adapter / PEFT 4-bit serving for 32B) and serve on Kaggle `GPU T4 x2` via `zstd` + Ollama (`OLLAMA_SCHED_SPREAD=1`, `OLLAMA_NUM_PARALLEL=1`, `CUDA_VISIBLE_DEVICES=0,1`, `OLLAMA_MODELS=/kaggle/tmp/ollama_models`) + `cloudflared` Quick Tunnel (`https://*.trycloudflare.com/v1`) + 120s keep-alive monitor.

---

## 3. Elephant-Goldfish Model (EGM) Operating Protocol

This repository embeds Google's **Elephant-Goldfish Model (EGM)** plugin in `.agents/plugins/egm/`:

> **"Design with an elephant. Review with a goldfish."**

1. **Elephant (Long-Context Architect)**: Holds full project context (`Agent.md`, `plan.md`, reference repos, experiment logs) to brainstorm (`/egm:egm-brainstorm`), draft specs (`/egm:egm-draft`), and resolve deficiencies (`/egm:egm-resolve`).
2. **Goldfish (Fresh-Context Adversarial Reviewer)**: Runs in an **isolated subagent with zero conversation memory** (`/egm:egm-review` / `/egm:egm-review-loop`) to audit Kaggle T4 VRAM/disk math, NCCL/precision flags, dataset leakage, RLCD reward hacking, and resumability **before** running notebooks on Kaggle.
3. **Human-in-the-Loop Gate**: Never push models publicly or start multi-session training runs without user review of the Goldfish audit.

---

## 4. Mandatory Data, Calibration & Code Rules

1. **Zero Data Leakage**: Group train/val/eval splits strictly by `session_id` / `conversation_lineage` / `source_doc_id` / `pmid`. Held-out `data/evaluation/` never enters SFT or RL prompts.
2. **Strict Schema Contracts**: All Jev records validate against Pydantic v2 schemas (`src/dataset/schema.py`).
3. **Dual Code Architecture**:
   - Reusable Python modules live in `src/`, `configs/`, and `tests/`.
   - Kaggle notebooks in `notebooks/` are **complete, self-contained, cell-by-cell runnable orchestrators** (capable of running standalone on Kaggle with `GPU T4 x2` + Internet ON, or cloning this repo and importing `src/`).
4. **Secret Hygiene**: Never hardcode or commit `HF_TOKEN`, `OPENROUTER_API_KEY`, `TYPESAFE_API_KEY`, `KAGGLE_KEY`, or `.env`. Use Kaggle Secrets (`UserSecretsClient`) in notebooks and gitignored `.env` locally.

---

## 5. Repository Structure & Skills

```text
Tuning LLM to Jev/
├── .agents/
│   ├── plugins/egm/             # Google Elephant-Goldfish Model (EGM) plugin
│   └── skills.json              # Registers ./skills/ for Antigravity discovery
├── skills/                      # 1,095 skills (Google Workspace, Google, Antigravity, & custom T4/Jev skills)
├── Agent.md                     # Master agent specification (this file)
├── AGENTS.md                    # Antigravity auto-discovered workspace rule entry
├── plan.md                      # Phased roadmap & full Kaggle notebook blueprint
├── configs/                     # YAML configs (model.yaml, dataset.yaml, training.yaml, eval.yaml)
├── data/                        # raw/, interim/, processed/, sft/, rl/, evaluation/
├── docs/                        # Hardware audits, EGM design docs, run reports, scorecards
├── notebooks/                   # Self-contained Kaggle Dual-T4 training & serving notebooks
├── outputs/                     # checkpoints/, evaluation/, logs/
├── scripts/                     # CLI utilities, GGUF export, Kaggle sync
├── src/                         # Modular Python package (data, training, calibration, eval, inference)
└── tests/                       # Pytest unit & schema tests
```

---

## 6. Definition of Done

Before declaring any phase or notebook complete:
1. Run EGM Goldfish review (`/egm:egm-review`) on the spec or notebook.
2. Run automated local checks (`pytest`, Pydantic schema checks, dry-run/memory-math validation).
3. Report exact file paths, commands run, and quantitative metrics (ECE, Brier, NLL, AUROC, Macro F1, JSON validity, peak VRAM).
4. Update checkboxes in `plan.md`.
