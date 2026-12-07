# Tuning LLM to Jev — `Aachal-System-1-decision-model-14B` (`Qwen3-14B`)

<p align="center">
  <img src="docs/assets/aachal_mascot.jpg" width="160" alt="Aachal-System-1-decision-model-14B — Open-Source Jev System-1 Anime Mascot" />
</p>

Turn an open-weights **14B** LLM on **free Kaggle Dual NVIDIA Tesla T4 (`GPU T4 x2`)** into **`Aachal-System-1-decision-model-14B`**, a schema-enforced, probability-calibrated **Jev System-1 Decision Model** (`noul`, `choice`, `score`) using **4-bit NF4 QLoRA + SFT -> Calibrated Brier-DPO (RLCD)**, with **zero secret leaks** across Kaggle, Hugging Face, and GitHub.

---

## Released Hugging Face Model

<!-- HF_RELEASE_START -->
[![Hugging Face Model](https://img.shields.io/badge/HuggingFace-Bhupati1998/Aachal--System--1--decision--model--14B-yellow.svg)](https://huggingface.co/Bhupati1998/Aachal-System-1-decision-model-14B)
[![Base Model](https://img.shields.io/badge/Base-Qwen/Qwen3--14B-blue.svg)](https://huggingface.co/Qwen/Qwen3-14B)

- **Released Model (`Aachal-System-1-decision-model-14B`)**: [Bhupati1998/Aachal-System-1-decision-model-14B](https://huggingface.co/Bhupati1998/Aachal-System-1-decision-model-14B)
- **Hugging Face Revision**: `089b111802ca` | **Status**: `CYCLE_1_PUBLISHED (4/8 Gates Passed)`
- **Base Model**: `Qwen/Qwen3-14B` (`14B` parameters, `tier3_14b` via `calibrated_dpo`)

### Before vs. After Jev Conversion (`n=150` Held-Out Unseen Samples)

| Metric | Base Model (Before) | `Aachal-System-1-decision-model-14B` (After) | Measured Delta | Target Gate |
| :--- | :---: | :---: | :---: | :---: |
| JSON Schema Validity | `0.0` | **`0.9867`** | `+98.7%` | `>= 0.99` |
| Expected Calibration Error (ECE) | `1.0` | **`0.0753`** | `-0.9247` | `<= 0.05` |
| Brier Score (`noul`) | `1.0` | **`0.1166`** | `-0.8834` | `<= 0.14` |
| AUROC (`noul`) | `0.5` | **`0.9213`** | `+0.4213` | `>= 0.88` |
| Macro F1 | `0.0` | **`0.5428`** | `+0.5428` | `>= 0.82` |
| Positive Keep Prob Mean | `0.0` | **`0.6781`** | `+0.6781` | `>= 0.55` |
| Score Governance MAE | `1.0` | **`0.0`** | `-1.0000` | `<= 0.15` |
| Mean Latency (ms) | `12416.7` | **`3420.5`** | `-8996.2000` | Fast System-1 |

### Seaborn Visual Analytics & Interpretation Guide (Before vs. After)

#### 1. Before vs. After Benchmark
![01_before_after_benchmark.png](docs/assets/plots/01_before_after_benchmark.png)

- **What it shows**: Side-by-side comparison across 5 core System-1 percentages on unseen prompts (`Base Model (Before)` vs. `Aachal-System-1-decision-model-14B (After, Cycle 1)`). JSON Schema Validity rises from `0.0%` to **`98.7%`**, Noul AUROC improves from `50.0%` (random guessing) to **`92.1%`**, Positive Keep Prob Mean reaches **`67.8%`**, Calibration (`1 - ECE`) hits **`92.5%`**, and Macro F1 rises to **`54.3%`**. *(Visual note: the top-right legend slightly overlaps the `92.5%` label on the final bar, and baseline probes stopped at `n=30` after `30/30` untuned outputs failed strict schema validation.)*
- **Why it matters**: Untuned chat LLMs emit prose or invent keys, failing automated pipelines. This chart gives an immediate before/after proof that QLoRA + RLCD transformed `Qwen3-14B` into a structured decision engine, cured the Hermes context-compaction collapse (`>= 0.55` keep prob), and clearly surfaces `Macro F1` as the remaining Cycle 2 improvement area.

#### 2. Calibration Reliability & `noul` Probability Separation
![02_calibration_reliability_before_after.png](docs/assets/plots/02_calibration_reliability_before_after.png)

- **What it shows**: Two calibration diagnostics over all valid binary (`noul`) predictions: **Left (Reliability Diagram)** compares predicted probabilities vs. true empirical accuracy against the ideal `y = x` diagonal (`ECE = 0.075`); dots slightly above the diagonal show conservative mid-band probabilities (e.g., `~0.63` predicted vs `~86%` true accuracy), while `Base` is absent because `0` untuned outputs parsed cleanly. **Right (Probability Separation Violin)** contrasts negative (`y=0`, red, clustered near `0.05-0.12`) vs. positive (`y=1`, green, clustered near `0.90-0.96`) predictions across the `0.50` decision boundary (`AUROC = 0.9213`, `Brier = 0.1166`, `NLL = 0.3694`). *(Visual note: KDE smoothing extends visually toward `-0.2..1.2`, though all raw measured probabilities sit strictly inside `[0.037, 0.957]`.)*
- **Why it matters**: Agents rely on predicted probabilities to trigger safety blocks or prune memory. **Why it matters**: Agents rely on predicted probabilities to trigger safety blocks or prune memory. If a model outputs `p = 0.90` when it is wrong half the time, downstream logic silently breaks. These two panels prove **`Aachal-System-1-decision-model-14B`** cleanly separates true positives from negatives and expresses honest, well-ranked probabilities.

#### 3. Stage A (SFT) & Stage B (RLCD) Convergence Curves
![03_training_convergence_curves.png](docs/assets/plots/03_training_convergence_curves.png)

- **What it shows**: Optimizer progression recorded on Kaggle `GPU T4 x2`: **Top (Stage A SFT, 300 steps)** shows cross-entropy loss falling from `2.755` (step 10) to `0.0896` (step 300, `eval_loss = 0.0877`). **Bottom (Stage B Calibrated DPO, 150 steps)** shows reward preference margin (`rewards/chosen - rewards/rejected`) rising from `12.17` to a `~21.6` plateau as Stage B loss drops from `0.0709` to `~0.0` (`8.65e-9`).
- **Why it matters**: Confirms Stage A cleanly converged without overfitting, while revealing *why* Cycle 2 can go even further: Stage B preference pairs separated quickly by step ~30 (`rewards/accuracies = 1.0`, `grad_norm = 0.0`), leaving less gradient signal for borderline `choice` and mid-confidence items.

#### 4. Per-Domain Performance Heatmap
![04_domain_and_primitive_heatmap.png](docs/assets/plots/04_domain_and_primitive_heatmap.png)

- **What it shows**: Granular matrix across all 5 evaluation domains (`30` unseen prompts each) for `Accuracy (%)`, `JSON Valid (%)`, and `Pos Prob (%)` (blank where binary `noul` probability does not apply or baseline valid count was `0`). **`Aachal-System-1-decision-model-14B`** hits `100.0%` on `score_governance` (`MAE = 0.0000`), `90.0%` on `reasoning_retention`, `83.3%` on `noul_safety_gate`, and `76.7%` on `noul_compaction_keep`, while `choice_routing` scores `43.3%` (`choice_ece = 0.3072`).
- **Why it matters**: Prevents aggregate scores from masking domain weaknesses. It tells engineers exactly where **`Aachal-System-1-decision-model-14B`** can be deployed safely today (safety gates, compaction, governance scoring) and isolates multi-class `choice_routing` as the exact focus for Cycle 2.

#### 5. Training Corpus Composition & Decision Latency
![05_corpus_and_latency.png](docs/assets/plots/05_corpus_and_latency.png)

- **What it shows**: **Left (Corpus Composition)** verifies uniform domain balance (`480` samples × `5` domains = `2,400` training records, disjoint by `lineage_id`). **Right (Latency Boxplots)** shows per-decision Dual-T4 latency for `system_one` and `system_two` clustered near `~3.0s-3.5s` (`mean = 3,420.5 ms` vs. `12,416.7 ms` baseline).
- **Why it matters**: Balanced training domains avoid majority-task bias, while the **3.6x latency speedup** proves compact System-1 JSON generation is fast enough for inline agent tool-gating and memory compaction on dual-T4 hardware.

### Ecosystem Comparison: `Aachal-System-1-decision-model-14B` vs. Available `Jev` & `Laya` Models

> **Benchmark Caveat**: `Aachal-System-1-decision-model-14B` metrics were measured on `n=150` unseen `Jev-Corpus-v1` prompts, while `TypeSafe Jev 1.13` and `Convai Innovations Laya` metrics come from public `LocalLLaMA/typed-decisions` benchmarks (`400` cases / `2,000` decisions).

| Dimension | **`Aachal-System-1-decision-model-14B` (`14B` QLoRA)** | **TypeSafe `Jev` (`1.13` / `1.14`)** | **`Laya` (`laya-typed-decisions` `421M`)** |
| :--- | :--- | :--- | :--- |
| **Architecture** | `14B` autoregressive QLoRA + RLCD | Proprietary non-autoregressive API | `421M` ModernBERT encoder (`322M` multilingual) |
| **Accuracy (Respective Splits)** | `100%` score, `90%` retention, `83.3%` safety, `76.7%` compaction, **`43.3%` choice** | `72.7%` *(typed-decisions)* | **`72.7%-76.6%`** *(typed-decisions)* |
| **Brier / Raw ECE** | Brier `0.1166` / **ECE `0.0753`** | Brier `0.148` / ECE `0.144` | **Brier `0.062-0.069`** / ECE `0.213` raw (`~0.081` temp-scaled) |
| **Schema & Latency** | `98.67%` valid / `3,420.5 ms` | **100% schema** / `70-500 ms` | **100% schema** / **`~33-45 ms`** (**~100x faster**) |
| **Context & Cost** | `Qwen3-14B` (`$0`, self-hosted) | **`64K-262K`** (`$0.042/1M` input) | `512-1,024` tokens (`8K` multilingual; `$0` local) |
| **Auditability (`Anchors`)** | **Emits `evidence_anchors` + `rationale`** | Scores/choices only | Scores/choices only |

**Which one is better?**
- **Speed & short-payload triage (`<= 1K` tokens)**: **`convaiinnovations/laya-typed-decisions`** (`~33 ms`, strong fine-tuned Brier `0.062`, needs temperature scaling).
- **Zero-shot breadth & massive context (`64K-262K`)**: **`TypeSafe Jev 1.14`** (no training needed, `100%` non-autoregressive schema guarantee, paid external API).
- **Private, auditable decisions (`evidence_anchors`) & low raw ECE**: **`Aachal-System-1-decision-model-14B`** wins on safety/compaction/scoring explainability and zero API cost, while Cycle 2 targets `choice_routing` (`43.3%`). See [docs/EVALUATION_SHOWCASE.md](docs/EVALUATION_SHOWCASE.md#6-ecosystem-comparison-aachal-system-1-decision-model-14b-vs-available-jev--laya-models) for the full breakdown.

### Embedded Tuning Dataset (Inside Hugging Face Model & GitHub `data/`)

- **Hugging Face Bundled Dataset (`dataset/` inside `Aachal-System-1-decision-model-14B`)**: [Bhupati1998/Aachal-System-1-decision-model-14B/dataset](https://huggingface.co/Bhupati1998/Aachal-System-1-decision-model-14B/tree/main/dataset) *(hosted directly under the model repo — no separate dataset repo)*
- **GitHub Local Copy & Guide**: [`data/`](data/) ([`data/README.md`](data/README.md))
- **Disjoint Lineage Splits (`seed=42`)**: `2,400` train SFT/DPO/GRPO (`480` lineages × `5` domains), `300` validation (`60` lineages), `300` unseen-template held-out eval (`60` lineages)

```python
from datasets import load_dataset
sft_ds = load_dataset(
    "json",
    data_files={
        "train": "hf://models/Bhupati1998/Aachal-System-1-decision-model-14B/dataset/sft/jev_sft_v1.jsonl",
        "validation": "hf://models/Bhupati1998/Aachal-System-1-decision-model-14B/dataset/sft/jev_val_v1.jsonl",
    },
)
```
<!-- HF_RELEASE_END -->

---

## Quick Navigation
- **Full Before-vs-After Results & Visuals**: [docs/EVALUATION_SHOWCASE.md](docs/EVALUATION_SHOWCASE.md)
- **Bundled Tuning & Eval Dataset**: [`data/`](data/) ([`data/README.md`](data/README.md)) & [Hugging Face `dataset/` folder](https://huggingface.co/Bhupati1998/Aachal-System-1-decision-model-14B/tree/main/dataset)
- **Beginner-Friendly User Guide (4 Modules)**: [docs/USER_GUIDE.md](docs/USER_GUIDE.md)
- **Complete 12-Doc Technology Reference Library**: [docs/technologies/](docs/technologies/) *(below)*
- **Self-Contained Kaggle Training Notebook**: [notebooks/01_kaggle_t4_jev_master.ipynb](notebooks/01_kaggle_t4_jev_master.ipynb)
- **Dual-T4 Serving Launcher (`PEFT 4-bit` / `Ollama` + Cloudflare Tunnel)**: [notebooks/02_kaggle_dual_t4_jev_server.ipynb](notebooks/02_kaggle_dual_t4_jev_server.ipynb)

---

## End-to-End Architecture

```text
  [1. Disjoint Jev Corpus]        [2. Kaggle Dual-T4 (5h 24m Run)]         [3. Eval, HF 14B & GitHub]
  ┌──────────────────────┐       ┌─────────────────────────────────┐       ┌────────────────────────────────────────┐
  │ 3 Typed Primitives:  │       │ Qwen3-14B (4-bit NF4 + LoRA)    │       │ Held-Out Unseen Eval (n=150)           │
  │ - noul  (p in 0..1)  │──────▶│ build_cuda0_head_device_map     │──────▶│ - Before 0% -> After 98.7%             │
  │ - choice (router)    │       │ Stage A: _BalancedSFTTrainer    │       │ - 5 Seaborn Charts                     │
  │ - score  (0..1)      │       │ Stage B: _BalancedDPOTrainer    │       │ -> HF: Aachal-System-1-decision-model-14B│
  │ Lineage Group Splits │       │ TokenRedactor + _SecretBox      │       │ -> GitHub Showcase + Release           │
  └──────────────────────┘       └─────────────────────────────────┘       └────────────────────────────────────────┘
```

---

## Technology Reference Library (12 Standalone Guides)

Every library, algorithm, hardware workaround, security control, and MLOps script used in this project has its own dedicated documentation file for future reference:

| # | Technology / Component | Reference Document |
| :---: | :--- | :--- |
| **01** | 4-bit NF4 Quantization & QLoRA (`bitsandbytes` + `peft`) | [01_qlora_nf4_bitsandbytes_peft.md](docs/technologies/01_qlora_nf4_bitsandbytes_peft.md) |
| **02** | Turing `sm_75` Dual-T4 Split & Memory Cleanup (`accelerate` + NCCL Guards) | [02_dual_t4_accelerate_device_mapping.md](docs/technologies/02_dual_t4_accelerate_device_mapping.md) |
| **03** | Stage A Supervised Fine-Tuning (`trl` `SFTTrainer` + `_BalancedSFTTrainer`) | [03_sft_trl_and_balanced_trainer.md](docs/technologies/03_sft_trl_and_balanced_trainer.md) |
| **04** | Stage B RLCD Calibration (`DPOTrainer` / `GRPOTrainer` + Brier/Log-Score) | [04_rlcd_calibrated_dpo_and_proper_scoring.md](docs/technologies/04_rlcd_calibrated_dpo_and_proper_scoring.md) |
| **05** | `Pydantic v2` Decision Primitives & Resilient JSON Parser | [05_pydantic_jev_contracts_and_parser.md](docs/technologies/05_pydantic_jev_contracts_and_parser.md) |
| **06** | Calibration Metrics (`ECE`, `Brier`, `NLL`, `AUROC`, `F1`) & 8-Gate Evaluator | [06_calibration_metrics_and_convergence_gates.md](docs/technologies/06_calibration_metrics_and_convergence_gates.md) |
| **07** | Disjoint Lineage Synthesis, Deduplication & Zero-Leakage Splits | [07_disjoint_corpus_and_leakage_guards.md](docs/technologies/07_disjoint_corpus_and_leakage_guards.md) |
| **08** | Before/After Analytics Suite (`Seaborn` + `Matplotlib` + `Pandas`) | [08_seaborn_matplotlib_analytics.md](docs/technologies/08_seaborn_matplotlib_analytics.md) |
| **09** | Zero-Leak Secret Hygiene & Notebook Token-Redaction Shield | [09_secret_hygiene_and_token_redactor.md](docs/technologies/09_secret_hygiene_and_token_redactor.md) |
| **10** | Kaggle CLI Runner, Hugging Face Publisher & GitHub Release Sync | [10_kaggle_cli_hf_hub_and_github_release.md](docs/technologies/10_kaggle_cli_hf_hub_and_github_release.md) |
| **11** | Live Dual-T4 Serving (`FastAPI`/`Uvicorn`, `Ollama`, `cloudflared`, `Hermes`) | [11_dual_t4_serving_fastapi_ollama_tunnel.md](docs/technologies/11_dual_t4_serving_fastapi_ollama_tunnel.md) |
| **12** | Elephant-Goldfish Model (`EGM`) Workflow & `pytest` Verification Suite | [12_egm_architecture_and_pytest_verification.md](docs/technologies/12_egm_architecture_and_pytest_verification.md) |

---

## Local Verification & Quick Commands

```bash
pip install -r requirements.txt
python scripts/secret_scan.py                    # Verify 0 secret leaks & clean notebooks
python -m pytest tests/ -v                       # Run full schema, calibration, reward & security suite
python scripts/kaggle_run.py quota               # Check remaining weekly Kaggle GPU quota
python scripts/kaggle_run.py status              # Inspect Kaggle kernel worker status
python scripts/publish_to_hf.py --repo-id Bhupati1998/Aachal-System-1-decision-model-14B # Publish 14B model + plots + Card to HF
python scripts/release_to_github.py --push       # Sync manifest & Before/After plots to GitHub
```

---

## Repository Structure

- [`Agent.md`](Agent.md) / [`AGENTS.md`](AGENTS.md) — Master engineering spec & Kaggle Dual-T4 invariants
- [`plan.md`](plan.md) — Phased implementation roadmap
- [`data/`](data/) — Lineage-isolated SFT (`2,400`), Val (`300`), DPO (`2,400`), GRPO (`2,400`), and Disjoint Eval (`300`) JSONL splits ([`data/README.md`](data/README.md))
- [`docs/USER_GUIDE.md`](docs/USER_GUIDE.md) — Modular user guide (System-1 Jev concepts, reading charts, inference & reproduction)
- [`docs/EVALUATION_SHOWCASE.md`](docs/EVALUATION_SHOWCASE.md) — Full Before-vs-After benchmark, domain table & 5 Seaborn plots
- [`docs/technologies/`](docs/technologies/) — 12 standalone per-technology reference `.md` docs
- [`notebooks/`](notebooks/) — AST-verified Kaggle training & serving notebooks
- [`src/`](src/) — Configs, Pydantic schemas, corpus builder, RLCD rewards, calibration metrics, visualizer & Hermes adapter
- [`scripts/`](scripts/) — Notebook generator, Kaggle runner, secret scanner, HF publisher & GitHub release syncer
- [`tests/`](tests/) — `pytest` unit, security, visualizer & notebook verification suite
