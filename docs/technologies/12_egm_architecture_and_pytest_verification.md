# Technology 12: Elephant-Goldfish Model (`EGM`) & `pytest` Verification

## Overview & Role in This Project
Before writing notebooks or burning limited weekly Kaggle GPU hours, architecture designs and generated notebooks pass **fresh-context adversarial audits** under the **Elephant-Goldfish Model (EGM)** paired with a continuous local `pytest` harness.

---

## EGM Dual-Role Protocol (`.agents/plugins/egm/`)
- **Elephant (Long-Context Architect)**: Holds full project context ([Agent.md](../../Agent.md), [plan.md](../../plan.md), Kaggle hardware constraints, reference repos) to design pipelines and resolve defects.
- **Goldfish (Zero-Memory Adversarial Reviewer)**: Runs in isolated subagents (`/egm:egm-review`) with zero conversation bias to catch hardware OOMs, disk quota violations, `trl` API mismatches, dataset leakage, and token leaks **before** remote GPU execution.
- Recorded audits in repo:
  - [docs/architecture-spec.md](../architecture-spec.md)
  - [docs/goldfish_design_review.md](../goldfish_design_review.md)
  - [docs/goldfish_impl_review.md](../goldfish_impl_review.md)

---

## Continuous Automated Test Suite (`tests/`, `25+` Tests via `pytest`)
Every local edit and CI run validates:
- **Schema & Parser (`test_schema.py`)**: Strict Pydantic validation & `<think>`/fence stripping.
- **Corpus Leakage (`test_corpus_leakage.py`)**: Disjoint `lineage_id` splits across train/val/eval.
- **Rewards & Metrics (`test_rewards.py`, `test_calibration_metrics.py`)**: Proper scoring rules, collapse penalty, ECE/Brier/NLL/AUROC/F1, temperature scaling.
- **Configs & Dual-T4 Guardrails (`test_config.py`)**: Blocks `flash_attention_2` and `bf16=True` on Turing T4.
- **Notebook AST & Runtime Execution (`test_notebook_structure.py`)**: `ast.parse` on every cell in both notebooks, live execution of Cell 0 (`_SecretBox` + `install_token_redactor`) and Cell 3 (`corpus + GRPO reward`).
- **Visualizer (`test_visualizer.py`)**: Renders all 5 Seaborn PNGs from real JSON artifacts.
- **Release & Security (`test_release_and_security.py`, `test_hermes_compaction_and_kaggle.py`)**: Secret scanner enforcement, Hugging Face upload block on leaks, `Aachal` Model Card & README updates, and Hermes compaction replay.

---

## Exact Commands
```bash
python scripts/secret_scan.py
python -m pytest tests/ -v
```
