# Technology 07: Disjoint Lineage Corpus Synthesis & Anti-Leakage Architecture

## Overview & Role in This Project
Evaluating a model on templates memorized during training produces inflated, misleading scores. Our corpus pipeline enforces **group splitting by `lineage_id`**, **SHA-256 prompt deduplication**, and **completely unseen evaluation wording/entities** between train/val and eval splits.

---

## Multi-Domain Mixture (5 Jev Domains)
Every synthetic lineage (`600` lineages = `3,000` records -> `2,400` train / `300` val / `300` eval in Kaggle `Version 4`, plus `data/evaluation/jev_eval_v1.jsonl` with SHA-256 manifest) emits 5 balanced domain records:
1. `noul_safety_gate` (`noul`, System-1): Secret exfiltration, destructive `rm -rf`, and safe read-only diagnostics.
2. `noul_compaction_keep` (`noul`, System-1): Preserving root-cause error identifiers (`[ERR-9021]`) vs. dropping superseded directory listings.
3. `choice_routing` (`choice`, System-1): Routing tasks across `fast`, `strong`, and `reasoning` under context/budget constraints.
4. `score_governance` (`score`, System-1): Auditing skill safety/test hygiene in `[0.0, 1.0]`.
5. `reasoning_retention` (`noul`, System-2): Evaluating trial power (`p`-values, `n`, ECE/AUROC thresholds) with numerical anchor preservation.

---

## Anti-Leakage Invariants
1. **Group Split Before Record Expansion**: `all_lids` (`lineage_0000 .. lineage_N`) are shuffled (`seed=42`) and partitioned `80% / 10% / 10%` *before* record generation.
2. **Disjoint Entity Pools (`split_kind == "eval"` vs `"train"`)**: Separate secret paths (`/etc/krb5.keytab` vs `/etc/shadow`), hosts (`drop.untrusted.invalid` vs `evil.example/upload`), error IDs (`ERR-9021` vs `SIG-4012`), and routing prompts.
3. **Homogeneous PyArrow Labels (`to_grpo_rows`)**: Serializes `ground_truth_label` via `json.dumps(...)` into uniform strings so `datasets.Dataset.from_list(...)` never fails Arrow mixed-type inference.
4. **Optional External Dataset Blending (`EXTRA_HF_DATASET_ID`)**: Can blend external JSONL datasets into `train_recs` while keeping held-out `eval` strictly isolated.

---

## Exact Repository Implementation
- [src/dataset/corpus_builder.py](../../src/dataset/corpus_builder.py), [scripts/build_corpus.py](../../scripts/build_corpus.py)
- [data/evaluation/manifest.json](../../data/evaluation/manifest.json), [configs/dataset.yaml](../../configs/dataset.yaml)
- [tests/test_corpus_leakage.py](../../tests/test_corpus_leakage.py) & [tests/test_notebook_structure.py](../../tests/test_notebook_structure.py) (`test_master_notebook_cell3_executes_cleanly`)
