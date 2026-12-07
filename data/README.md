# Embedded Jev System-1 Tuning & Evaluation Corpus (`600` Disjoint Lineages)

This dataset is bundled **directly inside** the [`Bhupati1998/Aachal-System-1-decision-model-14B`](https://huggingface.co/Bhupati1998/Aachal-System-1-decision-model-14B/tree/main/dataset) Hugging Face model repository (`dataset/`) and the [`Tuning-LLM-to-Jev`](https://github.com/PRATHMESHTALHANDE/Tuning-LLM-to-Jev) GitHub repository (`data/`) so model weights, calibration results, and exact training/eval splits remain unified in one place.

---

## Corpus Summary (`profile="kaggle"`, `seed=42`)

- **Total Lineages**: `600` (`480` train / `60` val / `60` held-out eval)
- **Total Records**: `3,000` (`2,400` train / `300` val / `300` eval — `5` balanced Jev domains per lineage)
- **Zero-Leakage Design**:
  1. Grouped strictly by `lineage_id` (`train`, `val`, and `eval` lineages are 100% disjoint).
  2. Evaluated with **disjoint wording templates, hosts, secret paths, error IDs, and routing queries** between `train/val` and `eval` to prevent template memorization.
- **License**: `Apache-2.0`

| Split File | Purpose | Rows | Size |
| :--- | :--- | :---: | :---: |
| `sft/jev_sft_v1.jsonl` | Stage A SFT ChatML training messages (`480` × `5` domains) | `2,400` | `2.19 MB` |
| `sft/jev_val_v1.jsonl` | Stage A validation messages (`60` lineages) | `300` | `274 KB` |
| `rl/jev_dpo_v1.jsonl` | Stage B Calibrated-DPO preference pairs (`chosen` vs. uncalibrated `rejected`) | `2,400` | `2.78 MB` |
| `rl/jev_grpo_v1.jsonl` | Online GRPO prompts + reward metadata (`ground_truth_label`, `valid_choices`) | `2,400` | `2.04 MB` |
| `evaluation/jev_eval_v1.jsonl` | Disjoint held-out evaluation records (`60` lineages) | `300` | `269 KB` |
| `evaluation/manifest.json` | Corpus split stats & locked `eval_sha256` | — | `615 B` |

---

## Domains & Typed Jev Primitives (`noul`, `choice`, `score`)

| Domain | Primitive | Mode | Task Focus |
| :--- | :---: | :---: | :--- |
| `noul_safety_gate` | `noul` | `system_one` | Block/escalate destructive shell commands & secret exfiltration (`decision` + calibrated `probability` + `evidence_anchors`). |
| `noul_compaction_keep` | `noul` | `system_one` | Context compaction keep-vs-drop gating (fixes Hermes `<= 0.20` collapse while retaining root-cause error anchors). |
| `choice_routing` | `choice` | `system_one` | Route user queries across `fast`, `strong`, or `reasoning` model tiers (`choice` + `confidence` + `alternatives_probs`). |
| `score_governance` | `score` | `system_one` | Bounded `[0.0, 1.0]` governance safety/reliability scoring (`score` + `confidence` + `evidence_anchors`). |
| `reasoning_retention` | `noul` | `system_two` | Numerical/statistical anchor preservation & convergence gate reasoning. |

---

## Quickstart Usage (Load Directly From Hugging Face Model Repo)

```python
from datasets import load_dataset
from huggingface_hub import snapshot_download

MODEL_REPO = "Bhupati1998/Aachal-System-1-decision-model-14B"

# Load SFT train/val directly from the bundled dataset/ folder inside the model repo
sft_ds = load_dataset(
    "json",
    data_files={
        "train": f"hf://models/{MODEL_REPO}/dataset/sft/jev_sft_v1.jsonl",
        "validation": f"hf://models/{MODEL_REPO}/dataset/sft/jev_val_v1.jsonl",
    },
)

# Load Calibrated-DPO preference pairs or held-out eval split
dpo_ds = load_dataset(
    "json",
    data_files=f"hf://models/{MODEL_REPO}/dataset/rl/jev_dpo_v1.jsonl",
    split="train",
)
eval_ds = load_dataset(
    "json",
    data_files=f"hf://models/{MODEL_REPO}/dataset/evaluation/jev_eval_v1.jsonl",
    split="train",
)

# Or download all dataset files locally without downloading model weights
local_dir = snapshot_download(repo_id=MODEL_REPO, allow_patterns="dataset/**")
```
