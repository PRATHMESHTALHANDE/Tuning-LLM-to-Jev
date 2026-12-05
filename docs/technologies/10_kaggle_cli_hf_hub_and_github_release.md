# Technology 10: Cloud MLOps Automation (`kaggle` CLI, `huggingface_hub`, GitHub Sync)

## Overview & Role in This Project
All remote training, quota monitoring, artifact retrieval, Hugging Face Model Card publishing, and GitHub showcase syncing are scriptable cleanly from Python without browser copy-pasting or writing legacy plaintext `kaggle.json` files.

---

## Components & Workflows

### 1. In-Memory Kaggle Runner ([scripts/kaggle_run.py](../../scripts/kaggle_run.py))
- Loads `KAGGLE_API_TOKEN` from `.env` strictly into subprocess memory (no `KAGGLE_KEY` / `kaggle.json` needed).
- Invokes `[sys.executable, "-m", "kaggle", *args]` directly (bypassing Windows Application Control blocks on `kaggle.exe`).
- Subcommands:
  - `check`: Secret-scans repo + authenticates with Kaggle (`kernels list --mine`).
  - `quota`: Queries `KaggleApi().quota_view()` for exact weekly GPU/TPU seconds & reset timestamp.
  - `push`: Secret-scans repo + pushes `notebooks/` (`--accelerator NvidiaTeslaT4` for Dual-T4).
  - `status`: Checks live worker status (`RUNNING`, `COMPLETE`, `ERROR`).
  - `pull-output`: Downloads remote model adapters, plots, and `.log` into `outputs/kaggle_run/` + runs token leak verification.

### 2. Clean Hugging Face Publisher ([scripts/publish_to_hf.py](../../scripts/publish_to_hf.py))
- Resolves `<hf-username>` dynamically via `HfApi(token=...).whoami()`, strips Kaggle's `490 MB` `ref/` artifact via `stage_clean_release(...)`, builds the **`Aachal`** Before/After Model Card + embeds 5 Seaborn PNGs, uploads to Hugging Face Hub, updates `release_manifest.json` + local `MODEL_RELEASE.json`, and prints zero credentials.

### 3. GitHub Showcase & Release Syncer ([scripts/release_to_github.py](../../scripts/release_to_github.py))
- Updates [MODEL_RELEASE.json](../../MODEL_RELEASE.json), syncs Seaborn plots into [docs/assets/plots/](../assets/plots/), refreshes the `<!-- HF_RELEASE_START --> ... <!-- HF_RELEASE_END -->` table in [README.md](../../README.md), runs `secret_scan.py` + `pytest`, and supports tagged `gh release create`.

---

## Exact Repository Implementation
- [scripts/kaggle_run.py](../../scripts/kaggle_run.py), [notebooks/kernel-metadata.json](../../notebooks/kernel-metadata.json)
- [scripts/publish_to_hf.py](../../scripts/publish_to_hf.py), [scripts/release_to_github.py](../../scripts/release_to_github.py)
