# Technology 09: Zero-Leak Secret Hygiene & Notebook Token-Redaction Shield

## Overview & Role in This Project
Publicly sharing ML notebooks, Hugging Face model cards, and GitHub repositories carries severe credential-leak risks (`HF_TOKEN`, `KAGGLE_API_TOKEN`, `JEV_API_KEY`, `.env`, `kaggle.json`, unstripped `.ipynb` outputs). We enforce **five defense-in-depth layers** across local dev, Kaggle runtime, Hugging Face uploads, and Git commits.

---

## Defense-in-Depth Layers
1. **Static & Staged Repository Scanner ([scripts/secret_scan.py](../../scripts/secret_scan.py))**:
   - Scans tracked & staged (`git diff --cached --name-only`) files for `hf_...`, `KGAT_...`, `ghp_...`, `github_pat_...`, `sk-...`, AWS keys, PEM private keys, hardcoded credential assignments, forbidden filenames (`.env`, `kaggle.json`, `access_token`, `.env.local`), and unstripped `.ipynb` cell outputs.
   - Installed automatically as [.git/hooks/pre-commit](../../.git/hooks/pre-commit) and verified in CI ([.github/workflows/ci.yml](../../.github/workflows/ci.yml)).
2. **Runtime Notebook Token Shield (`install_token_redactor` + `_SecretBox`)**:
   - Runs at top of Cell 0 *before* any library import or Kaggle Secret fetch.
   - Wraps `sys.stdout`, `sys.stderr`, root `logging.Filter`, `sys.excepthook`, and IPython custom exception hooks to scrub registered secret values and token regexes into `[REDACTED_TOKEN]`.
   - Pops `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` out of `os.environ` into `_SecretBox` (`__repr__` / `__str__` = `[REDACTED_SECRET]`) and authenticates directly via `HfApi(token=...).whoami()` without calling `login()` or saving `HF_HOME/token` to disk.
3. **Dual-T4 Server Secret Isolation (`02_kaggle_dual_t4_jev_server.ipynb`)**:
   - Never embeds `JEV_API_KEY` inside generated Python server source or `print(...)` logs; injects secrets strictly via child process `env` and writes auto-generated keys `0o600` to `/kaggle/tmp/.jev_bearer.secret`.
4. **Pre-Upload Hugging Face Guard ([scripts/publish_to_hf.py](../../scripts/publish_to_hf.py))**:
   - Stages cleanly (excluding `ref/`, `.env*`, `*token*`, `*.secret`, `kaggle.json`), runs `scan_repository`, and enforces `ignore_patterns`.
5. **Post-Pull Kaggle Output Scan ([scripts/kaggle_run.py](../../scripts/kaggle_run.py))**:
   - Runs `scan_repository(..., allow_notebook_outputs=True)` automatically after `pull-output` downloads executed logs and notebooks (`0 token leaks in outputs/kaggle_run` verified).

---

## Exact Repository Implementation
- [scripts/secret_scan.py](../../scripts/secret_scan.py), [.gitignore](../../.gitignore), [.env.example](../../.env.example), [.git/hooks/pre-commit](../../.git/hooks/pre-commit)
- [tests/test_release_and_security.py](../../tests/test_release_and_security.py), [tests/test_hermes_compaction_and_kaggle.py](../../tests/test_hermes_compaction_and_kaggle.py), [tests/test_notebook_structure.py](../../tests/test_notebook_structure.py) (`test_master_notebook_cell0_token_redactor_blocks_leaks`)
