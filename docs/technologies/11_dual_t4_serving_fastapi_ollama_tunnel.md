# Technology 11: Dual-T4 Inference Serving & Self-Hosted `Hermes` Integration

## Overview & Role in This Project
Trained `Aachal` (`Jev-LLM`) adapters can be served both **locally** (directly via `PeftModel` + `parse_jev_output`) and as a **live OpenAI-compatible remote endpoint on Kaggle `GPU T4 x2`** without paying for OpenRouter or TypeSafe commercial APIs (`OPENROUTER_API_KEY` / `TYPESAFE_API_KEY` eliminated).

---

## Serving Modes ([notebooks/02_kaggle_dual_t4_jev_server.ipynb](../../notebooks/02_kaggle_dual_t4_jev_server.ipynb))
1. **`SERVE_MODE = "peft_4bit"` (`FastAPI` + `Uvicorn`)**:
   - Loads `unsloth/Qwen3-14B-bnb-4bit` + `jev_best_adapter` across `cuda:0,1` (`device_map="balanced"`, `float16`, `sdpa`), exposing `/health` and `/v1/chat/completions`.
   - Protected by `JEV_API_KEY` bearer header passed exclusively through child process `env` (never embedded in server source or notebook logs).
2. **`SERVE_MODE = "ollama"`**:
   - Installs `zstd` + `Ollama` on `/kaggle/tmp/ollama_models` (avoiding `/kaggle/working`'s 20 GB cap), configures `OLLAMA_SCHED_SPREAD=1`, `OLLAMA_NUM_PARALLEL=1`, `OLLAMA_CONTEXT_LENGTH=8192`, and loads the Jev `Modelfile`.
3. **Cloudflare Quick Tunnel + Keep-Alive**:
   - Exposes `https://<random>.trycloudflare.com/v1` and runs a 120s health loop (6-hour window).

---

## Zero-Commercial-Key Hermes Compaction Adapter ([src/hermes_adapter/compaction_replay.py](../../src/hermes_adapter/compaction_replay.py))
- Reuses deterministic compaction mechanics from `Hermes/evals/compaction/jev_arm.py` (`estimate_tokens`, `abridge`, `collect_tool_calls`, `fit_compaction_state`).
- Routes `evaluate_compaction_with_jev_model(...)` directly into `call_self_hosted_jev(...)` against your own OpenAI-compatible `Jev-LLM` endpoint or local Python callable, validating outputs strictly through `parse_jev_output(..., "noul")`.

---

## Exact Repository Implementation
- [notebooks/02_kaggle_dual_t4_jev_server.ipynb](../../notebooks/02_kaggle_dual_t4_jev_server.ipynb)
- [src/hermes_adapter/compaction_replay.py](../../src/hermes_adapter/compaction_replay.py)
- [tests/test_hermes_compaction_and_kaggle.py](../../tests/test_hermes_compaction_and_kaggle.py)
