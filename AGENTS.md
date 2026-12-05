# Workspace Rules — Tuning LLM to Jev

@[Master Agent Specification](Agent.md)

## Quick Antigravity Guardrails
1. **EGM Workflow**: Use `.agents/plugins/egm/` (`egm-brainstorm` -> `egm-draft` -> `egm-review` -> `egm-resolve`) for specs and Kaggle notebooks. Always run fresh-context Goldfish review before multi-session GPU runs.
2. **Kaggle Dual-T4 (`GPU T4 x2`, 30 GB VRAM)**:
   - Pre-import env: `NCCL_P2P_DISABLE=1`, `NCCL_IB_DISABLE=1`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
   - Precision: `fp16=True` (`bf16=False`), `bnb_4bit_compute_dtype=torch.float16`, `sdpa`/`eager` attention (NO FlashAttention-2).
   - Heavy models (14B–32B): 4-bit NF4 + `device_map="balanced"` + `gradient_checkpointing` + `paged_adamw_8bit`.
   - Storage: `HF_HOME=/kaggle/tmp/hf_cache` and `OLLAMA_MODELS=/kaggle/tmp/ollama_models` (avoid filling 20 GB `/kaggle/working` Commit cap); keep only LoRA checkpoints (`save_total_limit=2`) + private HF Hub sync.
3. **Resumable "Run Until Jev" Loop**: Auto-resume from `/kaggle/working/checkpoints` or HF Hub and check convergence gates (`ECE`, `Brier`, `Macro F1`, `JSON Validity`) after every cycle.
4. **Reference Repos**:
   - Dual-T4 Ollama/Tunnel serving, EGM & Jev evals: `C:\Users\roari\Downloads\AI Projects\Hermes`
   - Modular QLoRA pipeline, Pydantic schemas, YAML configs: `C:\Users\roari\Downloads\AI Projects\Fine Tunning LLM`
5. **No Secret Leaks**: Use Kaggle `UserSecretsClient` in notebooks and gitignored `.env` locally.
