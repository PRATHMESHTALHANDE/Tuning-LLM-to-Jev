---
name: kaggle-dual-t4-training
description: >-
  Run resumable QLoRA SFT, RLCD/GRPO calibration training, and Dual-T4 Ollama +
  Cloudflare Quick Tunnel serving on Kaggle GPU T4 x2 (2x 14.6 GB VRAM, 57.6 GB
  /kaggle/working scratch disk). Use when building or debugging Kaggle T4 notebooks.
---

# Kaggle Dual-T4 Training & Serving Skill

Use this skill when designing, modifying, or debugging Kaggle `GPU T4 x2` notebooks for training or serving `Jev-LLM`.

## 1. Hardware Invariants (NVIDIA Tesla T4, Turing `sm_75`)

1. **Precision**: T4 does **NOT** have native `bf16` tensor cores. Always configure:
   - `torch_dtype = torch.float16`
   - `bnb_4bit_compute_dtype = torch.float16`
   - `fp16 = True`, `bf16 = False` in `TrainingArguments` / `SFTConfig` / `GRPOConfig`
   - `attn_implementation = "sdpa"` (or `"eager"` — never FlashAttention-2)
2. **VRAM Budget (`GPU T4 x2` = ~29.2–30.0 GiB combined)**:
   - 7B–14B NF4 QLoRA + gradient checkpointing + `paged_adamw_8bit`: fits comfortably for training.
   - 32B `Q4_K_M` (~19.8 GB): fits across both T4s for **inference** via Ollama (`CUDA_VISIBLE_DEVICES="0,1"`, `OLLAMA_SCHED_SPREAD="1"`).
3. **Storage Budget (`/kaggle/working` = 20 GB Commit Cap vs `/kaggle/tmp`)**:
   - Redirect `HF_HOME`, `HF_DATASETS_CACHE`, `TORCH_HOME`, bulky trainer checkpoints, and `OLLAMA_MODELS` into `/kaggle/tmp/...` to avoid exhausting `/kaggle/working`'s 20 GB Commit quota.
   - Keep `save_total_limit = 2` and sync lightweight adapters + `training_state.json` to a private Hugging Face Hub repo.

## 2. Multi-Session Resumable Training Pattern

Kaggle sessions time out (`9h` interactive / `12h` commit). Every training notebook must:
1. Check for existing `checkpoint-*` folders in `/kaggle/tmp/checkpoints/` or `/kaggle/working/checkpoints/` (or pull from private HF Hub).
2. Cast trainable LoRA weights to `torch.float32` when resuming under `fp16=True` `GradScaler`.
3. Save LoRA adapter + optimizer/scheduler state every `save_steps` (e.g., every 50–100 steps) and stop cleanly before `MAX_SESSION_MINUTES` via a Watchdog callback.
4. Run a validation/calibration check at the end of each cycle (`ECE`, `Brier`, `Macro F1`, `JSON Validity`) and print clear resume instructions if the convergence gate has not yet passed.

## 3. Dual-T4 Ollama + Cloudflare Quick Tunnel Pattern (from Hermes)

When serving the trained GGUF/PEFT model on Kaggle `GPU T4 x2`:
1. Install `zstd` (`apt-get install -y zstd wget curl procps`) before installing Ollama.
2. Start `ollama serve` with `CUDA_VISIBLE_DEVICES="0,1"`, `OLLAMA_MODELS="/kaggle/tmp/ollama_models"`, `OLLAMA_SCHED_SPREAD="1"`, `OLLAMA_NUM_PARALLEL="1"`, `OLLAMA_KEEP_ALIVE="-1"`.
3. Expose port `11434` via `cloudflared tunnel --url http://127.0.0.1:11434` (zero static credentials).
4. Run a 120s keep-alive loop hitting `http://127.0.0.1:11434/api/tags`.
