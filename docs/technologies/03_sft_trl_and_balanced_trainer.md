# Technology 03: Supervised Fine-Tuning (`trl` `SFTTrainer` + `_BalancedSFTTrainer`)

## Overview & Role in This Project
**Stage A (SFT)** teaches `Qwen3-14B` Jev's exact structured JSON schemas (`noul`, `choice`, `score`), evidence anchor grounding, and System-1 (`/no_think`) vs. System-2 (`enable_thinking=True`) formatting before calibration reinforcement begins. On `Version 4`, Stage A ran for `2 epochs` over `2,400` training samples (`~2.6 hours`), raising valid JSON compliance from **`0.0%` -> `98.67%`**.

---

## `_BalancedSFTTrainer` & Precision Alignment
When `device_map="balanced"` splits layers across two GPUs, standard `trl.SFTTrainer.compute_loss` (`trl >= 0.17`) crashes with `RuntimeError: Expected all tensors to be on the same device, cuda:1 and cuda:0` because `per_token_loss` sits on the `lm_head` GPU while `num_tokens` sits on `args.device`. Additionally, `fp16=True` invokes `GradScaler.unscale_`, which fails if any `bfloat16` metadata enters.

`_BalancedSFTTrainer(SFTTrainer)` solves both cleanly:
1. Sets `self.model_accepts_loss_kwargs = False` so `transformers.Trainer` performs standard gradient-accumulation division cleanly across versions.
2. Wraps forward pass in `torch.amp.autocast("cuda", dtype=torch.float16)` while setting `fp16=False, bf16=False` in `SFTConfig` (no `GradScaler` crash, FP32 LoRA updates).
3. Computes shifted causal-LM `cross_entropy(shift_logits.float(), shift_labels.to(shift_logits.device), ignore_index=-100)` and moves scalar `loss.to(self.args.device)`.

---

## Chat Rendering & Hyperparameters
- **Chat Formatter (`render_chat`)**: Calls `tokenizer.apply_chat_template(..., enable_thinking=(mode == "system_two"))` with `TypeError` fallback for non-thinking chat models (Mistral/Gemma).
- **Stage A Hyperparameters (`tier3_14b`)**:
  - `num_train_epochs=2`, `per_device_train_batch_size=2`, `gradient_accumulation_steps=8` (effective batch `16`), `learning_rate=1e-4` (`cosine`, `warmup_ratio=0.05`, `weight_decay=0.01`, `max_grad_norm=0.3`), `max_length=2048`.
  - Checkpoint resume: `get_last_checkpoint(SFT_OUT_DIR)` + `SessionWatchdogCallback(MAX_SESSION_MINUTES=330)`.
  - API compatibility helper: `_pick_trl_kwargs(...)` inspects live constructor signatures (`processing_class` vs `tokenizer`, `max_length` vs `max_seq_length`).

---

## Exact Repository Implementation
- [scripts/generate_notebooks.py](../../scripts/generate_notebooks.py): `_BalancedSFTTrainer`, `_pick_trl_kwargs`, `SessionWatchdogCallback`, `render_chat`
- [configs/training.yaml](../../configs/training.yaml)
