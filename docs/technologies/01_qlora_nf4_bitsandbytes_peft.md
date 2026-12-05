# Technology 01: 4-Bit NF4 Quantization & QLoRA (`bitsandbytes` + `peft`)

## Overview & Role in This Project
To fine-tune 14B–32B parameter open-weights LLMs inside **Kaggle's 29.2 GB Dual NVIDIA Tesla T4 VRAM**, weights cannot stay in 16-bit (`~28 GB` for 14B, `~64 GB` for 32B before optimizer/activations). **4-bit NormalFloat (`NF4`) Quantization** via `bitsandbytes` paired with **LoRA (`peft`)** compresses base weights ~4× while training lightweight float32 adapter matrices (`0.86%` of total parameters on `Qwen3-14B`).

---

## Architecture & Configuration Used
- **Base Quantized Models**:
  - Default 1-session tier (`tier3_14b`): `unsloth/Qwen3-14B-bnb-4bit` (`14,896,757,760` total params, `128,450,560` trainable LoRA params = `0.8623%`).
  - Heavy multi-session tier (`tier1_32b`): `unsloth/Qwen3-32B-bnb-4bit` (`0.8127%` trainable).
- **Quantization Spec**:
  - `load_in_4bit=True`, `bnb_4bit_quant_type="nf4"`, `bnb_4bit_use_double_quant=True`, `bnb_4bit_compute_dtype=torch.float16` (Turing `sm_75` rule — **never `bfloat16`**).
- **LoRA Target Coverage (`LORA_CONFIG_PARAMS`)**:
  - `r=32`, `lora_alpha=64`, `lora_dropout=0.05`, `bias="none"`, `task_type="CAUSAL_LM"`
  - Target modules: `["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]`
- **Optimizer**: `paged_adamw_8bit` (offloads optimizer page spikes to CPU RAM when GPU approaches capacity).

---

## Exact Repository Implementation
- [scripts/generate_notebooks.py](../../scripts/generate_notebooks.py): `LORA_CONFIG_PARAMS`, `load_clean_base_model`, `ensure_fp32_trainable_lora`
- [configs/model.yaml](../../configs/model.yaml) and [configs/training.yaml](../../configs/training.yaml): Tier definitions & LoRA config schema
- [notebooks/01_kaggle_t4_jev_master.ipynb](../../notebooks/01_kaggle_t4_jev_master.ipynb): Cell 2 & Cell 4

---

## Real Kaggle Bugs Solved
1. **Unintended `bfloat16` Metadata in Pre-Quantized Models (`Version 3`)**: `unsloth/Qwen3-14B-bnb-4bit` stores `bnb_4bit_compute_dtype: "bfloat16"` inside `config.json`, which triggered PyTorch `GradScaler` crashes on T4. Fixed in `load_clean_base_model` by coercing `cfg.torch_dtype`, `cfg.dtype`, `qc["bnb_4bit_compute_dtype"]`, and every `mod.weight.quant_state.dtype` to `torch.float16`.
2. **Trainable Parameter Dtype**: `ensure_fp32_trainable_lora(model)` keeps base 4-bit weights frozen (`float16` compute) while casting every trainable LoRA tensor (`requires_grad=True`) to `torch.float32`, asserting `bf16_left == 0` before training begins.
3. **29 GB CPU RAM Guard**: Exporting keeps the lightweight **245 MB PEFT adapter** (`adapter_model.safetensors`) instead of forcing an unnecessary full-precision merge inside Kaggle's 29 GB CPU host.
