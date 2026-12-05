# Technology 02: Dual-T4 Multi-GPU Orchestration (`accelerate` + NCCL Guards)

## Overview & Role in This Project
Kaggle's `GPU T4 x2` provides two separate **NVIDIA Tesla T4 (`sm_75`, `14.56 GiB` usable VRAM each)** cards over PCIe **without NVLink or P2P memory access**, plus **no hardware `bf16` tensor cores** and **no FlashAttention-2**. Naive single-GPU loading OOMs, and naive multi-GPU defaults hang or crash across processes.

---

## Mandatory Hardware & Pre-Import Guards (Cell 0)
Set strictly **before** importing `torch`, `transformers`, or `accelerate`:
- `NCCL_P2P_DISABLE=1` and `NCCL_IB_DISABLE=1`: Disables peer-to-peer GPU memory transfers that hang/segfault on Kaggle's virtualized Dual-T4 PCIe topology.
- `CUDA_VISIBLE_DEVICES=0,1` & `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`: Exposes both T4s and reduces CUDA allocator fragmentation.
- `attn_implementation="sdpa"`, `torch_dtype=torch.float16`: Forces Turing-compatible scaled dot-product attention (`sm_75`).
- Storage isolation: `HF_HOME=/kaggle/tmp/hf_cache` and `TMP_CKPT_DIR=/kaggle/tmp/trainer_ckpts` keep bulky base downloads & optimizer states out of `/kaggle/working`'s strict 20 GB commit quota.

---

## Custom Head-on-`cuda:0` Device Mapping (`build_cuda0_head_device_map`)
Using `accelerate.init_empty_weights()` on `AutoConfig` (`0 bytes` RAM), `build_cuda0_head_device_map(cfg)` assigns:
- **`cuda:0`**: `model.embed_tokens`, `model.rotary_emb`, `model.norm`, `lm_head`, and the first **20%** of transformer blocks (`model.layers.0 .. cut-1`)
- **`cuda:1`**: Remaining **80%** of transformer blocks (`model.layers.cut .. N-1`)

**Why 20% / 80% Split?** `prepare_model_for_kbit_training` upcasts `embed_tokens` + `lm_head` to `float32` (`~6.2 GB` combined on `Qwen3-14B`). Placing only 20% of 4-bit layers on `cuda:0` keeps measured footprint balanced (`7.17 GB` on `cuda:0`, `5.47 GB` on `cuda:1` on `Qwen3-14B`) while ensuring **`outputs.logits` always returns on `cuda:0`**.

---

## Explicit VRAM Release (`Version 1` Fix)
In `Version 1`, calling `free_model_memory(b_model)` left `b_model` referenced in notebook `globals()`, leaking `8.02 GB` on `cuda:0` and crashing Stage A. Fixed by:
- Explicit `del b_model` / `del sft_trainer, sft_model, base_m` in caller scopes, AND
- `free_model_memory(*objs, global_names=(...))` clearing `globals()`, running `gc.collect()` twice, calling `torch.cuda.empty_cache()` + `torch.cuda.ipc_collect()`, and logging `[After Cleanup]` (`0.01 GB` verified in `Version 2–4`).

---

## Exact Repository Implementation
- [scripts/generate_notebooks.py](../../scripts/generate_notebooks.py): Cell 0 guards, `build_cuda0_head_device_map`, `free_model_memory`, `_print_vram`
- [src/utils/config.py](../../src/utils/config.py) & [tests/test_config.py](../../tests/test_config.py): Validates `bf16=False` and blocks `flash_attention_2` on Turing `sm_75`
