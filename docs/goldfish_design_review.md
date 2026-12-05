# Goldfish Design Review: Jev-LLM on Kaggle Dual-T4 (`GPU T4 x2`)

**Audited Artifacts**:
- `docs/architecture-spec.md`
- `notebooks/01_kaggle_t4_jev_master.ipynb`
- `notebooks/02_kaggle_dual_t4_jev_server.ipynb`

**Verdict**: **NO-GO for Kaggle GPU run** until the 6 **Blockers** below are resolved.

---

## Blockers (Must Fix Before Kaggle Run)

### B1. Arrow Type Crash in `grpo_train_ds` (`Dataset.from_list` on Mixed-Type `ground_truth_label`)
- `build_jev_corpus` assigns `bool` (`noul`), `str` (`choice`), and `float` (`score`) to `ground_truth_label`. PyArrow raises `ArrowInvalid` on mixed-type columns.
- **Fix**: Serialize `ground_truth_label` as JSON string (`json.dumps(...)`) in `to_grpo_rows` and decode inside `grpo_jev_reward_func`.

### B2. In-Place `base_model` Mutation & Double/Triple PEFT Wrapping Across Cells 5 -> 6 -> 7
- `get_peft_model(base_model, lora_cfg)` mutates `base_model` in-place; Cell 6 and Cell 7 wrap it again via `PeftModel.from_pretrained`, and dead trainers/optimizers are never freed.
- **Fix**: Unload/delete trainers (`sft_model.unload()`, `del`, `gc.collect()`, `torch.cuda.empty_cache()`) or reload clean base model per stage.

### B3. `fp16=True` + `GradScaler` Crash (`Attempting to unscale FP16 gradients`)
- Reloaded `PeftModel` adapters in `float16` crash `GradScaler` on `fp16=True`.
- **Fix**: Cast all trainable LoRA params (`p.requires_grad`) explicitly to `torch.float32` after both `get_peft_model` and `PeftModel.from_pretrained`.

### B4. `GRPOTrainer` `generation_batch_size` Divisibility Crash & Tier-1/2 `cuda:1` OOM
- `per_device_train_batch_size=1` with `num_generations=2/4` fails TRL's `generation_batch_size % num_generations == 0` check.
- `device_map="balanced"` places `lm_head` (`151,936` vocab) + loss on `cuda:1` with tight headroom on 32B.
- **Fix**: Set `steps_per_generation=TIER_CFG["grpo_num_generations"]`, restrict `GRPOTrainer` to Tier 3 (`14B`) / Tier 2 (`24B` with `num_generations=2`), keep Tier 1 (`32B`) on `DPOTrainer` (`precompute_ref_log_probs=True`, `max_length=1024`, `max_memory={0: "13GiB", 1: "11GiB"}`), and skip passing a redundant `BitsAndBytesConfig` for `*-bnb-4bit` pre-quantized repos.

### B5. Cross-Session HF Hub Collision & `/kaggle/working` 20 GB Cap
- `SFTConfig` and `DPOConfig`/`GRPOConfig` push checkpoints to the same repo root; `upload_folder(CKPT_DIR)` pushes multi-GB `optimizer.pt` files.
- **Fix**: Store bulky trainer checkpoints in `/kaggle/tmp/checkpoints`, sync lightweight adapters + `training_state.json` + stage-scoped checkpoints (`stage_a/` vs `stage_b/`) immediately on save.

### B6. Serving Notebook (`02`) Violates 20 GB `/kaggle/working` Cap & Lacks 32B Bridge
- `OLLAMA_MODELS=/kaggle/working/ollama_models` + `qwen3:32b` (`~20.2 GB`) breaches `/kaggle/working` 20 GB commit cap; `OLLAMA_NUM_PARALLEL=1` missing for 16K ctx; Cell 8 skips 32B merge without a LoRA-to-GGUF export bridge.
- **Fix**: Move `OLLAMA_MODELS` to `/kaggle/tmp/ollama_models`, set `OLLAMA_NUM_PARALLEL=1` & `OLLAMA_MAX_LOADED_MODELS=1`, and provide `llama.cpp convert_lora_to_gguf.py` export for 32B adapters (and/or vLLM/PEFT serving option in Notebook 02).

---

## Major Deficiencies

- **M1**: 24 static templates cause memorization; need parameterized/disjoint eval templates, optional HF dataset blending (`EXTRA_HF_DATASET_ID`), and non-strawman DPO negative pairs.
- **M2**: Hardcoded `num_train_epochs=1` in Stage B causes 0-step infinite resume loop on session 2; Cell 7 needs batched inference (`batch_size=8`) + watchdog guard.
- **M3**: Convergence gate ignored `ChoiceOutput` confidence calibration and `ScoreOutput` MAE.
- **M4**: Unauthenticated public tunnel notice, unused `EXTRA_HF_DATASET_ID`, unquantized Tier-2 `Mistral-Small-24B` download size.

## Nits
- Avoid duplicate/deprecated TRL kwargs (`max_length` vs `max_seq_length`, `processing_class` vs `tokenizer`) via explicit priority selection.
- Use `TIER_CFG` base tag in `Modelfile` instead of hardcoding `qwen3:32b`.
- Close `matplotlib` figures (`plt.close(fig)`) and subprocess log file handles; replace `!` magics in Notebook 02 with `subprocess.run`.
- Enable `HF_HUB_ENABLE_HF_TRANSFER=1` when `hf_transfer` is available.
