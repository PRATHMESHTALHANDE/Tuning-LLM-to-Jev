# Goldfish Implementation-Readiness Review: Jev-LLM

**Audited Artifacts**:
- `notebooks/01_kaggle_t4_jev_master.ipynb`
- `scripts/generate_notebooks.py`
- `src/calibration/rewards.py`
- `src/calibration/metrics.py`

**Verdict**: **NO-GO until Blockers 1–6 and Major findings 7–11 are resolved.**

---

## Blockers
1. **Cell 3 (`grpo_train_ds`) PyArrow Crash**: `to_grpo_rows` mixes `bool`, `str`, `float` in `ground_truth_label`, crashing `Dataset.from_list` with `ArrowInvalid`. Fix: JSON-serialize `ground_truth_label` as `str` and decode in `grpo_jev_reward_func`.
2. **In-Place `base_model` Mutation Across Cells 5 -> 6 -> 7**: `get_peft_model` mutates `base_model` in-place while leaving `isinstance(base_model, PeftModel) == False`, causing double/triple LoRA wrapping and breaking `DPOTrainer(ref_model=None)`. Fix: track single `active_model`, `unload()`/`del` + `gc.collect()` + `torch.cuda.empty_cache()` between stages.
3. **Stage B Cycle 2+ Zero-Step Resume Loop**: Fixed `num_train_epochs=1` in `RLCD_OUT_DIR` causes Cycle 2+ to resume at 100% of Epoch 1 and run 0 steps. Fix: cycle-scoped checkpoint directory or `num_train_epochs = cycle + 1`.
4. **Cell 1 Version-Blind Dependency Check**: `importlib.import_module` skips upgrading Kaggle's stale pre-installed `transformers`/`trl`. Fix: check `importlib.metadata.version` against minimum specifiers (`transformers>=4.51.0`, `trl>=0.17.0`).
5. **`unsloth/Qwen3-32B-bnb-4bit` `bf16` Residue & `cuda:1` `lm_head` fp32 OOM**: Unsloth `bnb-4bit` `config.json` contains `bfloat16` dtype fields; `prepare_model_for_kbit_training` upcasts `lm_head` (~3.1 GB) onto `cuda:1`. Fix: cast any residual `bf16` tensors to `fp16`/`fp32`, cast trainable LoRA params to `fp32` for `GradScaler`, and set `max_memory={0: "13.5GiB", 1: "11.0GiB"}`.
6. **Watchdog -> Cell 7 Unbounded Eval Timeout & Hub Sync Mismatch**: Running 240 sequential 32B generations after Watchdog stops Cell 5/6 breaches Kaggle's 9h limit; Trainer `push_to_hub` collides at repo root without `hub_private_repo=True`. Fix: skip Cell 7 eval when near timeout, store heavy trainer checkpoints in `/kaggle/tmp/checkpoints`, sync adapters + `training_state.json` to private stage-scoped Hub paths.

## Major & Minor Findings
7. Fix `/kaggle/tmp` fallback (never fall back to `WORK_ROOT / "tmp"` on Kaggle).
8. Fix `GRPOConfig` `steps_per_generation` / `per_device_train_batch_size` divisibility (`trl>=0.17.0`), `padding_side="left"`, and `use_reentrant=False`.
9. Pass `enable_thinking=(rec.mode == "system_two")` in `apply_chat_template` so Qwen3 doesn't exhaust `max_new_tokens` inside `<think>` on System-1 prompts.
10. Pass single canonical TRL kwarg (`processing_class` or `tokenizer`, `max_length` or `max_seq_length`).
11. Sync `rewards.py` vs Cell 3 (`ChoiceOutput` non-empty `alternatives_probs` & `ScoreOutput` `_anchor_bonus`), add `ScoreOutput` MAE + `ChoiceOutput` ECE to Cell 7, wire `EXTRA_HF_DATASET_ID`, fix `Modelfile` base tag & Cell 8 RAM cleanup, and include `score` in Cell 9 probes.
