"""Tests for YAML configuration loading and Kaggle T4 safety validators."""

import pytest

from src.utils.config import (
    HardwareConfig,
    load_dataset_config,
    load_evaluation_config,
    load_model_config,
    load_training_config,
)


def test_load_all_configs():
    model_cfg = load_model_config("configs/model.yaml")
    ds_cfg = load_dataset_config("configs/dataset.yaml")
    train_cfg = load_training_config("configs/training.yaml")
    eval_cfg = load_evaluation_config("configs/evaluation.yaml")

    assert model_cfg.active_tier == "tier1_32b"
    assert model_cfg.hardware.torch_dtype == "float16"
    assert model_cfg.hardware.device_map == "balanced"
    assert model_cfg.quantization.load_in_4bit is True
    assert train_cfg["training"]["sft"]["fp16"] is True
    assert train_cfg["training"]["sft"]["bf16"] is False
    assert ds_cfg.dataset.group_by_field == "lineage_id"
    assert eval_cfg.convergence_gates.max_ece <= 0.05


def test_t4_blocks_flash_attention_2():
    with pytest.raises(ValueError, match="flash_attention_2"):
        HardwareConfig(attn_implementation="flash_attention_2")
