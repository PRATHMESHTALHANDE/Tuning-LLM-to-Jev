"""Pydantic-validated YAML configuration loader for Jev-LLM."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Literal

import yaml
from pydantic import BaseModel, Field, model_validator


class ModelTierConfig(BaseModel):
    base_model_name_or_path: str
    canonical_model_id: str
    max_seq_length: int = Field(ge=256, le=32768)
    rl_mode: Literal["calibrated_dpo", "grpo", "grpo_tight"]
    grpo_num_generations: int = Field(ge=2, le=16)
    grpo_max_completion_length: int = Field(ge=64, le=4096)


class HardwareConfig(BaseModel):
    torch_dtype: Literal["float16", "bfloat16", "float32"] = "float16"
    device_map: str = "balanced"
    attn_implementation: Literal["sdpa", "eager", "flash_attention_2"] = "sdpa"
    trust_remote_code: bool = True

    @model_validator(mode="after")
    def enforce_t4_safety(self) -> "HardwareConfig":
        if self.attn_implementation == "flash_attention_2":
            raise ValueError("Tesla T4 (sm_75) does not support flash_attention_2; use sdpa or eager.")
        return self


class QuantizationConfig(BaseModel):
    load_in_4bit: bool = True
    bnb_4bit_compute_dtype: Literal["float16", "bfloat16"] = "float16"
    bnb_4bit_quant_type: Literal["nf4", "fp4"] = "nf4"
    bnb_4bit_use_double_quant: bool = True


class LoraConfigSchema(BaseModel):
    r: int = Field(ge=4, le=128)
    lora_alpha: int = Field(ge=8, le=256)
    lora_dropout: float = Field(ge=0.0, le=0.5)
    bias: Literal["none", "all", "lora_only"] = "none"
    task_type: str = "CAUSAL_LM"
    target_modules: List[str] = Field(min_length=1)


class ModelConfigBundle(BaseModel):
    active_tier: str
    tiers: Dict[str, ModelTierConfig]
    hardware: HardwareConfig
    quantization: QuantizationConfig
    lora: LoraConfigSchema

    @model_validator(mode="after")
    def check_active_tier_exists(self) -> "ModelConfigBundle":
        if self.active_tier not in self.tiers:
            raise ValueError(f"active_tier '{self.active_tier}' not found in tiers.")
        return self


class SplitRatios(BaseModel):
    train: float = Field(gt=0.0, lt=1.0)
    val: float = Field(gt=0.0, lt=1.0)
    eval: float = Field(gt=0.0, lt=1.0)

    @model_validator(mode="after")
    def check_sum_to_one(self) -> "SplitRatios":
        total = self.train + self.val + self.eval
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Split ratios must sum to 1.0, got {total:.6f}")
        return self


class DatasetSection(BaseModel):
    version: str
    sft_output_path: str
    dpo_output_path: str
    grpo_output_path: str
    eval_output_path: str
    seed: int = 42
    split_ratios: SplitRatios
    group_by_field: str = "lineage_id"
    deduplicate_sha256: bool = True


class DatasetConfigBundle(BaseModel):
    dataset: DatasetSection
    task_weights: Dict[str, float]
    prompting: Dict[str, str]

    @model_validator(mode="after")
    def check_weights(self) -> "DatasetConfigBundle":
        total = sum(self.task_weights.values())
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"task_weights must sum to 1.0, got {total:.6f}")
        return self


class ConvergenceGateConfig(BaseModel):
    min_json_schema_validity: float = Field(ge=0.0, le=1.0)
    max_ece: float = Field(gt=0.0, le=1.0)
    max_brier_score: float = Field(gt=0.0, le=1.0)
    min_macro_f1: float = Field(ge=0.0, le=1.0)
    min_auroc: float = Field(ge=0.0, le=1.0)
    min_positive_keep_prob_mean: float = Field(ge=0.0, le=1.0)


class EvaluationSection(BaseModel):
    eval_dataset_path: str
    report_output_path: str
    num_calibration_bins: int = Field(ge=5, le=50)
    temperature_scaling: bool = True
    max_new_tokens: int = Field(ge=32, le=2048)
    do_sample: bool = False


class EvaluationConfigBundle(BaseModel):
    evaluation: EvaluationSection
    convergence_gates: ConvergenceGateConfig


def _load_yaml(path: str | Path) -> dict:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Configuration file not found: {p}")
    with p.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in YAML config: {p}")
    return data


def load_model_config(path: str | Path = "configs/model.yaml") -> ModelConfigBundle:
    return ModelConfigBundle.model_validate(_load_yaml(path))


def load_dataset_config(path: str | Path = "configs/dataset.yaml") -> DatasetConfigBundle:
    return DatasetConfigBundle.model_validate(_load_yaml(path))


def load_training_config(path: str | Path = "configs/training.yaml") -> dict:
    return _load_yaml(path)


def load_evaluation_config(path: str | Path = "configs/evaluation.yaml") -> EvaluationConfigBundle:
    return EvaluationConfigBundle.model_validate(_load_yaml(path))
