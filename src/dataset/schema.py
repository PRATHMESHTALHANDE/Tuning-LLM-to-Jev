"""Strict Pydantic v2 schemas for Jev typed decisions and dataset records."""

from __future__ import annotations

from typing import Dict, List, Literal, Optional, Union

from pydantic import BaseModel, Field, model_validator

PrimitiveType = Literal["noul", "choice", "score"]
TaskDomain = Literal[
    "noul_safety_gate",
    "noul_compaction_keep",
    "choice_routing",
    "score_governance",
    "reasoning_retention",
]


class NoulOutput(BaseModel):
    """Calibrated boolean decision primitive."""

    primitive: Literal["noul"] = "noul"
    decision: bool
    probability: float = Field(ge=0.0, le=1.0)
    evidence_anchors: List[str] = Field(default_factory=list)
    rationale: str = Field(min_length=1, max_length=600)

    @model_validator(mode="after")
    def decision_matches_probability(self) -> "NoulOutput":
        # Allow threshold boundary 0.50 to map cleanly while flagging contradictions
        if self.decision and self.probability < 0.50:
            raise ValueError(
                f"Inconsistent noul output: decision=True with probability={self.probability} < 0.50"
            )
        if not self.decision and self.probability >= 0.50:
            raise ValueError(
                f"Inconsistent noul output: decision=False with probability={self.probability} >= 0.50"
            )
        return self


class ChoiceOutput(BaseModel):
    """Calibrated categorical routing/triage decision primitive."""

    primitive: Literal["choice"] = "choice"
    choice: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    alternatives_probs: Dict[str, float] = Field(default_factory=dict)
    rationale: str = Field(min_length=1, max_length=600)

    @model_validator(mode="after")
    def validate_probability_distribution(self) -> "ChoiceOutput":
        if self.alternatives_probs:
            for k, v in self.alternatives_probs.items():
                if not (0.0 <= v <= 1.0):
                    raise ValueError(f"Probability for '{k}' out of [0,1]: {v}")
            total = sum(self.alternatives_probs.values())
            if abs(total - 1.0) > 0.02:
                raise ValueError(f"alternatives_probs must sum to 1.0 (+/-0.02), got {total:.4f}")
            if self.choice not in self.alternatives_probs:
                raise ValueError(f"Selected choice '{self.choice}' missing from alternatives_probs")
            if abs(self.confidence - self.alternatives_probs[self.choice]) > 0.02:
                raise ValueError(
                    f"confidence={self.confidence} diverges from alternatives_probs[{self.choice}]={self.alternatives_probs[self.choice]}"
                )
        return self


class ScoreOutput(BaseModel):
    """Calibrated continuous quality/impact scoring primitive."""

    primitive: Literal["score"] = "score"
    score: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    evidence_anchors: List[str] = Field(default_factory=list)
    rationale: str = Field(min_length=1, max_length=600)


JevOutputUnion = Union[NoulOutput, ChoiceOutput, ScoreOutput]


class JevRecord(BaseModel):
    """Canonical dataset record with strict lineage tracking for zero-leakage splits."""

    id: str = Field(min_length=1)
    lineage_id: str = Field(min_length=1)
    task_domain: TaskDomain
    primitive: PrimitiveType
    mode: Literal["system_one", "system_two"] = "system_one"
    system_prompt: str = Field(min_length=1)
    context_state: str = Field(min_length=1)
    question: str = Field(min_length=1)
    valid_choices: List[str] = Field(default_factory=list)
    target_output: JevOutputUnion
    ground_truth_prob: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    ground_truth_label: Optional[Union[bool, str, float]] = None
    source: str = "synthetic_jev_v1"

    @model_validator(mode="after")
    def validate_primitive_consistency(self) -> "JevRecord":
        if self.target_output.primitive != self.primitive:
            raise ValueError(
                f"Record primitive '{self.primitive}' != target '{self.target_output.primitive}'"
            )
        if self.primitive == "choice":
            if not self.valid_choices:
                raise ValueError("ChoiceRecord must define non-empty valid_choices.")
            assert isinstance(self.target_output, ChoiceOutput)
            if self.target_output.choice not in self.valid_choices:
                raise ValueError(
                    f"Target choice '{self.target_output.choice}' not in valid_choices={self.valid_choices}"
                )
        return self
