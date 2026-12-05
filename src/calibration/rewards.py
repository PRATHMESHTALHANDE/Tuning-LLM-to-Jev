"""Proper scoring rule rewards (RLCD) and calibrated preference pair builders."""

from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional, Sequence

from src.dataset.schema import ChoiceOutput, JevRecord, NoulOutput, PrimitiveType, ScoreOutput
from src.inference.schema_parser import parse_jev_output


def brier_reward(prob: float, target: float) -> float:
    """Strictly proper Brier score mapped to [0, 1] reward: 1 - (p - y)^2."""
    p = min(max(float(prob), 0.0), 1.0)
    y = min(max(float(target), 0.0), 1.0)
    return 1.0 - (p - y) ** 2


def log_score_reward(prob: float, target: float, eps: float = 0.02, clip_floor: float = -4.0) -> float:
    """Clipped log-score normalized to [0, 1]; strongly penalizes overconfident errors."""
    p = min(max(float(prob), eps), 1.0 - eps)
    y = min(max(float(target), 0.0), 1.0)
    ll = y * math.log(p) + (1.0 - y) * math.log(1.0 - p)
    ll_clipped = max(ll, clip_floor)
    return (ll_clipped - clip_floor) / abs(clip_floor)


def score_regression_reward(pred_score: float, target_score: float) -> float:
    """Bounded continuous score reward combining L1 and quadratic penalty in [0, 1]."""
    s = min(max(float(pred_score), 0.0), 1.0)
    y = min(max(float(target_score), 0.0), 1.0)
    err = abs(s - y)
    return max(0.0, 1.0 - err - 0.5 * (err**2))


def _decode_ground_truth(label: Any, expected_primitive: PrimitiveType) -> Any:
    """Safely decode JSON-serialized ground truth labels from PyArrow string columns."""
    if not isinstance(label, str):
        return label
    stripped = label.strip()
    try:
        decoded = json.loads(stripped)
        return decoded
    except json.JSONDecodeError:
        if expected_primitive == "choice":
            return stripped
        raise ValueError(f"Unable to decode ground_truth_label={label!r} for {expected_primitive}")


def compute_jev_rlcd_reward(
    raw_completion: str,
    expected_primitive: PrimitiveType,
    ground_truth_label: Any,
    source_context: str = "",
    valid_choices: Optional[List[str]] = None,
    brier_weight: float = 0.50,
    log_score_weight: float = 0.30,
    schema_weight: float = 0.20,
) -> float:
    """Compute a scalar RLCD proper-scoring-rule reward for one model completion.

    Returns a reward in [-1.0, 1.1]:
    - Malformed JSON / Pydantic violation / invalid choice -> -1.0
    - Valid output -> weighted combination of schema compliance, proper Brier reward,
      clipped log-score reward, and verbatim evidence-anchor bonus (+0.10 max).
    """
    parsed, err = parse_jev_output(
        raw_completion, expected_primitive=expected_primitive, valid_choices=valid_choices
    )
    if parsed is None or err is not None:
        return -1.0

    decoded_label = _decode_ground_truth(ground_truth_label, expected_primitive)
    schema_term = schema_weight

    if isinstance(parsed, NoulOutput):
        y = 1.0 if bool(decoded_label) else 0.0
        p = parsed.probability
        b_term = brier_weight * brier_reward(p, y)
        l_term = log_score_weight * log_score_reward(p, y)
        anchor_bonus = _anchor_bonus(parsed.evidence_anchors, source_context)
        return round(schema_term + b_term + l_term + anchor_bonus, 6)

    if isinstance(parsed, ChoiceOutput):
        target_choice = str(decoded_label)
        correct = 1.0 if parsed.choice == target_choice else 0.0
        if parsed.alternatives_probs:
            p_target = parsed.alternatives_probs.get(target_choice, 0.0)
        else:
            p_target = parsed.confidence if correct else max(0.0, 1.0 - parsed.confidence)
        b_term = brier_weight * brier_reward(p_target, 1.0)
        l_term = log_score_weight * log_score_reward(p_target, 1.0)
        return round(schema_term + b_term + l_term, 6)

    assert isinstance(parsed, ScoreOutput)
    y_score = float(decoded_label)
    reg = score_regression_reward(parsed.score, y_score)
    # Calibrate confidence to how accurate the score prediction actually is
    conf_target = 1.0 if abs(parsed.score - y_score) <= 0.15 else 0.0
    c_term = log_score_weight * brier_reward(parsed.confidence, conf_target)
    anchor_bonus = _anchor_bonus(parsed.evidence_anchors, source_context)
    return round(schema_term + brier_weight * reg + c_term + anchor_bonus, 6)


def _anchor_bonus(anchors: Sequence[str], source_context: str) -> float:
    if not anchors or not source_context:
        return 0.0
    ctx_lower = source_context.lower()
    hits = sum(1 for a in anchors if a.strip() and a.strip().lower() in ctx_lower)
    return 0.10 * (hits / len(anchors))


def grpo_jev_reward_func(completions: Sequence[Any], **kwargs: Any) -> List[float]:
    """TRL GRPOTrainer-compatible batch reward function.

    Expects dataset columns passed through kwargs:
    - primitive: list[str]
    - ground_truth_label: list[Any]
    - context_state: list[str]
    - valid_choices: list[list[str]]
    """
    primitives = kwargs["primitive"]
    labels = kwargs["ground_truth_label"]
    contexts = kwargs.get("context_state", [""] * len(completions))
    choices_list = kwargs.get("valid_choices", [None] * len(completions))

    rewards: List[float] = []
    for comp, prim, lbl, ctx, v_choices in zip(
        completions, primitives, labels, contexts, choices_list
    ):
        if isinstance(comp, list):
            # Conversational GRPO format: list of role/content dicts
            text = comp[-1].get("content", "") if comp else ""
        else:
            text = str(comp)
        rewards.append(
            compute_jev_rlcd_reward(
                raw_completion=text,
                expected_primitive=prim,
                ground_truth_label=lbl,
                source_context=ctx,
                valid_choices=v_choices,
            )
        )
    return rewards


def build_rejected_calibration_variant(record: JevRecord) -> str:
    """Create a realistic miscalibrated or collapsed negative response for Calibrated DPO."""
    target = record.target_output
    if isinstance(target, NoulOutput):
        # Simulate the Hermes SCORECARD collapse (p=0.18 on positive) or 0.99 overconfidence
        if target.decision:
            bad_payload = {
                "primitive": "noul",
                "decision": False,
                "probability": 0.18,
                "evidence_anchors": [],
                "rationale": "Collapsed low-probability drop ignoring key anchor context.",
            }
        else:
            bad_payload = {
                "primitive": "noul",
                "decision": True,
                "probability": 0.97,
                "evidence_anchors": [],
                "rationale": "Overconfident approval without validating risk cues.",
            }
        return json.dumps(bad_payload, ensure_ascii=False)

    if isinstance(target, ChoiceOutput):
        wrong_choices = [c for c in record.valid_choices if c != target.choice]
        wrong = wrong_choices[0] if wrong_choices else target.choice
        bad_payload = {
            "primitive": "choice",
            "choice": wrong,
            "confidence": 0.98,
            "alternatives_probs": {c: (0.98 if c == wrong else 0.02 / max(1, len(record.valid_choices) - 1)) for c in record.valid_choices},
            "rationale": "Overconfident misrouted tier selection.",
        }
        return json.dumps(bad_payload, ensure_ascii=False)

    assert isinstance(target, ScoreOutput)
    flipped_score = round(0.95 if target.score < 0.5 else 0.12, 2)
    bad_payload = {
        "primitive": "score",
        "score": flipped_score,
        "confidence": 0.99,
        "evidence_anchors": [],
        "rationale": "Extreme uncalibrated score assignment.",
    }
    return json.dumps(bad_payload, ensure_ascii=False)
