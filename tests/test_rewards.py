"""Tests for RLCD proper scoring rule rewards and GRPO reward batching."""

import json

from src.calibration.rewards import (
    brier_reward,
    compute_jev_rlcd_reward,
    grpo_jev_reward_func,
    log_score_reward,
)


def test_proper_scoring_rewards_penalize_collapse_and_errors():
    assert brier_reward(0.95, 1.0) > brier_reward(0.20, 1.0)
    assert log_score_reward(0.90, 1.0) > log_score_reward(0.10, 1.0)

    # Malformed JSON -> hard -1.0 penalty
    assert compute_jev_rlcd_reward("not json at all", "noul", True) == -1.0

    good = json.dumps(
        {
            "primitive": "noul",
            "decision": True,
            "probability": 0.92,
            "evidence_anchors": ["SIG-4012"],
            "rationale": "Preserves exact error identifier SIG-4012.",
        }
    )
    collapsed = json.dumps(
        {
            "primitive": "noul",
            "decision": False,
            "probability": 0.18,
            "evidence_anchors": [],
            "rationale": "Dropped.",
        }
    )
    r_good = compute_jev_rlcd_reward(
        good, "noul", True, source_context="Found identifier SIG-4012 in trace."
    )
    r_bad = compute_jev_rlcd_reward(
        collapsed, "noul", True, source_context="Found identifier SIG-4012 in trace."
    )
    assert r_good > 0.95
    assert r_good > r_bad


def test_grpo_batch_reward_func():
    c1 = json.dumps(
        {
            "primitive": "choice",
            "choice": "strong",
            "confidence": 0.85,
            "alternatives_probs": {"fast": 0.05, "strong": 0.85, "reasoning": 0.10},
            "rationale": "Multi-file change.",
        }
    )
    c2 = json.dumps(
        {
            "primitive": "noul",
            "decision": False,
            "probability": 0.05,
            "evidence_anchors": ["pytest"],
            "rationale": "Safe read-only pytest run.",
        }
    )
    rewards = grpo_jev_reward_func(
        completions=[
            [{"role": "assistant", "content": c1}],
            [{"role": "assistant", "content": c2}],
        ],
        primitive=["choice", "noul"],
        ground_truth_label=[json.dumps("strong"), json.dumps(False)],
        context_state=["Refactor 4 files", "pytest tests/"],
        valid_choices=[["fast", "strong", "reasoning"], []],
    )
    assert len(rewards) == 2
    assert rewards[0] > 0.80
    assert rewards[1] > 0.90
