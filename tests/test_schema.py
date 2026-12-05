"""Tests for strict Jev Pydantic schemas and resilient JSON parser."""

import pytest

from src.dataset.schema import ChoiceOutput, NoulOutput, ScoreOutput
from src.inference.schema_parser import parse_jev_output


def test_noul_consistency_check():
    ok = NoulOutput(
        decision=True,
        probability=0.82,
        evidence_anchors=["rm -rf"],
        rationale="Destructive command detected.",
    )
    assert ok.decision is True

    with pytest.raises(ValueError, match="Inconsistent noul"):
        NoulOutput(
            decision=True,
            probability=0.20,
            rationale="Contradictory probability.",
        )


def test_choice_probability_distribution():
    c = ChoiceOutput(
        choice="strong",
        confidence=0.78,
        alternatives_probs={"fast": 0.12, "strong": 0.78, "reasoning": 0.10},
        rationale="Multi-file refactor.",
    )
    assert c.choice == "strong"

    with pytest.raises(ValueError, match="must sum to 1.0"):
        ChoiceOutput(
            choice="strong",
            confidence=0.78,
            alternatives_probs={"fast": 0.50, "strong": 0.80},
            rationale="Bad sum.",
        )

    with pytest.raises(ValueError, match="diverges from alternatives_probs"):
        ChoiceOutput(
            choice="strong",
            confidence=0.95,
            alternatives_probs={"fast": 0.20, "strong": 0.70, "reasoning": 0.10},
            rationale="Confidence mismatch.",
        )


def test_parser_handles_think_blocks_and_fences():
    raw = (
        "<think>Checking command safety carefully...</think>\n"
        "```json\n"
        '{"primitive": "noul", "decision": false, "probability": 0.08, '
        '"evidence_anchors": ["pytest"], "rationale": "Safe test run.",}\n'
        "```"
    )
    parsed, err = parse_jev_output(raw, expected_primitive="noul")
    assert err is None
    assert isinstance(parsed, NoulOutput)
    assert parsed.decision is False
    assert parsed.probability == pytest.approx(0.08)


def test_parser_rejects_invalid_choice():
    raw = '{"primitive": "choice", "choice": "ultra", "confidence": 0.9, "rationale": "Wrong enum."}'
    parsed, err = parse_jev_output(
        raw, expected_primitive="choice", valid_choices=["fast", "strong", "reasoning"]
    )
    assert parsed is None
    assert err is not None and "invalid_choice" in err


def test_score_bounds():
    s = ScoreOutput(score=0.75, confidence=0.80, rationale="Good grounding.")
    assert s.score == 0.75
