"""Resilient JSON extraction and Pydantic validation for Jev model outputs."""

from __future__ import annotations

import json
import re
from typing import List, Optional, Tuple

from pydantic import ValidationError

from src.dataset.schema import ChoiceOutput, JevOutputUnion, NoulOutput, PrimitiveType, ScoreOutput

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")


def strip_thinking_and_fences(raw_text: str) -> str:
    """Remove Qwen3 <think>...</think> blocks and markdown code fences."""
    cleaned = _THINK_BLOCK_RE.sub("", raw_text).strip()
    fence_match = _CODE_FENCE_RE.search(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    return cleaned


def extract_json_object(raw_text: str) -> Optional[dict]:
    """Extract the first valid JSON object from raw model output with minimal syntax repair."""
    cleaned = strip_thinking_and_fences(raw_text)
    candidates = [cleaned]

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidates.append(cleaned[start : end + 1])

    for cand in candidates:
        repaired = _TRAILING_COMMA_RE.sub(r"\1", cand)
        try:
            obj = json.loads(repaired)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


def parse_jev_output(
    raw_text: str,
    expected_primitive: PrimitiveType,
    valid_choices: Optional[List[str]] = None,
) -> Tuple[Optional[JevOutputUnion], Optional[str]]:
    """Parse and strictly validate raw LLM text into a typed Jev output primitive.

    Returns:
        (parsed_model, error_message)
    """
    payload = extract_json_object(raw_text)
    if payload is None:
        return None, "json_parse_error"

    model_cls = {
        "noul": NoulOutput,
        "choice": ChoiceOutput,
        "score": ScoreOutput,
    }[expected_primitive]

    try:
        parsed = model_cls.model_validate(payload)
    except ValidationError as exc:
        return None, f"schema_validation_error: {exc.error_count()} errors"

    if expected_primitive == "choice" and valid_choices:
        assert isinstance(parsed, ChoiceOutput)
        if parsed.choice not in valid_choices:
            return None, f"invalid_choice: '{parsed.choice}' not in {valid_choices}"

    return parsed, None
