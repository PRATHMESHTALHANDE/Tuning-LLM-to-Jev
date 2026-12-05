"""Hermes compaction state builder & self-hosted Jev-LLM replay evaluator.

Ported from Hermes/evals/compaction/jev_arm.py (state fitting, token estimation,
tool call extraction, and noul keep/drop questions) and re-targeted to any
self-hosted OpenAI-compatible Jev-LLM server (e.g. Dual-T4 Notebook 02) so
zero OPENROUTER_API_KEY or TYPESAFE_API_KEY is required.
"""

from __future__ import annotations

import json
import math
import re
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from src.dataset.schema import NoulOutput
from src.inference.schema_parser import parse_jev_output

STATE_CONTEXT = (
    "A coding assistant conversation is being compacted to free context. `history` is the "
    "whole conversation so far, oldest first; tool outputs are replaced by a short `result` "
    "note and long texts may be abridged. Each question asks whether one tool call, or the "
    "full output of that call, still needs to stay in the history verbatim."
)
INPUT_CHARS = (1000, 200, 60)
TEXT_HEAD = 400
TEXT_TAIL = 150

_TOKEN_PIECES = re.compile(r"[A-Za-z]+|\d+|[^\sA-Za-z\d]")


def estimate_tokens(text: str) -> int:
    """Tokenizer-free estimate matching Hermes jev_arm.py."""
    tokens = 0.0
    for piece in _TOKEN_PIECES.findall(text):
        c = piece[0]
        if c.isdigit():
            tokens += len(piece) / 2
        elif c.isascii() and c.isalpha():
            tokens += 1 + (len(piece) - 1) // 6
        else:
            tokens += 0.9
    return math.ceil(tokens)


def truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: max(0, limit - 1)] + "…"


def abridge(text: str, head: int = TEXT_HEAD, tail: int = TEXT_TAIL) -> str:
    if len(text) <= head + tail + 40:
        return text
    return f"{text[:head]}\n[… {len(text) - head - tail} chars omitted …]\n{text[-tail:]}"


def message_text(m: Dict[str, Any]) -> str:
    c = m.get("content")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "\n".join(
            p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text"
        )
    return ""


@dataclass
class ToolCall:
    id: str
    tool_call_id: str
    tool: str
    input: Any
    call_index: int
    result_index: int
    result_chars: int
    is_error: bool
    pinned: bool


@dataclass
class CompactionDecision:
    id: str
    tool: str
    keep_call: float
    keep_result: float
    action: str  # keep | drop_result | drop_call


def collect_tool_calls(messages: List[Dict[str, Any]], preserve_recent: int = 6) -> List[ToolCall]:
    results: Dict[str, int] = {}
    for idx, m in enumerate(messages):
        if m.get("role") == "tool" and m.get("tool_call_id"):
            results[str(m["tool_call_id"])] = idx

    calls: List[ToolCall] = []
    total = len(messages)
    for idx, m in enumerate(messages):
        for tc in m.get("tool_calls") or []:
            tcid = tc.get("id")
            if tcid not in results:
                continue
            ridx = results[tcid]
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments", {})
            if isinstance(raw_args, str):
                try:
                    parsed_inp = json.loads(raw_args)
                except json.JSONDecodeError:
                    parsed_inp = {"arguments": raw_args}
            else:
                parsed_inp = raw_args
            rtext = message_text(messages[ridx])
            pinned = (idx == 0 or idx >= total - preserve_recent) or (
                ridx == 0 or ridx >= total - preserve_recent
            )
            calls.append(
                ToolCall(
                    id=f"t{len(calls) + 1}",
                    tool_call_id=str(tcid),
                    tool=str(fn.get("name") or tc.get("name") or "tool"),
                    input=parsed_inp,
                    call_index=idx,
                    result_index=ridx,
                    result_chars=len(rtext),
                    is_error=bool(re.match(r'\s*(\{"error"|Error\b|error:)', rtext[:40], re.I)),
                    pinned=pinned,
                )
            )
    return calls


def fit_compaction_state(
    messages: List[Dict[str, Any]],
    calls: List[ToolCall],
    max_state_tokens: int = 25_000,
) -> Dict[str, Any]:
    """Build compact Hermes-compatible state payload under max_state_tokens."""
    by_msg: Dict[int, List[ToolCall]] = {}
    for c in calls:
        by_msg.setdefault(c.call_index, []).append(c)

    for char_limit in INPUT_CHARS:
        history = []
        for i, m in enumerate(messages):
            tcs = [
                {
                    "id": c.id,
                    "tool": c.tool,
                    "input": truncate(json.dumps(c.input, ensure_ascii=False), char_limit),
                    "result": f"{'error' if c.is_error else 'ok'}, {c.result_chars} chars (omitted)",
                }
                for c in by_msg.get(i, [])
            ]
            txt = "" if m.get("role") == "tool" else abridge(message_text(m))
            if txt.strip() or tcs:
                row: Dict[str, Any] = {"i": i, "role": m.get("role"), "text": txt}
                if tcs:
                    row["tool_calls"] = tcs
                history.append(row)
        payload = {"context": STATE_CONTEXT, "history": history}
        toks = estimate_tokens(json.dumps(payload, ensure_ascii=False))
        if toks <= max_state_tokens or char_limit == INPUT_CHARS[-1]:
            return {"state": payload, "tokens": toks}
    return {"state": {"context": STATE_CONTEXT, "history": []}, "tokens": 0}


def call_self_hosted_jev(
    base_url: str,
    model_name: str,
    context_state: str,
    question: str,
    api_key: str = "",
) -> NoulOutput:
    """Query a self-hosted Jev-LLM OpenAI-compatible server (no OpenRouter/TypeSafe key needed)."""
    body = {
        "model": model_name,
        "temperature": 0.0,
        "max_tokens": 200,
        "messages": [
            {
                "role": "system",
                "content": (
                    "/no_think\nYou are Jev, a calibrated System-1 decision engine. "
                    "Respond ONLY with a valid JSON noul object."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Primitive: noul\nTask Domain: noul_compaction_keep\n\n"
                    f"State / Context:\n{context_state}\n\nDecision Question:\n{question}"
                ),
            },
        ],
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        raw_json = json.loads(resp.read().decode("utf-8"))
    content = raw_json["choices"][0]["message"]["content"]
    parsed, err = parse_jev_output(content, expected_primitive="noul")
    if parsed is None or not isinstance(parsed, NoulOutput):
        raise ValueError(f"Invalid Jev noul output ({err}): {content[:120]}")
    return parsed


def evaluate_compaction_with_jev_model(
    messages: List[Dict[str, Any]],
    decide_fn: Callable[[str, str], NoulOutput],
    keep_threshold: float = 0.50,
    preserve_recent: int = 6,
) -> List[CompactionDecision]:
    """Run Hermes-style compaction scoring using a self-hosted Jev-LLM callback."""
    calls = collect_tool_calls(messages, preserve_recent=preserve_recent)
    fitted = fit_compaction_state(messages, calls)
    state_str = json.dumps(fitted["state"], ensure_ascii=False)

    decisions: List[CompactionDecision] = []
    for c in calls:
        if c.pinned:
            decisions.append(
                CompactionDecision(id=c.id, tool=c.tool, keep_call=1.0, keep_result=1.0, action="keep")
            )
            continue
        q_res = (
            f"Must the full output of tool call {c.id} ({c.tool}, {c.result_chars} chars) "
            f"remain verbatim in compacted context?"
        )
        res_out = decide_fn(state_str, q_res)
        p_res = res_out.probability
        action = "keep" if p_res >= keep_threshold else "drop_result"
        decisions.append(
            CompactionDecision(
                id=c.id,
                tool=c.tool,
                keep_call=max(p_res, keep_threshold),
                keep_result=p_res,
                action=action,
            )
        )
    return decisions
