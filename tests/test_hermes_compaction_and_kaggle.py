"""Tests for self-hosted Hermes compaction adapter, Kaggle runner, and hardened secret guards."""

from pathlib import Path

import pytest

from scripts.kaggle_run import load_env_in_memory
from scripts.publish_to_hf import publish_release
from scripts.secret_scan import scan_repository
from src.dataset.schema import NoulOutput
from src.hermes_adapter.compaction_replay import (
    collect_tool_calls,
    evaluate_compaction_with_jev_model,
    fit_compaction_state,
)


def test_hermes_compaction_replay_without_openrouter():
    messages = [
        {"role": "user", "content": "Investigate JWT error"},
        {
            "role": "assistant",
            "content": "Reading auth.py",
            "tool_calls": [{"id": "c1", "function": {"name": "read_file", "arguments": '{"path":"src/auth.py"}'}}],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "Found root cause SIG-4012 in verify_token()"},
    ] + [{"role": "user", "content": f"Followup {i}"} for i in range(7)]

    calls = collect_tool_calls(messages, preserve_recent=6)
    assert len(calls) == 1
    assert calls[0].pinned is False

    fitted = fit_compaction_state(messages, calls)
    assert fitted["tokens"] > 0

    def mock_jev(_state: str, _q: str) -> NoulOutput:
        return NoulOutput(
            decision=True,
            probability=0.88,
            evidence_anchors=["SIG-4012"],
            rationale="Retains root cause identifier.",
        )

    decisions = evaluate_compaction_with_jev_model(messages, decide_fn=mock_jev)
    assert len(decisions) == 1
    assert decisions[0].action == "keep"
    assert decisions[0].keep_result == pytest.approx(0.88)


def test_secret_scan_catches_kaggle_tokens_and_access_token_file(tmp_path: Path):
    tok_file = tmp_path / "access_token"
    tok_file.write_text("secret", encoding="utf-8")
    py_file = tmp_path / "leak.py"
    kgat = "KGAT_" + "abcdef1234567890abcdef"
    py_file.write_text(f'TOKEN = "{kgat}"\n', encoding="utf-8")

    findings = scan_repository(tmp_path)
    assert any("access_token" in f for f in findings)
    assert any("Kaggle API Token Prefix" in f for f in findings)


def test_publish_to_hf_blocks_secret_leak_in_adapter_dir(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_" + "TestTokenOnly123456789012345")
    bad_dir = tmp_path / "adapter"
    bad_dir.mkdir()
    (bad_dir / "access_token").write_text("do_not_upload", encoding="utf-8")

    with pytest.raises(ValueError, match="Refusing Hugging Face upload"):
        publish_release(repo_id="user/test-repo", adapter_dir=str(bad_dir))


def test_load_env_in_memory(tmp_path: Path):
    env_file = tmp_path / ".env"
    env_file.write_text('KAGGLE_USERNAME=prathmeshtalhande\n# comment\nEMPTY=\n', encoding="utf-8")
    loaded = load_env_in_memory(env_file)
    assert loaded["KAGGLE_USERNAME"] == "prathmeshtalhande"
