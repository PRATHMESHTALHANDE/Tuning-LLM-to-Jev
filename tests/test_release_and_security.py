"""Tests for secret hygiene scanner, HF Model Card builder, and GitHub release linker."""

import json
from pathlib import Path

from scripts.publish_to_hf import build_model_card, stage_clean_release, stage_embedded_dataset
from scripts.release_to_github import render_release_block, update_readme_release_section
from scripts.secret_scan import scan_repository


def test_repository_has_zero_secrets_or_notebook_outputs():
    findings = scan_repository(Path("."))
    assert findings == [], f"Unexpected secret scan findings: {findings}"


def test_secret_scanner_catches_leaks_and_notebook_outputs(tmp_path: Path):
    fake_hf = "hf_" + "AbCdEfGhIjKlMnOpQrStUvWxYz123456"
    leaked = tmp_path / "bad.py"
    leaked.write_text(f'HF_TOKEN = "{fake_hf}"\n', encoding="utf-8")

    nb = tmp_path / "dirty.ipynb"
    nb.write_text(
        json.dumps({"cells": [{"cell_type": "code", "source": ["x=1"], "outputs": [{"output_type": "stream"}]}], "nbformat": 4}),
        encoding="utf-8",
    )

    findings = scan_repository(tmp_path)
    assert any("Hugging Face token" in f for f in findings)
    assert any("non-empty outputs" in f for f in findings)


def test_model_card_and_readme_release_update(tmp_path: Path):
    metrics = {
        "json_schema_validity": 0.995,
        "ece": 0.031,
        "brier_score": 0.112,
        "auroc": 0.918,
        "macro_f1": 0.874,
        "positive_keep_prob_mean": 0.78,
    }
    card = build_model_card(
        repo_id="PRATHMESHTALHANDE/Jev-Qwen3-32B-RLCD",
        base_model="Qwen/Qwen3-32B",
        github_url="https://github.com/PRATHMESHTALHANDE/Tuning-LLM-to-Jev",
        metrics=metrics,
    )
    assert "base_model: Qwen/Qwen3-32B" in card
    assert "0.995" in card

    readme = tmp_path / "README.md"
    readme.write_text(
        "# Title\n<!-- HF_RELEASE_START -->\nold\n<!-- HF_RELEASE_END -->\nFooter\n",
        encoding="utf-8",
    )
    plots_dir = tmp_path / "plots"
    plots_dir.mkdir()
    (plots_dir / "01_before_after_benchmark.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    manifest = {
        "hf_repo_id": "PRATHMESHTALHANDE/Jev-Qwen3-32B-RLCD",
        "hf_url": "https://huggingface.co/PRATHMESHTALHANDE/Jev-Qwen3-32B-RLCD",
        "hf_commit_sha": "abcdef1234567890",
        "base_model": "Qwen/Qwen3-32B",
        "model_tier": "tier1_32b",
        "rl_method": "calibrated_dpo",
        "converged": True,
        "baseline_metrics": {"json_schema_validity": 0.45, "ece": 0.22},
        "metrics": metrics,
        "plots": ["01_before_after_benchmark.png"],
    }
    update_readme_release_section(manifest, readme, assets_dir=plots_dir)
    updated = readme.read_text(encoding="utf-8")
    assert "abcdef123456" in updated
    assert "CONVERGED" in updated
    assert "01_before_after_benchmark.png" in updated
    assert "Footer" in updated


def test_stage_clean_release_excludes_ref_and_secrets(tmp_path: Path):
    src = tmp_path / "src_release"
    src.mkdir()
    (src / "adapter_model.safetensors").write_bytes(b"weights")
    (src / ".env").write_text("HF_TOKEN=" + "hf_" + "secret12345678901234567890\n", encoding="utf-8")
    (src / "ref").mkdir()
    (src / "ref" / "adapter_model.safetensors").write_bytes(b"huge_unused_ref")
    (src / "plots").mkdir()
    (src / "plots" / "01_before_after_benchmark.png").write_bytes(b"\x89PNG\r\n\x1a\n")

    stage = tmp_path / "stage"
    stage_clean_release(src, stage)
    assert (stage / "adapter_model.safetensors").exists()
    assert (stage / "plots" / "01_before_after_benchmark.png").exists()
    assert not (stage / "ref").exists()
    assert not (stage / ".env").exists()


def test_user_docs_and_12_technology_guides_exist():
    assert Path("docs/USER_GUIDE.md").exists()
    assert Path("docs/EVALUATION_SHOWCASE.md").exists()
    assert Path("data/README.md").exists()
    tech_files = sorted(Path("docs/technologies").glob("*.md"))
    assert len(tech_files) == 12
    assert len(list(Path("docs/assets/plots").glob("*.png"))) == 5


def test_stage_embedded_dataset_and_model_card_bundling(tmp_path: Path):
    data_dir = tmp_path / "data"
    for sub, fname in [("sft", "jev_sft_v1.jsonl"), ("rl", "jev_dpo_v1.jsonl"), ("evaluation", "jev_eval_v1.jsonl")]:
        (data_dir / sub).mkdir(parents=True)
        (data_dir / sub / fname).write_text('{"ok": true}\n', encoding="utf-8")
    (data_dir / "evaluation" / "manifest.json").write_text(
        json.dumps({"stats": {"train_records": 2400, "val_records": 300, "eval_records": 300, "train_lineages": 480, "val_lineages": 60, "eval_lineages": 60}}),
        encoding="utf-8",
    )
    (data_dir / "README.md").write_text("# Dataset\n", encoding="utf-8")

    stage = tmp_path / "stage"
    stage.mkdir()
    copied, stats = stage_embedded_dataset(data_dir, stage)
    assert "dataset/sft/jev_sft_v1.jsonl" in copied
    assert (stage / "dataset" / "rl" / "jev_dpo_v1.jsonl").exists()
    assert stats["train_records"] == 2400

    card = build_model_card(
        repo_id="Bhupati1998/Aachal-System-1-decision-model-14B",
        base_model="Qwen/Qwen3-14B",
        github_url="https://github.com/PRATHMESHTALHANDE/Tuning-LLM-to-Jev",
        metrics={"json_schema_validity": 0.9867, "ece": 0.0753, "brier_score": 0.1166, "auroc": 0.9213, "macro_f1": 0.5428, "positive_keep_prob_mean": 0.6781},
        dataset_files=copied,
        dataset_stats=stats,
    )
    assert "## Embedded Tuning Dataset (`dataset/`)" in card
    assert "hf://models/{MODEL_REPO}/dataset/sft/jev_sft_v1.jsonl" in card

