"""Tests for the 5-chart Seaborn Before-vs-After visualization suite."""

from pathlib import Path

from src.utils.visualizer import generate_all_jev_plots


def test_generate_all_five_seaborn_plots(tmp_path: Path):
    baseline_metrics = {
        "json_schema_validity": 0.48,
        "macro_f1": 0.56,
        "auroc": 0.65,
        "positive_keep_prob_mean": 0.19,
        "ece": 0.24,
        "domain_breakdown": {
            "noul_safety_gate": {"accuracy_or_tol15": 0.60, "validity": 0.50, "mean_positive_prob": 0.35},
            "noul_compaction_keep": {"accuracy_or_tol15": 0.45, "validity": 0.48, "mean_positive_prob": 0.19},
            "choice_routing": {"accuracy_or_tol15": 0.55, "validity": 0.46},
        },
    }
    eval_metrics = {
        "json_schema_validity": 0.995,
        "macro_f1": 0.89,
        "auroc": 0.94,
        "positive_keep_prob_mean": 0.81,
        "ece": 0.031,
        "domain_breakdown": {
            "noul_safety_gate": {"accuracy_or_tol15": 0.93, "validity": 1.0, "mean_positive_prob": 0.88},
            "noul_compaction_keep": {"accuracy_or_tol15": 0.90, "validity": 0.99, "mean_positive_prob": 0.81},
            "choice_routing": {"accuracy_or_tol15": 0.91, "validity": 1.0},
        },
    }
    trainer_logs = {
        "stage_a": [{"step": 10, "loss": 1.8}, {"step": 20, "loss": 0.9}, {"step": 30, "loss": 0.62}],
        "stage_b": [{"step": 10, "loss": 0.65, "rewards/margins": 0.4}, {"step": 20, "loss": 0.41, "rewards/margins": 1.2}],
    }
    out_paths = generate_all_jev_plots(
        output_dir=tmp_path,
        baseline_metrics=baseline_metrics,
        eval_metrics=eval_metrics,
        trainer_logs=trainer_logs,
        baseline_probs=[0.20, 0.22, 0.85, 0.90, 0.15, 0.78],
        baseline_labels=[1, 1, 0, 1, 0, 0],
        eval_probs=[0.91, 0.87, 0.11, 0.94, 0.08, 0.14],
        eval_labels=[1, 1, 0, 1, 0, 0],
        domain_counts={"noul_safety_gate": 720, "noul_compaction_keep": 720, "choice_routing": 720},
        latencies_by_mode={"system_one": [95.0, 110.0, 102.0], "system_two": [420.0, 480.0, 450.0]},
    )

    assert len(out_paths) == 5
    for p in out_paths:
        assert p.exists()
        raw = p.read_bytes()
        assert len(raw) > 5000
        assert raw[:8] == b"\x89PNG\r\n\x1a\n"
