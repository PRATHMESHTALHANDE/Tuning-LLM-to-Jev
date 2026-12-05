"""Tests for calibration metrics, temperature scaling, and convergence gates."""

import numpy as np

from src.calibration.metrics import (
    apply_temperature,
    check_convergence_gate,
    compute_auroc,
    compute_brier_score,
    compute_ece,
    compute_macro_f1,
    evaluate_jev_predictions,
    fit_temperature_scaler,
)
from src.dataset.corpus_builder import generate_seed_jev_corpus
from src.utils.config import load_evaluation_config


def test_calibration_metrics_and_temperature_scaling():
    probs = [0.95, 0.90, 0.85, 0.10, 0.15, 0.05]
    labels = [1, 1, 1, 0, 0, 0]

    assert compute_ece(probs, labels) < 0.10
    assert compute_brier_score(probs, labels) < 0.03
    assert compute_auroc(probs, labels) == 1.0
    assert compute_macro_f1(["a", "b", "a"], ["a", "b", "a"]) == 1.0

    # Overconfident miscalibrated batch should get T > 1.0
    overconf_p = [0.99, 0.99, 0.99, 0.99, 0.01, 0.01, 0.01, 0.01]
    overconf_y = [1, 1, 0, 1, 0, 0, 1, 0]
    t = fit_temperature_scaler(overconf_p, overconf_y)
    assert t > 1.0
    scaled = apply_temperature(overconf_p, t)
    assert np.max(scaled) < 0.99


def test_perfect_predictions_pass_convergence_gate():
    gate = load_evaluation_config("configs/evaluation.yaml").convergence_gates
    records = generate_seed_jev_corpus(num_lineages=160, seed=42)
    perfect_outputs = [r.target_output.model_dump_json() for r in records]

    metrics = evaluate_jev_predictions(records, perfect_outputs)
    passed, failures = check_convergence_gate(metrics, gate)
    assert passed is True, f"Unexpected failures: {failures}"
    assert metrics["json_schema_validity"] == 1.0
    assert metrics["positive_keep_prob_mean"] > 0.75
