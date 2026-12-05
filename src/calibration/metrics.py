"""Calibration metrics, AUROC, Macro F1, Temperature Scaling, and Convergence Gate."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize_scalar

from src.dataset.schema import ChoiceOutput, JevRecord, NoulOutput, ScoreOutput
from src.inference.schema_parser import parse_jev_output
from src.utils.config import ConvergenceGateConfig


def compute_ece(probs: Sequence[float], labels: Sequence[int], n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width bins in [0, 1]."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if len(p) == 0:
        return 1.0
    p = np.clip(p, 0.0, 1.0)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(p))
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        count = int(np.sum(mask))
        if count > 0:
            avg_conf = float(np.mean(p[mask]))
            avg_acc = float(np.mean(y[mask]))
            ece += (count / n) * abs(avg_acc - avg_conf)
    return float(ece)


def compute_brier_score(probs: Sequence[float], labels: Sequence[int]) -> float:
    """Compute Brier score: mean((p - y)^2)."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(labels, dtype=np.float64)
    if len(p) == 0:
        return 1.0
    return float(np.mean((p - y) ** 2))


def compute_nll(probs: Sequence[float], labels: Sequence[int], eps: float = 1e-6) -> float:
    """Compute binary negative log-likelihood (cross-entropy)."""
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    y = np.asarray(labels, dtype=np.float64)
    if len(p) == 0:
        return 10.0
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def compute_auroc(probs: Sequence[float], labels: Sequence[int]) -> float:
    """Compute exact AUROC via Mann-Whitney U / rank statistics (no sklearn dependency)."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    pos = p[y == 1]
    neg = p[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Pairwise comparison supports ties cleanly
    diff = pos[:, None] - neg[None, :]
    wins = float(np.sum(diff > 0))
    ties = 0.5 * float(np.sum(diff == 0))
    return (wins + ties) / float(len(pos) * len(neg))


def compute_macro_f1(y_true: Sequence[Any], y_pred: Sequence[Any]) -> float:
    """Compute unweighted Macro F1 across all unique classes in y_true."""
    if len(y_true) == 0:
        return 0.0
    classes = sorted(set(y_true), key=str)
    f1s: List[float] = []
    for cls in classes:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == cls and yp == cls)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != cls and yp == cls)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == cls and yp != cls)
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(sum(f1s) / len(f1s))


def apply_temperature(probs: Sequence[float], temperature: float) -> np.ndarray:
    """Apply logit-space temperature scaling p' = sigmoid(logit(p) / T)."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    logits = np.log(p / (1.0 - p))
    scaled_logits = np.clip(logits / max(temperature, 1e-3), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-scaled_logits))


def fit_temperature_scaler(probs: Sequence[float], labels: Sequence[int]) -> float:
    """Find optimal scalar temperature T > 0 minimizing validation NLL."""
    if len(probs) < 5 or len(set(labels)) < 2:
        return 1.0

    def _obj(temp: float) -> float:
        scaled = apply_temperature(probs, temp)
        return compute_nll(scaled, labels)

    res = minimize_scalar(_obj, bounds=(0.25, 5.0), method="bounded")
    return float(res.x) if res.success else 1.0


def evaluate_jev_predictions(
    records: Sequence[JevRecord],
    raw_outputs: Sequence[str],
    n_bins: int = 10,
) -> Dict[str, Any]:
    """Evaluate a batch of Jev predictions against ground-truth records."""
    assert len(records) == len(raw_outputs), "records and raw_outputs length mismatch"
    n_total = len(records)
    valid_count = 0

    noul_probs: List[float] = []
    noul_labels: List[int] = []
    choice_confs: List[float] = []
    choice_correct: List[int] = []
    compaction_pos_probs: List[float] = []

    cls_true: List[str] = []
    cls_pred: List[str] = []

    score_errs: List[float] = []
    errors: Dict[str, int] = {}

    for rec, raw in zip(records, raw_outputs):
        parsed, err = parse_jev_output(
            raw, expected_primitive=rec.primitive, valid_choices=rec.valid_choices
        )
        if parsed is None:
            key = err or "parse_error"
            errors[key] = errors.get(key, 0) + 1
            if rec.primitive in ("noul", "choice"):
                cls_true.append(str(rec.ground_truth_label))
                cls_pred.append("__INVALID__")
            continue

        valid_count += 1
        if isinstance(parsed, NoulOutput):
            lbl = 1 if bool(rec.ground_truth_label) else 0
            noul_probs.append(parsed.probability)
            noul_labels.append(lbl)
            cls_true.append(str(bool(lbl)))
            cls_pred.append(str(parsed.decision))
            if rec.task_domain == "noul_compaction_keep" and lbl == 1:
                compaction_pos_probs.append(parsed.probability)
        elif isinstance(parsed, ChoiceOutput):
            cls_true.append(str(rec.ground_truth_label))
            cls_pred.append(parsed.choice)
            choice_confs.append(parsed.confidence)
            choice_correct.append(1 if parsed.choice == str(rec.ground_truth_label) else 0)
        elif isinstance(parsed, ScoreOutput):
            score_errs.append(abs(parsed.score - float(rec.ground_truth_label)))

    json_validity = valid_count / n_total if n_total > 0 else 0.0
    ece = compute_ece(noul_probs, noul_labels, n_bins=n_bins) if noul_probs else 1.0
    brier = compute_brier_score(noul_probs, noul_labels) if noul_probs else 1.0
    nll = compute_nll(noul_probs, noul_labels) if noul_probs else 10.0
    auroc = compute_auroc(noul_probs, noul_labels) if noul_probs else 0.5
    macro_f1 = compute_macro_f1(cls_true, cls_pred) if cls_true else 0.0
    choice_ece = compute_ece(choice_confs, choice_correct, n_bins=n_bins) if choice_confs else 0.0
    choice_brier = compute_brier_score(choice_confs, choice_correct) if choice_confs else 0.0
    pos_keep_mean = (
        float(np.mean(compaction_pos_probs))
        if compaction_pos_probs
        else (float(np.mean([p for p, y in zip(noul_probs, noul_labels) if y == 1])) if any(noul_labels) else 0.0)
    )
    score_mae = float(np.mean(score_errs)) if score_errs else 0.0

    return {
        "n_total": n_total,
        "json_schema_validity": round(json_validity, 4),
        "ece": round(ece, 4),
        "brier_score": round(brier, 4),
        "nll": round(nll, 4),
        "auroc": round(auroc, 4),
        "macro_f1": round(macro_f1, 4),
        "choice_ece": round(choice_ece, 4),
        "choice_brier": round(choice_brier, 4),
        "positive_keep_prob_mean": round(pos_keep_mean, 4),
        "score_mae": round(score_mae, 4),
        "error_breakdown": errors,
    }


def check_convergence_gate(
    metrics: Dict[str, Any], gate: ConvergenceGateConfig
) -> Tuple[bool, List[str]]:
    """Verify whether all Jev convergence gates pass."""
    failures: List[str] = []
    if metrics["json_schema_validity"] < gate.min_json_schema_validity:
        failures.append(
            f"json_schema_validity {metrics['json_schema_validity']:.4f} < {gate.min_json_schema_validity}"
        )
    if metrics["ece"] > gate.max_ece:
        failures.append(f"ece {metrics['ece']:.4f} > {gate.max_ece}")
    if metrics["brier_score"] > gate.max_brier_score:
        failures.append(f"brier_score {metrics['brier_score']:.4f} > {gate.max_brier_score}")
    if metrics["macro_f1"] < gate.min_macro_f1:
        failures.append(f"macro_f1 {metrics['macro_f1']:.4f} < {gate.min_macro_f1}")
    if metrics["auroc"] < gate.min_auroc:
        failures.append(f"auroc {metrics['auroc']:.4f} < {gate.min_auroc}")
    if metrics["positive_keep_prob_mean"] < gate.min_positive_keep_prob_mean:
        failures.append(
            f"positive_keep_prob_mean {metrics['positive_keep_prob_mean']:.4f} < {gate.min_positive_keep_prob_mean}"
        )
    return len(failures) == 0, failures
