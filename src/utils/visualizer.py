"""Seaborn Visualization Suite for Jev-LLM Before-vs-After Evaluation.

Generates 5 publication-grade Seaborn charts strictly from measured JSON artifacts:
1. 01_before_after_benchmark.png
2. 02_calibration_reliability_before_after.png
3. 03_training_convergence_curves.png
4. 04_domain_and_primitive_heatmap.png
5. 05_corpus_and_latency.png
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def _apply_style() -> None:
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    sns.set_theme(style="whitegrid", font="sans-serif")
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["axes.titlesize"] = 13
    plt.rcParams["axes.titleweight"] = "bold"
    plt.rcParams["axes.labelsize"] = 11
    plt.rcParams["axes.labelweight"] = "bold"


def plot_before_after_benchmark(
    baseline_metrics: Dict[str, Any],
    eval_metrics: Dict[str, Any],
    output_path: Path,
) -> Path:
    """Plot Base Model (Before) vs. Fine-Tuned Jev-LLM (After) bar comparison."""
    _apply_style()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def _to_row(m: Dict[str, Any]) -> List[float]:
        return [
            round(float(m.get("json_schema_validity", 0.0)) * 100.0, 1),
            round(float(m.get("macro_f1", 0.0)) * 100.0, 1),
            round(float(m.get("auroc", 0.5)) * 100.0, 1),
            round(float(m.get("positive_keep_prob_mean", 0.0)) * 100.0, 1),
            round(max(0.0, 1.0 - float(m.get("ece", 1.0))) * 100.0, 1),
        ]

    metric_names = [
        "JSON Schema\nValidity",
        "Macro F1\nScore",
        "Noul\nAUROC",
        "Positive Keep\nProb Mean",
        "Calibration\n(1 - ECE)",
    ]
    df = pd.DataFrame(
        {
            "Metric": metric_names,
            "Base Model (Before)": _to_row(baseline_metrics),
            "Jev-LLM (After)": _to_row(eval_metrics),
        }
    ).melt(id_vars="Metric", var_name="Model", value_name="Score (%)")

    fig, ax = plt.subplots(figsize=(11, 5.8))
    palette = {"Base Model (Before)": "#94a3b8", "Jev-LLM (After)": "#0284c7"}
    bp = sns.barplot(data=df, x="Metric", y="Score (%)", hue="Model", palette=palette, ax=ax)
    ax.set_title("Before vs. After Jev Conversion (Held-Out Disjoint Evaluation)", pad=14)
    ax.set_ylim(0, 118)
    ax.set_xlabel("")
    for patch in bp.patches:
        h = patch.get_height()
        if not np.isnan(h) and h > 0:
            ax.annotate(
                f"{h:.1f}%",
                (patch.get_x() + patch.get_width() / 2.0, h + 1.5),
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
                color="#1e293b",
            )
    ax.legend(loc="upper right", frameon=True)
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _reliability_bins(probs: Sequence[float], labels: Sequence[int], n_bins: int = 10):
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    y = np.asarray(labels, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bc, ba = [], []
    for i in range(n_bins):
        mask = (p >= edges[i]) & (p <= edges[i + 1] if i == n_bins - 1 else p < edges[i + 1])
        if np.sum(mask) > 0:
            bc.append(float(np.mean(p[mask])))
            ba.append(float(np.mean(y[mask])))
    return bc, ba


def plot_calibration_and_density(
    baseline_probs: Sequence[float],
    baseline_labels: Sequence[int],
    eval_probs: Sequence[float],
    eval_labels: Sequence[int],
    baseline_ece: float,
    eval_ece: float,
    output_path: Path,
) -> Path:
    """Plot Before/After 10-bin Reliability Diagram + Probability Separation Violin."""
    _apply_style()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))

    # Left: Reliability diagram
    ax1.plot([0, 1], [0, 1], "k--", linewidth=1.5, label="Perfect Calibration")
    if len(baseline_probs) > 0:
        b_c, b_a = _reliability_bins(baseline_probs, baseline_labels)
        sns.lineplot(
            x=b_c, y=b_a, marker="s", color="#94a3b8", linewidth=2.0,
            label=f"Base Model (ECE={baseline_ece:.3f})", ax=ax1,
        )
    if len(eval_probs) > 0:
        e_c, e_a = _reliability_bins(eval_probs, eval_labels)
        sns.lineplot(
            x=e_c, y=e_a, marker="o", color="#0284c7", linewidth=2.4,
            label=f"Jev-LLM After (ECE={eval_ece:.3f})", ax=ax1,
        )
    ax1.set_title("Reliability Diagram (Confidence vs. Accuracy)")
    ax1.set_xlabel("Predicted Probability")
    ax1.set_ylabel("Empirical Positive Frequency")
    ax1.set_xlim(-0.02, 1.02)
    ax1.set_ylim(-0.02, 1.02)
    ax1.legend(loc="upper left", frameon=True)

    # Right: Violin plot of probability separation by true label
    rows = []
    for p, y in zip(baseline_probs, baseline_labels):
        rows.append({"Stage": "Base (Before)", "True Label": f"y={int(y)}", "Predicted p": float(p)})
    for p, y in zip(eval_probs, eval_labels):
        rows.append({"Stage": "Jev-LLM (After)", "True Label": f"y={int(y)}", "Predicted p": float(p)})
    if rows:
        vdf = pd.DataFrame(rows)
        sns.violinplot(
            data=vdf, x="Stage", y="Predicted p", hue="True Label",
            split=True, inner="quartile", palette={"y=0": "#ef4444", "y=1": "#10b981"}, ax=ax2,
        )
    ax2.axhline(0.50, color="#334155", linestyle=":", linewidth=1.2, label="Decision Threshold (0.50)")
    ax2.set_title("Probability Separation (Negative vs. Positive)")
    ax2.set_ylim(-0.05, 1.05)
    ax2.set_xlabel("")
    ax2.legend(loc="upper right", frameon=True)

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_training_convergence(trainer_logs: Dict[str, Any], output_path: Path) -> Path:
    """Plot actual Stage A SFT and Stage B RLCD training curves from log_history."""
    _apply_style()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    stage_a = [row for row in trainer_logs.get("stage_a", []) if "loss" in row]
    stage_b = [row for row in trainer_logs.get("stage_b", []) if ("loss" in row or "reward" in row or "rewards/margins" in row)]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 7.0))

    if stage_a:
        df_a = pd.DataFrame(stage_a)
        sns.lineplot(data=df_a, x="step", y="loss", color="#0284c7", linewidth=2.2, label="Stage A SFT Loss", ax=ax1)
        ax1.set_title(f"Stage A (SFT) Loss Convergence ({len(df_a)} Logged Steps)")
    else:
        ax1.text(0.5, 0.5, "No Stage A SFT logs recorded", ha="center", va="center", transform=ax1.transAxes)
        ax1.set_title("Stage A (SFT) Loss Convergence")
    ax1.set_ylabel("Loss")
    ax1.set_xlabel("Step")

    if stage_b:
        df_b = pd.DataFrame(stage_b)
        if "rewards/margins" in df_b.columns and df_b["rewards/margins"].notna().any():
            sns.lineplot(data=df_b, x="step", y="rewards/margins", color="#10b981", linewidth=2.2, label="RLCD Reward Margin (Chosen - Rejected)", ax=ax2)
            ax2.set_ylabel("Reward Margin")
        elif "reward" in df_b.columns and df_b["reward"].notna().any():
            sns.lineplot(data=df_b, x="step", y="reward", color="#10b981", linewidth=2.2, label="GRPO Mean Proper-Scoring Reward", ax=ax2)
            ax2.set_ylabel("Mean Reward")
        if "loss" in df_b.columns and df_b["loss"].notna().any():
            sns.lineplot(data=df_b, x="step", y="loss", color="#8b5cf6", linewidth=2.0, label="Stage B RLCD Loss", ax=ax2)
            if "reward" not in df_b.columns and "rewards/margins" not in df_b.columns:
                ax2.set_ylabel("Loss")
        ax2.set_title("Stage B (RLCD Calibration) Training Progression")
    else:
        ax2.text(0.5, 0.5, "No Stage B RLCD logs recorded", ha="center", va="center", transform=ax2.transAxes)
        ax2.set_title("Stage B (RLCD Calibration) Training Progression")
    ax2.set_xlabel("Step")

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_domain_heatmap(
    baseline_metrics: Dict[str, Any],
    eval_metrics: Dict[str, Any],
    output_path: Path,
) -> Path:
    """Plot Before vs. After Per-Domain Accuracy, JSON Validity & Mean Positive Prob heatmap."""
    _apply_style()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    b_dom = baseline_metrics.get("domain_breakdown", {})
    e_dom = eval_metrics.get("domain_breakdown", {})
    domains = sorted(set(b_dom.keys()) | set(e_dom.keys())) or [
        "noul_safety_gate", "noul_compaction_keep", "choice_routing", "score_governance", "reasoning_retention"
    ]

    def _build_matrix(dom_map: Dict[str, Any]) -> pd.DataFrame:
        rows = []
        for d in domains:
            info = dom_map.get(d, {})
            rows.append(
                {
                    "Accuracy / Tol (%)": round(float(info.get("accuracy_or_tol15", 0.0)) * 100.0, 1),
                    "JSON Validity (%)": round(float(info.get("validity", 0.0)) * 100.0, 1),
                    "Mean Pos Prob (%)": round(float(info.get("mean_positive_prob", 0.0)) * 100.0, 1)
                    if "mean_positive_prob" in info
                    else np.nan,
                }
            )
        return pd.DataFrame(rows, index=domains)

    df_before = _build_matrix(b_dom)
    df_after = _build_matrix(e_dom)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    sns.heatmap(df_before, annot=True, fmt=".1f", vmin=0, vmax=100, cmap="YlGnBu", cbar=False, ax=ax1)
    ax1.set_title("Base Model (Before)")
    sns.heatmap(df_after, annot=True, fmt=".1f", vmin=0, vmax=100, cmap="YlGnBu", cbar=True, ax=ax2)
    ax2.set_title("Jev-LLM (After)")

    plt.suptitle("Per-Domain Performance & Calibration Breakdown", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_corpus_and_latency(
    domain_counts: Dict[str, int],
    latencies_by_mode: Dict[str, Sequence[float]],
    output_path: Path,
) -> Path:
    """Plot Jev multi-task domain composition and System-1 vs System-2 latency boxplot."""
    _apply_style()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))

    if domain_counts:
        cdf = pd.DataFrame({"Domain": list(domain_counts.keys()), "Samples": list(domain_counts.values())})
        sns.barplot(data=cdf, x="Samples", y="Domain", hue="Domain", palette="crest", legend=False, ax=ax1)
        for p in ax1.patches:
            w = p.get_width()
            if not np.isnan(w) and w > 0:
                ax1.annotate(f"{int(w)}", (w + 1, p.get_y() + p.get_height() / 2.0), va="center", fontsize=9, fontweight="bold")
    ax1.set_title("Jev Multi-Task Corpus Composition")

    lat_rows = []
    for mode, vals in latencies_by_mode.items():
        for v in vals:
            lat_rows.append({"Mode": mode, "Latency (ms)": float(v)})
    if lat_rows:
        ldf = pd.DataFrame(lat_rows)
        sns.boxplot(data=ldf, x="Mode", y="Latency (ms)", hue="Mode", palette="Set2", legend=False, ax=ax2)
    else:
        ax2.text(0.5, 0.5, "No latency samples", ha="center", va="center", transform=ax2.transAxes)
    ax2.set_title("Inference Latency (System-1 vs. System-2)")

    plt.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def generate_all_jev_plots(
    output_dir: Path,
    baseline_metrics: Dict[str, Any],
    eval_metrics: Dict[str, Any],
    trainer_logs: Dict[str, Any],
    baseline_probs: Sequence[float],
    baseline_labels: Sequence[int],
    eval_probs: Sequence[float],
    eval_labels: Sequence[int],
    domain_counts: Dict[str, int],
    latencies_by_mode: Dict[str, Sequence[float]],
) -> List[Path]:
    """Render all 5 Seaborn analytics charts into output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    return [
        plot_before_after_benchmark(baseline_metrics, eval_metrics, output_dir / "01_before_after_benchmark.png"),
        plot_calibration_and_density(
            baseline_probs,
            baseline_labels,
            eval_probs,
            eval_labels,
            float(baseline_metrics.get("ece", 1.0)),
            float(eval_metrics.get("ece", 1.0)),
            output_dir / "02_calibration_reliability_before_after.png",
        ),
        plot_training_convergence(trainer_logs, output_dir / "03_training_convergence_curves.png"),
        plot_domain_heatmap(baseline_metrics, eval_metrics, output_dir / "04_domain_and_primitive_heatmap.png"),
        plot_corpus_and_latency(domain_counts, latencies_by_mode, output_dir / "05_corpus_and_latency.png"),
    ]
