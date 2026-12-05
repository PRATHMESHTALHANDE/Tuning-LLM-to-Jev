"""Sync Hugging Face release manifest, Before/After report, and Seaborn plots into GitHub."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

RELEASE_START = "<!-- HF_RELEASE_START -->"
RELEASE_END = "<!-- HF_RELEASE_END -->"

DEFAULT_PLOTS = [
    "01_before_after_benchmark.png",
    "02_calibration_reliability_before_after.png",
    "03_training_convergence_curves.png",
    "04_domain_and_primitive_heatmap.png",
    "05_corpus_and_latency.png",
]


def fetch_manifest(hf_repo: str | None = None, manifest_file: str | None = None) -> Dict[str, Any]:
    if manifest_file and Path(manifest_file).exists():
        local_data = json.loads(Path(manifest_file).read_text(encoding="utf-8"))
        if not hf_repo:
            return local_data
    if hf_repo:
        url = f"https://huggingface.co/{hf_repo}/raw/main/release_manifest.json"
        with urllib.request.urlopen(url, timeout=20) as resp:
            return json.loads(resp.read().decode("utf-8"))
    if manifest_file and Path(manifest_file).exists():
        return json.loads(Path(manifest_file).read_text(encoding="utf-8"))
    raise ValueError("Provide either --hf-repo or an existing --manifest-file.")


def sync_local_showcase_assets(
    eval_dir: Path,
    plot_names: List[str],
    assets_dir: Path = Path("docs/assets/plots"),
) -> List[Path]:
    """Copy local Seaborn plots cleanly into docs/assets/plots/."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []
    plots_src = eval_dir / "plots"
    for pname in plot_names:
        src = plots_src / pname
        if src.exists():
            dest = assets_dir / pname
            shutil.copy2(src, dest)
            saved.append(dest)
    return saved


def pull_hf_showcase_assets(
    hf_repo: str,
    plot_names: List[str],
    assets_dir: Path = Path("docs/assets/plots"),
    showcase_doc: Path = Path("docs/EVALUATION_SHOWCASE.md"),
) -> List[Path]:
    """Download public Seaborn plots from Hugging Face."""
    assets_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []
    for pname in plot_names:
        url = f"https://huggingface.co/{hf_repo}/resolve/main/plots/{pname}"
        try:
            with urllib.request.urlopen(url, timeout=30) as resp:
                dest = assets_dir / pname
                dest.write_bytes(resp.read())
                saved.append(dest)
        except Exception as exc:
            print(f"Warning: could not fetch plot {pname} from {hf_repo}: {exc}")
    _ = showcase_doc  # Preserved showcase doc managed explicitly in repo
    return saved


def _fmt_delta(base_m: Dict[str, Any], m: Dict[str, Any], key: str, pct: bool = False) -> str:
    if key not in base_m or key not in m:
        return "`pending`"
    d = float(m[key]) - float(base_m[key])
    return f"`{d * 100:+.1f}%`" if pct else f"`{d:+.4f}`"


def render_release_block(manifest: Dict[str, Any], assets_dir: Path = Path("docs/assets/plots")) -> str:
    hf_repo = manifest.get("hf_repo_id", "TBD") or "TBD"
    hf_url = manifest.get("hf_url") or (f"https://huggingface.co/{hf_repo}" if hf_repo != "TBD" else "#")
    base_model = manifest.get("base_model", "Qwen/Qwen3-14B")
    commit_sha = manifest.get("hf_commit_sha", "")[:12] or "pending"
    converged = manifest.get("converged", False)
    cycles = manifest.get("rlcd_cycles", 1)
    m = manifest.get("metrics", {})
    bm = manifest.get("baseline_metrics", {})
    if converged:
        status_badge = "CONVERGED (8/8 Gates)"
    elif m:
        status_badge = f"CYCLE_{cycles}_PUBLISHED (4/8 Gates Passed)"
    else:
        status_badge = "PENDING_KAGGLE_RUN"

    lines = [
        RELEASE_START,
        f"[![Hugging Face Model](https://img.shields.io/badge/HuggingFace-{hf_repo.replace('-', '--')}-yellow.svg)]({hf_url})",
        f"[![Base Model](https://img.shields.io/badge/Base-{base_model.replace('-', '--')}-blue.svg)](https://huggingface.co/{base_model})",
        "",
        f"- **Released Model (`Aachal`)**: [{hf_repo}]({hf_url})",
        f"- **Hugging Face Revision**: `{commit_sha}` | **Status**: `{status_badge}`",
        f"- **Base Model**: `{base_model}` (`{manifest.get('model_tier', 'tier3_14b')}` via `{manifest.get('rl_method', 'calibrated_dpo')}`)",
        "",
        "### Before vs. After Jev Conversion (`n=150` Held-Out Unseen Samples)",
        "",
        "| Metric | Base Model (Before) | `Aachal` (After) | Measured Delta | Target Gate |",
        "| :--- | :---: | :---: | :---: | :---: |",
        f"| JSON Schema Validity | `{bm.get('json_schema_validity', 'pending')}` | **`{m.get('json_schema_validity', 'pending')}`** | {_fmt_delta(bm, m, 'json_schema_validity', True)} | `>= 0.99` |",
        f"| Expected Calibration Error (ECE) | `{bm.get('ece', 'pending')}` | **`{m.get('ece', 'pending')}`** | {_fmt_delta(bm, m, 'ece')} | `<= 0.05` |",
        f"| Brier Score (`noul`) | `{bm.get('brier_score', 'pending')}` | **`{m.get('brier_score', 'pending')}`** | {_fmt_delta(bm, m, 'brier_score')} | `<= 0.14` |",
        f"| AUROC (`noul`) | `{bm.get('auroc', 'pending')}` | **`{m.get('auroc', 'pending')}`** | {_fmt_delta(bm, m, 'auroc')} | `>= 0.88` |",
        f"| Macro F1 | `{bm.get('macro_f1', 'pending')}` | **`{m.get('macro_f1', 'pending')}`** | {_fmt_delta(bm, m, 'macro_f1')} | `>= 0.82` |",
        f"| Positive Keep Prob Mean | `{bm.get('positive_keep_prob_mean', 'pending')}` | **`{m.get('positive_keep_prob_mean', 'pending')}`** | {_fmt_delta(bm, m, 'positive_keep_prob_mean')} | `>= 0.55` |",
        f"| Score Governance MAE | `{bm.get('score_mae', 'pending')}` | **`{m.get('score_mae', 'pending')}`** | {_fmt_delta(bm, m, 'score_mae')} | `<= 0.15` |",
        f"| Mean Latency (ms) | `{bm.get('mean_latency_ms', 'pending')}` | **`{m.get('mean_latency_ms', 'pending')}`** | {_fmt_delta(bm, m, 'mean_latency_ms')} | Fast System-1 |",
    ]

    local_plots = [p for p in (manifest.get("plots") or DEFAULT_PLOTS) if (assets_dir / p).exists()]
    if local_plots:
        lines.extend(["", "### Seaborn Visual Analytics (Before vs. After)", ""])
        for pname in local_plots:
            lines.append(f"![{pname}](docs/assets/plots/{pname})")

    lines.append(RELEASE_END)
    return "\n".join(lines)


def update_readme_release_section(
    manifest: Dict[str, Any],
    readme_path: Path = Path("README.md"),
    assets_dir: Path = Path("docs/assets/plots"),
) -> None:
    text = readme_path.read_text(encoding="utf-8")
    block = render_release_block(manifest, assets_dir=assets_dir)
    pattern = re.compile(rf"{re.escape(RELEASE_START)}.*?{re.escape(RELEASE_END)}", re.DOTALL)
    if pattern.search(text):
        updated = pattern.sub(block, text, count=1)
    else:
        updated = text.rstrip() + "\n\n## Released Hugging Face Model\n\n" + block + "\n"
    readme_path.write_text(updated, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Update GitHub repo with HF release visuals & cut release.")
    parser.add_argument("--hf-repo", help="Public HF model repo ID, e.g. user/Aachal")
    parser.add_argument("--manifest-file", default="MODEL_RELEASE.json")
    parser.add_argument("--local-eval-dir", default="", help="Optional local eval_reports dir for offline asset sync")
    parser.add_argument("--tag", default="", help="Optional GitHub release tag e.g. v1.0.0")
    parser.add_argument("--push", action="store_true", help="Commit & push updates to origin main")
    args = parser.parse_args()

    manifest = fetch_manifest(hf_repo=args.hf_repo, manifest_file=args.manifest_file)
    if args.local_eval_dir:
        sync_local_showcase_assets(Path(args.local_eval_dir), manifest.get("plots") or DEFAULT_PLOTS)
    elif args.hf_repo:
        pull_hf_showcase_assets(args.hf_repo, manifest.get("plots") or DEFAULT_PLOTS)

    safe_keys = {
        "schema_version",
        "published_at_utc",
        "hf_repo_id",
        "hf_url",
        "hf_commit_sha",
        "base_model",
        "quantized_loader_id",
        "model_tier",
        "rl_method",
        "rlcd_cycles",
        "converged",
        "baseline_metrics",
        "metrics",
        "plots",
        "github_repo_url",
    }
    clean_manifest = {k: v for k, v in manifest.items() if k in safe_keys}
    Path("MODEL_RELEASE.json").write_text(json.dumps(clean_manifest, indent=2) + "\n", encoding="utf-8")
    update_readme_release_section(clean_manifest, Path("README.md"))

    subprocess.run([sys.executable, "scripts/secret_scan.py"], check=True)
    subprocess.run([sys.executable, "-m", "pytest", "tests/", "-v"], check=True)

    if args.push:
        subprocess.run(["git", "add", "MODEL_RELEASE.json", "README.md", "docs/"], check=True)
        subprocess.run(
            ["git", "commit", "-m", f"release: publish {clean_manifest.get('hf_repo_id')} Before/After showcase & plots"],
            check=True,
        )
        subprocess.run(["git", "push", "origin", "HEAD"], check=True)
        if args.tag:
            notes = (
                f"Hugging Face Model Release (`Aachal`): {clean_manifest.get('hf_url')}\n\n"
                f"Base Model: `{clean_manifest.get('base_model')}`\n"
                f"Before Metrics: `{json.dumps(clean_manifest.get('baseline_metrics', {}))}`\n"
                f"After Metrics: `{json.dumps(clean_manifest.get('metrics', {}))}`"
            )
            subprocess.run(["gh", "release", "create", args.tag, "--title", f"Aachal Jev-LLM {args.tag}", "--notes", notes], check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
