"""Build and export zero-leakage SFT, Calibrated DPO, GRPO, and locked Eval splits."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset.corpus_builder import (
    build_disjoint_kaggle_corpus,
    deduplicate_and_split,
    export_jsonl,
    format_dpo_pair,
    format_grpo_prompt,
    format_kaggle_dpo_pairs,
    format_sft_messages,
    generate_seed_jev_corpus,
)
from src.utils.config import load_dataset_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Jev multi-task training and eval corpora.")
    parser.add_argument("--num-lineages", type=int, default=600, help="Number of distinct lineages.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--profile", choices=("kaggle", "seed"), default="kaggle", help="Corpus profile to export.")
    args = parser.parse_args()

    cfg = load_dataset_config("configs/dataset.yaml").dataset
    if args.profile == "kaggle":
        train, val, eval_recs, stats = build_disjoint_kaggle_corpus(
            num_lineages=args.num_lineages,
            train_ratio=cfg.split_ratios.train,
            val_ratio=cfg.split_ratios.val,
            seed=args.seed,
        )
        dpo_rows = format_kaggle_dpo_pairs(train)
    else:
        records = generate_seed_jev_corpus(num_lineages=args.num_lineages, seed=args.seed)
        train, val, eval_recs, stats = deduplicate_and_split(
            records,
            train_ratio=cfg.split_ratios.train,
            val_ratio=cfg.split_ratios.val,
            seed=args.seed,
        )
        dpo_rows = [format_dpo_pair(r) for r in train]

    sft_rows = [format_sft_messages(r) for r in train]
    grpo_rows = [format_grpo_prompt(r) for r in train]
    val_rows = [format_sft_messages(r) for r in val]
    eval_rows = [json.loads(r.model_dump_json()) for r in eval_recs]

    sft_path = export_jsonl(sft_rows, cfg.sft_output_path)
    export_jsonl(val_rows, "data/sft/jev_val_v1.jsonl")
    dpo_path = export_jsonl(dpo_rows, cfg.dpo_output_path)
    grpo_path = export_jsonl(grpo_rows, cfg.grpo_output_path)
    eval_path = export_jsonl(eval_rows, cfg.eval_output_path)

    eval_sha = hashlib.sha256(eval_path.read_bytes()).hexdigest()
    manifest = {
        "profile": args.profile,
        "num_lineages": args.num_lineages,
        "seed": args.seed,
        "stats": stats,
        "eval_sha256": eval_sha,
        "files": {
            "sft": str(sft_path),
            "val": "data/sft/jev_val_v1.jsonl",
            "dpo": str(dpo_path),
            "grpo": str(grpo_path),
            "eval": str(eval_path),
        },
    }
    Path("data/evaluation/manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
