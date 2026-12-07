"""Tests for zero-leakage lineage splitting and corpus builders."""

from src.dataset.corpus_builder import (
    build_disjoint_kaggle_corpus,
    deduplicate_and_split,
    format_dpo_pair,
    format_grpo_prompt,
    format_kaggle_dpo_pairs,
    format_sft_messages,
    generate_seed_jev_corpus,
)


def test_zero_lineage_leakage_across_splits():
    records = generate_seed_jev_corpus(num_lineages=60, seed=123)
    train, val, eval_recs, stats = deduplicate_and_split(records, train_ratio=0.8, val_ratio=0.1)

    train_lids = {r.lineage_id for r in train}
    val_lids = {r.lineage_id for r in val}
    eval_lids = {r.lineage_id for r in eval_recs}

    assert train_lids.isdisjoint(val_lids)
    assert train_lids.isdisjoint(eval_lids)
    assert val_lids.isdisjoint(eval_lids)
    assert stats["train_records"] + stats["val_records"] + stats["eval_records"] == stats["deduplicated"]


def test_build_disjoint_kaggle_corpus_isolation_and_balance():
    train, val, eval_recs, stats = build_disjoint_kaggle_corpus(num_lineages=50, seed=42)
    assert {r.lineage_id for r in train}.isdisjoint({r.lineage_id for r in val})
    assert {r.lineage_id for r in train}.isdisjoint({r.lineage_id for r in eval_recs})
    assert {r.lineage_id for r in val}.isdisjoint({r.lineage_id for r in eval_recs})
    assert stats["train_records"] == 200
    assert stats["val_records"] == 25
    assert stats["eval_records"] == 25
    dpo_pairs = format_kaggle_dpo_pairs(train[:5])
    assert len(dpo_pairs) == 5
    assert dpo_pairs[0]["chosen"][0]["content"] != dpo_pairs[0]["rejected"][0]["content"]


def test_formatters_produce_valid_structures():
    records = generate_seed_jev_corpus(num_lineages=6, seed=7)
    sft = format_sft_messages(records[0])
    dpo = format_dpo_pair(records[0])
    grpo = format_grpo_prompt(records[0])

    assert [m["role"] for m in sft["messages"]] == ["system", "user", "assistant"]
    assert dpo["chosen"][0]["content"] != dpo["rejected"][0]["content"]
    assert isinstance(grpo["ground_truth_label"], str)
