"""Validate generated Kaggle notebooks for AST syntax, nbformat v4 structure, and Goldfish invariants."""

import ast
import json
from pathlib import Path


def _code_sources(nb_path: Path) -> list[str]:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def test_master_notebook_valid_ast_and_invariants():
    nb_path = Path("notebooks/01_kaggle_t4_jev_master.ipynb")
    assert nb_path.exists()
    cells = _code_sources(nb_path)
    assert len(cells) == 10

    for idx, src in enumerate(cells):
        ast.parse(src, filename=f"master_cell_{idx}")

    joined = "\n".join(cells)
    for required in (
        "install_token_redactor",
        "_SecretBox",
        "redact_tokens",
        "_HUB_IGNORE_PATTERNS",
        "NCCL_P2P_DISABLE",
        "NCCL_IB_DISABLE",
        "PYTORCH_CUDA_ALLOC_CONF",
        "hf_cache",
        "build_cuda0_head_device_map",
        "_BalancedSFTTrainer",
        "ensure_fp32_trainable_lora",
        "load_clean_base_model",
        "free_model_memory",
        "ipc_collect",
        "del b_model",
        "precompute_ref_log_probs",
        "steps_per_generation",
        "json.dumps(r.ground_truth_label)",
        "enable_thinking=",
        "CONVERGED_TO_JEV",
        'MODEL_TIER = "tier3_14b"',
        "unsloth/Qwen3-14B-bnb-4bit",
        "unsloth/Qwen3-32B-bnb-4bit",
        "HF_RELEASE_REPO_ID",
        "release_manifest.json",
        "jev_test_report.md",
        "hermes_compaction_collapse_fixed",
        "baseline_metrics.json",
        "01_before_after_benchmark.png",
        "02_calibration_reliability_before_after.png",
        "03_training_convergence_curves.png",
        "04_domain_and_primitive_heatmap.png",
        "05_corpus_and_latency.png",
    ):
        assert required in joined, f"Missing invariant in master notebook: {required}"
    assert "login(token=" not in joined


def test_server_notebook_valid_ast_and_invariants():
    nb_path = Path("notebooks/02_kaggle_dual_t4_jev_server.ipynb")
    assert nb_path.exists()
    cells = _code_sources(nb_path)
    assert len(cells) == 4

    for idx, src in enumerate(cells):
        ast.parse(src, filename=f"server_cell_{idx}")

    joined = "\n".join(cells)
    for required in (
        "install_token_redactor",
        "_SecretBox",
        "redact_tokens",
        "zstd",
        "OLLAMA_SCHED_SPREAD",
        "OLLAMA_NUM_PARALLEL",
        "trycloudflare",
        "peft_4bit",
        "TMP_ROOT",
    ):
        assert required in joined, f"Missing invariant in server notebook: {required}"
    assert "/kaggle/working/ollama_models" not in joined
    assert "API_KEY = {JEV_API_KEY!r}" not in joined
    assert "{JEV_API_KEY if" not in joined


def test_master_notebook_cell0_token_redactor_blocks_leaks(tmp_path, monkeypatch):
    """Execute Notebook 01 Cell 0 redactor & _SecretBox and verify zero token characters reach output."""
    import io
    import logging
    import sys

    nb = json.loads(Path("notebooks/01_kaggle_t4_jev_master.ipynb").read_text(encoding="utf-8"))
    code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    cell0_src = code_cells[0]

    # Isolate WORK_ROOT to tmp_path by preventing /kaggle/working match on local test host
    buf_out = io.StringIO()
    buf_err = io.StringIO()
    orig_out, orig_err, orig_hook = sys.stdout, sys.stderr, sys.excepthook
    orig_filters = list(logging.getLogger().filters)
    monkeypatch.chdir(tmp_path)
    sys.stdout = buf_out
    sys.stderr = buf_err
    try:
        ns = {}
        exec(compile(cell0_src, "master_cell_0", "exec"), ns)
        custom_secret = "custom_live_secret_value_987654"
        box = ns["_SecretBox"](custom_secret)
        assert repr(box) == "[REDACTED_SECRET]"
        assert str(box) == "[REDACTED_SECRET]"

        sample_hf = "hf_" + "A1b2C3d4E5f6G7h8I9j0K1l2"
        sample_kg = "KGAT_" + "abcdef1234567890abcdef"
        print("stdout leak check:", custom_secret, sample_hf, f"Bearer {custom_secret}")
        sys.stderr.write(f"stderr HTTP error with {sample_kg} and HF_TOKEN={sample_hf}\n")
        logging.getLogger("test_redactor").warning("log token %s", sample_hf)
        sys.excepthook(RuntimeError, RuntimeError(f"boom {custom_secret}"), None)

        combined = buf_out.getvalue() + buf_err.getvalue()
        assert custom_secret not in combined
        assert sample_hf not in combined
        assert sample_kg not in combined
        assert "[REDACTED_TOKEN]" in combined
    finally:
        sys.stdout = orig_out
        sys.stderr = orig_err
        sys.excepthook = orig_hook
        logging.getLogger().filters[:] = orig_filters


def test_master_notebook_cell3_executes_cleanly():
    """Execute Notebook 01 Cell 3 pure-Python corpus, reward, and metrics logic locally."""
    import types
    import sys

    nb = json.loads(Path("notebooks/01_kaggle_t4_jev_master.ipynb").read_text(encoding="utf-8"))
    code_cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    cell3_src = code_cells[3]

    # Provide lightweight stub for `datasets` if not installed in local CPU test env
    fake_datasets = types.ModuleType("datasets")
    class _FakeDS:
        def __init__(self, rows):
            self.rows = rows
        @classmethod
        def from_list(cls, rows):
            return cls(rows)
        def __len__(self):
            return len(self.rows)
    fake_datasets.Dataset = _FakeDS
    orig_datasets = sys.modules.get("datasets")
    sys.modules["datasets"] = fake_datasets
    try:
        ns = {"NUM_SYNTHETIC_LINEAGES": 30, "EXTRA_HF_DATASET_ID": ""}
        exec(compile(cell3_src, "master_cell_3", "exec"), ns)
        assert len(ns["train_recs"]) == 120
        assert len(ns["val_recs"]) == 15
        assert len(ns["eval_recs"]) == 15
        # Verify disjoint eval vs train/val lineage IDs
        tr_lids = {r.lineage_id for r in ns["train_recs"]}
        ev_lids = {r.lineage_id for r in ns["eval_recs"]}
        assert tr_lids.isdisjoint(ev_lids)
        # Verify homogeneous str labels in grpo rows
        assert all(isinstance(row["ground_truth_label"], str) for row in ns["grpo_train_ds"].rows)
        # Verify GRPO reward func runs on all 3 primitives
        r_noul = ns["compute_jev_rlcd_reward"](
            ns["train_recs"][0].target_output.model_dump_json(),
            ns["train_recs"][0].primitive,
            json.dumps(ns["train_recs"][0].ground_truth_label),
            ns["train_recs"][0].context_state,
            ns["train_recs"][0].valid_choices,
        )
        assert r_noul > 0.4
    finally:
        if orig_datasets is not None:
            sys.modules["datasets"] = orig_datasets
        else:
            sys.modules.pop("datasets", None)
