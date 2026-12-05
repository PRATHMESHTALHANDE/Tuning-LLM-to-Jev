# Technology 04: RLCD Calibration (`DPOTrainer` / `GRPOTrainer` & Proper Scoring Rules)

## Overview & Role in This Project
SFT alone teaches JSON *syntax*, not calibrated probabilities (`Hermes` suffered a `0.20` collapse at a `0.50` threshold). **Stage B (RLCD — Reinforcement Learning for Calibrated Decisions)** optimizes probabilities toward **proper scoring rules** so predicted `p = 0.80` matches `~80%` empirical frequency.

---

## Proper Scoring Rule Reward Suite (`src/calibration/rewards.py`)
1. **Schema Validity Penalty / Bonus**: `+0.20` when output parses and validates strictly against Pydantic v2 (`NoulOutput`, `ChoiceOutput`, `ScoreOutput`); **`-1.0`** if malformed or enum-invalid.
2. **Brier Proper Scoring Reward** (`brier_reward`):
   $$R_{\text{Brier}}(p, y) = 1.0 - (p - y)^2$$
   Strictly maximized when reported probability $p$ equals true outcome frequency.
3. **Clipped Log-Score Reward** (`log_score_reward`):
   Clips $p \in [0.02, 0.98]$ and logs normalized cross-entropy (`clip_floor = -4.0`), heavily penalizing overconfident errors (e.g. predicting `p = 0.97` when `y = 0`).
4. **Evidence Anchor Bonus**: `+0.10` weighted fraction of stated `evidence_anchors` found verbatim inside `context_state`.

---

## Dual Stage-B Tracks: Calibrated Brier-DPO vs. Online GRPO
- **Calibrated Brier-DPO (`_BalancedDPOTrainer`, default on Kaggle 6h quota)**:
  - Builds contrastive `(chosen, rejected)` pairs (`to_dpo_rows`): pairs well-calibrated targets against both flipped wrong decisions and **subtle overconfident negatives** (`p = 0.96` when true `p ∈ [0.25, 0.75]`).
  - Uses `ref_model=None` + `precompute_ref_log_probs=True` (`beta=0.1`, `lr=2e-5`) to avoid loading a second 14B/32B model into 29 GB VRAM, wrapped in `torch.amp.autocast("cuda", dtype=torch.float16)`.
  - Ran `~2.6 hours` in `Version 4`, cutting NLL from `10.0 -> 0.3694`, Brier from `1.0 -> 0.1166`, and lifting `positive_keep_prob_mean` to `0.6781`.
- **Online `GRPOTrainer` (`grpo_jev_reward_func`)**:
  - Live proper-scoring rollout scoring for custom extended GPU budgets (`RL_METHOD="grpo"`, `num_generations=2..4`).

---

## Exact Repository Implementation
- [src/calibration/rewards.py](../../src/calibration/rewards.py) & [tests/test_rewards.py](../../tests/test_rewards.py)
- [scripts/generate_notebooks.py](../../scripts/generate_notebooks.py): Cell 3 (`compute_jev_rlcd_reward`, `to_dpo_rows`, `grpo_jev_reward_func`) & Cell 6 (`_BalancedDPOTrainer`, `GRPOTrainer`)
