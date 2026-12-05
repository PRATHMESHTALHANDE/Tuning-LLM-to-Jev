---
name: jev-decision-tuning
description: >-
  Train and calibrate an open-weights LLM into a Jev-style System-1 calibrated
  decision, routing, and gating model supporting noul, choice, and score primitives.
  Use when designing Jev datasets, RLCD/GRPO rewards, or calibration evaluations.
---

# Jev Decision & Calibration Tuning Skill

Use this skill when building datasets, training objectives, or evaluations that turn an open-weights LLM into a calibrated `Jev` decision engine.

## 1. Jev Decision Primitives

Every training and evaluation sample maps to one of three typed primitives:
1. **`noul` (Calibrated Boolean Probability)**: Outputs a JSON decision with `decision: true|false` and calibrated `probability` $p \in [0.0, 1.0]$ (e.g., pre-tool safety gate, compaction keep/drop, verification pass/fail).
2. **`choice` (Discrete Routing / Triage)**: Selects from an enumerated set of valid options with calibrated class confidence (e.g., model tier routing, reasoning effort tier, skill/agent selection, failure category).
3. **`score` (Scalar / Ordinal Rating)**: Outputs a bounded score $s \in [0.0, 1.0]$ with calibrated uncertainty (e.g., evidence grounding, skill quality, blast radius).

## 2. Fixing Known Jev Failure Modes (Observed in Hermes Evals)

- **Uncalibrated Threshold Collapse**: Always evaluate **Expected Calibration Error (ECE)**, **Brier Score**, and **Log-Loss** alongside Accuracy/Macro F1. Do not accept a model whose predicted probabilities collapse below or above decision thresholds (`0.50`).
- **Context Window & Prompt-Cache Discipline**: Include realistic long tool-trace and multi-turn histories in training with exact anchor identifiers so the model handles long contexts without degrading to simple recency heuristics.
- **Zero Leakage**: Group train/val/eval splits strictly by `lineage_id` / `session_id` / `source_doc_id`.

## 3. Two-Stage Training Recipe

1. **Stage A — Supervised Fine-Tuning (SFT)**: Train with 4-bit NF4 QLoRA (`fp16` on T4) on strict Pydantic-validated JSON decision targets + concise evidence-grounded rationales, mixed with general reasoning retention samples.
2. **Stage B — RLCD / GRPO / DPO Calibration**: Optimize proper scoring rules (negative Brier score + log-score reward + schema-validity penalty) across sampled rollouts until `ECE <= 0.05` and `JSON Validity >= 99%` on the locked held-out evaluation split.
