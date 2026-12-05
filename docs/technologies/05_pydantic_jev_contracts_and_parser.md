# Technology 05: Typed Decision Contracts & Resilient JSON Parser (`Pydantic v2`)

## Overview & Role in This Project
Downstream autonomous agents require guaranteed typed payloads without brittle regex ad-hoc parsing. We model every Jev output strictly using **Pydantic v2 (`>= 2.7`)** validators and a deterministic recovery parser (`parse_jev_output`).

---

## The Three Jev Primitives (`src/dataset/schema.py`)

| Primitive | Schema Model | Enforced Field Invariants |
| :--- | :--- | :--- |
| **`noul`** | `NoulOutput` | `decision: bool`, `probability: float ∈ [0, 1]`, `evidence_anchors: list[str]`, `rationale: str`. Cross-field validator: `decision=True` requires `probability >= 0.50`; `decision=False` requires `probability < 0.50`. |
| **`choice`** | `ChoiceOutput` | `choice: str`, `confidence: float ∈ [0, 1]`, `alternatives_probs: dict[str, float]`, `rationale: str`. When `alternatives_probs` is present, sum must equal `1.0 ± 0.02`, must include `choice`, and must match `confidence ± 0.02`. |
| **`score`** | `ScoreOutput` | `score: float ∈ [0, 1]`, `confidence: float ∈ [0, 1]`, `evidence_anchors: list[str]`, `rationale: str`. |

---

## Resilient Parser (`src/inference/schema_parser.py`)
`parse_jev_output(raw_text, expected_primitive, valid_choices=None)` performs safe extraction **without relaxing schema correctness**:
1. Strips `<think>...</think>` blocks emitted in System-2 reasoning traces.
2. Unwraps ```json ... ``` markdown fences if present.
3. Falls back to outermost `{ ... }` JSON object slice and repairs trailing commas (`_COMMA_RE`).
4. Runs `model_validate(payload)` against `NoulOutput` / `ChoiceOutput` / `ScoreOutput` and verifies `parsed.choice in valid_choices` when `choice` enums are specified.

---

## Exact Repository Implementation
- [src/dataset/schema.py](../../src/dataset/schema.py) & [tests/test_schema.py](../../tests/test_schema.py)
- [src/inference/schema_parser.py](../../src/inference/schema_parser.py)
- [notebooks/01_kaggle_t4_jev_master.ipynb](../../notebooks/01_kaggle_t4_jev_master.ipynb): Cell 3
