# Technology 06: Calibration Metrics, Temperature Scaling & 8-Gate Convergence

## Overview & Role in This Project
Standard accuracy alone hides probability miscalibration (e.g., predicting `p = 0.20` on every positive keep item in `Hermes`). Our evaluation engine tracks **proper-scoring calibration, discrimination, and schema reliability** across 8 strict convergence gates.

---

## Implemented Metrics (`src/calibration/metrics.py`)
- **`compute_ece(probs, labels, n_bins=10)`**: 10-bin Expected Calibration Error ($\sum_b \frac{n_b}{N} |\text{acc}(b) - \text{conf}(b)|$).
- **`compute_brier(probs, labels)`**: Mean squared error $\frac{1}{N} \sum (p_i - y_i)^2$.
- **`compute_nll(probs, labels)`**: Clipped binary negative log-likelihood (`eps = 1e-6`).
- **`compute_auroc(probs, labels)`**: Exact pairwise Mann-Whitney rank separation ($0.5$ random, $1.0$ perfect).
- **`compute_macro_f1(y_true, y_pred)`**: Class-balanced F1 where unparseable JSON maps to `__INVALID__` (penalizing invalid formatting directly in F1).
- **`fit_temperature(probs, labels)` / `apply_temperature`**: Brent/scalar logit-space temperature scaling (`scipy.optimize.minimize_scalar`) for optional post-hoc recalibration without modifying weights.

---

## 8-Gate Convergence System (`ConvergenceGate`)

| Gate | Target Threshold | Measured (`Aachal` Cycle 1) | Status |
| :--- | :---: | :---: | :---: |
| `min_json_schema_validity` | `>= 0.99` | `0.9867` (`148/150`) | Close (`-0.0033`) |
| `max_ece` (`noul`) | `<= 0.05` | `0.0753` | Close (`+0.0253`) |
| `max_brier_score` | `<= 0.14` | **`0.1166`** | **PASS** |
| `min_macro_f1` | `>= 0.82` | `0.5428` | Needs Cycle 2 (`choice_routing`) |
| `min_auroc` | `>= 0.88` | **`0.9213`** | **PASS** |
| `min_positive_keep_prob_mean` | `>= 0.55` | **`0.6781`** | **PASS** *(Collapse fixed)* |
| `max_choice_ece` | `<= 0.08` | `0.3072` | Needs Cycle 2 |
| `max_score_mae` | `<= 0.15` | **`0.0000`** | **PASS** |

*Note*: Unparsed `choice`/`score` batches default to `1.0` error (fixed in `Version 2`) so a zero-JSON baseline never falsely reports `0.0` error.

---

## Exact Repository Implementation
- [src/calibration/metrics.py](../../src/calibration/metrics.py) & [tests/test_calibration_metrics.py](../../tests/test_calibration_metrics.py)
- [configs/evaluation.yaml](../../configs/evaluation.yaml)
