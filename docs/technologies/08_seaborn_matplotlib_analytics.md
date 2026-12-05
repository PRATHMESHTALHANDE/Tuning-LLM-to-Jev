# Technology 08: Automated Before/After Analytics (`Seaborn` + `Matplotlib` + `Pandas`)

## Overview & Role in This Project
Raw training logs don't show users whether an LLM actually became a calibrated System-1 engine. Our visualization suite renders **5 publication-grade Seaborn charts** strictly from measured JSON artifacts (`baseline_metrics.json`, `eval_metrics.json`, `baseline_probs.json`, `eval_probs.json`, `trainer_logs.json`) — zero hardcoded dummy numbers.

---

## The 5-Chart Visualization Suite (`src/utils/visualizer.py` & Notebook Cell 7)

| File Name | Chart Type(s) | What It Proves |
| :--- | :--- | :--- |
| `01_before_after_benchmark.png` | Grouped Seaborn `barplot` with % labels | Side-by-side Before vs. After jump across JSON Validity, Macro F1, AUROC, Keep Prob Mean, and `1 - ECE`. |
| `02_calibration_reliability_before_after.png` | 10-bin Seaborn `lineplot` + split `violinplot` | Reliability curve alignment with ideal `y = x` calibration diagonal + binary separation (`y=0` vs `y=1`). |
| `03_training_convergence_curves.png` | Dual-panel Seaborn `lineplot` | Stage A SFT training loss + Stage B RLCD reward-margin/loss trajectory from `trainer.state.log_history`. |
| `04_domain_and_primitive_heatmap.png` | Side-by-side annotated `sns.heatmap` | Accuracy, JSON validity, and positive mean probability across all 5 domains Before vs. After. |
| `05_corpus_and_latency.png` | Horizontal `barplot` + `boxplot` | Balanced sample distribution across domains + System-1 vs. System-2 generation latency in ms. |

---

## Exact Repository Implementation
- [src/utils/visualizer.py](../../src/utils/visualizer.py): Modular chart generator (`generate_all_plots(...)`)
- [scripts/generate_notebooks.py](../../scripts/generate_notebooks.py): Inline Kaggle Cell 7 renderer
- [tests/test_visualizer.py](../../tests/test_visualizer.py): Validates PNG generation & non-empty headers
- [docs/assets/plots/](../assets/plots/): Published PNG artifacts from `Version 4`
