# Cost-Sensitive Predictive Maintenance & Post-Hoc Calibration (PyTorch)

Reproducible PyTorch machine learning engineering project that trains, calibrates, and evaluates a cost-sensitive binary failure predictor on the [UCI AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/ml/datasets/AI4I+2020+Predictive+Maintenance+Dataset) (10,000 rows, 3.39% failure rate).

## Problem Setup & Asymmetric Cost Structure

In industrial maintenance, prediction errors have highly asymmetric financial consequences:

| Error Type | Operational Meaning | Unit Cost |
| :--- | :--- | ---: |
| **False Negative (FN)** | Missed failure causing unplanned machine breakdown | **$1,500** |
| **False Positive (FP)** | False alarm triggering a routine inspection | **$100** |

Total operational cost is defined as:

$$\text{Total Cost} = 1500 \times \text{FN} + 100 \times \text{FP}$$

Under calibrated probabilities, this 15:1 cost ratio implies a theoretical Bayes-optimal decision threshold of $t^* = \frac{100}{1500 + 100} = 0.0625$, far below the default `0.50` cutoff.

## Leakage-Free Data Pipeline (`src/features.py`)

To mirror real-world deployment and prevent data leakage:

1. **Strict Chronological Split (70 / 15 / 15):** Rows are sorted ascending by `UDI` with no shuffling across time:
   - **Train:** `UDI 1–7,000` (7,000 rows, 278 failures, 3.97% failure rate)
   - **Validation:** `UDI 7,001–8,500` (1,500 rows, 32 failures, 2.13% failure rate)
   - **Test:** `UDI 8,501–10,000` (1,500 rows, 29 failures, 1.93% failure rate)
2. **Explicit Leakage Removal:** Identifier columns (`UDI`, `Product ID`) and post-hoc failure-mode indicator columns (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) are dropped prior to modeling; the target is `Machine failure`.
3. **Physics-Informed Features:**
   - `temp_diff = Process temperature [K] - Air temperature [K]`
   - `power_proxy = Torque [Nm] * Rotational speed [rpm]`
4. **Train-Only Feature Scaling:** `Type` (`L`, `M`, `H`) is deterministically one-hot encoded, and `StandardScaler` is fit strictly on the 7 numeric training features before transforming validation and test splits (10 total model inputs).
5. **Reproducibility:** Fixed random seed (`42`) across Python, NumPy, and PyTorch.

## Methodology

- **Architecture (`src/model.py`):** `ResidualMLP` for tabular binary classification — input linear projection + `LayerNorm` + `GELU`, two residual blocks (`Linear -> LayerNorm -> GELU -> Dropout(0.25) -> Linear + skip`), and a linear head outputting raw logits (`[N, 1]`).
- **Training (`src/train.py`):** Both runs share identical hyperparameters (`AdamW`, `lr=5e-4`, `weight_decay=1e-3`, `batch_size=256`, gradient clipping `max_norm=1.0`, `CosineAnnealingLR`, early stopping on validation PR-AUC with `patience=25`) and log per-epoch losses, validation PR-AUC, and gradient norms to local MLflow (`mlruns/`, experiment `predictive-maintenance-calibration`):
  - `baseline_bce`: standard `BCEWithLogitsLoss` (best epoch 52, val PR-AUC `0.7574`).
  - `asymmetric_loss_15x`: `AsymmetricBCELoss(fn_weight=15.0, fp_weight=1.0)` implemented via numerically stable per-sample weighted `F.binary_cross_entropy_with_logits` (`src/losses.py`; best epoch 76, val PR-AUC `0.7344`).
- **Post-Hoc Calibration & Thresholding (`src/calibration.py`, `src/evaluate.py`):**
  - `TemperatureScaler` learns a single scalar temperature $T$ (initialized to `1.0`) on validation logits via `torch.optim.LBFGS` minimizing validation NLL (`BCEWithLogitsLoss`).
  - Decision thresholds are swept from `0.01` to `0.99` strictly on validation calibrated probabilities to minimize operational cost, then frozen and evaluated on the holdout test set.

## Holdout Test Results

Exact metrics recorded in [`reports/metrics_summary.json`](reports/metrics_summary.json) on the chronological test split ($N = 1{,}500$, 29 failures):

| Model Variant | Calibration | Threshold | Temp ($T$) | PR-AUC | ROC-AUC | Brier | ECE | FN | FP | Total Cost ($) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline BCE | Uncalibrated | 0.50 | 1.00 | 0.7107 | 0.9713 | 0.0096 | 0.0088 | 15 | 2 | **$22,700** |
| Baseline BCE | Temperature Scaled | 0.05 | 1.10 | 0.7107 | 0.9713 | 0.0095 | 0.0078 | 8 | 25 | **$14,500** |
| Asymmetric Loss 15x | Uncalibrated | 0.50 | 1.00 | 0.7350 | 0.9411 | 0.0136 | 0.0161 | 8 | 15 | **$13,500** |
| Asymmetric Loss 15x | Temperature Scaled | 0.74 | 1.35 | 0.7350 | 0.9411 | 0.0133 | 0.0130 | 9 | 8 | **$14,300** |

### Key Takeaways

- **Cost Reduction:** Accounting for the 15:1 failure asymmetry reduces holdout operational cost by **36.1%–40.5%** compared to uncalibrated BCE at the default `0.50` threshold (`$22,700` down to `$13,500–$14,500`), cutting missed failures nearly in half (`15 -> 8`).
- **Calibration Effect:** Temperature Scaling preserves rank-based discrimination (identical PR-AUC and ROC-AUC) while lowering both Brier score and ECE on both models (`0.0088 -> 0.0078` for BCE; `0.0161 -> 0.0130` for Asymmetric Loss).
- **Loss Weighting vs. Thresholding Tradeoff:** `Baseline BCE` + Temperature Scaling + validation threshold optimization (`t = 0.05`, close to the theoretical `0.0625` Bayes cutoff) yields well-calibrated probabilities (`ECE = 0.0078`) and strong cost reduction (`$14,500`). `Asymmetric Loss 15x` achieves higher test PR-AUC (`0.7350`) and the lowest holdout cost at `t = 0.50` (`$13,500`) because the 15:1 penalty is baked directly into its logits, though at the cost of higher raw probability distortion (`ECE = 0.0161`) that single-parameter scaling only partially removes without an intercept shift.

## Evaluation Figures

### Reliability Diagrams (Before vs. After Temperature Scaling)
![Reliability Diagrams](reports/figures/reliability_diagram.png)

### Holdout Test Precision-Recall Curves
![Precision-Recall Curves](reports/figures/pr_curve.png)

### Operational Cost vs. Decision Threshold
![Operational Cost vs Threshold](reports/figures/cost_vs_threshold.png)

## Project Structure

```text
pytorch-predictive-maintenance-calibration/
├── data/
│   └── ai4i2020.csv              # UCI AI4I 2020 dataset (10,000 rows)
├── src/
│   ├── features.py               # Chronological split, physics features, train-only scaling
│   ├── model.py                  # ResidualMLP binary classifier
│   ├── losses.py                 # AsymmetricBCELoss (fn_weight=15.0, fp_weight=1.0)
│   ├── calibration.py            # TemperatureScaler, ECE, Brier, cost & threshold optimizer
│   ├── train.py                  # Training loop + MLflow tracking + checkpointing
│   └── evaluate.py               # Calibration, 4-variant evaluation, JSON & plots
├── checkpoints/                  # Saved best checkpoints (*.pt, gitignored)
├── reports/
│   ├── metrics_summary.json      # Structured test/validation metrics summary
│   └── figures/
│       ├── reliability_diagram.png
│       ├── pr_curve.png
│       └── cost_vs_threshold.png
├── requirements.txt              # Pinned package versions
├── .gitignore
└── README.md
```

## Reproducing the Project

```bash
# 1. Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install pinned dependencies
pip install -r requirements.txt

# 3. Train both models (logs metrics to local mlruns/ and saves checkpoints/)
python src/train.py

# 4. Calibrate, evaluate on holdout test set, generate plots & metrics_summary.json
python src/evaluate.py

# 5. Inspect tracked runs, curves, and artifacts in MLflow UI
mlflow ui --backend-store-uri ./mlruns
```
