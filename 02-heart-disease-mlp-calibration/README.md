**English** | [简体中文](README.zh-CN.md)

# Heart Disease Diagnosis with PyTorch MLP: Calibration & Clinical Thresholding

Binary cardiovascular diagnosis on the UCI Cleveland Heart Disease dataset (**303 patients, 13 clinical features**) evaluated with **5×3 Repeated Stratified Cross-Validation**. A regularized PyTorch MLP trained with `BCEWithLogitsLoss` achieves **0.9047 ROC-AUC** and the **lowest Brier calibration error (0.1220)** across baselines, and supports cost-sensitive screening thresholding (**92.09% sensitivity at threshold 0.19**).

| Model (5×3 Repeated Stratified CV) | ROC-AUC | PR-AUC | Brier Score ↓ | Accuracy (@ 0.50) |
|---|---|---|---|---|
| Logistic Regression | `0.9023 ± 0.0279` | `0.8967` | `0.1233` | `0.8274` |
| Random Forest | `0.9026 ± 0.0318` | `0.8985` | `0.1267` | `0.8317` |
| **MLP (PyTorch, BCEWithLogits)** | **`0.9047 ± 0.0258`** | **`0.9021`** | **`0.1220`** | **`0.8406`** |

![ROC, PR, and Calibration Curves](results/roc_pr_calibration.png)

**Skills:** Python · PyTorch · BCEWithLogitsLoss · Probability Calibration · Repeated Stratified CV · Cost-Sensitive Thresholding · Gradient Verification

---

## Key findings

1. **Calibration matters as much as discrimination in clinical triage.** Alongside competitive ranking (`0.9047` ROC-AUC, `0.9021` PR-AUC), `HeartMLP` produces well-calibrated risk probabilities (`Brier = 0.1220`), avoiding the overconfidence common in uncalibrated classifiers.
2. **Threshold tuning aligns the model with asymmetric clinical costs.** At the default `0.50` cutoff, false negatives carry severe medical risk. Lowering the screening cutoff to **`0.19`** raises out-of-fold sensitivity (recall) to **`92.09%`** while retaining `74.59%` overall accuracy (see `results/threshold_recall_tradeoff.png`).
3. **Numerical stability via `BCEWithLogitsLoss`.** Outputting raw logits instead of embedding `nn.Sigmoid()` inside the network prevents double-sigmoid saturation bugs and pairs cleanly with log-sum-exp numerical stability.

![Clinical Screening Threshold Tradeoff](results/threshold_recall_tradeoff.png)

## Approach

- **Zero-Leakage Fold Preprocessing (`src/data.py`)**: Missing UCI values (`?` in `ca` and `thal`) are median-imputed and standardized strictly inside each training fold (`FoldPreprocessor`).
- **Repeated Stratified CV (`run_experiment.py`)**: Because 303 samples produce noisy single-split estimates, all models are evaluated over **15 stratified splits (5 folds × 3 repeats)** with internal stratified early stopping for the MLP.
- **Gradient Verification (`tests/test_bce_gradients.py`)**: Hand-derived gradients for `BCEWithLogitsLoss` on linear and 1-hidden-layer ReLU networks are verified against PyTorch autograd.

## Reproduce

```bash
pip install -r ../requirements.txt
python data/download_data.py
python run_experiment.py
python tests/test_bce_gradients.py
```

## Data and acknowledgements

- **Data**: Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1988). *Heart Disease* [Dataset]. UCI Machine Learning Repository (`doi:10.24432/C52P4X`, CC BY 4.0). Raw CSVs are gitignored.
- *Independent portfolio implementation inspired by topics studied in deep learning coursework. Contains no proprietary course materials or assignment files.*
