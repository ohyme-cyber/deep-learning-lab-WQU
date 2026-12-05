**English** | [简体中文](README.zh-CN.md)

# Protein Localization Classification: Regularization & Imbalance Ablation

Controlled ablation study on the UCI Yeast 10-class protein localization dataset (**1,484 proteins, 8 sequence-derived features**, extreme **93:1 class imbalance** from `CYT=463` to `ERL=5`). Regularization rescues a high-capacity PyTorch MLP from severe overfitting, lifting 5-fold Stratified CV accuracy by **+7.4 percentage points** (`52.22% → 59.57%`) and Macro-F1 from **`0.4950` to `0.5690`** (with `Dropout(0.3)`).

| Model (5-Fold Stratified CV) | Accuracy | Macro-F1 (Fold Mean) | Macro-F1 (OOF) |
|---|---|---|---|
| Logistic Regression | `0.5903 ± 0.0254` | `0.5560` | `0.5559` |
| **Random Forest** | **`0.6125 ± 0.0334`** | `0.5534` | `0.5676` |
| MLP (no regularization) | `0.5222 ± 0.0285` | `0.4950` | `0.5113` |
| **MLP + Dropout(0.3)** | `0.5923 ± 0.0329` | **`0.5690`** | **`0.5722`** |
| MLP + L2(`1e-2`) | `0.5344 ± 0.0278` | `0.4858` | `0.5060` |
| **MLP + Dropout + L2 + EarlyStop** | **`0.5957 ± 0.0285`** | `0.5591` | `0.5597` |
| MLP + Reg + Dampened ClassWeights | `0.5944 ± 0.0279` | `0.5488` | `0.5447` |

![Regularization Ablation Learning Curves](results/regularization_ablation_curves.png)

**Skills:** Python · PyTorch · Dropout & L2 Regularization · Early Stopping · Imbalanced Multi-Class Classification · Controlled Ablation · Autograd Verification

---

## Key findings

1. **Unregularized MLPs overfit severely on small tabular data.** Without regularization, the `(128, 64)` MLP memorizes training noise and drops to **`52.22%` CV accuracy**—nearly 7 points below simple Logistic Regression (`59.03%`).
2. **Dropout outperforms standalone L2 here.** Adding `Dropout(0.3)` lifts accuracy to **`59.23%`** and achieves the best Macro-F1 (**`0.5722` OOF**), whereas L2 (`1e-2`) alone underfits minority clusters (`0.4858` Macro-F1). Combining `Dropout + L2 + EarlyStop` reaches **`59.57%`**.
3. **Class weighting trades boundary sharpness across rare classes.** Sqrt-dampened class weights lift `ME2` (`n=51`) F1 from **`0.310 → 0.396`**, while `VAC` (`n=30`) remains `0.000` F1 due to feature-space overlap with `CYT`/`NUC`.
4. **Honest baseline comparison.** Random Forest remains the highest-accuracy model (`61.25%`) on this 8-feature tabular dataset, while `Dropout(0.3)` MLP edges out Random Forest on OOF Macro-F1 (`0.5722` vs `0.5676`).

![Per-Class F1 and Confusion Matrix](results/per_class_f1_and_cm.png)

## Approach

- **Fixed-Architecture Ablation (`src/models.py`, `src/train.py`)**: Holds network capacity `(128, 64)` and optimizer (`AdamW`) constant while toggling Dropout, weight decay, early stopping, and dampened inverse-frequency class weights inside 5-fold Stratified CV.
- **Gradient Verification (`tests/test_ce_gradients.py`)**: Verifies hand-derived `Softmax + CrossEntropy` gradients against PyTorch autograd.

## Reproduce

```bash
pip install -r ../requirements.txt
python data/download_data.py
python run_experiment.py
python tests/test_ce_gradients.py
```

## Data and acknowledgements

- **Data**: Horton, P. & Nakai, K. (1996). *Yeast* [Dataset]. UCI Machine Learning Repository (`doi:10.24432/C5KG68`, CC BY 4.0). Raw CSVs are gitignored.
- *Independent portfolio implementation inspired by topics studied in deep learning coursework. Contains no proprietary course materials or assignment files.*
