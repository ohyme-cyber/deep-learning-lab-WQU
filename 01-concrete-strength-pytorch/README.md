**English** | [简体中文](README.zh-CN.md)

# Predicting Concrete Strength with PyTorch

Predicting the compressive strength of concrete from its mix recipe and age. A small neural network cuts the prediction error **by about 50% compared with linear regression** (RMSE 5.2 vs 10.5 MPa, 5-fold cross-validation).

| Model | RMSE (MPa), 5-fold CV | R² |
|---|---|---|
| Predict the mean | 16.70 ± 0.57 | 0.00 |
| Linear regression | 10.47 ± 0.57 | 0.61 |
| Linear regression + log(age) | 7.06 ± 0.25 | 0.82 |
| **MLP (PyTorch)** | **5.17 ± 0.16** | **0.90** |

![Predicted vs actual strength](results/pred_vs_actual.png)

**Skills:** Python · PyTorch · NumPy · pandas · scikit-learn · cross-validation · feature engineering · regression

---

## Key findings

1. **Age is strongly non-linear.** Strength rises quickly in the first month and then levels off (see `results/strength_vs_age.png`). A straight line can't capture this: in cross-validation, linear regression over-predicts concrete younger than 7 days by 13.7 MPa on average, and under-predicts concrete aged 1–3 months by 8.2 MPa.
2. **One engineered feature does most of the work.** Adding `log(age)` to the linear model removes about a third of its error (10.5 → 7.1 MPa) with no change to the model itself.
3. **The neural network captures what is left.** The remaining gain (7.1 → 5.2 MPa) comes from interactions between ingredients (for example, the effect of adding cement depends on how much water is in the mix). Those interactions are hard to specify by hand.

## Approach

- **Leakage-free evaluation.** I used 5-fold cross-validation, and all preprocessing is fitted inside each training fold. That includes standardizing the features and the target, and choosing the early-stopping point. No statistics from the test fold are used.
- **Baselines first.** I compared the network with a mean predictor and with closed-form least squares (`np.linalg.lstsq`), so the gain from the network can be measured.
- **Training.** The network has two hidden layers (64 and 32 units, ReLU). It is trained with Adam on mini-batches of 32. Early stopping uses a 15% validation split with a patience of 100 epochs, and the best weights are restored at the end.
- **Correctness checks.** `tests/test_gradients.py` derives the gradients of the MSE loss by hand for a linear model and for a one-hidden-layer ReLU network, and checks them against PyTorch autograd.

![Learning curve](results/learning_curve.png)

## Reproduce

```bash
pip install -r requirements.txt
python data/download_data.py     # downloads the UCI dataset to data/concrete.csv
python run_experiment.py         # about 1 minute on a laptop CPU; writes results/
python tests/test_gradients.py
```

## Project structure

```
├── data/download_data.py   # fetches the public dataset (the data itself is not committed)
├── src/
│   ├── data.py             # loading, train-fold-only standardization, log(age) feature
│   ├── models.py           # closed-form OLS and a configurable MLP
│   └── train.py            # mini-batch training with early stopping
├── run_experiment.py       # 5-fold CV for all models, saves metrics and figures
├── tests/test_gradients.py # hand-derived gradients vs autograd
└── results/                # metrics.json and figures
```

## Limitations and next steps

- The dataset is small (1,030 mixes from one study), so results may not transfer to other materials or labs.
- Tree-based models (e.g. gradient boosting) are a natural next baseline for tabular data like this.
- I have not tuned hyperparameters systematically. A nested cross-validation search would give a fairer estimate.

## Data and acknowledgements

- Data: Yeh, I. (1998). *Concrete Compressive Strength* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5PK67. Licensed under CC BY 4.0.
- The topic was inspired by a deep learning course I took. This repository is my own independent implementation on the public dataset and contains no course materials.
