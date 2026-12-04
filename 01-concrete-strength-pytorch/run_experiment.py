"""Compare models with 5-fold cross-validation and save metrics + figures to results/.

Usage:  python run_experiment.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.model_selection import KFold

from src.data import FEATURES, add_log_age, load_data, Standardizer
from src.models import LinearOLS
from src.train import fit_mlp

torch.set_num_threads(1)
OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)


def rmse(y, p):
    return float(np.sqrt(np.mean((y - p) ** 2)))


def r2(y, p):
    return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))


def main(n_splits=5, seed=0):
    X, y = load_data()
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    names = ["Mean baseline", "Linear regression", "Linear + log(age)", "MLP (PyTorch)"]
    oof = {n: np.zeros_like(y) for n in names}
    histories = []

    for k, (tr, te) in enumerate(kf.split(X)):
        oof["Mean baseline"][te] = y[tr].mean()
        oof["Linear regression"][te] = LinearOLS().fit(X[tr], y[tr]).predict(X[te])
        Xl = add_log_age(X)
        s = Standardizer().fit(Xl[tr])
        oof["Linear + log(age)"][te] = LinearOLS().fit(s.transform(Xl[tr]), y[tr]).predict(s.transform(Xl[te]))
        predict, hist = fit_mlp(X[tr], y[tr], seed=seed + k)
        oof["MLP (PyTorch)"][te] = predict(X[te])
        histories.append(hist)
        print(f"fold {k + 1}/{n_splits} done, MLP stopped at epoch {len(hist)}")

    folds = list(kf.split(X))
    table = {}
    for n in names:
        per_fold = [rmse(y[te], oof[n][te]) for _, te in folds]
        table[n] = {"rmse_mean": float(np.mean(per_fold)), "rmse_std": float(np.std(per_fold)),
                    "r2_oof": r2(y, oof[n])}
    (OUT / "metrics.json").write_text(json.dumps(table, indent=2))

    # Figure 1: predicted vs actual (out-of-fold)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharex=True, sharey=True)
    for ax, n in zip(axes, ["Linear regression", "MLP (PyTorch)"]):
        ax.scatter(y, oof[n], s=8, alpha=0.5)
        ax.plot([0, 85], [0, 85], color="black", lw=1)
        ax.set_title(f"{n}: RMSE {table[n]['rmse_mean']:.2f} MPa")
        ax.set_xlabel("Actual strength (MPa)")
    axes[0].set_ylabel("Predicted strength (MPa)")
    fig.tight_layout()
    fig.savefig(OUT / "pred_vs_actual.png", dpi=150)

    # Figure 2: learning curve of the first fold (standardized MSE)
    h = np.array(histories[0])
    best = int(h[np.argmin(h[:, 2]), 0])
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(h[:, 0], h[:, 1], label="train")
    ax.plot(h[:, 0], h[:, 2], label="validation")
    ax.axvline(best, color="gray", ls="--", label=f"best epoch {best}")
    ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE (standardized target)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "learning_curve.png", dpi=150)

    # Figure 3: why log(age) helps -- strength vs age
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(X[:, FEATURES.index("age")], y, s=8, alpha=0.4)
    ax.set_xscale("log")
    ax.set_xlabel("Age (days, log scale)")
    ax.set_ylabel("Strength (MPa)")
    fig.tight_layout()
    fig.savefig(OUT / "strength_vs_age.png", dpi=150)

    for n in names:
        print(f"{n:20s} RMSE {table[n]['rmse_mean']:.2f} ± {table[n]['rmse_std']:.2f}   R2 {table[n]['r2_oof']:.3f}")


if __name__ == "__main__":
    main()
