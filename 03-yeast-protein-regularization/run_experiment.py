"""Run 5-fold Stratified CV regularization & imbalance ablation on UCI Yeast.

Usage:
    python run_experiment.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold

from src.data import Standardizer, load_yeast_data
from src.train import fit_yeast_mlp

torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)


def main() -> None:
    X, y, classes = load_yeast_data()
    n_classes = len(classes)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

    configs = {
        "Logistic Regression": {"kind": "sk", "fn": lambda Xtr, ytr, s: LogisticRegression(max_iter=600).fit(Xtr, ytr)},
        "Random Forest": {"kind": "sk", "fn": lambda Xtr, ytr, s: RandomForestClassifier(n_estimators=200, random_state=s).fit(Xtr, ytr)},
        "MLP (no regularization)": {"kind": "mlp", "dropout": 0.0, "weight_decay": 0.0, "early_stop": False, "use_class_weights": False},
        "MLP + Dropout(0.3)": {"kind": "mlp", "dropout": 0.3, "weight_decay": 0.0, "early_stop": False, "use_class_weights": False},
        "MLP + L2(1e-2)": {"kind": "mlp", "dropout": 0.0, "weight_decay": 1e-2, "early_stop": False, "use_class_weights": False},
        "MLP + Dropout + L2 + EarlyStop": {"kind": "mlp", "dropout": 0.3, "weight_decay": 1e-2, "early_stop": True, "use_class_weights": False},
        "MLP + Reg + ClassWeights": {"kind": "mlp", "dropout": 0.3, "weight_decay": 1e-2, "early_stop": True, "use_class_weights": True},
    }

    oof_preds = {name: np.zeros_like(y) for name in configs}
    fold_acc = {name: [] for name in configs}
    fold_f1 = {name: [] for name in configs}
    fold0_histories = {}

    for k, (tr, te) in enumerate(skf.split(X, y)):
        scaler = Standardizer().fit(X[tr])
        Xtr_s, Xte_s = scaler.transform(X[tr]), scaler.transform(X[te])

        for name, cfg in configs.items():
            if cfg["kind"] == "sk":
                clf = cfg["fn"](Xtr_s, y[tr], k)
                pred = clf.predict(Xte_s)
            else:
                predict_fn, hist = fit_yeast_mlp(
                    X[tr], y[tr], n_classes=n_classes, seed=k,
                    dropout=cfg["dropout"], weight_decay=cfg["weight_decay"],
                    early_stop=cfg["early_stop"], use_class_weights=cfg["use_class_weights"],
                )
                pred = predict_fn(X[te])
                if k == 0:
                    fold0_histories[name] = np.array(hist)
            oof_preds[name][te] = pred
            fold_acc[name].append(accuracy_score(y[te], pred))
            fold_f1[name].append(f1_score(y[te], pred, average="macro", zero_division=0))

    summary = {}
    for name in configs:
        summary[name] = {
            "accuracy_mean": round(float(np.mean(fold_acc[name])), 4),
            "accuracy_std": round(float(np.std(fold_acc[name])), 4),
            "macro_f1_mean": round(float(np.mean(fold_f1[name])), 4),
            "macro_f1_oof": round(float(f1_score(y, oof_preds[name], average="macro", zero_division=0)), 4),
        }

    # Per-class F1 comparison: unweighted vs class-weighted regularized MLP
    f1_unw = f1_score(y, oof_preds["MLP + Dropout + L2 + EarlyStop"], average=None, zero_division=0)
    f1_w = f1_score(y, oof_preds["MLP + Reg + ClassWeights"], average=None, zero_division=0)

    results = {
        "n_samples": int(len(y)),
        "class_counts": {classes[i]: int((y == i).sum()) for i in range(n_classes)},
        "cv_5fold": summary,
        "per_class_f1_unweighted": {classes[i]: round(float(f1_unw[i]), 3) for i in range(n_classes)},
        "per_class_f1_weighted": {classes[i]: round(float(f1_w[i]), 3) for i in range(n_classes)},
    }
    (OUT / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Figure 1: Regularization Ablation Learning Curves (Fold 0)
    curve_names = [
        "MLP (no regularization)",
        "MLP + Dropout(0.3)",
        "MLP + L2(1e-2)",
        "MLP + Dropout + L2 + EarlyStop",
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), sharex=True, sharey=True)
    for ax, n in zip(axes.ravel(), curve_names):
        h = fold0_histories[n]
        ax.plot(h[:, 0], h[:, 1], label="train loss")
        ax.plot(h[:, 0], h[:, 2], label="val loss")
        ax.set_title(f"{n}\n(CV Acc {summary[n]['accuracy_mean']:.3f})")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Cross-Entropy Loss")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "regularization_ablation_curves.png", dpi=150)

    # Figure 2: Per-class F1 (Unweighted vs Class-Weighted) + Normalized Confusion Matrix
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    x = np.arange(n_classes)
    w = 0.36
    axes[0].bar(x - w / 2, f1_unw, w, label="Reg MLP (unweighted)")
    axes[0].bar(x + w / 2, f1_w, w, label="Reg MLP (class-weighted)")
    axes[0].set_xticks(x, classes, rotation=30)
    axes[0].set_ylabel("OOF F1 Score")
    axes[0].set_title("Impact of Dampened Class Weights Across Imbalanced Classes")
    axes[0].legend(fontsize=8)

    cm = confusion_matrix(y, oof_preds["MLP + Dropout + L2 + EarlyStop"], normalize="true")
    im = axes[1].imshow(cm, cmap="Blues", vmin=0, vmax=1)
    axes[1].set_xticks(range(n_classes), classes, rotation=35)
    axes[1].set_yticks(range(n_classes), classes)
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Actual")
    axes[1].set_title("Normalized OOF Confusion Matrix (Reg MLP)")
    fig.colorbar(im, ax=axes[1], fraction=0.046)
    fig.tight_layout()
    fig.savefig(OUT / "per_class_f1_and_cm.png", dpi=150)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
