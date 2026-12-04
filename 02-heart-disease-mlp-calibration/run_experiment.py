"""Repeated Stratified CV evaluation (ROC-AUC, PR-AUC, Brier, clinical threshold) for Heart Disease.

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
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RepeatedStratifiedKFold

from src.data import FoldPreprocessor, load_heart_data
from src.train import fit_heart_mlp

torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)


def main() -> None:
    X, y = load_heart_data()
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=0)

    names = ["Logistic Regression", "Random Forest", "MLP (PyTorch)"]
    fold_metrics = {n: {"roc_auc": [], "pr_auc": [], "brier": [], "acc": []} for n in names}
    oof_probs = {n: np.zeros(len(y)) for n in names}
    oof_counts = np.zeros(len(y))

    for fold_id, (tr, te) in enumerate(rskf.split(X, y)):
        prep = FoldPreprocessor().fit(X[tr])
        Xtr, Xte = prep.transform(X[tr]), prep.transform(X[te])

        lr = LogisticRegression(max_iter=500, C=1.0).fit(Xtr, y[tr])
        rf = RandomForestClassifier(n_estimators=200, max_depth=5, random_state=fold_id).fit(Xtr, y[tr])
        mlp_predict = fit_heart_mlp(X[tr], y[tr], seed=fold_id)

        preds = {
            "Logistic Regression": lr.predict_proba(Xte)[:, 1],
            "Random Forest": rf.predict_proba(Xte)[:, 1],
            "MLP (PyTorch)": mlp_predict(X[te]),
        }
        oof_counts[te] += 1
        for n, p in preds.items():
            oof_probs[n][te] += p
            fold_metrics[n]["roc_auc"].append(roc_auc_score(y[te], p))
            fold_metrics[n]["pr_auc"].append(average_precision_score(y[te], p))
            fold_metrics[n]["brier"].append(brier_score_loss(y[te], p))
            fold_metrics[n]["acc"].append(accuracy_score(y[te], (p >= 0.5).astype(int)))

    avg_probs = {n: oof_probs[n] / oof_counts for n in names}
    summary = {}
    for n in names:
        summary[n] = {
            f"{m}_mean": round(float(np.mean(vals)), 4)
            for m, vals in fold_metrics[n].items()
        }
        summary[n]["roc_auc_std"] = round(float(np.std(fold_metrics[n]["roc_auc"])), 4)

    # Clinical screening threshold analysis: highest threshold achieving >= 90% recall
    mlp_p = avg_probs["MLP (PyTorch)"]
    thresholds = np.linspace(0.05, 0.90, 86)
    recalls = [recall_score(y, mlp_p >= t) for t in thresholds]
    valid_ts = [t for t, r in zip(thresholds, recalls) if r >= 0.90]
    chosen_t = float(max(valid_ts)) if valid_ts else 0.5

    results = {
        "n_samples": int(len(y)),
        "positive_rate": round(float(y.mean()), 4),
        "cv_5x3": summary,
        "clinical_threshold_90pct_recall": {
            "threshold": round(chosen_t, 2),
            "recall": round(float(recall_score(y, mlp_p >= chosen_t)), 4),
            "accuracy": round(float(accuracy_score(y, mlp_p >= chosen_t)), 4),
        },
    }
    (OUT / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Figure 1: ROC, PR, and Calibration curves
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0))
    for n in names:
        p = avg_probs[n]
        fpr, tpr, _ = roc_curve(y, p)
        axes[0].plot(fpr, tpr, label=f"{n} ({summary[n]['roc_auc_mean']:.3f})")
        prec, rec, _ = precision_recall_curve(y, p)
        axes[1].plot(rec, prec, label=f"{n} ({summary[n]['pr_auc_mean']:.3f})")
        prob_true, prob_pred = calibration_curve(y, p, n_bins=8, strategy="quantile")
        axes[2].plot(prob_pred, prob_true, marker="o", label=f"{n} (Brier {summary[n]['brier_mean']:.3f})")

    axes[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[0].set_title("ROC Curve (5×3 OOF)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=8)

    axes[1].set_title("Precision-Recall Curve")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(fontsize=8)

    axes[2].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[2].set_title("Probability Calibration")
    axes[2].set_xlabel("Mean Predicted Probability")
    axes[2].set_ylabel("Observed Positive Rate")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "roc_pr_calibration.png", dpi=150)

    # Figure 2: Clinical threshold vs Recall / Accuracy
    accs = [accuracy_score(y, mlp_p >= t) for t in thresholds]
    fig, ax = plt.subplots(figsize=(6.8, 4.0))
    ax.plot(thresholds, recalls, label="Recall (Sensitivity)", lw=1.8)
    ax.plot(thresholds, accs, label="Accuracy", lw=1.5)
    ax.axvline(chosen_t, color="crimson", ls="--", label=f"90% Recall threshold = {chosen_t:.2f}")
    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Score")
    ax.set_title("HeartMLP Clinical Screening Threshold Tradeoff")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "threshold_recall_tradeoff.png", dpi=150)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
