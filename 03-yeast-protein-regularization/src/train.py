"""Controlled regularization & class-weighting trainer for 10-class Yeast localization."""
import copy
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, TensorDataset

from .data import Standardizer
from .models import YeastMLP


def fit_yeast_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_classes: int,
    seed: int = 0,
    hidden: tuple = (128, 64),
    dropout: float = 0.0,
    weight_decay: float = 0.0,
    use_class_weights: bool = False,
    early_stop: bool = False,
    lr: float = 2e-3,
    max_epochs: int = 250,
    patience: int = 35,
):
    """Train YeastMLP with controlled regularization flags; returns (predict_fn, history)."""
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    tr_idx, va_idx = next(splitter.split(X_train, y_train))

    scaler = Standardizer().fit(X_train[tr_idx])
    Xtr = torch.as_tensor(scaler.transform(X_train[tr_idx]), dtype=torch.float32)
    Xva = torch.as_tensor(scaler.transform(X_train[va_idx]), dtype=torch.float32)
    ytr = torch.as_tensor(y_train[tr_idx], dtype=torch.long)
    yva = torch.as_tensor(y_train[va_idx], dtype=torch.long)

    weight_tensor: Optional[torch.Tensor] = None
    if use_class_weights:
        counts = np.bincount(y_train[tr_idx], minlength=n_classes).astype(np.float64)
        counts = np.maximum(counts, 1.0)
        # Dampened inverse frequency (sqrt) prevents extreme gradient spikes on ERL (n=5)
        weights = np.sqrt(counts.sum() / (n_classes * counts))
        weight_tensor = torch.as_tensor(weights, dtype=torch.float32)

    torch.manual_seed(seed)
    model = YeastMLP(n_in=X_train.shape[1], n_classes=n_classes, hidden=hidden, dropout=dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss(weight=weight_tensor)
    loader = DataLoader(
        TensorDataset(Xtr, ytr),
        batch_size=32,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )

    best_val, best_state, wait, history = float("inf"), None, 0, []
    for epoch in range(1, max_epochs + 1):
        model.train()
        tr_sum = 0.0
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            tr_sum += float(loss.item()) * len(xb)
        model.eval()
        with torch.no_grad():
            va_loss = float(loss_fn(model(Xva), yva).item())
        history.append((epoch, tr_sum / len(Xtr), va_loss))

        if va_loss < best_val:
            best_val = va_loss
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if early_stop and wait >= patience:
                break

    if early_stop and best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    def predict(X: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            logits = model(torch.as_tensor(scaler.transform(X), dtype=torch.float32))
            return logits.argmax(dim=1).numpy()

    return predict, history
