"""Training loop with stratified validation split and early stopping for HeartMLP."""
import copy

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, TensorDataset

from .data import FoldPreprocessor
from .models import HeartMLP


def fit_heart_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int = 0,
    hidden: tuple = (32, 16),
    dropout: float = 0.2,
    lr: float = 2e-3,
    weight_decay: float = 1e-3,
    batch_size: int = 32,
    max_epochs: int = 400,
    patience: int = 40,
):
    """Fit HeartMLP using an internal stratified validation split; returns predict_proba(X)."""
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.18, random_state=seed)
    tr_idx, va_idx = next(splitter.split(X_train, y_train))

    prep = FoldPreprocessor().fit(X_train[tr_idx])
    Xtr = torch.as_tensor(prep.transform(X_train[tr_idx]), dtype=torch.float32)
    Xva = torch.as_tensor(prep.transform(X_train[va_idx]), dtype=torch.float32)
    ytr = torch.as_tensor(y_train[tr_idx], dtype=torch.float32).unsqueeze(1)
    yva = torch.as_tensor(y_train[va_idx], dtype=torch.float32).unsqueeze(1)

    torch.manual_seed(seed)
    model = HeartMLP(n_in=X_train.shape[1], hidden=hidden, dropout=dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()
    loader = DataLoader(
        TensorDataset(Xtr, ytr),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )

    best_loss, best_state, wait = float("inf"), None, 0
    for _ in range(max_epochs):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(Xva), yva).item())
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()

    def predict_proba(X: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            logits = model(torch.as_tensor(prep.transform(X), dtype=torch.float32)).squeeze(1)
            return torch.sigmoid(logits).numpy()

    return predict_proba
