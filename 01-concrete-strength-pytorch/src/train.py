"""Mini-batch training with a validation split and early stopping."""
import copy

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .data import Standardizer
from .models import MLP


def _t(a):
    return torch.as_tensor(a, dtype=torch.float32)


def fit_mlp(X_train, y_train, seed=0, hidden=(64, 32), lr=1e-3, batch_size=32,
            max_epochs=2000, patience=100, val_frac=0.15):
    """Train an MLP on (X_train, y_train). Returns a predict function and the loss history.

    A random `val_frac` of the training fold is held out for early stopping; the scaler is
    fitted on the remaining rows only, so neither the validation nor the test data leak in.
    """
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X_train))
    n_val = int(len(idx) * val_frac)
    va, tr = idx[:n_val], idx[n_val:]

    scaler = Standardizer().fit(X_train[tr])
    y_mean, y_std = y_train[tr].mean(), y_train[tr].std()
    Xtr, Xva = _t(scaler.transform(X_train[tr])), _t(scaler.transform(X_train[va]))
    ytr = _t((y_train[tr] - y_mean) / y_std).unsqueeze(1)
    yva = _t((y_train[va] - y_mean) / y_std).unsqueeze(1)

    torch.manual_seed(seed)
    model = MLP(X_train.shape[1], hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))

    best, best_state, wait, history = float("inf"), None, 0, []
    for epoch in range(1, max_epochs + 1):
        model.train()
        total = 0.0
        for xb, yb in loader:
            loss = loss_fn(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
        model.eval()
        with torch.no_grad():
            val = loss_fn(model(Xva), yva).item()
        history.append((epoch, total / len(Xtr), val))
        if val < best:
            best, best_state, wait = val, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()

    def predict(X):
        with torch.no_grad():
            out = model(_t(scaler.transform(X))).squeeze(1).numpy()
        return out * y_std + y_mean

    return predict, history
