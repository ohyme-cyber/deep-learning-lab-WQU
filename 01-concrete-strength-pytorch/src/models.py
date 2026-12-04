"""Models: closed-form linear regression and a configurable PyTorch MLP."""
import numpy as np
import torch
import torch.nn as nn


class LinearOLS:
    """Ordinary least squares via np.linalg.lstsq (no sklearn)."""

    def fit(self, X, y):
        A = np.column_stack([np.ones(len(X)), X])
        self.beta_, *_ = np.linalg.lstsq(A, y, rcond=None)
        return self

    def predict(self, X):
        return self.beta_[0] + X @ self.beta_[1:]


class MLP(nn.Module):
    """Fully connected network: Linear -> ReLU -> ... -> Linear."""

    def __init__(self, n_in=8, hidden=(64, 32), n_out=1):
        super().__init__()
        layers, prev = [], n_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        layers.append(nn.Linear(prev, n_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)
