"""Configurable multi-class PyTorch MLP for regularization ablation."""
import torch
import torch.nn as nn


class YeastMLP(nn.Module):
    """Feedforward multi-class classifier with optional Dropout regularization."""

    def __init__(self, n_in: int = 8, n_classes: int = 10, hidden: tuple = (128, 64), dropout: float = 0.0):
        super().__init__()
        layers = []
        prev = n_in
        for h in hidden:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
