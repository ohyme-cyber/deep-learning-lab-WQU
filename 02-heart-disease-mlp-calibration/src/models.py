"""PyTorch HeartMLP outputting raw logits (paired with BCEWithLogitsLoss)."""
import torch
import torch.nn as nn


class HeartMLP(nn.Module):
    """Feedforward network outputting raw logits for numerically stable BCEWithLogitsLoss."""

    def __init__(self, n_in: int = 13, hidden: tuple = (32, 16), dropout: float = 0.2):
        super().__init__()
        layers = []
        prev = n_in
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
