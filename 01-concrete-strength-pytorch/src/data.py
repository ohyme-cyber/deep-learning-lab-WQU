"""Loading the UCI Concrete Compressive Strength data and leakage-free preprocessing."""
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = [
    "cement", "slag", "fly_ash", "water", "superplasticizer",
    "coarse_agg", "fine_agg", "age",
]
TARGET = "strength"
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "concrete.csv"


def load_data(path=DATA_PATH):
    """Return (X, y) as numpy arrays. Run `python data/download_data.py` first."""
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found. Run `python data/download_data.py` first.")
    df = pd.read_csv(path)
    return df[FEATURES].to_numpy(dtype=np.float64), df[TARGET].to_numpy(dtype=np.float64)


class Standardizer:
    """Fit mean/std on the training fold only, then apply to any fold (no test-set leakage)."""

    def fit(self, X):
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_[self.std_ == 0] = 1.0
        return self

    def transform(self, X):
        return (X - self.mean_) / self.std_


def add_log_age(X):
    """Feature engineering for the linear model: strength grows roughly with log(age)."""
    age = X[:, FEATURES.index("age")]
    return np.column_stack([X, np.log(age)])
