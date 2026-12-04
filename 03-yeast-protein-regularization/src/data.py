"""Data loading and fold-isolated standardization for UCI Yeast 10-class localization."""
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

FEATURES = ["mcg", "gvh", "alm", "mit", "erl", "pox", "vac", "nuc"]
TARGET = "localization_site"
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "yeast.csv"


def load_yeast_data(path: Path = DATA_PATH) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Return (X, y_int, class_names) sorted by class frequency descending."""
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found. Run `python data/download_data.py` first.")
    df = pd.read_csv(path)
    classes = list(df[TARGET].value_counts().index)
    cls_to_id = {c: i for i, c in enumerate(classes)}
    X = df[FEATURES].to_numpy(dtype=np.float64)
    y = df[TARGET].map(cls_to_id).to_numpy(dtype=np.int64)
    return X, y, classes


class Standardizer:
    def fit(self, X: np.ndarray) -> "Standardizer":
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_[self.std_ == 0] = 1.0
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean_) / self.std_
