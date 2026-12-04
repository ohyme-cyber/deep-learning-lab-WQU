"""Loading and leakage-free fold preprocessing for UCI Cleveland Heart Disease data."""
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

FEATURES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal",
]
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "heart.csv"


def load_heart_data(path: Path = DATA_PATH) -> Tuple[np.ndarray, np.ndarray]:
    """Return (X, y_binary) where y_binary=1 indicates angiographic disease (num > 0)."""
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found. Run `python data/download_data.py` first.")
    df = pd.read_csv(path, na_values="?")
    X = df[FEATURES].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    y = (pd.to_numeric(df["num"], errors="coerce").to_numpy() > 0).astype(np.float64)
    return X, y


class FoldPreprocessor:
    """Median imputation + standardization fitted strictly on the training fold."""

    def fit(self, X: np.ndarray) -> "FoldPreprocessor":
        self.medians_ = np.nanmedian(X, axis=0)
        X_imp = self._impute(X)
        self.mean_ = X_imp.mean(axis=0)
        self.std_ = X_imp.std(axis=0)
        self.std_[self.std_ == 0] = 1.0
        return self

    def _impute(self, X: np.ndarray) -> np.ndarray:
        out = X.copy()
        nan_mask = np.isnan(out)
        if nan_mask.any():
            out[nan_mask] = np.take(self.medians_, np.where(nan_mask)[1])
        return out

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (self._impute(X) - self.mean_) / self.std_
