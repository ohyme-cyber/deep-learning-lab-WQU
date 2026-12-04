"""Download the UCI Heart Disease (Cleveland) dataset to data/heart.csv.

Source: Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1988). Heart Disease [Dataset].
UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X (CC BY 4.0)

Usage:
    python data/download_data.py
    python data/download_data.py --from-file /path/to/heart.csv
"""
import argparse
import urllib.request
from pathlib import Path

import pandas as pd

URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num",
]
OUT = Path(__file__).resolve().parent / "heart.csv"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--from-file", type=Path, help="Local copy of Cleveland heart.csv")
    args = parser.parse_args()

    if args.from_file:
        df = pd.read_csv(args.from_file)
    else:
        print(f"Downloading {URL} ...")
        with urllib.request.urlopen(URL, timeout=60) as resp:
            df = pd.read_csv(resp, header=None, names=COLUMNS, na_values="?")

    df.to_csv(OUT, index=False)
    print(f"Saved {OUT} ({len(df)} rows, {df.shape[1]} cols)")


if __name__ == "__main__":
    main()
