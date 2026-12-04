"""Download UCI Yeast Protein Localization Sites dataset to data/yeast.csv.

Source: Horton, P. & Nakai, K. (1996). Yeast [Dataset].
UCI Machine Learning Repository. https://doi.org/10.24432/C5KG68 (CC BY 4.0)

Usage:
    python data/download_data.py
    python data/download_data.py --from-file /path/to/yeast.csv
"""
import argparse
import urllib.request
from pathlib import Path

import pandas as pd

URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/yeast/yeast.data"
COLUMNS = ["seq_name", "mcg", "gvh", "alm", "mit", "erl", "pox", "vac", "nuc", "localization_site"]
OUT = Path(__file__).resolve().parent / "yeast.csv"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--from-file", type=Path, help="Local copy of yeast.csv")
    args = parser.parse_args()

    if args.from_file:
        df = pd.read_csv(args.from_file)
    else:
        print(f"Downloading {URL} ...")
        with urllib.request.urlopen(URL, timeout=60) as resp:
            df = pd.read_csv(resp, sep=r"\s+", header=None, names=COLUMNS)
        df = df.drop(columns=["seq_name"])

    df.to_csv(OUT, index=False)
    print(f"Saved {OUT} ({len(df)} rows, {df['localization_site'].nunique()} classes)")


if __name__ == "__main__":
    main()
