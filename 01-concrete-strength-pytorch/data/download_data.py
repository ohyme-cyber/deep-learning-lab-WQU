"""Download the UCI Concrete Compressive Strength dataset and save it as data/concrete.csv.

Source: Yeh, I. (1998). Concrete Compressive Strength [Dataset]. UCI Machine Learning
Repository. https://doi.org/10.24432/C5PK67  (license: CC BY 4.0)

Usage:
    python data/download_data.py                         # download from UCI
    python data/download_data.py --from-file Concrete_Data.xls   # use a file you downloaded yourself
"""
import argparse
import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/165/concrete+compressive+strength.zip"
COLUMNS = ["cement", "slag", "fly_ash", "water", "superplasticizer",
           "coarse_agg", "fine_agg", "age", "strength"]
OUT = Path(__file__).resolve().parent / "concrete.csv"


def read_any(path_or_buffer, name):
    if str(name).lower().endswith((".xls", ".xlsx")):
        return pd.read_excel(path_or_buffer)
    return pd.read_csv(path_or_buffer)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-file", help="local .xls/.csv copy of the UCI file")
    args = ap.parse_args()

    if args.from_file:
        df = read_any(args.from_file, args.from_file)
    else:
        print(f"Downloading {URL} ...")
        with urllib.request.urlopen(URL, timeout=60) as r:
            z = zipfile.ZipFile(io.BytesIO(r.read()))
        name = next(n for n in z.namelist() if n.lower().endswith((".xls", ".xlsx", ".csv")))
        df = read_any(io.BytesIO(z.read(name)), name)

    if df.shape != (1030, 9):
        raise ValueError(f"unexpected shape {df.shape}; expected (1030, 9)")
    df.columns = COLUMNS  # the original headers are long; columns are in the documented order
    df.to_csv(OUT, index=False)
    print(f"Saved {OUT} ({len(df)} rows)")


if __name__ == "__main__":
    main()
