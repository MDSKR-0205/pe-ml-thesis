"""
99_preview_dataset.py

Previews the processed Parquet modeling dataset by printing its shape,
column names, data types, missing-value counts, and the first few rows.
This is a lightweight inspection script for checking that the dataset looks
as expected after the build and transformation steps.

This script reads:

    data/processed/modeling_dataset.parquet

Run from terminal:

    python -m scripts.99_preview_dataset
"""

from pathlib import Path
import pandas as pd

DATA_PATH = Path("data/processed/modeling_dataset.parquet")


def main():

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_parquet(DATA_PATH)

    print("\n==============================")
    print("DATASET SHAPE")
    print("==============================")
    print(df.shape)

    print("\n==============================")
    print("COLUMN NAMES")
    print("==============================")
    for c in df.columns:
        print(c)

    print("\n==============================")
    print("DATA TYPES")
    print("==============================")
    print(df.dtypes)

    print("\n==============================")
    print("MISSING VALUES")
    print("==============================")
    print(df.isna().sum().sort_values(ascending=False))

    print("\n==============================")
    print("HEAD OF DATASET")
    print("==============================")
    print(df.head())


if __name__ == "__main__":
    main()
