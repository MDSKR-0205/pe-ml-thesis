"""
99_preview_dataset.py

Preview the modeling dataset to inspect:
- dataset shape
- column names
- data types
- missing values
- aligned variables
- first rows

Run:
    python -m scripts.99_preview_dataset
"""

from pathlib import Path
import pandas as pd


DATA_PATH = Path("data/processed/modeling_dataset.parquet")


def main():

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
    print("ALIGNED VARIABLES (_region)")
    print("==============================")

    aligned = [c for c in df.columns if "_region" in c]

    for c in aligned:
        print(c)

    print("\n==============================")
    print("HEAD OF DATASET")
    print("==============================")

    print(df.head())


if __name__ == "__main__":
    main()