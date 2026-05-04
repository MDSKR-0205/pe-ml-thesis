"""
20_train_test.py

Creates the train and test datasets used in the empirical analysis from the
processed modeling dataset. The script filters the sample to vintage years
from 1993 onward, drops observations with missing target values, creates a
binary Net IRR target using the threshold NET IRR (%) > 7.7, performs an
80/20 stratified train/test split based on that binary target, and exports
split metadata and descriptive target statistics.

This script creates:

    outputs/train_test/train.parquet
    outputs/train_test/test.parquet
    outputs/train_test/train_test_metadata.txt
    outputs/train_test/target_descriptive_stats.csv

Run from terminal:

    python -m scripts.20_train_test
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


DATA_PATH = Path("data/processed/modeling_dataset.parquet")
OUT_DIR = Path("outputs/train_test")

TARGET_COL = "NET IRR (%)"
TARGET_BINARY_COL = "NET IRR Binary"
VINTAGE_COL = "Vintage Year"
MIN_VINTAGE = 1993
TEST_SIZE = 0.2
RANDOM_STATE = 42
BINARY_THRESHOLD = 7.7


def _validate_columns(df, cols, label):
    missing = [col for col in cols if col not in df.columns]
    if missing:
        raise KeyError("Missing {0} columns: {1}".format(label, missing))


def _describe_target(series):
    values = pd.to_numeric(series, errors="coerce").dropna()

    return {
        "n": int(values.shape[0]),
        "mean": float(values.mean()),
        "std": float(values.std()),
        "min": float(values.min()),
        "p25": float(values.quantile(0.25)),
        "median": float(values.median()),
        "p75": float(values.quantile(0.75)),
        "max": float(values.max()),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(DATA_PATH)

    _validate_columns(df, [TARGET_COL, VINTAGE_COL], "required")

    df = df.copy()
    df[VINTAGE_COL] = pd.to_numeric(df[VINTAGE_COL], errors="coerce")
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")

    df = df[df[VINTAGE_COL] >= MIN_VINTAGE].copy()
    df = df.dropna(subset=[TARGET_COL]).reset_index(drop=True)

    if df.empty:
        raise ValueError("No observations left after filtering the dataset.")

    df[TARGET_BINARY_COL] = (df[TARGET_COL] > BINARY_THRESHOLD).astype(int)

    row_ids = df.index.to_list()
    train_ids, test_ids = train_test_split(
        row_ids,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df[TARGET_BINARY_COL],
    )

    train_df = df.loc[train_ids].copy().sort_index().reset_index(drop=True)
    test_df = df.loc[test_ids].copy().sort_index().reset_index(drop=True)

    train_path = OUT_DIR / "train.parquet"
    test_path = OUT_DIR / "test.parquet"
    metadata_path = OUT_DIR / "train_test_metadata.txt"
    target_stats_path = OUT_DIR / "target_descriptive_stats.csv"

    full_target_stats = _describe_target(df[TARGET_COL])
    train_target_stats = _describe_target(train_df[TARGET_COL])
    test_target_stats = _describe_target(test_df[TARGET_COL])

    train_df.to_parquet(train_path, index=False)
    test_df.to_parquet(test_path, index=False)

    with open(metadata_path, "w", encoding="utf-8") as fh:
        fh.write("Train/test split metadata\n")
        fh.write("Minimum vintage year: {0}\n".format(MIN_VINTAGE))
        fh.write("Test size: {0}\n".format(TEST_SIZE))
        fh.write("Random state: {0}\n".format(RANDOM_STATE))
        fh.write("Total observations: {0}\n".format(df.shape[0]))
        fh.write("Train observations: {0}\n".format(train_df.shape[0]))
        fh.write("Test observations: {0}\n".format(test_df.shape[0]))
        fh.write("\n")
        fh.write("Continuous target: {0}\n".format(TARGET_COL))
        fh.write("Full sample min: {0:.6f}\n".format(full_target_stats["min"]))
        fh.write("Full sample max: {0:.6f}\n".format(full_target_stats["max"]))
        fh.write("Train min: {0:.6f}\n".format(train_target_stats["min"]))
        fh.write("Train max: {0:.6f}\n".format(train_target_stats["max"]))
        fh.write("Test min: {0:.6f}\n".format(test_target_stats["min"]))
        fh.write("Test max: {0:.6f}\n".format(test_target_stats["max"]))
        fh.write("\n")
        fh.write("Binary target: {0}\n".format(TARGET_BINARY_COL))
        fh.write("Binary threshold: NET IRR (%) > {0}\n".format(BINARY_THRESHOLD))
        fh.write("Positive class (1): NET IRR (%) > {0}\n".format(BINARY_THRESHOLD))
        fh.write("Negative class (0): NET IRR (%) <= {0}\n".format(BINARY_THRESHOLD))
        fh.write("Train share of 1s: {0:.4f}\n".format(train_df[TARGET_BINARY_COL].mean()))
        fh.write("Test share of 1s: {0:.4f}\n".format(test_df[TARGET_BINARY_COL].mean()))

    pd.DataFrame(
        [
            {"sample": "full", **full_target_stats},
            {"sample": "train", **train_target_stats},
            {"sample": "test", **test_target_stats},
        ]
    ).to_csv(target_stats_path, index=False)

    print("Train/test split complete.")
    print("Total observations: {0}".format(df.shape[0]))
    print("Train observations: {0}".format(train_df.shape[0]))
    print("Test observations: {0}".format(test_df.shape[0]))
    print("Binary threshold: NET IRR (%) > {0}".format(BINARY_THRESHOLD))
    print("Train share of 1s: {0:.4f}".format(train_df[TARGET_BINARY_COL].mean()))
    print("Test share of 1s: {0:.4f}".format(test_df[TARGET_BINARY_COL].mean()))
    print("Saved train set to: {0}".format(train_path))
    print("Saved test set to: {0}".format(test_path))
    print("Saved metadata to: {0}".format(metadata_path))


if __name__ == "__main__":
    main()
