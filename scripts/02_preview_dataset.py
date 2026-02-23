import pandas as pd
from pathlib import Path

DATA_PATH = Path("data/processed/modeling_dataset.parquet")
# If you saved CSV instead, use:
# DATA_PATH = Path("data/processed/modeling_dataset.csv")

def main() -> None:
    try:
        if not DATA_PATH.exists():
            raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

        if DATA_PATH.suffix == ".parquet":
            df = pd.read_parquet(DATA_PATH)
        else:
            df = pd.read_csv(DATA_PATH)

        print("\nShape:")
        print(df.shape)

        print("\nColumns:")
        print(df.columns.tolist())

        print("\nFirst 5 rows:")
        print(df.head())

        print("\nData types:")
        print(df.dtypes)

        print("\nTop 15 missing-value columns:")
        print(df.isna().sum().sort_values(ascending=False).head(15))

    except Exception as e:
        print(e)
        raise

if __name__ == "__main__":
    main()