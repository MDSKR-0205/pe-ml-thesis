from pathlib import Path
import pandas as pd


def read_excel(path: Path) -> pd.DataFrame:
    try:
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        return pd.read_excel(path, keep_default_na=False, na_values=[""])
    except Exception as e:
        print(f"Error reading Excel {path}: {e}")
        raise


def read_parquet(path: Path) -> pd.DataFrame:
    try:
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        return pd.read_parquet(path)
    except Exception as e:
        print(f"Error reading Parquet {path}: {e}")
        raise


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path, index=False)
    except Exception as e:
        print(f"Error writing Parquet {path}: {e}")
        raise