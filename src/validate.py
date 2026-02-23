import pandas as pd


def require_columns(df: pd.DataFrame, cols: list[str], name: str) -> None:
    try:
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ValueError(f"{name}: Missing required columns: {missing}. Found: {list(df.columns)}")
    except Exception as e:
        print(f"Validation error in require_columns({name}): {e}")
        raise


def require_unique(df: pd.DataFrame, col: str, name: str) -> None:
    try:
        if df[col].duplicated().any():
            examples = df.loc[df[col].duplicated(), col].head(10).tolist()
            raise ValueError(f"{name}: Duplicate keys in '{col}'. Examples: {examples}")
    except Exception as e:
        print(f"Validation error in require_unique({name}): {e}")
        raise


def coerce_numeric(df: pd.DataFrame, col: str, name: str) -> pd.DataFrame:
    try:
        out = df.copy()
        out[col] = pd.to_numeric(out[col], errors="coerce")
        if out[col].isna().all():
            raise ValueError(f"{name}: Column '{col}' could not be coerced to numeric (all NA).")
        return out
    except Exception as e:
        print(f"Validation error in coerce_numeric({name}): {e}")
        raise