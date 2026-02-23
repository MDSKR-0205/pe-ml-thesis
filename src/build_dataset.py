import pandas as pd

from .config import DATA_PROCESSED, FUNDS_FILE, MACRO_FILE, INDUSTRY_FILE, TARGET_COL, VINTAGE_COL
from .io import read_excel, write_parquet
from .validate import require_columns, require_unique, coerce_numeric


def _rename_year_to_vintage(df: pd.DataFrame) -> pd.DataFrame:
    try:
        # Macro file has "Year" -> rename to the fund vintage column name
        if "Year" in df.columns and VINTAGE_COL not in df.columns:
            return df.rename(columns={"Year": VINTAGE_COL})
        return df
    except Exception as e:
        print(f"Error renaming Year -> {VINTAGE_COL}: {e}")
        raise


def _coerce_year_int(df: pd.DataFrame, col: str, name: str) -> pd.DataFrame:
    try:
        out = df.copy()
        out[col] = pd.to_numeric(out[col], errors="coerce").astype("Int64")
        if out[col].isna().all():
            raise ValueError(f"{name}: '{col}' could not be coerced to year integers (all NA).")
        return out
    except Exception as e:
        print(f"Error coercing {name}.{col} to int: {e}")
        raise


def build_modeling_dataset() -> pd.DataFrame:
    """
    Builds a single modeling dataset by merging fund-level yearly data
    with yearly macro variables (and optional industry variables) on Vintage Year.
    """
    try:
        funds = read_excel(FUNDS_FILE)
        macro = read_excel(MACRO_FILE)

        funds = _rename_year_to_vintage(funds)
        macro = _rename_year_to_vintage(macro)

        require_columns(funds, [VINTAGE_COL, TARGET_COL], "funds")
        funds = coerce_numeric(funds, TARGET_COL, "funds")
        funds = _coerce_year_int(funds, VINTAGE_COL, "funds")

        require_columns(macro, [VINTAGE_COL], "macro")
        macro = _coerce_year_int(macro, VINTAGE_COL, "macro")
        require_unique(macro, VINTAGE_COL, "macro")

        df = funds.merge(macro, on=VINTAGE_COL, how="left")

        # Industry is optional until available
        if INDUSTRY_FILE is not None:
            try:
                industry = read_excel(INDUSTRY_FILE)
                industry = _rename_year_to_vintage(industry)
                require_columns(industry, [VINTAGE_COL], "industry")
                industry = _coerce_year_int(industry, VINTAGE_COL, "industry")
                require_unique(industry, VINTAGE_COL, "industry")
                df = df.merge(industry, on=VINTAGE_COL, how="left")
            except Exception as e:
                print(f"Industry merge skipped (missing/invalid file): {e}")

        return df
    except Exception as e:
        print(f"Error building modeling dataset: {e}")
        raise


def run_build() -> None:
    try:
        df = build_modeling_dataset()
        out_path = DATA_PROCESSED / "modeling_dataset.parquet"
        write_parquet(df, out_path)
        print(f"Saved modeling dataset to: {out_path}")
        print(f"Shape: {df.shape}")
    except Exception as e:
        print(f"run_build() failed: {e}")
        raise