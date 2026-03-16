import pandas as pd

from .config import DATA_PROCESSED, FUNDS_FILE, MACRO_FILE, PE_MARKET_FILE, TARGET_COL, VINTAGE_COL
from .io import read_excel, write_parquet
from .validate import require_columns, require_unique, coerce_numeric


# -------------------------
# NEW: config for cleaning
# -------------------------
WINSOR_LO = 0.01
WINSOR_HI = 0.99

FUND_OVERALL_COL = "FUND NUMBER (OVERALL)"
FUND_SERIES_COL = "FUND NUMBER (SERIES)"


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


def _restore_literal_none_labels(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """
    Restore missing values in selected categorical columns as the literal string
    "None". This is used when Excel text values like "None" are parsed as NA
    during import, but should be treated as a valid category label.
    """
    try:
        out = df.copy()
        for col in columns:
            if col in out.columns:
                out[col] = out[col].where(~out[col].isna(), "None")
        return out
    except Exception as e:
        print(f"_restore_literal_none_labels failed: {e}")
        raise


# -------------------------
# NEW: helpers for cleaning
# -------------------------
def _winsorize_series(s: pd.Series, lo: float = WINSOR_LO, hi: float = WINSOR_HI) -> pd.Series:
    try:
        s_num = pd.to_numeric(s, errors="coerce")
        q_lo = s_num.quantile(lo)
        q_hi = s_num.quantile(hi)
        return s_num.clip(lower=q_lo, upper=q_hi)
    except Exception as e:
        print(f"_winsorize_series failed: {e}")
        raise


def _enforce_fund_number_consistency(df: pd.DataFrame) -> pd.DataFrame:
    """
    Enforce: FUND NUMBER (SERIES) <= FUND NUMBER (OVERALL)
    by capping Series at Overall.
    """
    try:
        out = df.copy()

        if FUND_OVERALL_COL not in out.columns or FUND_SERIES_COL not in out.columns:
            # Not an error—just means your file doesn't have these columns right now
            return out

        out[FUND_OVERALL_COL] = pd.to_numeric(out[FUND_OVERALL_COL], errors="coerce")
        out[FUND_SERIES_COL] = pd.to_numeric(out[FUND_SERIES_COL], errors="coerce")

        # cap series at overall (row-wise min), preserving NaNs if both are NaN
        out[FUND_SERIES_COL] = out[[FUND_SERIES_COL, FUND_OVERALL_COL]].min(axis=1)

        return out
    except Exception as e:
        print(f"_enforce_fund_number_consistency failed: {e}")
        raise


def build_modeling_dataset() -> pd.DataFrame:
    """
    Builds a single modeling dataset by merging fund-level yearly data
    with yearly macro and PE market variables on Vintage Year.
    """
    try:
        funds = read_excel(FUNDS_FILE)
        macro = read_excel(MACRO_FILE)
        pe_market = read_excel(PE_MARKET_FILE)

        # Remove fund observations with missing STRATEGY
        if "STRATEGY" in funds.columns:
            funds = funds[funds["STRATEGY"].notna()].copy()

        funds = _rename_year_to_vintage(funds)
        funds = _restore_literal_none_labels(funds, ["Secondary industry"])
        macro = _rename_year_to_vintage(macro)
        pe_market = _rename_year_to_vintage(pe_market)

        require_columns(funds, [VINTAGE_COL, TARGET_COL], "funds")
        funds = coerce_numeric(funds, TARGET_COL, "funds")
        funds = _coerce_year_int(funds, VINTAGE_COL, "funds")

        # NEW: enforce Series <= Overall (if cols exist)
        funds = _enforce_fund_number_consistency(funds)

        require_columns(macro, [VINTAGE_COL], "macro")
        macro = _coerce_year_int(macro, VINTAGE_COL, "macro")
        require_unique(macro, VINTAGE_COL, "macro")

        require_columns(pe_market, [VINTAGE_COL], "pe_market")
        pe_market = _coerce_year_int(pe_market, VINTAGE_COL, "pe_market")
        require_unique(pe_market, VINTAGE_COL, "pe_market")

        df = funds.merge(macro, on=VINTAGE_COL, how="left")
        df = df.merge(pe_market, on=VINTAGE_COL, how="left")


        return df
    except Exception as e:
        print(f"Error building modeling dataset: {e}")
        raise


def run_build() -> None:
    try:
        df = build_modeling_dataset()

        # Ensure vintage is numeric
        df[VINTAGE_COL] = pd.to_numeric(df[VINTAGE_COL], errors="coerce").astype("Int64")

        # Drop missing vintage values
        df = df.dropna(subset=[VINTAGE_COL])

        # Apply vintage filter
        df = df[df[VINTAGE_COL] >= 1993].copy()

        # NEW: winsorize the target after filtering to your final sample period
        if TARGET_COL in df.columns:
            df[TARGET_COL] = _winsorize_series(df[TARGET_COL], WINSOR_LO, WINSOR_HI)

        # Reset index (clean dataset)
        df = df.reset_index(drop=True)

        out_path = DATA_PROCESSED / "modeling_dataset.parquet"
        write_parquet(df, out_path)

        print(f"Saved modeling dataset to: {out_path}")
        print(f"Shape: {df.shape}")
        print(f"Vintage range: {df[VINTAGE_COL].min()} - {df[VINTAGE_COL].max()}")

        # Optional sanity check print
        if FUND_OVERALL_COL in df.columns and FUND_SERIES_COL in df.columns:
            bad = int((pd.to_numeric(df[FUND_SERIES_COL], errors="coerce") > pd.to_numeric(df[FUND_OVERALL_COL], errors="coerce")).sum())
            print(f"Fund number consistency violations (Series > Overall): {bad}")

    except Exception as e:
        print(f"run_build() failed: {e}")
        raise