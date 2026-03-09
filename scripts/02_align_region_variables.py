"""
02_align_region_variables.py

Creates region-aligned macro and private equity market variables so that
 each fund observation receives the correct regional value based on REGION.

Examples:
    REAL_GDP_GROWTH_region =
        REAL_US_GDP_GROWTH if REGION == North America
        REAL_EU_GDP_GROWTH if REGION == Europe

    Deal_count_region =
        Deal_count_NA if REGION == North America
        Deal_count_EA if REGION == Europe

This script updates:

    data/processed/modeling_dataset.parquet

Run from terminal:

    python -m scripts.02_align_region_variables
"""

import pandas as pd
import numpy as np

from src.config import MODELING_DATA_FILE, REGION_COL


def align_var(df: pd.DataFrame, us_col: str, eu_col: str, new_col: str) -> pd.DataFrame:

    cond_na = df[REGION_COL] == "North America"
    cond_eu = df[REGION_COL] == "Europe"

    df[new_col] = np.where(
        cond_na,
        df[us_col],
        np.where(cond_eu, df[eu_col], np.nan)
    )

    return df


def main() -> None:

    df = pd.read_parquet(MODELING_DATA_FILE)

    # -------------------
    # Macro variables
    # -------------------

    df = align_var(df,
                   "REAL_US_GDP_GROWTH",
                   "REAL_EU_GDP_GROWTH",
                   "REAL_GDP_GROWTH_region")

    df = align_var(df,
                   "Inflation_US",
                   "Inflation_EU",
                   "Inflation_region")

    df = align_var(df,
                   "10Y_US_TBILL",
                   "10Y_EA_TBILL",
                   "Bond_yield_region")

    df = align_var(df,
                   "ICE_BofA_US",
                   "ICE_BofA_EU",
                   "Credit_spread_region")


    # -------------------
    # Equity markets
    # -------------------

    df["Equity_returns_region"] = np.where(
        df[REGION_COL] == "North America",
        df["SP&500_log_growth (%)"],
        df["STOXX600_log_growth (%)"]
    )


    # -------------------
    # PE market variables
    # -------------------

    df = align_var(df,
                   "Deal_count_NA",
                   "Deal_count_EA",
                   "Deal_count_region")

    df = align_var(df,
                   "Capital_invested_NA (MEUR)",
                   "Capital_invested_EA (MEUR)",
                   "Capital_invested_region")

    df = align_var(df,
                   "Fund_count_NA",
                   "Fund_count_EA",
                   "Fund_count_region")

    df = align_var(df,
                   "Fund_size_sum_NA (MEUR)",
                   "Fund_size_sum_EA (MEUR)",
                   "Fund_size_sum_region")

    df = align_var(df,
                   "Dry_powder_sum_NA (MEUR)",
                   "Dry_powder_sum_EA (MEUR)",
                   "Dry_powder_sum_region")


    df.to_parquet(MODELING_DATA_FILE, index=False)

    print("Aligned regional variables created and dataset updated.")


if __name__ == "__main__":
    main()