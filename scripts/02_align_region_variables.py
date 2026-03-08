"""
05b_align_macro_pe_variables.py

Creates region-aligned macro and PE market variables so that each fund
observation receives the correct regional value.

Example:
    REAL_GDP_GROWTH_region =
        REAL_US_GDP_GROWTH if region == NA
        REAL_EU_GDP_GROWTH if region == EU

Outputs updated modeling_dataset.parquet
"""

from pathlib import Path
import pandas as pd
import numpy as np


DATA_PATH = Path("data/processed/modeling_dataset.parquet")
OUT_PATH = Path("data/processed/modeling_dataset.parquet")

REGION_COL = "REGION"  # change if needed


def align_var(df, us_col, eu_col, new_col):

    cond_na = df[REGION_COL] == "North America"
    cond_eu = df[REGION_COL] == "Europe"

    df[new_col] = np.where(
        cond_na,
        df[us_col],
        np.where(cond_eu, df[eu_col], np.nan)
    )

    return df


def main():

    df = pd.read_parquet(DATA_PATH)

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


    df.to_parquet(OUT_PATH, index=False)

    print("Aligned variables created and dataset updated.")


if __name__ == "__main__":
    main()