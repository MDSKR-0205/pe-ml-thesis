"""
02_align_region_variables.py

Creates region-aligned macro and private equity market variables so that
 each fund observation receives the correct regional value based on the fund's geographic focus (GEOGRAPHIC FOCUS (Region)).

The aligned variables follow the transformation choices used in the thesis:
• Macro variables are aligned in levels
• Bond yields are aligned in first differences
• PE market variables are aligned using log-difference series
• Lagged variables are constructed from the raw annual macro and PE market series
  so that lags 1--5 are available even for funds with early vintage years

Examples:
    REAL_GDP_GROWTH_region =
        REAL_US_GDP_GROWTH if GEOGRAPHIC FOCUS (Region) == North America
        REAL_EU_GDP_GROWTH if GEOGRAPHIC FOCUS (Region) == Europe

    Deal_count_region =
        Deal_count_NA_lnDIFF if GEOGRAPHIC FOCUS (Region) == North America
        Deal_count_EA_lnDIFF if GEOGRAPHIC FOCUS (Region) == Europe

    Dry_powder_sum_region =
        Dry_powder_sum_NA (MEUR)_lnDIFF if GEOGRAPHIC FOCUS (Region) == North America
        Dry_powder_sum_EA (MEUR)_lnDIFF if GEOGRAPHIC FOCUS (Region) == Europe

    Dry_powder_sum_region_lag5 =
        Dry_powder_sum_region from five years prior if GEOGRAPHIC FOCUS (Region) == North America
        Dry_powder_sum_region from five years prior if GEOGRAPHIC FOCUS (Region) == Europe

This script updates:

    data/processed/modeling_dataset.parquet

Run from terminal:

    python -m scripts.02_align_region_variables
"""

import pandas as pd
import numpy as np

from src.config import MODELING_DATA_FILE, REGION_COL, VINTAGE_COL, MACRO_FILE, PE_MARKET_FILE
from src.io import read_excel


def _make_region_panel(macro_df: pd.DataFrame, pe_df: pd.DataFrame) -> pd.DataFrame:

    macro = macro_df.copy()
    pe = pe_df.copy()

    macro[VINTAGE_COL] = pd.to_numeric(macro[VINTAGE_COL], errors="coerce")
    pe[VINTAGE_COL] = pd.to_numeric(pe[VINTAGE_COL], errors="coerce")

    macro = macro.sort_values(VINTAGE_COL).drop_duplicates(subset=[VINTAGE_COL], keep="first")
    pe = pe.sort_values(VINTAGE_COL).drop_duplicates(subset=[VINTAGE_COL], keep="first")

    years = sorted(set(macro[VINTAGE_COL].dropna().tolist()) | set(pe[VINTAGE_COL].dropna().tolist()))

    na = pd.DataFrame({VINTAGE_COL: years})
    na[REGION_COL] = "North America"
    na = na.merge(macro, on=VINTAGE_COL, how="left")
    na = na.merge(pe, on=VINTAGE_COL, how="left")

    eu = pd.DataFrame({VINTAGE_COL: years})
    eu[REGION_COL] = "Europe"
    eu = eu.merge(macro, on=VINTAGE_COL, how="left")
    eu = eu.merge(pe, on=VINTAGE_COL, how="left")

    na["REAL_GDP_GROWTH_region"] = na["REAL_US_GDP_GROWTH"]
    eu["REAL_GDP_GROWTH_region"] = eu["REAL_EU_GDP_GROWTH"]

    na["Inflation_region"] = na["Inflation_US"]
    eu["Inflation_region"] = eu["Inflation_EU"]

    na["Bond_yield_region"] = na["10Y_US_TBILL_DIFF"]
    eu["Bond_yield_region"] = eu["10Y_EA_TBILL_DIFF"]

    na["Equity_returns_region"] = na["SP&500_log_growth (%)"]
    eu["Equity_returns_region"] = eu["STOXX600_log_growth (%)"]

    na["Deal_count_region"] = na["Deal_count_NA_lnDIFF"]
    eu["Deal_count_region"] = eu["Deal_count_EA_lnDIFF"]

    na["Capital_invested_region"] = na["Capital_invested_NA (MEUR)_lnDIFF"]
    eu["Capital_invested_region"] = eu["Capital_invested_EA (MEUR)_lnDIFF"]

    na["Fund_count_region"] = na["Fund_count_NA_lnDIFF"]
    eu["Fund_count_region"] = eu["Fund_count_EA_lnDIFF"]

    na["Fund_size_sum_region"] = na["Fund_size_sum_NA (MEUR)_lnDIFF"]
    eu["Fund_size_sum_region"] = eu["Fund_size_sum_EA (MEUR)_lnDIFF"]

    na["Dry_powder_sum_region"] = na["Dry_powder_sum_NA (MEUR)_lnDIFF"]
    eu["Dry_powder_sum_region"] = eu["Dry_powder_sum_EA (MEUR)_lnDIFF"]

    panel = pd.concat([na, eu], ignore_index=True)
    panel = panel.sort_values([REGION_COL, VINTAGE_COL]).copy()

    base_cols = [
        "REAL_GDP_GROWTH_region",
        "Inflation_region",
        "Bond_yield_region",
        "Equity_returns_region",
        "Deal_count_region",
        "Capital_invested_region",
        "Fund_count_region",
        "Fund_size_sum_region",
        "Dry_powder_sum_region",
    ]

    for col in base_cols:
        for lag in range(1, 6):
            panel[f"{col}_lag{lag}"] = panel.groupby(REGION_COL)[col].shift(lag)

    keep_cols = [VINTAGE_COL, REGION_COL] + base_cols + [
        f"{col}_lag{lag}" for col in base_cols for lag in range(1, 6)
    ]

    return panel[keep_cols]


def main() -> None:

    df = pd.read_parquet(MODELING_DATA_FILE)
    macro_df = read_excel(MACRO_FILE)
    pe_df = read_excel(PE_MARKET_FILE)

    region_panel = _make_region_panel(macro_df, pe_df)

    df[VINTAGE_COL] = pd.to_numeric(df[VINTAGE_COL], errors="coerce")
    region_panel[VINTAGE_COL] = pd.to_numeric(region_panel[VINTAGE_COL], errors="coerce")

    region_cols = [c for c in region_panel.columns if c not in [VINTAGE_COL, REGION_COL]]
    drop_existing = [c for c in region_cols if c in df.columns]
    if drop_existing:
        df = df.drop(columns=drop_existing)

    df = df.merge(region_panel, on=[VINTAGE_COL, REGION_COL], how="left")

    df.to_parquet(MODELING_DATA_FILE, index=False)

    print("Aligned regional variables and lagged region variables (lag1-lag5) created and dataset updated.")


if __name__ == "__main__":
    main()