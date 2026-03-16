from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = REPO_ROOT / "data" / "processed" / "modeling_dataset.parquet"
OUTPUT_DIR = REPO_ROOT / "outputs" / "eda" / "tables"
OUTPUT_FILE = OUTPUT_DIR / "stationarity_tests.csv"
SUMMARY_FILE = OUTPUT_DIR / "stationarity_summary.csv"

# Adjust these lists to match your exact column names if needed.
TIME_COL_CANDIDATES = [
    "VINTAGE / INCEPTION YEAR",
    "Vintage Year",
    "vintage_year",
    "vintage",
    "year",
]

TARGET_COLS = {
    "NET IRR (%)",
    "NET MOIC",
    "NET DPI",
    "NET RVPI",
    "PME",
}

# Fund-level columns to exclude from the stationarity screen.
FUND_LEVEL_EXCLUDE = {
    "FUND NUMBER (OVERALL)",
    "FUND NUMBER (SERIES)",
    "FUND SIZE",
    "Fund size (mUSD)",
    "SEQUENCE NUMBER",
    "LIQUIDATED",
    "CLOSE DATE",
    "RAISING DATE",
    "VINTAGE",
    "VINTAGE / INCEPTION YEAR",
}

# Exact macro and PE-market variables to test for stationarity.
VARIABLES_TO_TEST: tuple[str, ...] = (
    "10Y_US_TBILL",
    "10Y_EA_TBILL",
    "REAL_US_GDP_GROWTH",
    "REAL_EU_GDP_GROWTH",
    "Inflation_US",
    "Inflation_EU",
    "Deal_count_EA",
    "Deal_count_NA",
    "Capital_invested_EA (MEUR)",
    "Capital_invested_NA (MEUR)",
    "Fund_count_EA",
    "Fund_count_NA",
    "Fund_size_sum_EA (MEUR)",
    "Fund_size_sum_NA (MEUR)",
    "Dry_powder_sum_EA (MEUR)",
    "Dry_powder_sum_NA (MEUR)",
)

# PE market variables are tested in logs before the ADF test.
PE_MARKET_LOG_VARIABLES: tuple[str, ...] = (
    "Deal_count_EA",
    "Deal_count_NA",
    "Capital_invested_EA (MEUR)",
    "Capital_invested_NA (MEUR)",
    "Fund_count_EA",
    "Fund_count_NA",
    "Fund_size_sum_EA (MEUR)",
    "Fund_size_sum_NA (MEUR)",
    "Dry_powder_sum_EA (MEUR)",
    "Dry_powder_sum_NA (MEUR)",
)



def find_time_column(columns: Iterable[str]) -> str:
    """Return the first matching time column from the candidate list."""
    for candidate in TIME_COL_CANDIDATES:
        if candidate in columns:
            return candidate
    raise KeyError(
        "Could not identify the time column. Update TIME_COL_CANDIDATES in "
        "scripts/15_stationarity.py to match your dataset."
    )


def should_include_column(column: str) -> bool:
    """Return True if the column is one of the exact variables selected for testing."""
    return column in VARIABLES_TO_TEST


def prepare_time_series(df: pd.DataFrame, time_col: str, value_col: str) -> pd.Series:
    """Collapse repeated fund rows into one annual time series for the selected variable."""
    series_df = (
        df[[time_col, value_col]]
        .dropna()
        .sort_values(time_col)
        .groupby(time_col, as_index=True)[value_col]
        .first()
    )

    series = pd.to_numeric(series_df, errors="coerce").dropna()
    series.index = pd.Index(series.index.astype(int), name=time_col)
    return series


def run_adf(series: pd.Series) -> dict[str, float | str | int | None]:
    """Run the Augmented Dickey-Fuller test."""
    try:
        stat, pvalue, usedlag, nobs, crit_values, _ = adfuller(series, autolag="AIC")
        return {
            "adf_stat": stat,
            "adf_pvalue": pvalue,
            "adf_usedlag": usedlag,
            "adf_nobs": nobs,
            "adf_crit_1pct": crit_values.get("1%"),
            "adf_crit_5pct": crit_values.get("5%"),
            "adf_crit_10pct": crit_values.get("10%"),
        }
    except Exception as exc:
        return {
            "adf_stat": np.nan,
            "adf_pvalue": np.nan,
            "adf_usedlag": np.nan,
            "adf_nobs": np.nan,
            "adf_crit_1pct": np.nan,
            "adf_crit_5pct": np.nan,
            "adf_crit_10pct": np.nan,
            "adf_error": str(exc),
        }


def difference_series(series: pd.Series) -> pd.Series:
    """Return the first-differenced version of a time series."""
    return series.diff().dropna()


def maybe_log_transform(series: pd.Series, variable_name: str) -> tuple[pd.Series, str]:
    """Log-transform PE market variables before testing when values are strictly positive."""
    if variable_name not in PE_MARKET_LOG_VARIABLES:
        return series.copy(), "level"

    if (series <= 0).any():
        raise ValueError(
            f"Variable '{variable_name}' contains non-positive values and cannot be log-transformed."
        )

    return np.log(series), "log"



def build_stationarity_table(df: pd.DataFrame) -> pd.DataFrame:
    """Test the selected macro and PE-market variables for stationarity using ADF."""
    time_col = find_time_column(df.columns)

    excluded_cols = set(TARGET_COLS) | set(FUND_LEVEL_EXCLUDE) | {time_col}
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    missing_requested_cols = [col for col in VARIABLES_TO_TEST if col not in df.columns]
    if missing_requested_cols:
        raise KeyError(
            "The following requested variables were not found in the dataset: "
            + ", ".join(missing_requested_cols)
        )

    candidate_cols = [
        col
        for col in VARIABLES_TO_TEST
        if col in numeric_cols and col not in excluded_cols
    ]

    results: list[dict[str, object]] = []

    for col in candidate_cols:
        raw_series = prepare_time_series(df, time_col, col)
        series, transformation = maybe_log_transform(raw_series, col)

        if series.nunique() <= 1:
            results.append(
                {
                    "variable": col,
                    "transformation": transformation,
                    "n_years_level": int(series.shape[0]),
                    "start_year_level": int(series.index.min()) if not series.empty else np.nan,
                    "end_year_level": int(series.index.max()) if not series.empty else np.nan,
                    "mean_level": float(series.mean()) if not series.empty else np.nan,
                    "std_level": float(series.std()) if not series.empty else np.nan,
                    "level_classification": "Insufficient variation",
                    "n_years_diff": np.nan,
                    "start_year_diff": np.nan,
                    "end_year_diff": np.nan,
                    "mean_diff": np.nan,
                    "std_diff": np.nan,
                    "diff_classification": "Not differenced",
                }
            )
            continue

        if series.shape[0] < 8:
            results.append(
                {
                    "variable": col,
                    "transformation": transformation,
                    "n_years_level": int(series.shape[0]),
                    "start_year_level": int(series.index.min()),
                    "end_year_level": int(series.index.max()),
                    "mean_level": float(series.mean()),
                    "std_level": float(series.std()),
                    "level_classification": "Too few observations",
                    "n_years_diff": np.nan,
                    "start_year_diff": np.nan,
                    "end_year_diff": np.nan,
                    "mean_diff": np.nan,
                    "std_diff": np.nan,
                    "diff_classification": "Not differenced",
                }
            )
            continue

        adf_result_level = run_adf(series)
        adf_pvalue_level = adf_result_level.get("adf_pvalue", np.nan)

        if pd.isna(adf_pvalue_level):
            level_classification = "Test failed"
        elif adf_pvalue_level < 0.05:
            level_classification = "Stationary"
        else:
            level_classification = "Non-stationary"

        # If non-stationary in levels → test first difference
        if level_classification == "Non-stationary":
            diff_series = difference_series(series)

            adf_result_diff = run_adf(diff_series) if diff_series.shape[0] >= 8 else {}
            adf_pvalue_diff = adf_result_diff.get("adf_pvalue", np.nan)

            if pd.isna(adf_pvalue_diff):
                diff_classification = "Test failed"
            elif adf_pvalue_diff < 0.05:
                diff_classification = "Stationary"
            else:
                diff_classification = "Non-stationary"

            # If still non-stationary → test second difference
            if diff_classification == "Non-stationary":
                diff2_series = difference_series(diff_series)

                adf_result_diff2 = run_adf(diff2_series) if diff2_series.shape[0] >= 8 else {}
                adf_pvalue_diff2 = adf_result_diff2.get("adf_pvalue", np.nan)

                if pd.isna(adf_pvalue_diff2):
                    diff2_classification = "Test failed"
                elif adf_pvalue_diff2 < 0.05:
                    diff2_classification = "Stationary"
                else:
                    diff2_classification = "Non-stationary"

                n_years_diff2 = int(diff2_series.shape[0]) if not diff2_series.empty else np.nan
                mean_diff2 = float(diff2_series.mean()) if not diff2_series.empty else np.nan
                std_diff2 = float(diff2_series.std()) if not diff2_series.empty else np.nan
            else:
                diff2_series = pd.Series(dtype=float)
                adf_result_diff2 = {}
                adf_pvalue_diff2 = np.nan
                diff2_classification = "Not needed"
                n_years_diff2 = np.nan
                mean_diff2 = np.nan
                std_diff2 = np.nan

            n_years_diff = int(diff_series.shape[0])
            mean_diff = float(diff_series.mean()) if not diff_series.empty else np.nan
            std_diff = float(diff_series.std()) if not diff_series.empty else np.nan

        else:
            diff_series = pd.Series(dtype=float)
            adf_result_diff = {}
            adf_pvalue_diff = np.nan
            diff_classification = "Not differenced"

            diff2_series = pd.Series(dtype=float)
            adf_result_diff2 = {}
            adf_pvalue_diff2 = np.nan
            diff2_classification = "Not differenced"

            n_years_diff = np.nan
            mean_diff = np.nan
            std_diff = np.nan

            n_years_diff2 = np.nan
            mean_diff2 = np.nan
            std_diff2 = np.nan

        results.append(
            {
                "variable": col,
                "transformation": transformation,
                "n_years_level": int(series.shape[0]),
                "start_year_level": int(series.index.min()),
                "end_year_level": int(series.index.max()),
                "mean_level": float(series.mean()),
                "std_level": float(series.std()),
                "adf_stat_level": adf_result_level.get("adf_stat", np.nan),
                "adf_pvalue_level": adf_result_level.get("adf_pvalue", np.nan),
                "adf_usedlag_level": adf_result_level.get("adf_usedlag", np.nan),
                "adf_nobs_level": adf_result_level.get("adf_nobs", np.nan),
                "adf_crit_1pct_level": adf_result_level.get("adf_crit_1pct", np.nan),
                "adf_crit_5pct_level": adf_result_level.get("adf_crit_5pct", np.nan),
                "adf_crit_10pct_level": adf_result_level.get("adf_crit_10pct", np.nan),
                "level_classification": level_classification,
                "n_years_diff": n_years_diff,
                "start_year_diff": int(diff_series.index.min()) if not diff_series.empty else np.nan,
                "end_year_diff": int(diff_series.index.max()) if not diff_series.empty else np.nan,
                "mean_diff": mean_diff,
                "std_diff": std_diff,
                "adf_stat_diff": adf_result_diff.get("adf_stat", np.nan),
                "adf_pvalue_diff": adf_result_diff.get("adf_pvalue", np.nan),
                "adf_pvalue_diff2": adf_pvalue_diff2,
                "diff2_classification": diff2_classification,
                "n_years_diff2": n_years_diff2,
                "mean_diff2": mean_diff2,
                "std_diff2": std_diff2,
                "adf_usedlag_diff": adf_result_diff.get("adf_usedlag", np.nan),
                "adf_nobs_diff": adf_result_diff.get("adf_nobs", np.nan),
                "adf_crit_1pct_diff": adf_result_diff.get("adf_crit_1pct", np.nan),
                "adf_crit_5pct_diff": adf_result_diff.get("adf_crit_5pct", np.nan),
                "adf_crit_10pct_diff": adf_result_diff.get("adf_crit_10pct", np.nan),
                "diff_classification": diff_classification,
            }
        )

    results_df = pd.DataFrame(results).sort_values("variable").reset_index(drop=True)
    return results_df


def main() -> None:
    """Run ADF stationarity tests and save outputs."""
    try:
        print(f"Loading dataset from: {DATA_PATH}")
        df = pd.read_parquet(DATA_PATH)

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        results_df = build_stationarity_table(df)

        results_df.to_csv(OUTPUT_FILE, index=False)

        print("\nADF Stationarity Test Results:\n")
        print("Variable | Transform | Level p | Level | Diff1 p | Diff1 | Diff2 p | Diff2")
        print("--------------------------------------------------------------------------------")

        for _, row in results_df.iterrows():
            variable = row["variable"]
            transform = row.get("transformation", "level")
            pval_level = row.get("adf_pvalue_level", np.nan)
            result_level = row.get("level_classification", "NA")
            pval_diff = row.get("adf_pvalue_diff", np.nan)
            result_diff = row.get("diff_classification", "NA")

            pval_level_str = "NA" if pd.isna(pval_level) else f"{pval_level:.5f}"
            pval_diff_str = "NA" if pd.isna(pval_diff) else f"{pval_diff:.5f}"

            pval_diff2 = row.get("adf_pvalue_diff2", np.nan)
            result_diff2 = row.get("diff2_classification", "NA")

            pval_diff2_str = "NA" if pd.isna(pval_diff2) else f"{pval_diff2:.5f}"

            print(
                f"{variable} | {transform} | {pval_level_str} | {result_level} | "
                f"{pval_diff_str} | {result_diff} | {pval_diff2_str} | {result_diff2}"
            )

        print("\nDetailed results saved to:")
        print(OUTPUT_FILE)

    except Exception as exc:
        print(f"Stationarity script failed: {exc}")
        raise


if __name__ == "__main__":
    main()