"""
14_lag_tests.py

Select the common lag depth for the OLS benchmark model used in the thesis.

Candidate models:
- depth 1: fund controls + all macro/PE variables at lag 1
- depth 2: fund controls + all macro/PE variables at lags 1-2
- depth 3: fund controls + all macro/PE variables at lags 1-3
- depth 4: fund controls + all macro/PE variables at lags 1-4
- depth 5: fund controls + all macro/PE variables at lags 1-5

Selection rule:
- Estimate all candidate models on the same sample.
- Choose the lag depth with the lowest BIC.

Important:
- The script estimates the actual multivariate OLS benchmark candidates,
  not separate univariate regressions.
- Fund-level variables ending in `_NORMALIZED` are log transformed.
- Fee variables are kept in levels.
- Diversification variables are kept numeric.
- Categorical variables are handled using statsmodels formula syntax via `C(...)`.

Outputs (saved in `outputs/lag_tests_bic/`):
- `ols_lag_depth_comparison.csv`
- `ols_chosen_lag_depth.csv`

Run from terminal:

    python -m scripts.14_lag_tests
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from src.config import MODELING_DATA_FILE


# -------------------------
# Config
# -------------------------
DATA_PATH = MODELING_DATA_FILE
OUT_DIR = Path("outputs/lag_tests_bic")

TARGET_COL = "NET IRR (%)"
MAX_LAG = 5

# Fund-level controls
LOG_NORMALIZED_CONTROLS = [
    "FUND SIZE_NORMALIZED",
    "FUND MANAGER TOTAL AUM_NORMALIZED",
    "FUND OVERALL_NORMALIZED",
    "FUND SERIES_NORMALIZED",
]

LEVEL_CONTROLS = [
    "MGMT fee",
    "Carried interest",
    "Geographic diversification",
    "Industry diversification",
]

CATEGORICAL_CONTROLS = [
    "STRATEGY",
    "Primary industry",
    "Secondary industry",
    "GEOGRAPHIC FOCUS",
    "COUNTRY",
]

# Base names for lagged macro and PE-market variables
LAGGED_BASE_VARS = [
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


# -------------------------
# Helpers
# -------------------------
def _quote(name: str) -> str:
    """Quote a column name for patsy/statsmodels formulas."""
    return f'Q("{name}")'


def _validate_columns(df: pd.DataFrame, cols: list[str], label: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"Missing {label} columns: {missing}")


def _prepare_logged_controls(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Create logged versions of the normalized fund controls.
    Returns the updated dataframe and list of created log-column names.
    """
    out = df.copy()
    created = []

    for col in LOG_NORMALIZED_CONTROLS:
        new_col = f"log_{col}"
        out[col] = pd.to_numeric(out[col], errors="coerce")
        out.loc[out[col] <= 0, col] = np.nan
        out[new_col] = np.log(out[col])
        created.append(new_col)

    return out, created


def _lag_cols_for_depth(depth: int) -> list[str]:
    cols: list[str] = []
    for base in LAGGED_BASE_VARS:
        for lag in range(1, depth + 1):
            cols.append(f"{base}_lag{lag}")
    return cols


def _all_lag_cols() -> list[str]:
    return _lag_cols_for_depth(MAX_LAG)


def _build_formula(target: str, log_controls: list[str], depth: int) -> str:
    rhs_terms: list[str] = []

    # Logged normalized controls
    rhs_terms.extend(_quote(c) for c in log_controls)

    # Level controls
    rhs_terms.extend(_quote(c) for c in LEVEL_CONTROLS)

    # Categorical controls
    rhs_terms.extend(f"C({_quote(c)})" for c in CATEGORICAL_CONTROLS)

    # Lag block up to selected depth
    rhs_terms.extend(_quote(c) for c in _lag_cols_for_depth(depth))

    rhs = " + ".join(rhs_terms)
    return f"{_quote(target)} ~ {rhs}"


def _fit_candidate(df: pd.DataFrame, log_controls: list[str], depth: int) -> dict:
    formula = _build_formula(TARGET_COL, log_controls, depth)
    res = smf.ols(formula=formula, data=df).fit()

    return {
        "lag_depth": depth,
        "n": int(res.nobs),
        "n_params": int(len(res.params)),
        "r2": float(res.rsquared),
        "adj_r2": float(res.rsquared_adj),
        "aic": float(res.aic),
        "bic": float(res.bic),
        "formula": formula,
    }


# -------------------------
# Main
# -------------------------
def main() -> None:
    try:
        OUT_DIR.mkdir(parents=True, exist_ok=True)

        df = pd.read_parquet(DATA_PATH)

        # Validate required columns present
        _validate_columns(df, [TARGET_COL], "target")
        _validate_columns(df, LOG_NORMALIZED_CONTROLS, "normalized control")
        _validate_columns(df, LEVEL_CONTROLS, "level control")
        _validate_columns(df, CATEGORICAL_CONTROLS, "categorical control")
        _validate_columns(df, _all_lag_cols(), "lagged macro/PE")

        # Prepare logged controls
        df, log_controls = _prepare_logged_controls(df)

        # Coerce numeric fields
        numeric_cols = [TARGET_COL, *LEVEL_CONTROLS, *log_controls, *_all_lag_cols()]
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        # Common sample across all candidate models
        common_required = [
            TARGET_COL,
            *log_controls,
            *LEVEL_CONTROLS,
            *_all_lag_cols(),
            *CATEGORICAL_CONTROLS,
        ]
        model_df = df[common_required].copy().dropna().reset_index(drop=True)

        if model_df.shape[0] < 50:
            raise ValueError(
                f"Common estimation sample is too small after dropping missing values: {model_df.shape[0]} rows."
            )

        rows: list[dict] = []
        for depth in range(1, MAX_LAG + 1):
            rows.append(_fit_candidate(model_df, log_controls, depth))

        results = pd.DataFrame(rows).sort_values("lag_depth").reset_index(drop=True)
        chosen = results.sort_values(["bic", "lag_depth"], ascending=[True, True]).iloc[[0]].copy()

        out_comparison = OUT_DIR / "ols_lag_depth_comparison.csv"
        out_chosen = OUT_DIR / "ols_chosen_lag_depth.csv"

        results.to_csv(out_comparison, index=False)
        chosen.to_csv(out_chosen, index=False)

        pd.set_option("display.width", 180)
        pd.set_option("display.max_columns", 50)

        print("\nSaved:", out_comparison)
        print("Saved:", out_chosen)
        print("\nLag-depth comparison for OLS benchmark:")
        print(results[["lag_depth", "n", "n_params", "r2", "adj_r2", "aic", "bic"]].to_string(index=False))

        best_depth = int(chosen.iloc[0]["lag_depth"])
        best_bic = float(chosen.iloc[0]["bic"])
        print(f"\nChosen lag depth (lowest BIC): {best_depth}")
        print(f"Chosen BIC: {best_bic:.3f}")
        print("\nDone.")

    except Exception as e:
        print("14_lag_tests failed:")
        print(e)


if __name__ == "__main__":
    main()