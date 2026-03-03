"""
06_bic_lag_select.py

Selects the best lag (by lowest BIC) for each macro + PE-market variable
in explaining NET IRR (%) using simple univariate OLS:

    NET IRR (%) ~ 1 + X_{t-lag}

Outputs:
- outputs/lag_tests_bic/variable_lag_bic_tests.csv
- outputs/lag_tests_bic/best_lag_per_variable_bic.csv

Notes:
- Uses fund-level modeling dataset.
- Constructs lagged values by mapping each fund's Vintage Year to the macro/PE value
  from (Vintage Year - lag).
- Optionally enforces a common sample across lags.

Run:
    python -m scripts.06_bic_lag_select
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm


# -------------------------
# Config
# -------------------------
DATA_PATH = Path("data/processed/modeling_dataset.parquet")
OUT_DIR = Path("outputs/lag_tests_bic")

YEAR_COL = "Vintage Year"
TARGET_COL = "NET IRR (%)"

MAX_LAG = 4

# Outlier handling (match your 05 logic)
WINSOR_LO = 0.01
WINSOR_HI = 0.99

# If True: compare lags on the same set of observations (cleaner comparison)
# If False: allow n to change with lag (note this in write-up)
USE_COMMON_SAMPLE = True

MACRO_VARS = [
    "SP&500_log_growth",
    "STOXX600_log_growth",
    "MSCI_EM_log_growth",
    "10Y_US_TBILL",
    "10Y_EA19_Yield",
    "ICE_BoFA_US",
    "ICE_BoFA_EU",
    "REAL_US_GDP_GROWTH",
    "REAL_EU_GDP_GROWTH",
    "Inflation_US",
    "Inflation_EU",
]

PE_VARS = [
    "Deal_count_EA",
    "Deal_count_NA",
    "Deal_count_RoW",
    "Capital_invested_EA (MEUR)",
    "Capital_invested_NA (MEUR)",
    "Capital_invested_RoW (MEUR)",
    "Fund_count_EA",
    "Fund_count_NA",
    "Fund_count_RoW",
    "Fund_size_sum_EA (MEUR)",
    "Fund_size_sum_NA (MEUR)",
    "Fund_size_sum_RoW (MEUR)",
    "Dry_powder_sum_EA (MEUR)",
    "Dry_powder_sum_NA (MEUR)",
    "Dry_powder_sum_RoW (MEUR)",
]


def _winsorize_series(s: pd.Series, lo: float = WINSOR_LO, hi: float = WINSOR_HI) -> pd.Series:
    try:
        s_num = pd.to_numeric(s, errors="coerce")
        q_lo = s_num.quantile(lo)
        q_hi = s_num.quantile(hi)
        return s_num.clip(lower=q_lo, upper=q_hi)
    except Exception as e:
        print(f"_winsorize_series failed: {e}")
        raise


def _make_year_table(df: pd.DataFrame, year_col: str, vars_: list[str]) -> pd.DataFrame:
    """
    Build a year-level table with one row per year for the requested variables.

    Since df is fund-level (many rows per year), we collapse to one row per year.
    If macro/PE variables are identical within year (as they should be), taking
    'first' is fine.
    """
    try:
        keep_vars = [v for v in vars_ if v in df.columns]
        cols = [year_col] + keep_vars

        yt = df[cols].copy()
        yt[year_col] = pd.to_numeric(yt[year_col], errors="coerce")
        yt = yt.dropna(subset=[year_col])
        yt[year_col] = yt[year_col].astype(int)

        yt = yt.groupby(year_col, as_index=False).first()
        yt = yt.sort_values(year_col).reset_index(drop=True)
        return yt
    except Exception as e:
        print(f"_make_year_table failed: {e}")
        raise


def _add_lagged_features(
    df: pd.DataFrame,
    year_table: pd.DataFrame,
    year_col: str,
    vars_: list[str],
    max_lag: int,
) -> pd.DataFrame:
    """
    For each variable v and lag k:
        v__lag{k} = value of v from (VintageYear - k)

    Implementation detail:
    We build a mapping (year -> value) from the year_table and map fund years
    to the correct shifted year (year - k).
    """
    try:
        out = df.copy()

        # Clean year series once
        year_s = pd.to_numeric(out[year_col], errors="coerce").astype("Int64")

        # Build dict of new columns FIRST (avoid fragmentation), then concat once
        new_cols: dict[str, pd.Series] = {}

        # Precompute per-variable year->value mapping once
        year_table = year_table.copy()
        year_table[year_col] = pd.to_numeric(year_table[year_col], errors="coerce").astype("Int64")

        for v in vars_:
            if v not in year_table.columns:
                continue

            v_series = pd.to_numeric(year_table[v], errors="coerce")
            mapping = dict(zip(year_table[year_col].tolist(), v_series.tolist()))

            # v at (t-k): map year_s - k
            for k in range(max_lag + 1):
                new_cols[f"{v}__lag{k}"] = (year_s - k).map(mapping)

        if len(new_cols) == 0:
            return out

        lag_df = pd.DataFrame(new_cols, index=out.index)
        out = pd.concat([out, lag_df], axis=1)

        # optional: de-fragment (very cheap, sometimes helps)
        out = out.copy()

        return out
    except Exception as e:
        print(f"_add_lagged_features failed: {e}")
        raise


def _fit_univariate_ols_bic(df: pd.DataFrame, y_col: str, x_col: str) -> dict:
    """
    Fit y ~ 1 + x and return BIC + key stats.
    """
    try:
        tmp = df[[y_col, x_col]].copy()
        tmp[y_col] = pd.to_numeric(tmp[y_col], errors="coerce")
        tmp[x_col] = pd.to_numeric(tmp[x_col], errors="coerce")
        tmp = tmp.dropna()

        n = int(tmp.shape[0])
        if n < 30:
            return {
                "n": n,
                "coef": np.nan,
                "t": np.nan,
                "p": np.nan,
                "r2": np.nan,
                "aic": np.nan,
                "bic": np.nan,
            }

        y = tmp[y_col].to_numpy()
        X = sm.add_constant(tmp[x_col].to_numpy(), has_constant="add")

        res = sm.OLS(y, X).fit()

        beta = float(res.params[1])
        tval = float(res.tvalues[1])
        pval = float(res.pvalues[1])

        return {
            "n": n,
            "coef": beta,
            "t": tval,
            "p": pval,
            "r2": float(res.rsquared),
            "aic": float(res.aic),
            "bic": float(res.bic),
        }
    except Exception as e:
        print(f"_fit_univariate_ols_bic failed for {x_col}: {e}")
        raise


def _sigstars(p: float) -> str:
    try:
        if pd.isna(p):
            return ""
        if p < 0.001:
            return "***"
        if p < 0.01:
            return "**"
        if p < 0.05:
            return "*"
        return ""
    except Exception as e:
        print(f"_sigstars failed: {e}")
        raise


def main() -> None:
    try:
        OUT_DIR.mkdir(parents=True, exist_ok=True)

        df = pd.read_parquet(DATA_PATH)

        if YEAR_COL not in df.columns:
            raise KeyError(f"Missing '{YEAR_COL}' in dataset. Available: {list(df.columns)[:40]} ...")
        if TARGET_COL not in df.columns:
            raise KeyError(f"Missing '{TARGET_COL}' in dataset. Available: {list(df.columns)[:40]} ...")

        # Winsorize target (match your 05 spirit)
        df = df.copy()
        df[TARGET_COL] = _winsorize_series(df[TARGET_COL], WINSOR_LO, WINSOR_HI)

        # Only keep vars that exist
        macro_vars = [v for v in MACRO_VARS if v in df.columns]
        pe_vars = [v for v in PE_VARS if v in df.columns]
        all_vars = [*macro_vars, *pe_vars]

        if len(all_vars) == 0:
            raise ValueError(
                "No MACRO_VARS or PE_VARS found in modeling_dataset.parquet. "
                "Check column names (especially spaces/casing)."
            )

        # Build a year-level table and add lagged features to the fund-level df
        year_table = _make_year_table(df, YEAR_COL, all_vars)
        df_lagged = _add_lagged_features(df, year_table, YEAR_COL, all_vars, MAX_LAG)

        rows: list[dict] = []

        for v in all_vars:
            group = "MACRO" if v in macro_vars else "PE"
            lag_cols = [f"{v}__lag{k}" for k in range(MAX_LAG + 1)]

            # Base dataset used for this variable's lag comparisons
            if USE_COMMON_SAMPLE:
                base = df_lagged[[TARGET_COL] + lag_cols].copy().dropna()
            else:
                base = df_lagged[[TARGET_COL] + lag_cols].copy()

            for k in range(MAX_LAG + 1):
                x_col = f"{v}__lag{k}"
                stats = _fit_univariate_ols_bic(base, TARGET_COL, x_col)

                rows.append(
                    {
                        "group": group,
                        "variable": v,
                        "lag": k,
                        **stats,
                    }
                )

        results = pd.DataFrame(rows)

        # Best lag per variable by lowest BIC (smaller is better)
        best = (
            results.dropna(subset=["bic"])
            .sort_values(["variable", "bic"], ascending=[True, True])
            .groupby(["group", "variable"], as_index=False)
            .head(1)
            .sort_values(["group", "bic"], ascending=[True, True])
            .reset_index(drop=True)
        )
        best["sig"] = best["p"].apply(_sigstars)

        # -------------------------
        # NEW: Wide BIC table (one row per variable, columns are lags)
        # -------------------------
        # 1) BIC table wide
        bic_wide = (
            results.pivot_table(
                index=["group", "variable"],
                columns="lag",
                values="bic",
                aggfunc="min",  # should be unique anyway
            )
            .rename(columns=lambda k: f"bic_lag{k}")
            .reset_index()
        )

        # 2) (optional but very useful) Delta-to-best BIC per variable
        bic_cols = [c for c in bic_wide.columns if c.startswith("bic_lag")]
        bic_wide["bic_best"] = bic_wide[bic_cols].min(axis=1)

        for c in bic_cols:
            bic_wide[c.replace("bic_", "delta_")] = bic_wide[c] - bic_wide["bic_best"]

        # 3) Add chosen best lag (argmin BIC)
        # (works even if some lags are NaN)
        def _best_lag_from_row(r: pd.Series) -> float:
            s = r[bic_cols]
            if s.isna().all():
                return np.nan
            return float(s.idxmin().replace("bic_lag", ""))

        bic_wide["best_lag_bic"] = bic_wide.apply(_best_lag_from_row, axis=1)

        # -------------------------
        # Save outputs
        # -------------------------
        out_all = OUT_DIR / "variable_lag_bic_tests.csv"
        out_best = OUT_DIR / "best_lag_per_variable_bic.csv"

        # NEW files
        out_bic_wide = OUT_DIR / "bic_wide_by_variable.csv"
        out_bic_delta = OUT_DIR / "bic_delta_to_best_by_variable.csv"

        results.to_csv(out_all, index=False)
        best.to_csv(out_best, index=False)

        # Save wide + delta tables
        bic_wide.to_csv(out_bic_wide, index=False)

        delta_cols = ["group", "variable", "best_lag_bic", "bic_best"] + [c for c in bic_wide.columns if c.startswith("delta_lag")]
        bic_wide[delta_cols].to_csv(out_bic_delta, index=False)

        # -------------------------
        # Print overview
        # -------------------------
        pd.set_option("display.width", 180)
        pd.set_option("display.max_rows", 300)

        print("\nSaved:", out_all)
        print("Saved:", out_best)
        print("Saved:", out_bic_wide)
        print("Saved:", out_bic_delta)

        print("\nBest lag per variable (lowest BIC):")
        show_cols = ["group", "variable", "lag", "n", "coef", "t", "p", "sig", "r2", "aic", "bic"]
        print(best[show_cols].to_string(index=False))

        print("\nBIC by lag (wide format, NaN means not enough observations):")
        print(bic_wide[["group", "variable", "best_lag_bic"] + bic_cols].to_string(index=False))

        print("\nDone.")
    except Exception as e:
        print(f"06_bic_lag_select failed: {e}")
        raise


if __name__ == "__main__":
    main()
