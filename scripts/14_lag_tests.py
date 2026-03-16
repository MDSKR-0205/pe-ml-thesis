"""
14_lag_tests.py

Selects the lag for each aligned macro and private equity market variable in
explaining `NET IRR (%)` using simple univariate OLS models of the form:

    NET IRR (%) ~ 1 + X_{t-lag}

Lag selection rule (ΔBIC):
- Baseline is lag 0.
- Only switch away from lag 0 if:
      BIC(lag k) <= BIC(lag 0) - BIC_IMPROVEMENT_THRESHOLD
- Default threshold = 6.0, corresponding to strong evidence in favor of the lagged specification.

Important:
The target variable in the final modeling dataset has already been winsorized in
`01_build.py`, so this script does NOT apply additional winsorization.

Outputs (saved in `outputs/lag_tests_bic/`):
- `variable_lag_bic_tests.csv`
- `chosen_lag_per_variable_bic.csv`
- `bic_wide_by_variable.csv`
- `bic_delta_to_best_by_variable.csv`

Run from terminal:

    python -m scripts.14_lag_tests
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.config import MODELING_DATA_FILE, VINTAGE_COL, TARGET_COL


# -------------------------
# Config
# -------------------------
DATA_PATH = MODELING_DATA_FILE
OUT_DIR = Path("outputs/lag_tests_bic")

YEAR_COL = VINTAGE_COL

MAX_LAG = 4

# Offset for reporting lag relative to information available before the vintage year
REPORT_LAG_OFFSET = 1  # so lag0 -> lag1 relative to vintage year

# Compare lags on the same set of observations (recommended)
USE_COMMON_SAMPLE = True

# ΔBIC rule threshold (strong evidence)
BIC_IMPROVEMENT_THRESHOLD = 6.0

# Aligned variable names (exact column names in modeling_dataset.parquet)
ALIGNED_MACRO_VARS = [
    "REAL_GDP_GROWTH_region",
    "Inflation_region",
    "Bond_yield_region",
    "Credit_spread_region",
    "Equity_returns_region",
]

ALIGNED_PE_VARS = [
    "Deal_count_region",
    "Capital_invested_region",
    "Fund_count_region",
    "Fund_size_sum_region",
    "Dry_powder_sum_region",
]


# -------------------------
# Helpers
# -------------------------
def _make_year_table(df: pd.DataFrame, year_col: str, vars_: list[str]) -> pd.DataFrame:
    """
    Build a year-level table with one row per year for the requested variables.
    Since df is fund-level (many rows per year), collapse to one row per year (first).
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
    """
    try:
        out = df.copy()
        year_s = pd.to_numeric(out[year_col], errors="coerce").astype("Int64")

        new_cols: dict[str, pd.Series] = {}

        year_table = year_table.copy()
        year_table[year_col] = pd.to_numeric(year_table[year_col], errors="coerce").astype("Int64")

        for v in vars_:
            if v not in year_table.columns:
                continue

            v_series = pd.to_numeric(year_table[v], errors="coerce")
            mapping = dict(zip(year_table[year_col].tolist(), v_series.tolist()))

            for k in range(max_lag + 1):
                new_cols[f"{v}__lag{k}"] = (year_s - k).map(mapping)

        if not new_cols:
            return out

        lag_df = pd.DataFrame(new_cols, index=out.index)
        out = pd.concat([out, lag_df], axis=1).copy()
        return out
    except Exception as e:
        print(f"_add_lagged_features failed: {e}")
        raise


def _fit_univariate_ols(df: pd.DataFrame, y_col: str, x_col: str) -> dict:
    """
    Fit y ~ 1 + x and return AIC/BIC + key stats.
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

        return {
            "n": n,
            "coef": float(res.params[1]),
            "t": float(res.tvalues[1]),
            "p": float(res.pvalues[1]),
            "r2": float(res.rsquared),
            "aic": float(res.aic),
            "bic": float(res.bic),
        }
    except Exception as e:
        print(f"_fit_univariate_ols failed for {x_col}: {e}")
        raise


def _sigstars(p: float) -> str:
    if pd.isna(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def _choose_lag_with_threshold(sub: pd.DataFrame) -> pd.Series:
    """
    sub has rows for one variable across lags, with columns including 'lag' and 'bic'.

    Rule:
    - baseline is lag 0
    - choose lag k only if BIC_k <= BIC_0 - threshold
    - among those that qualify, choose the lowest BIC
    - if none qualify, choose lag 0
    """
    try:
        sub = sub.dropna(subset=["bic"]).copy()
        if sub.empty:
            return pd.Series(dtype="object")

        row0 = sub.loc[sub["lag"] == 0]
        if row0.empty:
            # if lag0 missing, fallback: choose lowest BIC available
            return sub.sort_values("bic", ascending=True).iloc[0]

        bic0 = float(row0.iloc[0]["bic"])

        cand = sub[sub["bic"] <= bic0 - BIC_IMPROVEMENT_THRESHOLD]
        if cand.empty:
            return row0.iloc[0]

        return cand.sort_values("bic", ascending=True).iloc[0]
    except Exception as e:
        print(f"_choose_lag_with_threshold failed: {e}")
        raise


def main() -> None:
    try:
        OUT_DIR.mkdir(parents=True, exist_ok=True)

        df = pd.read_parquet(DATA_PATH)

        if YEAR_COL not in df.columns:
            raise KeyError(f"Missing '{YEAR_COL}' in dataset. Available: {list(df.columns)[:40]} ...")
        if TARGET_COL not in df.columns:
            raise KeyError(f"Missing '{TARGET_COL}' in dataset. Available: {list(df.columns)[:40]} ...")

        # Keep only aligned vars that exist
        macro_vars = [v for v in ALIGNED_MACRO_VARS if v in df.columns]
        pe_vars = [v for v in ALIGNED_PE_VARS if v in df.columns]
        all_vars = [*macro_vars, *pe_vars]

        if len(all_vars) == 0:
            raise ValueError(
                "No aligned variables found. Check ALIGNED_MACRO_VARS / ALIGNED_PE_VARS "
                "match modeling_dataset.parquet column names exactly."
            )

        # Build year-level table and add lagged features
        year_table = _make_year_table(df, YEAR_COL, all_vars)
        df_lagged = _add_lagged_features(df, year_table, YEAR_COL, all_vars, MAX_LAG)

        rows: list[dict] = []

        for v in all_vars:
            group = "MACRO" if v in macro_vars else "PE"
            lag_cols = [f"{v}__lag{k}" for k in range(MAX_LAG + 1)]

            if USE_COMMON_SAMPLE:
                base = df_lagged[[TARGET_COL] + lag_cols].copy().dropna()
            else:
                base = df_lagged[[TARGET_COL] + lag_cols].copy()

            for k in range(MAX_LAG + 1):
                x_col = f"{v}__lag{k}"
                stats = _fit_univariate_ols(base, TARGET_COL, x_col)
                rows.append({"group": group, "variable": v, "lag": k, **stats})

        results = pd.DataFrame(rows)

        # Report lag relative to information available before the vintage year
        results["lag_report"] = results["lag"] + REPORT_LAG_OFFSET

        # -------------------------
        # Choose lag per variable using ΔBIC rule
        # -------------------------
        chosen_rows = []
        for (g, v), sub in results.groupby(["group", "variable"]):
            chosen = _choose_lag_with_threshold(sub)
            if chosen is None or len(chosen) == 0:
                continue
            chosen_rows.append(chosen)

        best = pd.DataFrame(chosen_rows).reset_index(drop=True)
        best["lag_report"] = best["lag"] + REPORT_LAG_OFFSET
        best["sig"] = best["p"].apply(_sigstars)

        # -------------------------
        # Wide BIC + delta tables (inspection)
        # -------------------------
        bic_wide = (
            results.pivot_table(
                index=["group", "variable"],
                columns="lag",
                values="bic",
                aggfunc="min",
            )
            .rename(columns=lambda k: f"bic_lag{k}")
            .reset_index()
        )

        bic_cols = [c for c in bic_wide.columns if c.startswith("bic_lag")]
        bic_wide["bic_best"] = bic_wide[bic_cols].min(axis=1)

        for c in bic_cols:
            bic_wide[c.replace("bic_", "delta_")] = bic_wide[c] - bic_wide["bic_best"]

        chosen_map = best.set_index(["group", "variable"])["lag"].to_dict()
        bic_wide["chosen_lag_rule"] = bic_wide.apply(
            lambda r: chosen_map.get((r["group"], r["variable"]), np.nan),
            axis=1,
        )

        # -------------------------
        # Save outputs
        # -------------------------
        out_all = OUT_DIR / "variable_lag_bic_tests.csv"
        out_best = OUT_DIR / "chosen_lag_per_variable_bic.csv"
        out_bic_wide = OUT_DIR / "bic_wide_by_variable.csv"
        out_bic_delta = OUT_DIR / "bic_delta_to_best_by_variable.csv"

        results.to_csv(out_all, index=False)
        best.to_csv(out_best, index=False)
        bic_wide.to_csv(out_bic_wide, index=False)

        delta_cols = (
            ["group", "variable", "chosen_lag_rule", "bic_best"]
            + [c for c in bic_wide.columns if c.startswith("delta_lag")]
        )
        bic_wide[delta_cols].to_csv(out_bic_delta, index=False)

        # -------------------------
        # Print overview
        # -------------------------
        pd.set_option("display.width", 180)
        pd.set_option("display.max_rows", 400)

        print("\nSaved:", out_all)
        print("Saved:", out_best)
        print("Saved:", out_bic_wide)
        print("Saved:", out_bic_delta)

        print(f"\nLag rule: choose lag k only if BIC_k <= BIC_0 - {BIC_IMPROVEMENT_THRESHOLD:.1f}, else lag 0.\n")

        print("Chosen lag per variable (ΔBIC rule):")
        print("Note: lag_report = years prior to vintage year (1 = t-1, 2 = t-2, etc.)")
        show_cols = ["group", "variable", "lag_report", "n", "coef", "t", "p", "sig", "r2", "aic", "bic"]
        print(best[show_cols].sort_values(["group", "variable"]).to_string(index=False))

        print("\nDone.")

    except Exception as e:
        print("14_lag_tests failed:")
        print(e)


if __name__ == "__main__":
    main()