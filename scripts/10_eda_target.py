"""
10_eda_target.py

Explores the thesis target variable `NET IRR (%)` using the processed
modeling dataset. The script filters the sample to vintage years from 1993
onward, produces summary statistics by strategy, and saves scatter plots of
Net IRR by vintage year and strategy in both raw and winsorized form.
The output is used in thesis section 4.2.1.

This script creates:

    outputs/eda/tables/irr_by_strategy_summary_1993_onward.csv
    outputs/eda/figures/scatter_plot_raw_1993_onward.png
    outputs/eda/figures/scatter_plot_wind_1993_onward.png

Run from terminal:

    python -m scripts.10_eda_target
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# -------------------------
# Config
# -------------------------
DATA_PATH = Path("data/processed/modeling_dataset.parquet")
FIG_DIR = Path("outputs/eda/figures")
TAB_DIR = Path("outputs/eda/tables")

YEAR_COL = "Vintage Year"
STRAT_COL = "STRATEGY"
TARGET_COL = "NET IRR (%)"

MIN_VINTAGE = 1993

WINSOR_LO = 0.01
WINSOR_HI = 0.99


def _winsorize_series(s: pd.Series, lo: float = WINSOR_LO, hi: float = WINSOR_HI) -> pd.Series:
    try:
        s_num = pd.to_numeric(s, errors="coerce")
        q_lo = s_num.quantile(lo)
        q_hi = s_num.quantile(hi)
        return s_num.clip(lower=q_lo, upper=q_hi)
    except Exception as e:
        print(f"_winsorize_series failed: {e}")
        raise


def _scatter_irr_by_strategy(
    df: pd.DataFrame,
    title: str,
    out_path: Path,
    year_col: str = YEAR_COL,
    y_col: str = TARGET_COL,
    strat_col: str = STRAT_COL,
) -> None:
    try:
        # Keep only needed cols + clean
        tmp = df[[year_col, strat_col, y_col]].copy()
        tmp[year_col] = pd.to_numeric(tmp[year_col], errors="coerce")
        tmp[y_col] = pd.to_numeric(tmp[y_col], errors="coerce")
        tmp = tmp.dropna(subset=[year_col, strat_col, y_col])

        # Sort strategies by count for a stable legend order
        strat_order = (
            tmp[strat_col]
            .value_counts()
            .index
            .tolist()
        )

        plt.figure(figsize=(12, 6))

        for s in strat_order:
            sub = tmp[tmp[strat_col] == s]
            plt.scatter(
                sub[year_col],
                sub[y_col],
                s=18,
                alpha=0.7,
                label=str(s),
            )

        plt.title(title)
        plt.xlabel("Vintage Year")
        plt.ylabel(y_col)
        plt.legend(title="Strategy", bbox_to_anchor=(1.02, 1), loc="upper left")
        plt.tight_layout()
        plt.savefig(out_path, dpi=200)
        plt.close()

        print(f"Saved: {out_path}")

    except Exception as e:
        print(f"_scatter_irr_by_strategy failed: {e}")
        raise


def main() -> None:
    try:
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        TAB_DIR.mkdir(parents=True, exist_ok=True)

        df = pd.read_parquet(DATA_PATH)

        # --- Filter to Vintage Year >= 1993 ---
        if YEAR_COL not in df.columns:
            raise KeyError(f"Missing '{YEAR_COL}' in dataset. Found: {list(df.columns)[:30]} ...")

        df = df.copy()
        df[YEAR_COL] = pd.to_numeric(df[YEAR_COL], errors="coerce")
        df = df[df[YEAR_COL] >= MIN_VINTAGE].copy()

        # Keep relevant columns
        req = [STRAT_COL, TARGET_COL, YEAR_COL]
        missing = [c for c in req if c not in df.columns]
        if missing:
            raise KeyError(f"Missing required columns: {missing}. Found: {list(df.columns)[:30]} ...")

        df_plot = df[req].dropna().copy()

        # ---- Summary table by Strategy ----
        summary = (
            df_plot.groupby(STRAT_COL)[TARGET_COL]
            .agg(count="count", mean="mean", median="median", std="std", min="min", max="max")
            .sort_values("count", ascending=False)
        )
        summary.to_csv(TAB_DIR / f"irr_by_strategy_summary_{MIN_VINTAGE}_onward.csv")
        print("\nSummary statistics by strategy (filtered):")
        print(summary)

        # ---- Scatter plot (raw) ----
        _scatter_irr_by_strategy(
            df_plot,
            title=f"Net IRR by Vintage Year and Strategy (Raw, {MIN_VINTAGE}+)",
            out_path=FIG_DIR / f"scatter_plot_raw_{MIN_VINTAGE}_onward.png",
        )

        # ---- Scatter plot (winsorized) ----
        df_w = df_plot.copy()
        df_w[TARGET_COL] = _winsorize_series(df_w[TARGET_COL], WINSOR_LO, WINSOR_HI)

        _scatter_irr_by_strategy(
            df_w,
            title=f"Net IRR by Vintage Year and Strategy (Winsorized, {MIN_VINTAGE}+)",
            out_path=FIG_DIR / f"scatter_plot_wind_{MIN_VINTAGE}_onward.png",
        )

    except Exception as e:
        print(f"03_eda_target failed: {e}")
        raise


if __name__ == "__main__":
    main()
