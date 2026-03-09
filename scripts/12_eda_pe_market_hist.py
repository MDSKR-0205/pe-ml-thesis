"""
12_eda_pe_market_hist.py

Creates time-series plots for private equity market variables.

The script:
• Loads the final modeling dataset
• Restricts the sample to Vintage Year >= 1993
• Collapses PE market variables to one observation per vintage year
• Produces time-series plots for raw and log(1+x) transformations
• Plots EU and NA series together in the same figure

Outputs:

    outputs/eda/pe_market/timeseries/
        ├─ deal_count__raw.png
        ├─ deal_count__log1p.png
        ├─ capital_invested__raw.png
        ├─ capital_invested__log1p.png
        ├─ fund_count__raw.png
        ├─ fund_count__log1p.png
        ├─ fund_size_sum__raw.png
        ├─ fund_size_sum__log1p.png
        ├─ dry_powder_sum__raw.png
        └─ dry_powder_sum__log1p.png

Run from terminal:

    python -m scripts.12_eda_pe_market_hist
"""
from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.config import MODELING_DATA_FILE, VINTAGE_COL


# -------------------------
# Config
# -------------------------
DATA_PATH = MODELING_DATA_FILE

OUT_DIR = Path("outputs/eda/pe_market")
FIG_DIR = OUT_DIR / "timeseries"

YEAR_COL = VINTAGE_COL
MIN_VINTAGE = 1993

PE_VAR_PAIRS = {
    "deal_count": ("Deal_count_EA", "Deal_count_NA"),
    "capital_invested": ("Capital_invested_EA (MEUR)", "Capital_invested_NA (MEUR)"),
    "fund_count": ("Fund_count_EA", "Fund_count_NA"),
    "fund_size_sum": ("Fund_size_sum_EA (MEUR)", "Fund_size_sum_NA (MEUR)"),
    "dry_powder_sum": ("Dry_powder_sum_EA (MEUR)", "Dry_powder_sum_NA (MEUR)"),
}


# -------------------------
# Helpers
# -------------------------
def _safe_name(s: str) -> str:
    try:
        s = s.strip()
        s = s.replace("%", "pct")
        s = re.sub(r"[^\w\-]+", "_", s)
        s = re.sub(r"_+", "_", s).strip("_")
        return s.lower()
    except Exception as e:
        print(f"_safe_name failed: {e}")
        raise


def _safe_log1p(s: pd.Series) -> pd.Series:
    """
    Log-transform for nonnegative PE variables. Negative values become NaN.
    """
    try:
        x = pd.to_numeric(s, errors="coerce")
        x = x.where(x >= 0, np.nan)
        return np.log1p(x)
    except Exception as e:
        print(f"_safe_log1p failed: {e}")
        raise


def _year_level(df: pd.DataFrame, year_col: str, cols: list[str]) -> pd.DataFrame:
    """
    Collapse to one row per year to avoid duplicating market-level variables across funds.
    Uses first() per year (should be identical within year if merge is correct).
    """
    try:
        use_cols = [year_col] + [c for c in cols if c in df.columns]
        out = df[use_cols].copy()
        out[year_col] = pd.to_numeric(out[year_col], errors="coerce")
        out = out.dropna(subset=[year_col])
        out[year_col] = out[year_col].astype(int)

        out = out.sort_values(year_col)
        out = out.groupby(year_col, as_index=False).first()
        return out
    except Exception as e:
        print(f"_year_level failed: {e}")
        raise


def _plot_timeseries(
    df: pd.DataFrame,
    year_col: str,
    eu_col: str,
    na_col: str,
    title: str,
    ylabel: str,
    out_path: Path,
) -> None:
    try:
        years = pd.to_numeric(df[year_col], errors="coerce")
        eu = pd.to_numeric(df[eu_col], errors="coerce")
        na = pd.to_numeric(df[na_col], errors="coerce")

        if eu.dropna().empty and na.dropna().empty:
            print(f"Skip plot (no data): {out_path.name}")
            return

        plt.figure(figsize=(9, 5))
        plt.plot(years, eu, label="Europe")
        plt.plot(years, na, label="North America")
        plt.title(title)
        plt.xlabel(year_col)
        plt.ylabel(ylabel)
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_path, dpi=200)
        plt.close()
    except Exception as e:
        print(f"_plot_timeseries failed for {out_path}: {e}")
        raise


# -------------------------
# Main
# -------------------------
def main() -> None:
    try:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        FIG_DIR.mkdir(parents=True, exist_ok=True)

        df = pd.read_parquet(DATA_PATH)

        if YEAR_COL not in df.columns:
            raise KeyError(f"Missing '{YEAR_COL}'. Found: {list(df.columns)[:40]} ...")

        # Filter years (do this BEFORE collapsing)
        df[YEAR_COL] = pd.to_numeric(df[YEAR_COL], errors="coerce")
        df = df[df[YEAR_COL] >= MIN_VINTAGE].copy()

        all_cols = [c for pair in PE_VAR_PAIRS.values() for c in pair]
        pe_cols = [c for c in all_cols if c in df.columns]
        if not pe_cols:
            raise ValueError(
                "None of the PE market variables were found in the dataset. "
                "Check column names / underscores / spaces."
            )

        pe_year = _year_level(df, YEAR_COL, pe_cols)

        for base_name, (eu_col, na_col) in PE_VAR_PAIRS.items():
            if eu_col not in pe_year.columns or na_col not in pe_year.columns:
                print(f"Skip pair (missing column): {base_name}")
                continue

            eu_raw = pd.to_numeric(pe_year[eu_col], errors="coerce")
            na_raw = pd.to_numeric(pe_year[na_col], errors="coerce")

            eu_log = _safe_log1p(eu_raw)
            na_log = _safe_log1p(na_raw)

            raw_df = pd.DataFrame({YEAR_COL: pe_year[YEAR_COL], eu_col: eu_raw, na_col: na_raw})
            log_df = pd.DataFrame({YEAR_COL: pe_year[YEAR_COL], eu_col: eu_log, na_col: na_log})

            base_safe = _safe_name(base_name)

            raw_path = FIG_DIR / f"{base_safe}__raw.png"
            log_path = FIG_DIR / f"{base_safe}__log1p.png"

            pretty_name = base_name.replace("_", " ").title()

            _plot_timeseries(
                raw_df,
                year_col=YEAR_COL,
                eu_col=eu_col,
                na_col=na_col,
                title=f"{pretty_name} (Raw)",
                ylabel=pretty_name,
                out_path=raw_path,
            )

            _plot_timeseries(
                log_df,
                year_col=YEAR_COL,
                eu_col=eu_col,
                na_col=na_col,
                title=f"log(1+{pretty_name})",
                ylabel=f"log(1+{pretty_name})",
                out_path=log_path,
            )

        print(f"\nSaved figures to: {FIG_DIR}")
        print("\nDone.")

    except Exception as e:
        print("12_eda_pe_market_hist failed:")
        print(e)
        raise


if __name__ == "__main__":
    main()
