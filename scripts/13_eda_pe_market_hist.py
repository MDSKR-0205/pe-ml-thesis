"""
13_eda_pe_market_hist.py

Creates the raw and log-difference time-series plots for private equity market variables used in Appendix A.2 of the thesis.

The script:
• Loads the raw PE market dataset
• Restricts the sample to Vintage Year between 1988 and 2020
• Produces time-series plots for raw and log-difference transformations
• Plots EU and NA series together in the same figure

Outputs:

    outputs/eda/pe_market/timeseries/
        ├─ deal_count__raw.png
        ├─ deal_count__lndiff.png
        ├─ capital_invested__raw.png
        ├─ capital_invested__lndiff.png
        ├─ fund_count__raw.png
        ├─ fund_count__lndiff.png
        ├─ fund_size_sum__raw.png
        ├─ fund_size_sum__lndiff.png
        ├─ dry_powder_sum__raw.png
        └─ dry_powder_sum__lndiff.png

Run from terminal:

    python -m scripts.13_eda_pe_market_hist
"""
from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.config import PE_MARKET_FILE, VINTAGE_COL
from src.io import read_excel


# -------------------------
# Config
# -------------------------
DATA_PATH = PE_MARKET_FILE

OUT_DIR = Path("outputs/eda/pe_market")
FIG_DIR = OUT_DIR / "timeseries"

YEAR_COL = VINTAGE_COL
MIN_VINTAGE = 1988
MAX_VINTAGE = 2020

PE_VAR_PAIRS = {
    "deal_count": {
        "raw": ("Deal_count_EA", "Deal_count_NA"),
        "lndiff": ("Deal_count_EA_lnDIFF", "Deal_count_NA_lnDIFF"),
    },
    "capital_invested": {
        "raw": ("Capital_invested_EA (MEUR)", "Capital_invested_NA (MEUR)"),
        "lndiff": (
            "Capital_invested_EA (MEUR)_lnDIFF",
            "Capital_invested_NA (MEUR)_lnDIFF",
        ),
    },
    "fund_count": {
        "raw": ("Fund_count_EA", "Fund_count_NA"),
        "lndiff": ("Fund_count_EA_lnDIFF", "Fund_count_NA_lnDIFF"),
    },
    "fund_size_sum": {
        "raw": ("Fund_size_sum_EA (MEUR)", "Fund_size_sum_NA (MEUR)"),
        "lndiff": (
            "Fund_size_sum_EA (MEUR)_lnDIFF",
            "Fund_size_sum_NA (MEUR)_lnDIFF",
        ),
    },
    "dry_powder_sum": {
        "raw": ("Dry_powder_sum_EA (MEUR)", "Dry_powder_sum_NA (MEUR)"),
        "lndiff": (
            "Dry_powder_sum_EA (MEUR)_lnDIFF",
            "Dry_powder_sum_NA (MEUR)_lnDIFF",
        ),
    },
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

        if DATA_PATH is None or not DATA_PATH.exists():
            raise FileNotFoundError(f"PE market file not found: {DATA_PATH}")

        df = read_excel(DATA_PATH)

        if YEAR_COL not in df.columns:
            raise KeyError(f"Missing '{YEAR_COL}'. Found: {list(df.columns)[:40]} ...")

        # Filter years (do this BEFORE collapsing)
        df[YEAR_COL] = pd.to_numeric(df[YEAR_COL], errors="coerce")
        df = df[(df[YEAR_COL] >= MIN_VINTAGE) & (df[YEAR_COL] <= MAX_VINTAGE)].copy()

        all_cols = [
            c
            for spec in PE_VAR_PAIRS.values()
            for pair in spec.values()
            for c in pair
        ]
        pe_cols = [c for c in all_cols if c in df.columns]
        if not pe_cols:
            raise ValueError(
                "None of the PE market variables were found in the dataset. "
                "Check column names / underscores / spaces."
            )

        pe_year = _year_level(df, YEAR_COL, pe_cols)

        for base_name, spec in PE_VAR_PAIRS.items():
            eu_raw_col, na_raw_col = spec["raw"]
            eu_lndiff_col, na_lndiff_col = spec["lndiff"]

            missing_cols = [
                c
                for c in [eu_raw_col, na_raw_col, eu_lndiff_col, na_lndiff_col]
                if c not in pe_year.columns
            ]
            if missing_cols:
                print(f"Skip pair (missing column(s)) for {base_name}: {missing_cols}")
                continue

            eu_raw = pd.to_numeric(pe_year[eu_raw_col], errors="coerce")
            na_raw = pd.to_numeric(pe_year[na_raw_col], errors="coerce")
            eu_lndiff = pd.to_numeric(pe_year[eu_lndiff_col], errors="coerce")
            na_lndiff = pd.to_numeric(pe_year[na_lndiff_col], errors="coerce")

            raw_df = pd.DataFrame(
                {YEAR_COL: pe_year[YEAR_COL], eu_raw_col: eu_raw, na_raw_col: na_raw}
            )
            lndiff_df = pd.DataFrame(
                {
                    YEAR_COL: pe_year[YEAR_COL],
                    eu_lndiff_col: eu_lndiff,
                    na_lndiff_col: na_lndiff,
                }
            )

            base_safe = _safe_name(base_name)

            raw_path = FIG_DIR / f"{base_safe}__raw.png"
            lndiff_path = FIG_DIR / f"{base_safe}__lndiff.png"

            pretty_name = base_name.replace("_", " ").title()

            _plot_timeseries(
                raw_df,
                year_col=YEAR_COL,
                eu_col=eu_raw_col,
                na_col=na_raw_col,
                title=f"{pretty_name} (Raw)",
                ylabel=pretty_name,
                out_path=raw_path,
            )

            _plot_timeseries(
                lndiff_df,
                year_col=YEAR_COL,
                eu_col=eu_lndiff_col,
                na_col=na_lndiff_col,
                title=f"{pretty_name} (Log Difference)",
                ylabel=f"Δlog({pretty_name})",
                out_path=lndiff_path,
            )

        print(f"\nSaved figures to: {FIG_DIR}")
        print("\nDone.")

    except Exception as e:
        print("13_eda_pe_market_hist failed:")
        print(e)
        raise


if __name__ == "__main__":
    main()
