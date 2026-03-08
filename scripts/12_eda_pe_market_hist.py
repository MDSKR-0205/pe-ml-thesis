"""
12_eda_pe_market_hist.py

Exploratory diagnostics for private equity market variables.

The script:
• Loads the final modeling dataset
• Restricts the sample to Vintage Year >= 1993
• Collapses PE market variables to one observation per vintage year
• Produces histograms for raw and log(1+x) transformations
• Computes skewness diagnostics to assess whether log transformations are appropriate

Outputs:

    outputs/eda/pe_market/
        ├─ pe_market_log_diagnostics.csv
        └─ histograms/
            ├─ *__raw.png
            └─ *__log1p.png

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
FIG_DIR = OUT_DIR / "histograms"

YEAR_COL = VINTAGE_COL
MIN_VINTAGE = 1993

PE_VARS = [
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
]


# -------------------------
# Helpers
# -------------------------
def _safe_name(s: str) -> str:
    try:
        s = s.strip()
        s = s.replace("%", "pct")
        s = re.sub(r"[^\w\-]+", "_", s)  # replace spaces/symbols
        s = re.sub(r"_+", "_", s).strip("_")
        return s.lower()
    except Exception as e:
        print(f"_safe_name failed: {e}")
        raise


def _safe_skew(s: pd.Series) -> float:
    try:
        s = pd.to_numeric(s, errors="coerce").dropna()
        if len(s) < 3:
            return float("nan")
        return float(s.skew())
    except Exception as e:
        print(f"_safe_skew failed: {e}")
        raise


def _plot_hist(series: pd.Series, title: str, xlabel: str, out_path: Path) -> None:
    try:
        x = pd.to_numeric(series, errors="coerce").dropna().values
        if x.size == 0:
            print(f"Skip plot (no data): {out_path.name}")
            return

        plt.figure(figsize=(9, 5))
        plt.hist(x, bins=30)
        plt.title(title)
        plt.xlabel(xlabel)        # ← back to normal formatting
        plt.ylabel("Frequency")   # ← back to normal formatting
        plt.tight_layout()
        plt.savefig(out_path, dpi=200)
        plt.close()

    except Exception as e:
        print(f"_plot_hist failed for {out_path}: {e}")
        raise


def _safe_log1p(s: pd.Series) -> pd.Series:
    """
    Log-transform for nonnegative PE variables. Negative values become NaN.
    """
    try:
        x = pd.to_numeric(s, errors="coerce")
        x = x.where(x >= 0, np.nan)  # guard against accidental negatives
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

        # Keep only PE vars that exist
        pe_vars = [v for v in PE_VARS if v in df.columns]
        if not pe_vars:
            raise ValueError(
                "None of the PE_VARS were found in the dataset. "
                "Check column names / underscores / spaces."
            )

        # Collapse to year-level
        pe_year = _year_level(df, YEAR_COL, pe_vars)

        results: list[dict] = []

        for v in pe_vars:
            s_raw = pd.to_numeric(pe_year[v], errors="coerce")
            s_log = _safe_log1p(s_raw)

            n_years_total = int(pe_year.shape[0])
            n_missing = int(s_raw.isna().sum())
            n_used = int(s_raw.dropna().shape[0])

            raw_skew = _safe_skew(s_raw)
            log_skew = _safe_skew(s_log)

            vn = _safe_name(v)

            raw_path = FIG_DIR / f"{vn}__raw.png"
            log_path = FIG_DIR / f"{vn}__log1p.png"

            _plot_hist(
                s_raw,
                title=f"{v} (raw) | skew={raw_skew:.2f}",
                xlabel=v,
                out_path=raw_path,
            )
            _plot_hist(
                s_log,
                title=f"log(1+{v}) | skew={log_skew:.2f}",
                xlabel=f"log(1+{v})",
                out_path=log_path,
            )

            results.append(
                {
                    "variable": v,
                    "unit": "year",
                    "min_vintage": MIN_VINTAGE,
                    "n_years_total": n_years_total,
                    "n_used": n_used,
                    "n_missing": n_missing,
                    "mean_raw": float(s_raw.mean(skipna=True)),
                    "median_raw": float(s_raw.median(skipna=True)),
                    "std_raw": float(s_raw.std(skipna=True)),
                    "min_raw": float(s_raw.min(skipna=True)),
                    "max_raw": float(s_raw.max(skipna=True)),
                    "skew_raw": raw_skew,
                    "skew_log1p": log_skew,
                    "raw_fig": raw_path.as_posix(),
                    "log_fig": log_path.as_posix(),
                }
            )

        out_csv = OUT_DIR / "pe_market_log_diagnostics.csv"
        pd.DataFrame(results).to_csv(out_csv, index=False)

        print(f"\nSaved diagnostics CSV: {out_csv}")
        print(f"Saved figures to: {FIG_DIR}")
        print("\nDone.")

    except Exception as e:
        print("12_eda_pe_market_hist failed:")
        print(e)
        raise


if __name__ == "__main__":
    main()