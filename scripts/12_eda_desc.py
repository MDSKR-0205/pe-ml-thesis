"""
11_eda_desc.py

Exploratory diagnostics for key fund-level size variables.

The script:
• Loads the final modeling dataset
• Restricts the sample to Vintage Year >= 1993
• Produces histograms for raw and log(1+x) transformations of selected variables
• Computes skewness diagnostics to assess whether log transformations are appropriate

Outputs:

    outputs/eda/histograms/fund_level/
        ├─ *_raw_hist.png
        ├─ *_log1p_hist.png
        └─ fund_level_log_diagnostics.csv

Run from terminal:

    python -m scripts.11_eda_desc
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.config import MODELING_DATA_FILE, VINTAGE_COL


# -------------------------
# Config
# -------------------------
DATA_PATH = MODELING_DATA_FILE
OUT_DIR = Path("outputs/eda/histograms/fund_level")

MIN_VINTAGE = 1993

# Fund-level size variables you want to diagnose for logging
VARS = [
    "FUND SIZE (USD MN)",
    "FUND MANAGER TOTAL AUM (USD MN)",
    "FUND NUMBER (OVERALL)",
    "FUND NUMBER (SERIES)",
    "FUND SIZE_NORMALIZED",
    "FUND MANAGER TOTAL AUM_NORMALIZED",
    "FUND OVERALL_NORMALIZED",
    "FUND SERIES_NORMALIZED",
]

# Histogram bins
BINS = 40

def _safe_skew(x: pd.Series) -> float:
    try:
        x = pd.to_numeric(x, errors="coerce").dropna()
        if x.shape[0] < 3:
            return float("nan")
        return float(x.skew())
    except Exception as e:
        print(f"_safe_skew failed: {e}")
        raise


def _plot_hist(x: pd.Series, title: str, xlabel: str, out_path: Path) -> None:
    try:
        x = pd.to_numeric(x, errors="coerce").dropna()
        if x.empty:
            return

        plt.figure(figsize=(10, 6))
        plt.hist(x.values, bins=BINS)
        plt.title(title)
        plt.xlabel(xlabel)
        plt.ylabel("Count")
        plt.tight_layout()
        plt.savefig(out_path, dpi=200)
        plt.close()
    except Exception as e:
        print(f"_plot_hist failed for {out_path.name}: {e}")
        raise


def main() -> None:
    try:
        OUT_DIR.mkdir(parents=True, exist_ok=True)

        df = pd.read_parquet(DATA_PATH)

        # Filter vintage years (same for Fund Size + AUM + experience counts)
        if VINTAGE_COL not in df.columns:
            raise KeyError(f"Missing required column: {VINTAGE_COL}")

        df = df.copy()
        df[VINTAGE_COL] = pd.to_numeric(df[VINTAGE_COL], errors="coerce")
        df = df[df[VINTAGE_COL] >= MIN_VINTAGE].copy()

        results = []
        n_total = int(df.shape[0])

        for v in VARS:  # <-- include Fund Number (Overall/Series) in SIZE_VARS
            if v not in df.columns:
                print(f"Skip: '{v}' not found in dataset.")
                continue

            s_raw = pd.to_numeric(df[v], errors="coerce")
            # Safety: counts/sizes should be >=0; clip just in case to avoid log issues
            s_log = np.log(s_raw.clip(lower=1e-9))

            n_missing = int(s_raw.isna().sum())
            n_used = int(s_raw.dropna().shape[0])

            raw_skew = _safe_skew(s_raw)
            log_skew = _safe_skew(s_log)

            safe_name = (
                v.replace(" ", "_")
                 .replace("/", "_")
                 .replace("(", "")
                 .replace(")", "")
                 .replace("%", "pct")
            )

            raw_path = OUT_DIR / f"{safe_name}__raw_hist.png"
            log_path = OUT_DIR / f"{safe_name}__log_hist.png"

            _plot_hist(
                s_raw,
                title=f"{v} (Raw) | skew={raw_skew:.2f}",
                xlabel=v,
                out_path=raw_path,
            )

            _plot_hist(
                s_log,
                title=f"log({v}) | skew={log_skew:.2f}",
                xlabel=f"log({v})",
                out_path=log_path,
            )

            results.append(
                {
                    "variable": v,
                    "n_total_rows": n_total,
                    "n_used": n_used,
                    "n_missing": n_missing,
                    "min_raw": float(np.nanmin(s_raw.values)) if n_used else np.nan,
                    "max_raw": float(np.nanmax(s_raw.values)) if n_used else np.nan,
                    "skew_raw": raw_skew,
                    "skew_log": log_skew,
                    "raw_fig": raw_path.as_posix(),
                    "log_fig": log_path.as_posix(),
                }
            )

        out_csv = OUT_DIR / "fund_level_log_diagnostics.csv"
        pd.DataFrame(results).to_csv(out_csv, index=False)

        print(f"\nSaved diagnostics CSV: {out_csv}")
        print(f"Saved figures to: {OUT_DIR}")

    except Exception as e:
        print("11_eda_desc failed:")
        print(e)
        raise

if __name__ == "__main__":
    main()