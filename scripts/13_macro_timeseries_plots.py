"""
13_macro_timeseries_plots.py

Creates time-series plots for selected macroeconomic variables using the final
modeling dataset.

The script:
• Loads the final modeling dataset
• Restricts the sample to Vintage Year between 1988 and 2020
• Collapses the fund-level dataset to one observation per vintage year
• Produces grouped time-series plots for key macro variables

Outputs:

    outputs/eda/macro_plots/
        ├─ Equity_Returns.png
        ├─ Bond_Yields.png
        ├─ Bond_Yields_First_Difference.png
        ├─ Credit_Spreads.png
        ├─ GDP_Growth.png
        └─ Inflation.png

Run from terminal:

    python -m scripts.13_macro_timeseries_plots
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from src.config import MACRO_FILE, VINTAGE_COL


# -------------------------
# Config
# -------------------------
DATA_PATH = MACRO_FILE
OUT_DIR = Path("outputs/eda/macro_plots")

YEAR_COL = VINTAGE_COL
MIN_VINTAGE = 1988
MAX_VINTAGE = 2020

GROUPS = {
    "Equity_Returns": [
        "SP&500_log_growth (%)",
        "STOXX600_log_growth (%)",
    ],
    "Bond_Yields": [
        "10Y_US_TBILL",
        "10Y_EA_TBILL",
    ],
    "Bond_Yields_First_Difference": [
        "10Y_US_TBILL_DIFF",
        "10Y_EA_TBILL_DIFF",
    ],
    "Credit_Spreads": [
        "ICE_BofA_US",
        "ICE_BofA_EU",
    ],
    "GDP_Growth": [
        "REAL_US_GDP_GROWTH",
        "REAL_EU_GDP_GROWTH",
    ],
    "Inflation": [
        "Inflation_US",
        "Inflation_EU",
    ],
}


def _safe_filename(name: str) -> str:
    try:
        return (
            name.strip()
            .replace(" ", "_")
            .replace("/", "_")
            .replace("&", "and")
            .replace("%", "pct")
            .replace("(", "")
            .replace(")", "")
        )
    except Exception as e:
        print(f"_safe_filename failed: {e}")
        raise


def _plot_group(df: pd.DataFrame, group_name: str, cols: list[str]) -> Path | None:
    """
    Plot one figure with all series in `cols` over YEAR_COL.
    Returns saved path, or None if nothing to plot.
    """
    try:
        existing = [c for c in cols if c in df.columns]
        missing = [c for c in cols if c not in df.columns]

        if missing:
            print(f"[WARN] {group_name}: missing columns -> {missing}")

        if len(existing) == 0:
            print(f"[SKIP] {group_name}: no columns found.")
            return None

        fig, ax = plt.subplots(figsize=(10, 4))

        for c in existing:
            y = pd.to_numeric(df[c], errors="coerce")
            ax.plot(df[YEAR_COL], y, label=c)  # default matplotlib colors

        ax.set_xlabel("Vintage Year")
        ax.set_ylabel(group_name.replace("_", " "))
        ax.legend(frameon=False, fontsize=9)
        ax.grid(True, alpha=0.25)

        fig.tight_layout()

        out_path = OUT_DIR / f"{_safe_filename(group_name)}.png"
        fig.savefig(out_path, dpi=200)
        plt.close(fig)

        return out_path

    except Exception as e:
        print(f"_plot_group failed for '{group_name}': {e}")
        raise


def main() -> None:
    try:
        OUT_DIR.mkdir(parents=True, exist_ok=True)

        df = pd.read_excel(DATA_PATH)

        if YEAR_COL not in df.columns:
            raise KeyError(f"Missing '{YEAR_COL}' in dataset. Found: {list(df.columns)[:40]} ...")

        # Filter vintage years
        df = df.copy()
        df[YEAR_COL] = pd.to_numeric(df[YEAR_COL], errors="coerce")
        df = df.dropna(subset=[YEAR_COL])
        df = df[(df[YEAR_COL] >= MIN_VINTAGE) & (df[YEAR_COL] <= MAX_VINTAGE)].copy()

        print(f"Years in plot sample: {int(df[YEAR_COL].min())} to {int(df[YEAR_COL].max())}")
        print(f"Observations: {df.shape[0]}")

        for group_name, cols in GROUPS.items():
            try:
                out_path = _plot_group(df, group_name, cols)
                if out_path is not None:
                    print(f"Saved: {out_path}")
            except Exception as e:
                print(f"[ERROR] Failed plotting group '{group_name}': {e}")
                raise

        print("\nDone.")

    except Exception as e:
        print("13_macro_timeseries_plots failed:")
        print(e)
        raise


if __name__ == "__main__":
    main()