"""
04_generate_data_overview.py

Creates the descriptive statistics table used in the thesis "Data Overview" section.

The script:
• Loads the final modeling dataset
• Restricts the sample to the analysis period (Vintage Year ≥ 1993)
• Enforces the consistency rule:
  FUND NUMBER (SERIES) ≤ FUND NUMBER (OVERALL)
• Computes descriptive statistics for key variables
• Exports a LaTeX table for direct inclusion in the thesis

Output:

    outputs/eda/tables/table_4_4_data_overview.tex

Run from terminal:

    python -m scripts.04_generate_data_overview
"""

from pathlib import Path
import pandas as pd

from src.config import MODELING_DATA_FILE

OUT_DIR = Path("outputs/eda/tables")
OUT_FILE = OUT_DIR / "table_4_4_data_overview.tex"

VINTAGE_COL = "Vintage Year"
TARGET_COL = "NET IRR (%)"

SERIES_COL = "FUND NUMBER (SERIES)"
OVERALL_COL = "FUND NUMBER (OVERALL)"


def main() -> None:
    try:
        df = pd.read_parquet(MODELING_DATA_FILE)

        # Restrict vintage period
        if VINTAGE_COL in df.columns:
            df = df[df[VINTAGE_COL] >= 1993]

        # Enforce fund-number consistency rule
        if SERIES_COL in df.columns and OVERALL_COL in df.columns:
            df.loc[df[SERIES_COL] > df[OVERALL_COL], SERIES_COL] = df[OVERALL_COL]

        # Select numeric columns for summary
        desc = df.describe().T
        desc = desc[["count", "mean", "50%", "std"]]
        desc.columns = ["N", "Mean", "Median", "Std. dev."]

        OUT_DIR.mkdir(parents=True, exist_ok=True)

        latex_table = desc.to_latex(float_format="%.2f")

        with open(OUT_FILE, "w") as f:
            f.write(latex_table)

        print("Descriptive statistics table created.")
        print(f"Saved to: {OUT_FILE}")

    except Exception as e:
        print("04_generate_data_overview failed:")
        print(e)
        raise


if __name__ == "__main__":
    main()