"""
04_generate_data_overview.py

Creates the descriptive statistics table used in the thesis "Data Overview" section.

The script:
• Loads the final modeling dataset
• Restricts the sample to the analysis period (Vintage Year ≥ 1993)
• Enforces the consistency rule:
  FUND NUMBER (SERIES) ≤ FUND NUMBER (OVERALL)
• Computes descriptive statistics for key variables
• Exports LaTeX tables for direct inclusion in the thesis

Output:

    outputs/eda/tables/table_4_4_data_overview.tex
    outputs/eda/tables/table_4_5_categorical_variables.tex

Run from terminal:

    python -m scripts.04_generate_data_overview
"""

from pathlib import Path
import pandas as pd

from src.config import MODELING_DATA_FILE

OUT_DIR = Path("outputs/eda/tables")
OUT_FILE = OUT_DIR / "table_4_4_data_overview.tex"
CAT_OUT_FILE = OUT_DIR / "table_4_5_categorical_variables.tex"

VINTAGE_COL = "Vintage Year"
TARGET_COL = "NET IRR (%)"

SERIES_COL = "FUND NUMBER (SERIES)"
OVERALL_COL = "FUND NUMBER (OVERALL)"
STRATEGY_COL = "STRATEGY"
INDUSTRY_COL = "CORE INDUSTRIES"
GEO_FOCUS_COL = "GEOGRAPHIC FOCUS"
REGION_COL = "REGION"

FUND_SIZE_COL = "FUND SIZE (USD MN)"
AUM_COL = "FUND MANAGER TOTAL AUM (USD MN)"
MGMT_FEE_COL = "mgmt_fee"
CARRY_COL = "carry"

REAL_GDP_COL = "REAL_GDP_GROWTH_region"
INFLATION_COL = "Inflation_region"
BOND_YIELD_COL = "Bond_yield_region"
EQUITY_RETURNS_COL = "Equity_returns_region"

PE_DEAL_COUNT_COL = "Deal_count_region"
PE_CAPITAL_INVESTED_COL = "Capital_invested_region"
PE_FUND_COUNT_COL = "Fund_count_region"
PE_FUND_SIZE_SUM_COL = "Fund_size_sum_region"
PE_DRY_POWDER_COL = "Dry_powder_sum_region"


def _count_multilabel_categories(series: pd.Series) -> int:
    try:
        items = (
            series.dropna()
            .astype(str)
            .str.split(",")
            .explode()
            .str.strip()
        )
        items = items[items != ""]
        return int(items.nunique())
    except Exception as e:
        print(f"_count_multilabel_categories failed: {e}")
        raise


def _build_categorical_table(df: pd.DataFrame) -> pd.DataFrame:
    try:
        rows = []

        if STRATEGY_COL in df.columns:
            rows.append(
                {
                    "Variable": "Strategy",
                    "Categories": int(df[STRATEGY_COL].dropna().nunique()),
                    "Description": "Description placeholder",
                    "Data source": "Preqin",
                }
            )

        if INDUSTRY_COL in df.columns:
            rows.append(
                {
                    "Variable": "Preferred Industry",
                    "Categories": _count_multilabel_categories(df[INDUSTRY_COL]),
                    "Description": "Description placeholder",
                    "Data source": "Preqin",
                }
            )

        if GEO_FOCUS_COL in df.columns:
            rows.append(
                {
                    "Variable": "Geographic Focus",
                    "Categories": int(df[GEO_FOCUS_COL].dropna().nunique()),
                    "Description": "Description placeholder",
                    "Data source": "Preqin",
                }
            )

        if REGION_COL in df.columns:
            rows.append(
                {
                    "Variable": "Region",
                    "Categories": int(df[REGION_COL].dropna().nunique()),
                    "Description": "Description placeholder",
                    "Data source": "Preqin",
                }
            )

        return pd.DataFrame(rows)
    except Exception as e:
        print(f"_build_categorical_table failed: {e}")
        raise


def _format_stat(x: float) -> str:
    try:
        if pd.isna(x):
            return ""
        x = float(x)
        ax = abs(x)
        if ax >= 1000:
            return f"{x:,.0f}"
        if ax >= 10:
            return f"{x:.1f}"
        return f"{x:.2f}"
    except Exception as e:
        print(f"_format_stat failed: {e}")
        raise


def _make_stat_row(label: str, series: pd.Series, source: str) -> dict:
    try:
        s = pd.to_numeric(series, errors="coerce").dropna()
        return {
            "Variable": label,
            "N": int(s.shape[0]),
            "Mean": float(s.mean()) if not s.empty else float("nan"),
            "Median": float(s.median()) if not s.empty else float("nan"),
            "Std. dev.": float(s.std()) if not s.empty else float("nan"),
            "Source": source,
        }
    except Exception as e:
        print(f"_make_stat_row failed for {label}: {e}")
        raise


def _make_log_stat_row(label: str, series: pd.Series, source: str) -> dict:
    try:
        s = pd.to_numeric(series, errors="coerce")
        s = s.where(s > 0)
        s = s.dropna()
        s = s.map(lambda v: __import__("math").log(v))
        return _make_stat_row(label, s, source)
    except Exception as e:
        print(f"_make_log_stat_row failed for {label}: {e}")
        raise


def _write_desc_table(df: pd.DataFrame, out_path: Path) -> None:
    try:
        fund_rows = []
        macro_rows = []
        pe_rows = []

        if TARGET_COL in df.columns:
            fund_rows.append(_make_stat_row("Net IRR (\\%)", df[TARGET_COL], "Preqin"))

        if FUND_SIZE_COL in df.columns:
            fund_rows.append(_make_stat_row("Fund size", df[FUND_SIZE_COL], "Preqin"))
            fund_rows.append(_make_log_stat_row("Log(Fund size)", df[FUND_SIZE_COL], "Preqin"))

        if AUM_COL in df.columns:
            fund_rows.append(_make_stat_row("Manager AUM", df[AUM_COL], "Preqin"))
            fund_rows.append(_make_log_stat_row("Log(Manager AUM)", df[AUM_COL], "Preqin"))

        if OVERALL_COL in df.columns:
            fund_rows.append(_make_stat_row("Fund Number (Overall)", df[OVERALL_COL], "Preqin"))
            fund_rows.append(_make_log_stat_row("Log(Fund Number (Overall))", df[OVERALL_COL], "Preqin"))

        if SERIES_COL in df.columns:
            fund_rows.append(_make_stat_row("Fund Number (Series)", df[SERIES_COL], "Preqin"))
            fund_rows.append(_make_log_stat_row("Log(Fund Number (Series))", df[SERIES_COL], "Preqin"))

        if MGMT_FEE_COL in df.columns:
            fund_rows.append(_make_stat_row("Management fee (\\%)", df[MGMT_FEE_COL], "Preqin"))

        if CARRY_COL in df.columns:
            fund_rows.append(_make_stat_row("Carried interest (\\%)", df[CARRY_COL], "Preqin"))

        if REAL_GDP_COL in df.columns:
            macro_rows.append(_make_stat_row("Real GDP growth (region)", df[REAL_GDP_COL], "IMF"))

        if INFLATION_COL in df.columns:
            macro_rows.append(_make_stat_row("Inflation (region)", df[INFLATION_COL], "IMF"))

        if BOND_YIELD_COL in df.columns:
            macro_rows.append(_make_stat_row("Bond yield (region)", df[BOND_YIELD_COL], "Bloomberg/FRED"))

        if EQUITY_RETURNS_COL in df.columns:
            macro_rows.append(_make_stat_row("Equity returns (region)", df[EQUITY_RETURNS_COL], "Bloomberg"))

        if PE_DEAL_COUNT_COL in df.columns:
            pe_rows.append(_make_stat_row("PE deal count (region)", df[PE_DEAL_COUNT_COL], "PitchBook"))
            pe_rows.append(_make_log_stat_row("Log(PE deal count (region))", df[PE_DEAL_COUNT_COL], "PitchBook"))

        if PE_CAPITAL_INVESTED_COL in df.columns:
            pe_rows.append(_make_stat_row("PE capital invested (region)", df[PE_CAPITAL_INVESTED_COL], "PitchBook"))
            pe_rows.append(_make_log_stat_row("Log(PE capital invested (region))", df[PE_CAPITAL_INVESTED_COL], "PitchBook"))

        if PE_FUND_COUNT_COL in df.columns:
            pe_rows.append(_make_stat_row("PE fund count (region)", df[PE_FUND_COUNT_COL], "PitchBook"))
            pe_rows.append(_make_log_stat_row("Log(PE fund count (region))", df[PE_FUND_COUNT_COL], "PitchBook"))

        if PE_FUND_SIZE_SUM_COL in df.columns:
            pe_rows.append(_make_stat_row("PE fund size sum (region)", df[PE_FUND_SIZE_SUM_COL], "PitchBook"))
            pe_rows.append(_make_log_stat_row("Log(PE fund size sum (region))", df[PE_FUND_SIZE_SUM_COL], "PitchBook"))

        if PE_DRY_POWDER_COL in df.columns:
            pe_rows.append(_make_stat_row("PE dry powder (region)", df[PE_DRY_POWDER_COL], "PitchBook"))
            pe_rows.append(_make_log_stat_row("Log(PE dry powder (region))", df[PE_DRY_POWDER_COL], "PitchBook"))

        lines = []
        lines.append(r"\begin{table}[H]")
        lines.append(r"\centering")
        lines.append(r"\small")
        lines.append(r"\caption{Descriptive statistics for continuous variables used in the empirical analysis (Vintage Year $\geq$ 1993).}")
        lines.append(r"\label{tab:data_overview_desc}")
        lines.append(r"\resizebox{\textwidth}{!}{%")
        lines.append(r"\begin{tabular}{lrrrrp{2.4cm}}")
        lines.append(r"\toprule")
        lines.append(r"Variable & N & Mean & Median & Std. dev. & Source \\")
        lines.append(r"\midrule")

        if fund_rows:
            lines.append(r"\multicolumn{6}{l}{\textbf{Fund Variables}} \\")
            for row in fund_rows:
                source = row["Source"]
                if source == "Bloomberg/FRED":
                    source = r"\makecell[l]{Bloomberg\\FRED}"
                lines.append(f"{row['Variable']} & {row['N']:,} & {_format_stat(row['Mean'])} & {_format_stat(row['Median'])} & {_format_stat(row['Std. dev.'])} & {source} \\")
            lines.append(r"\addlinespace[0.4em]")

        if macro_rows:
            lines.append(r"\multicolumn{6}{l}{\textbf{Macroeconomic Variables}} \\")
            for row in macro_rows:
                source = row["Source"]
                if source == "Bloomberg/FRED":
                    source = r"\makecell[l]{Bloomberg\\FRED}"
                lines.append(f"{row['Variable']} & {row['N']:,} & {_format_stat(row['Mean'])} & {_format_stat(row['Median'])} & {_format_stat(row['Std. dev.'])} & {source} \\")
            lines.append(r"\addlinespace[0.4em]")

        if pe_rows:
            lines.append(r"\multicolumn{6}{l}{\textbf{PE Market Variables}} \\")
            for row in pe_rows:
                source = row["Source"]
                if source == "Bloomberg/FRED":
                    source = r"\makecell[l]{Bloomberg\\FRED}"
                lines.append(f"{row['Variable']} & {row['N']:,} & {_format_stat(row['Mean'])} & {_format_stat(row['Median'])} & {_format_stat(row['Std. dev.'])} & {source} \\")

        lines.append(r"\bottomrule")
        lines.append(r"\end{tabular}")
        lines.append(r"}")
        lines.append(r"\end{table}")

        with open(out_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
    except Exception as e:
        print(f"_write_desc_table failed: {e}")
        raise


def _write_categorical_table(cat_table: pd.DataFrame, out_path: Path) -> None:
    try:
        lines = []
        lines.append(r"\begin{table}[H]")
        lines.append(r"\centering")
        lines.append(r"\caption{Categorical variables included in the empirical analysis.}")
        lines.append(r"\label{tab:categorical_variables}")
        lines.append(r"\resizebox{\textwidth}{!}{%")
        lines.append(r"\begin{tabular}{lrcp{7.0cm}l}")
        lines.append(r"\toprule")
        lines.append(r"Variable & Categories & & Description & Data source \\")
        lines.append(r"\midrule")

        for _, row in cat_table.iterrows():
            variable = str(row["Variable"]).replace("_", r"\_")
            categories = int(row["Categories"])
            description = str(row["Description"]).replace("_", r"\_")
            data_source = str(row["Data source"]).replace("_", r"\_")
            lines.append(f"{variable} & {categories} & & {description} & {data_source} \\")

        lines.append(r"\bottomrule")
        lines.append(r"\end{tabular}")
        lines.append(r"}")
        lines.append(r"\end{table}")

        with open(out_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
    except Exception as e:
        print(f"_write_categorical_table failed: {e}")
        raise


def main() -> None:
    try:
        df = pd.read_parquet(MODELING_DATA_FILE)

        # Restrict vintage period
        if VINTAGE_COL in df.columns:
            df = df[df[VINTAGE_COL] >= 1993]

        # Enforce fund-number consistency rule
        if SERIES_COL in df.columns and OVERALL_COL in df.columns:
            df.loc[df[SERIES_COL] > df[OVERALL_COL], SERIES_COL] = df[OVERALL_COL]

        OUT_DIR.mkdir(parents=True, exist_ok=True)

        _write_desc_table(df, OUT_FILE)

        cat_table = _build_categorical_table(df)
        _write_categorical_table(cat_table, CAT_OUT_FILE)

        print("Descriptive statistics table created.")
        print(f"Saved to: {OUT_FILE}")
        print("Categorical variable table created.")
        print(f"Saved to: {CAT_OUT_FILE}")
        print(cat_table)

    except Exception as e:
        print("04_generate_data_overview failed:")
        print(e)
        raise


if __name__ == "__main__":
    main()