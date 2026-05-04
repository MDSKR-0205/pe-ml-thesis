"""
03_generate_data_overview.py

Creates the descriptive statistics table used in the thesis "Data Overview" section.

The script:
• Loads the final modeling dataset
• Uses the processed modeling dataset
• Computes fund-level descriptive statistics for the estimation sample (Vintage Year ≥ 1993)
• Computes macroeconomic and PE market descriptive statistics from unique yearly region-aligned series
• Uses the 1988–2020 period for macroeconomic and PE market variables
• Exports LaTeX tables for direct inclusion in the thesis

Output:

    outputs/eda/tables/table_4_4_data_overview.tex
    outputs/eda/tables/table_4_5_categorical_variables.tex

Run from terminal:

    python -m scripts.11_generate_data_overview
"""

from pathlib import Path
import pandas as pd

from src.config import MODELING_DATA_FILE, MACRO_FILE, PE_MARKET_FILE
from src.io import read_excel

OUT_DIR = Path("outputs/eda/tables")
OUT_FILE = OUT_DIR / "table_4_4_data_overview.tex"
CAT_OUT_FILE = OUT_DIR / "table_4_5_categorical_variables.tex"

VINTAGE_COL = "Vintage Year"
TARGET_COL = "NET IRR (%)"

SERIES_COL = "FUND SERIES_NORMALIZED"
OVERALL_COL = "FUND OVERALL_NORMALIZED"
STRATEGY_COL = "STRATEGY"
PRIMARY_INDUSTRY_COL = "Primary industry"
SECONDARY_INDUSTRY_COL = "Secondary industry"
GEO_FOCUS_COL = "GEOGRAPHIC FOCUS"
COUNTRY_COL = "COUNTRY"

FUND_SIZE_COL = "FUND SIZE_NORMALIZED"
AUM_COL = "FUND MANAGER TOTAL AUM_NORMALIZED"
MGMT_FEE_COL = "MGMT fee"
CARRY_COL = "Carried interest"
INDUSTRY_DIVERSIFICATION_COL = "Industry diversification"
GEOGRAPHIC_DIVERSIFICATION_COL = "Geographic diversification"

REAL_GDP_COL = "REAL_GDP_GROWTH_region"
INFLATION_COL = "Inflation_region"
BOND_YIELD_COL = "Bond_yield_region"
EQUITY_RETURNS_COL = "Equity_returns_region"

PE_DEAL_COUNT_COL = "Deal_count_region"
PE_CAPITAL_INVESTED_COL = "Capital_invested_region"
PE_FUND_COUNT_COL = "Fund_count_region"
PE_FUND_SIZE_SUM_COL = "Fund_size_sum_region"
PE_DRY_POWDER_COL = "Dry_powder_sum_region"

FUND_MIN_VINTAGE = 1993
TS_MIN_VINTAGE = 1988
TS_MAX_VINTAGE = 2020

MACRO_YEAR_COL = "Vintage Year"
PE_YEAR_COL = "Vintage Year"

MACRO_REAL_GDP_US_COL = "REAL_US_GDP_GROWTH"
MACRO_REAL_GDP_EU_COL = "REAL_EU_GDP_GROWTH"
MACRO_INFLATION_US_COL = "Inflation_US"
MACRO_INFLATION_EU_COL = "Inflation_EU"
MACRO_BOND_US_COL = "10Y_US_TBILL_DIFF"
MACRO_BOND_EU_COL = "10Y_EA_TBILL_DIFF"
MACRO_EQUITY_US_COL = "SP&500_log_growth (%)"
MACRO_EQUITY_EU_COL = "STOXX600_log_growth (%)"

PE_DEAL_EA_COL = "Deal_count_EA_lnDIFF"
PE_DEAL_NA_COL = "Deal_count_NA_lnDIFF"
PE_CAPITAL_EA_COL = "Capital_invested_EA (MEUR)_lnDIFF"
PE_CAPITAL_NA_COL = "Capital_invested_NA (MEUR)_lnDIFF"
PE_FUND_COUNT_EA_COL = "Fund_count_EA_lnDIFF"
PE_FUND_COUNT_NA_COL = "Fund_count_NA_lnDIFF"
PE_FUND_SIZE_EA_COL = "Fund_size_sum_EA (MEUR)_lnDIFF"
PE_FUND_SIZE_NA_COL = "Fund_size_sum_NA (MEUR)_lnDIFF"
PE_DRY_POWDER_EA_COL = "Dry_powder_sum_EA (MEUR)_lnDIFF"
PE_DRY_POWDER_NA_COL = "Dry_powder_sum_NA (MEUR)_lnDIFF"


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
                    "Description": "Buyout, Growth, and Venture.",
                    "Data source": "Preqin",
                }
            )

        if PRIMARY_INDUSTRY_COL in df.columns:
            rows.append(
                {
                    "Variable": "Primary Industry",
                    "Categories": int(df[PRIMARY_INDUSTRY_COL].dropna().nunique()),
                    "Description": "Primary industry classification reported by Preqin.",
                    "Data source": "Preqin",
                }
            )

        if SECONDARY_INDUSTRY_COL in df.columns:
            rows.append(
                {
                    "Variable": "Secondary Industry",
                    "Categories": int(df[SECONDARY_INDUSTRY_COL].dropna().nunique()),
                    "Description": "Secondary industry classification reported by Preqin, including None where no secondary industry is listed.",
                    "Data source": "Preqin",
                }
            )

        if GEO_FOCUS_COL in df.columns:
            rows.append(
                {
                    "Variable": "Geographic Focus",
                    "Categories": int(df[GEO_FOCUS_COL].dropna().nunique()),
                    "Description": "Fund geographic focus categories reported by Preqin.",
                    "Data source": "Preqin",
                }
            )

        if COUNTRY_COL in df.columns:
            rows.append(
                {
                    "Variable": "Country (Manager domicile)",
                    "Categories": int(df[COUNTRY_COL].dropna().nunique()),
                    "Description": "Manager domicile country reported by Preqin.",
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


def _extract_unique_year_series(df: pd.DataFrame, value_col: str) -> pd.Series:
    try:
        if value_col not in df.columns or VINTAGE_COL not in df.columns:
            return pd.Series(dtype=float)

        tmp = df[[VINTAGE_COL, value_col]].copy()
        tmp[VINTAGE_COL] = pd.to_numeric(tmp[VINTAGE_COL], errors="coerce")
        tmp = tmp.dropna(subset=[VINTAGE_COL])
        tmp = tmp[(tmp[VINTAGE_COL] >= TS_MIN_VINTAGE) & (tmp[VINTAGE_COL] <= TS_MAX_VINTAGE)].copy()
        tmp = tmp.sort_values(VINTAGE_COL)
        tmp = tmp.drop_duplicates(subset=[VINTAGE_COL], keep="first")
        return pd.to_numeric(tmp[value_col], errors="coerce")
    except Exception as e:
        print(f"_extract_unique_year_series failed for {value_col}: {e}")
        raise


def _extract_unique_year_series_from_raw(df: pd.DataFrame, year_col: str, value_col: str) -> pd.Series:
    try:
        if value_col not in df.columns or year_col not in df.columns:
            return pd.Series(dtype=float)

        tmp = df[[year_col, value_col]].copy()
        tmp[year_col] = pd.to_numeric(tmp[year_col], errors="coerce")
        tmp = tmp.dropna(subset=[year_col])
        tmp = tmp[(tmp[year_col] >= TS_MIN_VINTAGE) & (tmp[year_col] <= TS_MAX_VINTAGE)].copy()
        tmp = tmp.sort_values(year_col)
        tmp = tmp.drop_duplicates(subset=[year_col], keep="first")
        return pd.to_numeric(tmp[value_col], errors="coerce")
    except Exception as e:
        print(f"_extract_unique_year_series_from_raw failed for {value_col}: {e}")
        raise




def _write_desc_table(df: pd.DataFrame, macro_df: pd.DataFrame, pe_df: pd.DataFrame, out_path: Path) -> None:
    try:
        fund_rows = []
        macro_rows = []
        pe_rows = []

        fund_df = df.copy()
        if VINTAGE_COL in fund_df.columns:
            fund_df[VINTAGE_COL] = pd.to_numeric(fund_df[VINTAGE_COL], errors="coerce")
            fund_df = fund_df[fund_df[VINTAGE_COL] >= FUND_MIN_VINTAGE].copy()

        if TARGET_COL in fund_df.columns:
            fund_rows.append(_make_stat_row("Net IRR (\\%)", fund_df[TARGET_COL], "Preqin"))

        if FUND_SIZE_COL in fund_df.columns:
            fund_rows.append(_make_stat_row("Fund size (normalized)", fund_df[FUND_SIZE_COL], "Preqin"))

        if AUM_COL in fund_df.columns:
            fund_rows.append(_make_stat_row("Manager AUM (normalized)", fund_df[AUM_COL], "Preqin"))

        if OVERALL_COL in fund_df.columns:
            fund_rows.append(_make_stat_row("Fund number (overall, normalized)", fund_df[OVERALL_COL], "Preqin"))

        if SERIES_COL in fund_df.columns:
            fund_rows.append(_make_stat_row("Fund number (series, normalized)", fund_df[SERIES_COL], "Preqin"))

        if MGMT_FEE_COL in fund_df.columns:
            fund_rows.append(_make_stat_row("Management fee (\\%)", fund_df[MGMT_FEE_COL], "Preqin"))

        if CARRY_COL in fund_df.columns:
            fund_rows.append(_make_stat_row("Carried interest (\\%)", fund_df[CARRY_COL], "Preqin"))

        if INDUSTRY_DIVERSIFICATION_COL in fund_df.columns:
            fund_rows.append(_make_stat_row("Industry diversification", fund_df[INDUSTRY_DIVERSIFICATION_COL], "Preqin"))

        if GEOGRAPHIC_DIVERSIFICATION_COL in fund_df.columns:
            fund_rows.append(_make_stat_row("Geographic diversification", fund_df[GEOGRAPHIC_DIVERSIFICATION_COL], "Preqin"))

        real_gdp_us_series = _extract_unique_year_series_from_raw(macro_df, MACRO_YEAR_COL, MACRO_REAL_GDP_US_COL)
        real_gdp_eu_series = _extract_unique_year_series_from_raw(macro_df, MACRO_YEAR_COL, MACRO_REAL_GDP_EU_COL)
        inflation_us_series = _extract_unique_year_series_from_raw(macro_df, MACRO_YEAR_COL, MACRO_INFLATION_US_COL)
        inflation_eu_series = _extract_unique_year_series_from_raw(macro_df, MACRO_YEAR_COL, MACRO_INFLATION_EU_COL)
        bond_us_series = _extract_unique_year_series_from_raw(macro_df, MACRO_YEAR_COL, MACRO_BOND_US_COL)
        bond_eu_series = _extract_unique_year_series_from_raw(macro_df, MACRO_YEAR_COL, MACRO_BOND_EU_COL)
        equity_us_series = _extract_unique_year_series_from_raw(macro_df, MACRO_YEAR_COL, MACRO_EQUITY_US_COL)
        equity_eu_series = _extract_unique_year_series_from_raw(macro_df, MACRO_YEAR_COL, MACRO_EQUITY_EU_COL)

        if not real_gdp_us_series.empty:
            macro_rows.append(_make_stat_row("Real GDP growth (North America)", real_gdp_us_series, "IMF"))
        if not real_gdp_eu_series.empty:
            macro_rows.append(_make_stat_row("Real GDP growth (Europe)", real_gdp_eu_series, "IMF"))

        if not inflation_us_series.empty:
            macro_rows.append(_make_stat_row("Inflation (North America)", inflation_us_series, "IMF"))
        if not inflation_eu_series.empty:
            macro_rows.append(_make_stat_row("Inflation (Europe)", inflation_eu_series, "IMF"))

        if not bond_us_series.empty:
            macro_rows.append(_make_stat_row("Bond yield first difference (North America)", bond_us_series, "Bloomberg/FRED"))
        if not bond_eu_series.empty:
            macro_rows.append(_make_stat_row("Bond yield first difference (Europe)", bond_eu_series, "Bloomberg/FRED"))

        if not equity_us_series.empty:
            macro_rows.append(_make_stat_row("Equity returns (North America)", equity_us_series, "Bloomberg"))
        if not equity_eu_series.empty:
            macro_rows.append(_make_stat_row("Equity returns (Europe)", equity_eu_series, "Bloomberg"))

        deal_na_series = _extract_unique_year_series_from_raw(pe_df, PE_YEAR_COL, PE_DEAL_NA_COL)
        deal_ea_series = _extract_unique_year_series_from_raw(pe_df, PE_YEAR_COL, PE_DEAL_EA_COL)
        capital_na_series = _extract_unique_year_series_from_raw(pe_df, PE_YEAR_COL, PE_CAPITAL_NA_COL)
        capital_ea_series = _extract_unique_year_series_from_raw(pe_df, PE_YEAR_COL, PE_CAPITAL_EA_COL)
        fund_count_na_series = _extract_unique_year_series_from_raw(pe_df, PE_YEAR_COL, PE_FUND_COUNT_NA_COL)
        fund_count_ea_series = _extract_unique_year_series_from_raw(pe_df, PE_YEAR_COL, PE_FUND_COUNT_EA_COL)
        fund_size_sum_na_series = _extract_unique_year_series_from_raw(pe_df, PE_YEAR_COL, PE_FUND_SIZE_NA_COL)
        fund_size_sum_ea_series = _extract_unique_year_series_from_raw(pe_df, PE_YEAR_COL, PE_FUND_SIZE_EA_COL)
        dry_powder_na_series = _extract_unique_year_series_from_raw(pe_df, PE_YEAR_COL, PE_DRY_POWDER_NA_COL)
        dry_powder_ea_series = _extract_unique_year_series_from_raw(pe_df, PE_YEAR_COL, PE_DRY_POWDER_EA_COL)

        if not deal_na_series.empty:
            pe_rows.append(_make_stat_row("Deal count (log difference, North America)", deal_na_series, "PitchBook"))
        if not deal_ea_series.empty:
            pe_rows.append(_make_stat_row("Deal count (log difference, Europe)", deal_ea_series, "PitchBook"))

        if not capital_na_series.empty:
            pe_rows.append(_make_stat_row("Capital invested (log difference, North America)", capital_na_series, "PitchBook"))
        if not capital_ea_series.empty:
            pe_rows.append(_make_stat_row("Capital invested (log difference, Europe)", capital_ea_series, "PitchBook"))

        if not fund_count_na_series.empty:
            pe_rows.append(_make_stat_row("Fund count (log difference, North America)", fund_count_na_series, "PitchBook"))
        if not fund_count_ea_series.empty:
            pe_rows.append(_make_stat_row("Fund count (log difference, Europe)", fund_count_ea_series, "PitchBook"))

        if not fund_size_sum_na_series.empty:
            pe_rows.append(_make_stat_row("Fund size sum (log difference, North America)", fund_size_sum_na_series, "PitchBook"))
        if not fund_size_sum_ea_series.empty:
            pe_rows.append(_make_stat_row("Fund size sum (log difference, Europe)", fund_size_sum_ea_series, "PitchBook"))

        if not dry_powder_na_series.empty:
            pe_rows.append(_make_stat_row("Dry powder (log difference, North America)", dry_powder_na_series, "PitchBook"))
        if not dry_powder_ea_series.empty:
            pe_rows.append(_make_stat_row("Dry powder (log difference, Europe)", dry_powder_ea_series, "PitchBook"))

        lines = []
        lines.append(r"\begin{table}[H]")
        lines.append(r"\centering")
        lines.append(r"\small")
        lines.append(r"\caption{Descriptive statistics for continuous variables used in the empirical analysis. Fund-level variables are reported for the estimation sample (Vintage Year $\geq$ 1993), while macroeconomic and PE market variables are reported separately for North America and Europe from annual series over 1988--2020.}")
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
        macro_df = read_excel(MACRO_FILE)
        pe_df = read_excel(PE_MARKET_FILE)

        OUT_DIR.mkdir(parents=True, exist_ok=True)

        _write_desc_table(df, macro_df, pe_df, OUT_FILE)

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
