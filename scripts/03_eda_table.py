from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


DATA_PATH = Path("data/processed/modeling_dataset.parquet")
OUT_DIR = Path("outputs/eda/tables")

YEAR_COL = "Vintage Year"
STRAT_COL = "STRATEGY"
IRR_COL = "NET IRR (%)"

MIN_VINTAGE = 1993
WINSOR_LO = 0.01
WINSOR_HI = 0.99


def winsorize(s: pd.Series, lo=WINSOR_LO, hi=WINSOR_HI) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce")
    q_lo = s.quantile(lo)
    q_hi = s.quantile(hi)
    return s.clip(lower=q_lo, upper=q_hi)


def summary_table(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(STRAT_COL)[IRR_COL]
    tab = g.agg(
        count="count",
        mean="mean",
        median="median",
        std="std",
        min="min",
        max="max",
    )
    return tab

def plot_scatter(df: pd.DataFrame, filename: str, title: str):
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 6))

    for strat, g in df.groupby(STRAT_COL):
        plt.scatter(
            g[YEAR_COL],
            g[IRR_COL],
            alpha=0.6,
            label=strat
        )

    # Bold + bigger axis labels
    plt.xlabel(YEAR_COL, fontsize=14, fontweight="bold")
    plt.ylabel(IRR_COL, fontsize=14, fontweight="bold")

    plt.title(title, fontsize=14)

    plt.legend()
    plt.tight_layout()

    out_path = OUT_DIR / filename
    plt.savefig(out_path, dpi=300)
    plt.close()

    print(f"Saved: {out_path}")


def round_table(tab: pd.DataFrame) -> pd.DataFrame:
    tab = tab.copy()
    tab["count"] = tab["count"].astype(int)
    for col in ["mean", "median", "std", "min", "max"]:
        tab[col] = tab[col].round(1)
    return tab


def export_latex(tab: pd.DataFrame, filename: str, caption: str, label: str):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / filename

    lines = []
    lines.append(r"\begin{table}[H]")
    lines.append(r"\centering")
    lines.append(r"\small")
    lines.append(rf"\caption{{{caption}}}")
    lines.append(rf"\label{{{label}}}")
    lines.append(r"\begin{tabular}{lrrrrrr}")
    lines.append(r"\toprule")
    lines.append("Strategy & Count & Mean & Median & Std. dev. & Min & Max \\\\")
    lines.append(r"\midrule")

    for idx, row in tab.iterrows():
        line = (
            f"{idx} & "
            f"{row['count']} & "
            f"{row['mean']} & "
            f"{row['median']} & "
            f"{row['std']} & "
            f"{row['min']} & "
            f"{row['max']} \\\\"
        )
        lines.append(line)

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved: {path}")


def main():
    df = pd.read_parquet(DATA_PATH)

    # Filter vintage
    df[YEAR_COL] = pd.to_numeric(df[YEAR_COL], errors="coerce")
    df[IRR_COL] = pd.to_numeric(df[IRR_COL], errors="coerce")
    df = df[df[YEAR_COL] >= MIN_VINTAGE].copy()

    df = df[[YEAR_COL, STRAT_COL, IRR_COL]].dropna()

    # --------------------------------------------------
    # RAW SCATTER
    # --------------------------------------------------
    plot_scatter(
        df,
        "scatter_plot_raw.png",
        "Net IRR by Vintage Year and Strategy (Raw Observations)"
    )

    # --------------------------------------------------
    # WINSORIZED SCATTER
    # --------------------------------------------------
    df_w = df.copy()
    df_w[IRR_COL] = winsorize(df_w[IRR_COL])

    plot_scatter(
        df_w,
        "scatter_plot_winsorized.png",
        "Net IRR by Vintage Year and Strategy (Winsorized)"
    )

    # --------------------------------------------------
    # TABLES (unchanged)
    # --------------------------------------------------
    raw_tab = round_table(summary_table(df))
    export_latex(
        raw_tab,
        "irr_desc_raw.tex",
        "Descriptive statistics of Net IRR (\\%) by strategy (raw observations).",
        "tab:irr_desc_raw",
    )

    win_tab = round_table(summary_table(df_w))
    export_latex(
        win_tab,
        "irr_desc_winsorized.tex",
        "Descriptive statistics of Net IRR (\\%) by strategy (winsorized at 1st--99th percentile).",
        "tab:irr_desc_winsor",
    )


if __name__ == "__main__":
    main()