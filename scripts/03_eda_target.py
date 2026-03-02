import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

DATA_PATH = Path("data/processed/modeling_dataset.parquet")
FIG_DIR = Path("outputs/eda/figures")
TAB_DIR = Path("outputs/eda/tables")

VINTAGE_COL = "VINTAGE / INCEPTION YEAR"
IRR_COL = "NET IRR (%)"
STRATEGY_COL = "STRATEGY"


def winsorize(s: pd.Series, p_low: float = 0.01, p_high: float = 0.99) -> pd.Series:
    try:
        lo = s.quantile(p_low)
        hi = s.quantile(p_high)
        return s.clip(lower=lo, upper=hi)
    except Exception as e:
        print(f"winsorize failed: {e}")
        raise


def scatter_by_strategy(df: pd.DataFrame, y_col: str, title: str, out_path: Path) -> None:
    """
    Scatter plot:
    X = Vintage Year
    Y = IRR
    Colored by STRATEGY
    """
    try:
        plot_df = df[[VINTAGE_COL, STRATEGY_COL, y_col]].dropna().copy()

        strategies = sorted(plot_df[STRATEGY_COL].unique().tolist())

        plt.figure(figsize=(12, 6))
        ax = plt.gca()

        for s in strategies:
            sub = plot_df.loc[plot_df[STRATEGY_COL] == s]
            ax.scatter(
                sub[VINTAGE_COL].values,
                sub[y_col].values,
                s=18,
                alpha=0.75,
                label=str(s),
            )

        ax.set_title(title)
        ax.set_xlabel("Vintage Year")
        ax.set_ylabel("NET IRR (%)")

        # Legend on right side
        ax.legend(
            title="Strategy",
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            borderaxespad=0.0,
            frameon=True,
        )

        plt.tight_layout()
        plt.savefig(out_path, bbox_inches="tight")
        plt.close()

    except Exception as e:
        print(f"scatter_by_strategy failed: {e}")
        raise


def main() -> None:
    try:
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        TAB_DIR.mkdir(parents=True, exist_ok=True)

        df = pd.read_parquet(DATA_PATH)

        df = df[[VINTAGE_COL, STRATEGY_COL, IRR_COL]].dropna().copy()

        # ---- Summary Table by Strategy ----
        summary = (
            df.groupby(STRATEGY_COL)[IRR_COL]
            .agg(count="count", mean="mean", median="median", std="std", min="min", max="max")
            .sort_values("count", ascending=False)
        )
        summary.to_csv(TAB_DIR / "irr_by_strategy_summary.csv")

        print("\nSummary statistics by strategy:")
        print(summary)

        # ---- Scatter 1: Raw IRR ----
        scatter_by_strategy(
            df=df,
            y_col=IRR_COL,
            title="NET IRR (%) by Vintage Year (Raw)",
            out_path=FIG_DIR / "irr_scatter_by_strategy_raw.png",
        )
        print("Saved:", FIG_DIR / "irr_scatter_by_strategy_raw.png")

        # ---- Scatter 2: Winsorized IRR ----
        df_w = df.copy()
        df_w["IRR_winsorized"] = winsorize(df_w[IRR_COL], 0.01, 0.99)

        scatter_by_strategy(
            df=df_w,
            y_col="IRR_winsorized",
            title="NET IRR (%) by Vintage Year (Winsorized 1% / 99%)",
            out_path=FIG_DIR / "irr_scatter_by_strategy_winsorized.png",
        )
        print("Saved:", FIG_DIR / "irr_scatter_by_strategy_winsorized.png")

    except Exception as e:
        print(e)
        raise


if __name__ == "__main__":
    main()