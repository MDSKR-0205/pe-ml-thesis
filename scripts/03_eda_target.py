import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

DATA_PATH = Path("data/processed/modeling_dataset.parquet")
FIG_DIR = Path("outputs/eda/figures")
TAB_DIR = Path("outputs/eda/tables")


def main() -> None:
    try:
        FIG_DIR.mkdir(parents=True, exist_ok=True)
        TAB_DIR.mkdir(parents=True, exist_ok=True)

        df = pd.read_parquet(DATA_PATH)

        # Keep relevant columns
        df = df[["STRATEGY", "NET IRR (%)"]].dropna()

        # ---- Summary Table by Strategy ----
        summary = (
            df.groupby("STRATEGY")["NET IRR (%)"]
              .agg(
                  count="count",
                  mean="mean",
                  median="median",
                  std="std",
                  min="min",
                  max="max"
              )
              .sort_values("count", ascending=False)
        )

        summary.to_csv(TAB_DIR / "irr_by_strategy_summary.csv")

        print("\nSummary statistics by strategy:")
        print(summary)

        # ---- Boxplot by Strategy ----
        strategies = summary.index.tolist()
        data = [
            df.loc[df["STRATEGY"] == s, "NET IRR (%)"].values
            for s in strategies
        ]

        plt.figure(figsize=(10, 6))
        plt.boxplot(data, labels=strategies, showfliers=False)
        plt.title("NET IRR (%) by Strategy")
        plt.ylabel("NET IRR (%)")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(FIG_DIR / "irr_boxplot_by_strategy.png")
        plt.close()

        print("\nFigure saved to outputs/eda/figures/irr_boxplot_by_strategy.png")

    except Exception as e:
        print(e)
        raise


if __name__ == "__main__":
    main()