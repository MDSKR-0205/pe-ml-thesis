import pandas as pd

from src.config import (
    MODELING_DATA_FILE,
    ANON_FEES_FILE,
    STRATEGY_COL,
    REGION_COL,
    MGMT_FEE_COL,
    CARRY_COL,
)


def add_fee_variables():
    try:
        df_main = pd.read_parquet(MODELING_DATA_FILE)
        df_fee = pd.read_excel(ANON_FEES_FILE)

        df_fee = df_fee.rename(columns={"MANAGER REGION": REGION_COL})

        df_fee[STRATEGY_COL] = (
            df_fee[STRATEGY_COL]
            .replace({"Venture capital": "Venture"})
            .astype(str)
            .str.strip()
        )
        df_fee[REGION_COL] = df_fee[REGION_COL].astype(str).str.strip()

        df_main[STRATEGY_COL] = df_main[STRATEGY_COL].astype(str).str.strip()
        df_main[REGION_COL] = df_main[REGION_COL].astype(str).str.strip()

        fee_summary = (
            df_fee
            .groupby([STRATEGY_COL, REGION_COL], as_index=False)
            .agg(
                mgmt_fee=(MGMT_FEE_COL, "mean"),
                carry=(CARRY_COL, "mean"),
            )
        )

        df_main = df_main.drop(columns=["mgmt_fee", "carry"], errors="ignore")

        df_main = df_main.merge(
            fee_summary,
            on=[STRATEGY_COL, REGION_COL],
            how="left",
        )

        df_main.to_parquet(MODELING_DATA_FILE, index=False)

        print("Fees added to modeling dataset.")
        print(df_main[["mgmt_fee", "carry"]].isna().mean())

    except Exception as e:
        print(f"Error: {e}")