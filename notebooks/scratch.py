import pandas as pd
from src.config import MODELING_DATA_FILE

df = pd.read_parquet(MODELING_DATA_FILE)

print(df["NET IRR (%)"].describe())
print(df["NET IRR (%)"].min(), df["NET IRR (%)"].max())