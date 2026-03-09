import pandas as pd

df = pd.read_excel("data/raw/Fund_data.xlsx")

print(df["CORE INDUSTRIES"].nunique())