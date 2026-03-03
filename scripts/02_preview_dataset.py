import pandas as pd

fund = pd.read_excel("data/raw/Fund_data.xlsx")
macro = pd.read_excel("data/raw/Macro_data.xlsx")
pe = pd.read_excel("data/raw/PE_market_data.xlsx")

merged = fund.merge(macro, on="Vintage Year", how="left")
merged = merged.merge(pe, on="Vintage Year", how="left")

print("\nFUND columns:")
print(list(fund.columns))

print("\nMACRO columns:")
print(list(macro.columns))

print("\nPE MARKET columns:")
print(list(pe.columns))