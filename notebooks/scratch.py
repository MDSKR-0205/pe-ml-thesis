import pandas as pd
import numpy as np

# Load PE market data
pe = pd.read_excel("data/raw/PE_market_data.xlsx")

# Ensure correct ordering
pe = pe.sort_values("Vintage Year")

# Create full year range back to 1985
full_years = pd.DataFrame({
    "Vintage Year": range(1985, pe["Vintage Year"].max() + 1)
})

# Merge so missing years appear
pe = full_years.merge(pe, on="Vintage Year", how="left")

# Ensure correct ordering after merge
pe = pe.sort_values("Vintage Year").reset_index(drop=True)

# Linear interpolation including backwards extrapolation
pe["Dry_powder_sum_EA_interp"] = (
    pe["Dry_powder_sum_EA (MEUR)"]
    .astype(float)
    .interpolate(method="linear", limit_direction="both")
)

# Log first difference after interpolation
pe["Dry_powder_sum_EA_interp_lnDIFF"] = np.log(pe["Dry_powder_sum_EA_interp"]).diff()

cols = [
    "Vintage Year",
    "Dry_powder_sum_EA (MEUR)",
    "Dry_powder_sum_EA_interp",
    "Dry_powder_sum_EA_interp_lnDIFF",
]

# Show the first rows so we can verify interpolation from 1985
print(pe[cols].head(15))

# ------------------------------------------------------------
# Quick check: distribution of fund strategies
# ------------------------------------------------------------

# Load modeling dataset
funds = pd.read_parquet("data/processed/modeling_dataset.parquet")

# Count number of funds per strategy
strategy_counts = funds["STRATEGY"].value_counts().sort_values(ascending=False)

print("\nStrategy distribution (number of funds):")
print(strategy_counts)

# Also show percentages
strategy_pct = (strategy_counts / len(funds) * 100).round(2)

print("\nStrategy distribution (%):")
print(strategy_pct)

print(f"\nTotal funds in dataset: {len(funds)}")