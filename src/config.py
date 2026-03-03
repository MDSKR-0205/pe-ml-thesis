from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = REPO_ROOT / "data" / "raw"
DATA_PROCESSED = REPO_ROOT / "data" / "processed"
OUTPUTS = REPO_ROOT / "outputs"

# File names in data/raw/
FUNDS_FILE = DATA_RAW / "Fund_data.xlsx"
MACRO_FILE = DATA_RAW / "Macro_data.xlsx"
INDUSTRY_FILE = DATA_RAW / "PE_market_data.xlsx"  # <-- now included

# Column names (must match Excel exactly)
TARGET_COL = "NET IRR (%)"
VINTAGE_COL = "Vintage Year"  # <-- IMPORTANT: matches your preview output

RANDOM_STATE = 42
TEST_SIZE = 0.2