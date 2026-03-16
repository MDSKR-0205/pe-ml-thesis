from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = REPO_ROOT / "data" / "raw"
DATA_PROCESSED = REPO_ROOT / "data" / "processed"
OUTPUTS = REPO_ROOT / "outputs"

# File names in data/raw/
FUNDS_FILE = DATA_RAW / "Fund_data.xlsx"
MACRO_FILE = DATA_RAW / "Macro_data.xlsx"
PE_MARKET_FILE = DATA_RAW / "PE_market_data.xlsx"
ANON_FEES_FILE = DATA_RAW / "PE_anonymized_data.xlsx"

# Processed modeling dataset
MODELING_DATA_FILE = DATA_PROCESSED / "modeling_dataset.parquet"

# Column names
TARGET_COL = "NET IRR (%)"
VINTAGE_COL = "Vintage Year"
STRATEGY_COL = "STRATEGY"
REGION_COL = "GEOGRAPHIC FOCUS (Region)"

# Fee variable columns
MGMT_FEE_COL = "MGMT FEE RATE"
CARRY_COL = "CARRIED INTEREST"

RANDOM_STATE = 42
TEST_SIZE = 0.2