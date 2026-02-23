from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = REPO_ROOT / "data" / "raw"
DATA_PROCESSED = REPO_ROOT / "data" / "processed"
OUTPUTS = REPO_ROOT / "outputs"

# Your actual file names
FUNDS_FILE = DATA_RAW / "Fund_level_data.xlsx"
MACRO_FILE = DATA_RAW / "Macro_data.xlsx"

# You don't have industry data yet → set to None
INDUSTRY_FILE = None

# Exact column names from your Excel
TARGET_COL = "NET IRR (%)"
VINTAGE_COL = "VINTAGE / INCEPTION YEAR"

RANDOM_STATE = 42
TEST_SIZE = 0.2