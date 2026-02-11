from pathlib import Path
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data" / "raw"

DAILY_FILE  = DATA_DIR / "Daily macro data.xlsx"
FUND_FILE   = DATA_DIR / "Fund level data - clean.xlsx"
YEARLY_FILE = DATA_DIR / "Yearly macro data.xlsx"


def load_excel(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return pd.read_excel(path)


def preview(name: str, df: pd.DataFrame) -> None:
    print("\n" + "=" * 80)
    print(name)
    print("Shape:", df.shape)
    print("Columns:", list(df.columns))
    print(df.head())


def main() -> None:
    daily = load_excel(DAILY_FILE)
    funds = load_excel(FUND_FILE)
    yearly = load_excel(YEARLY_FILE)

    preview("Daily macro data", daily)
    preview("Fund level data", funds)
    preview("Yearly macro data", yearly)


if __name__ == "__main__":
    main()