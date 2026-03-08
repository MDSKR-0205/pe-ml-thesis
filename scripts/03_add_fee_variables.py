"""
03_add_fee_variables.py

Adds management fee and carried interest variables to the modeling dataset.

The script:
• Loads the anonymized fee dataset
• Computes average values of MGMT Fee and Carry by
  STRATEGY * REGION
• Merges these averages into the modeling dataset

The updated dataset is written back to:

    data/processed/modeling_dataset.parquet

Run from terminal:

    python -m scripts.03_add_fee_variables
"""

from src.add_fee_variables import add_fee_variables


def main() -> None:
    try:
        add_fee_variables()
    except Exception as e:
        print("03_add_fee_variables failed:")
        print(e)
        raise


if __name__ == "__main__":
    main()