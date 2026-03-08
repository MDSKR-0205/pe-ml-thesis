"""
01_build.py

Builds the base modeling dataset from the raw input files.

Run from terminal:

python -m scripts.01_build
"""
from src.build_dataset import run_build


if __name__ == "__main__":
    try:
        run_build()
    except Exception as e:
        print("01_build failed:")
        print(e)
        raise