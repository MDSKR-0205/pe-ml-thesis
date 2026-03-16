"""
01_build.py

Thin runner script for building the thesis modeling dataset.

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