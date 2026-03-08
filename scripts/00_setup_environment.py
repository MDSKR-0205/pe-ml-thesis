"""
00_setup_environment.py

Installs all Python dependencies required for the project.

Run:
    python -m scripts.00_setup_environment
"""

import subprocess
import sys
from pathlib import Path


def install_requirements():
    project_root = Path(__file__).resolve().parents[1]
    requirements_file = project_root / "requirements.txt"

    if not requirements_file.exists():
        print("requirements.txt not found.")
        sys.exit(1)

    print("Installing required Python packages...\n")

    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-r", str(requirements_file)]
    )

    print("\nEnvironment setup complete.")


if __name__ == "__main__":
    install_requirements()