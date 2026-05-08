"""
run_pipeline.py

Runs the full thesis script pipeline in sequence, including setup, dataset
construction, exploratory analysis, model estimation, holdout test
validation, Diebold-Mariano comparison, sensitivity analysis, and continuous
robustness models.

Run from terminal:

    python -m scripts.run_pipeline
"""

from pathlib import Path
import subprocess
import sys


SCRIPT_MODULES = [
    "scripts.00_setup_environment",
    "scripts.01_build",
    "scripts.02_align_region_variables",
    "scripts.10_eda_target",
    "scripts.11_generate_data_overview",
    "scripts.12_eda_desc",
    "scripts.13_eda_pe_market_hist",
    "scripts.14_macro_timeseries_plots",
    "scripts.15_lag_tests",
    "scripts.20_train_test",
    "scripts.21_logit_model_b",
    "scripts.22_lasso_regularCV",
    "scripts.23_XGBoost_regularCV",
    "scripts.24_Diebold",
    "scripts.30_test_validation",
    "scripts.31_sensitivity_analysis",
    "scripts.32_continuous_models",
]


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    total = len(SCRIPT_MODULES)

    print("Running full thesis pipeline...\n")

    for idx, module_name in enumerate(SCRIPT_MODULES, start=1):
        print("[{0}/{1}] Running {2}".format(idx, total, module_name))
        subprocess.run(
            [sys.executable, "-m", module_name],
            cwd=project_root,
            check=True,
        )
        print("[{0}/{1}] Completed {2}\n".format(idx, total, module_name))

    print("Full pipeline completed successfully.")


if __name__ == "__main__":
    main()
