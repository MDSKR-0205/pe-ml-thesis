from pathlib import Path
import runpy

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

LOGIT_SCRIPT = PROJECT_ROOT / "scripts" / "21_logit_model_b.py"
LASSO_SCRIPT = PROJECT_ROOT / "scripts" / "22_Lasso_model_b.py"

LOGIT_METRICS_PATH = PROJECT_ROOT / "outputs" / "ols_binary_baseline" / "ols_b_performance_metrics.csv"
LASSO_METRICS_PATH = PROJECT_ROOT / "outputs" / "lasso_binary" / "lasso_binary_performance_metrics.csv"

OUT_DIR = PROJECT_ROOT / "outputs" / "test_validation"
SUMMARY_PATH = OUT_DIR / "test_validation_summary.csv"


def _read_holdout_metrics(path, model_name):
    metrics = pd.read_csv(path)
    holdout = metrics.loc[metrics["sample"] == "test_holdout"].copy()
    if holdout.empty:
        raise ValueError("No 'test_holdout' row found in {0}".format(path))

    holdout.insert(0, "model", model_name)
    return holdout


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    runpy.run_path(str(LOGIT_SCRIPT), run_name="__main__")
    runpy.run_path(str(LASSO_SCRIPT), run_name="__main__")

    holdout_metrics = pd.concat(
        [
            _read_holdout_metrics(LOGIT_METRICS_PATH, "baseline_logit"),
            _read_holdout_metrics(LASSO_METRICS_PATH, "lasso_logit_l1"),
        ],
        ignore_index=True,
    )

    holdout_metrics.to_csv(SUMMARY_PATH, index=False)

    print("Saved combined holdout test validation summary to: {0}".format(SUMMARY_PATH))


if __name__ == "__main__":
    main()
