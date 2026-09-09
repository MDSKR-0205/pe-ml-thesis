"""
24_Diebold.py

Diebold-Mariano test for pairwise equal predictive accuracy across the three
binary classification models from scripts 21, 22, and 23. Per-observation
Brier score and log loss are computed on the held-out test set and used as
the loss functions. The test is run for all three pairwise comparisons.

H0: Equal predictive accuracy (E[d_t] = 0)
H1: Unequal predictive accuracy (two-sided)

A positive DM statistic means model A has higher (worse) loss than model B.
HAC variance uses Newey-West with lag = floor(T^(1/3)) for robustness against
serial correlation from vintage overlap across fund observations.

Run from terminal:

    python -m scripts.24_Diebold
"""

from pathlib import Path
import importlib.util

import joblib
import numpy as np
import pandas as pd
import statsmodels.api as sm


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TEST_PATH = PROJECT_ROOT / "outputs" / "train_test" / "test.parquet"

LOGIT_SCRIPT   = PROJECT_ROOT / "scripts" / "21_logit_model_b.py"
LASSO_SCRIPT   = PROJECT_ROOT / "scripts" / "22_lasso_regularCV.py"
XGBOOST_SCRIPT = PROJECT_ROOT / "scripts" / "23_XGBoost_regularCV.py"

LOGIT_MODEL_PATH   = PROJECT_ROOT / "outputs" / "logit_binary_baseline"     / "logit_binary_model.joblib"
LASSO_MODEL_PATH   = PROJECT_ROOT / "outputs" / "lasso_binary_regularCV"    / "lasso_regularCV_model.joblib"
XGBOOST_MODEL_PATH = PROJECT_ROOT / "outputs" / "xgboost_binary_regular_cv" / "xgboost_binary_model.joblib"

OUT_DIR = PROJECT_ROOT / "outputs" / "diebold_mariano"

CLASSIFICATION_THRESHOLD = 0.5

# Base case weights — consistent with class_weight="balanced" in scripts 21/22
# and the sample_weight formula in script 23 (n_total / (2 * n_class))
FP_WEIGHT = 1.627604  # weight on class 0 observations
FN_WEIGHT = 0.721709  # weight on class 1 observations


def _load_module(module_path, module_name):
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _brier_per_obs(y_true, y_prob):
    return (np.asarray(y_true, dtype=float) - np.asarray(y_prob)) ** 2


def _logloss_per_obs(y_true, y_prob):
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_prob), 1e-15, 1 - 1e-15)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def _weighted_logloss_per_obs(y_true, y_prob, fp_weight, fn_weight):
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_prob), 1e-15, 1 - 1e-15)
    raw = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    weights = np.where(y == 0, fp_weight, fn_weight)
    return raw * weights


def _dm_test(loss_a, loss_b):
    """
    Diebold-Mariano test via OLS of the loss differential on a constant.
    HAC standard errors (Newey-West) with lag = floor(T^(1/3)).
    Returns (DM statistic, two-sided p-value).
    Positive DM: model A has higher (worse) loss than model B.
    """
    d = np.asarray(loss_a) - np.asarray(loss_b)
    T = len(d)
    maxlags = int(np.floor(T ** (1 / 3)))
    result = sm.OLS(d, np.ones(T)).fit(
        cov_type="HAC", cov_kwds={"maxlags": maxlags}
    )
    return float(result.tvalues[0]), float(result.pvalues[0])


def _significance_stars(p):
    if p < 0.01:
        return "***"
    if p < 0.05:
        return "**"
    if p < 0.10:
        return "*"
    return ""


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    test_df = pd.read_parquet(TEST_PATH)

    logit_module = _load_module(LOGIT_SCRIPT,   "logit_model_b")
    lasso_module = _load_module(LASSO_SCRIPT,   "lasso_model_b")
    xgb_module   = _load_module(XGBOOST_SCRIPT, "xgboost_model")

    logit_model = joblib.load(LOGIT_MODEL_PATH)
    lasso_model = joblib.load(LASSO_MODEL_PATH)
    xgb_model   = joblib.load(XGBOOST_MODEL_PATH)

    # Preprocess test data — same logic as script 30
    logit_test_df, _, logit_feature_cols, _ = logit_module._prepare_model_data(test_df, logit_module.LAG_DEPTH)
    lasso_test_df, _, lasso_feature_cols, _ = lasso_module._prepare_data(test_df)
    xgb_test_df,   _, xgb_feature_cols      = xgb_module._prepare_model_data(test_df)
    xgb_module._set_categorical_dtypes(xgb_test_df)

    # Generate per-observation predictions
    y_logit = logit_test_df[logit_module.TARGET_COL].astype(int).values
    p_logit = logit_model.predict_proba(logit_test_df[logit_feature_cols])[:, 1]

    y_lasso = lasso_test_df[lasso_module.TARGET_COL].astype(int).values
    p_lasso = lasso_model.predict_proba(lasso_test_df[lasso_feature_cols])[:, 1]

    y_xgb = xgb_test_df[xgb_module.TARGET_COL].astype(int).values
    p_xgb = xgb_model.predict_proba(xgb_test_df[xgb_feature_cols])[:, 1]

    # Verify all models see the same test observations
    if not (np.array_equal(y_logit, y_lasso) and np.array_equal(y_logit, y_xgb)):
        raise ValueError(
            "Test targets differ across models — check that preprocessing drops "
            "the same observations. Sizes: logit={0}, lasso={1}, xgb={2}".format(
                len(y_logit), len(y_lasso), len(y_xgb)
            )
        )

    y_test = y_logit
    T = len(y_test)
    print("Test observations: {0}".format(T))
    print("Newey-West maxlags: {0}".format(int(np.floor(T ** (1 / 3)))))

    # Per-observation losses for each model
    brier = {
        "baseline_logit": _brier_per_obs(y_test, p_logit),
        "lasso_logit_l1": _brier_per_obs(y_test, p_lasso),
        "xgboost":        _brier_per_obs(y_test, p_xgb),
    }
    logloss = {
        "baseline_logit": _logloss_per_obs(y_test, p_logit),
        "lasso_logit_l1": _logloss_per_obs(y_test, p_lasso),
        "xgboost":        _logloss_per_obs(y_test, p_xgb),
    }
    wlogloss = {
        "baseline_logit": _weighted_logloss_per_obs(y_test, p_logit, FP_WEIGHT, FN_WEIGHT),
        "lasso_logit_l1": _weighted_logloss_per_obs(y_test, p_lasso, FP_WEIGHT, FN_WEIGHT),
        "xgboost":        _weighted_logloss_per_obs(y_test, p_xgb,   FP_WEIGHT, FN_WEIGHT),
    }

    pairs = [
        ("baseline_logit", "lasso_logit_l1"),
        ("baseline_logit", "xgboost"),
        ("lasso_logit_l1", "xgboost"),
    ]

    rows = []
    for model_a, model_b in pairs:
        dm_b,   p_b   = _dm_test(brier[model_a],    brier[model_b])
        dm_ll,  p_ll  = _dm_test(logloss[model_a],  logloss[model_b])
        dm_wll, p_wll = _dm_test(wlogloss[model_a], wlogloss[model_b])
        rows.append({
            "model_a":              model_a,
            "model_b":              model_b,
            "mean_brier_a":         float(np.mean(brier[model_a])),
            "mean_brier_b":         float(np.mean(brier[model_b])),
            "dm_stat_brier":        dm_b,
            "p_value_brier":        p_b,
            "mean_logloss_a":       float(np.mean(logloss[model_a])),
            "mean_logloss_b":       float(np.mean(logloss[model_b])),
            "dm_stat_logloss":      dm_ll,
            "p_value_logloss":      p_ll,
            "mean_wlogloss_a":      float(np.mean(wlogloss[model_a])),
            "mean_wlogloss_b":      float(np.mean(wlogloss[model_b])),
            "dm_stat_wlogloss":     dm_wll,
            "p_value_wlogloss":     p_wll,
        })
        print("\n{0} vs {1}".format(model_a, model_b))
        print("  Brier:           DM={0:.4f}  p={1:.4f}{2}".format(dm_b,   p_b,   _significance_stars(p_b)))
        print("  LogLoss:         DM={0:.4f}  p={1:.4f}{2}".format(dm_ll,  p_ll,  _significance_stars(p_ll)))
        print("  Weighted LogLoss DM={0:.4f}  p={1:.4f}{2}".format(dm_wll, p_wll, _significance_stars(p_wll)))

    results_df = pd.DataFrame(rows)
    results_path = OUT_DIR / "diebold_mariano_results.csv"
    results_df.to_csv(results_path, index=False)

    summary_path = OUT_DIR / "diebold_mariano_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as fh:
        fh.write("Diebold-Mariano Test — Pairwise Predictive Accuracy Comparison\n\n")
        fh.write("H0: Equal predictive accuracy (E[d_t] = 0)\n")
        fh.write("H1: Unequal predictive accuracy (two-sided)\n")
        fh.write("Loss functions: Brier score, log loss, and weighted log loss (per observation)\n")
        fh.write("Weighted log loss base case weights: fp_weight={0}, fn_weight={1}\n".format(FP_WEIGHT, FN_WEIGHT))
        fh.write("HAC variance: Newey-West, maxlags = floor(T^(1/3)) = {0}\n".format(
            int(np.floor(T ** (1 / 3)))
        ))
        fh.write("Test observations: {0}\n\n".format(T))
        fh.write("Significance: * p<0.10   ** p<0.05   *** p<0.01\n")
        fh.write("Positive DM: model A has higher (worse) loss than model B.\n\n")
        fh.write("=" * 65 + "\n")

        for _, row in results_df.iterrows():
            fh.write("\nPair: {0}  vs  {1}\n".format(row["model_a"], row["model_b"]))
            fh.write("-" * 65 + "\n")
            fh.write("  Brier score\n")
            fh.write("    Mean {0}: {1:.6f}\n".format(row["model_a"], row["mean_brier_a"]))
            fh.write("    Mean {0}: {1:.6f}\n".format(row["model_b"], row["mean_brier_b"]))
            fh.write("    DM statistic: {0:.4f}   p-value: {1:.4f} {2}\n".format(
                row["dm_stat_brier"], row["p_value_brier"],
                _significance_stars(row["p_value_brier"])
            ))
            fh.write("  Log loss\n")
            fh.write("    Mean {0}: {1:.6f}\n".format(row["model_a"], row["mean_logloss_a"]))
            fh.write("    Mean {0}: {1:.6f}\n".format(row["model_b"], row["mean_logloss_b"]))
            fh.write("    DM statistic: {0:.4f}   p-value: {1:.4f} {2}\n".format(
                row["dm_stat_logloss"], row["p_value_logloss"],
                _significance_stars(row["p_value_logloss"])
            ))
            fh.write("  Weighted log loss (fp={0}, fn={1})\n".format(FP_WEIGHT, FN_WEIGHT))
            fh.write("    Mean {0}: {1:.6f}\n".format(row["model_a"], row["mean_wlogloss_a"]))
            fh.write("    Mean {0}: {1:.6f}\n".format(row["model_b"], row["mean_wlogloss_b"]))
            fh.write("    DM statistic: {0:.4f}   p-value: {1:.4f} {2}\n".format(
                row["dm_stat_wlogloss"], row["p_value_wlogloss"],
                _significance_stars(row["p_value_wlogloss"])
            ))

        fh.write("\nNote: Holdout test set used for all comparisons.\n")

    print("\nSaved results to: {0}".format(results_path))
    print("Saved summary to: {0}".format(summary_path))


if __name__ == "__main__":
    main()
