"""
31_sensitivity_analysis.py

Runs a sensitivity analysis for the binary classification models under
alternative false-positive and false-negative weight preferences. The script
retrains the baseline logit, L1-penalized logit, and XGBoost models using the
same fixed hyperparameters as the main analysis, varies the class weights
across predefined scenarios, evaluates each retrained model on the held-out
test set, and exports comparative metrics and sensitivity plots.

Run from terminal:

    python -m scripts.31_sensitivity_analysis
"""

from pathlib import Path
import importlib.util

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = PROJECT_ROOT / "outputs" / "train_test" / "train.parquet"
TEST_PATH  = PROJECT_ROOT / "outputs" / "train_test" / "test.parquet"

LOGIT_SCRIPT   = PROJECT_ROOT / "scripts" / "21_logit_model_b.py"
LASSO_SCRIPT   = PROJECT_ROOT / "scripts" / "22_lasso_regularCV.py"
XGBOOST_SCRIPT = PROJECT_ROOT / "scripts" / "23_XGBoost_regularCV.py"

LOGIT_MODEL_PATH   = PROJECT_ROOT / "outputs" / "logit_binary_baseline"     / "logit_binary_model.joblib"
LASSO_MODEL_PATH   = PROJECT_ROOT / "outputs" / "lasso_binary_regularCV"    / "lasso_regularCV_model.joblib"
XGBOOST_MODEL_PATH = PROJECT_ROOT / "outputs" / "xgboost_binary_regular_cv" / "xgboost_binary_model.joblib"

OUT_DIR = PROJECT_ROOT / "outputs" / "sensitivity_analysis"

CLASSIFICATION_THRESHOLD = 0.5
RANDOM_STATE = 42

# Base case weights reflect class_weight="balanced" from training (derived from class imbalance).
# Scenarios shift weight between FP (misclassified underperformers) and FN (misclassified outperformers)
# while keeping total weight constant at 1.63 + 0.72 = 2.35.
WEIGHT_SCENARIOS = [
    {"label": "++FN",      "fp_weight": 1.53, "fn_weight": 0.82},
    {"label": "+FN",       "fp_weight": 1.58, "fn_weight": 0.77},
    {"label": "Base case", "fp_weight": 1.63, "fn_weight": 0.72},
    {"label": "+FP",       "fp_weight": 1.68, "fn_weight": 0.67},
    {"label": "++FP",      "fp_weight": 1.73, "fn_weight": 0.62},
]

METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc", "log_loss"]


def _load_module(module_path, module_name):
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _compute_metrics(y_true, y_pred_class, y_pred_prob):
    return {
        "accuracy":  float(accuracy_score(y_true, y_pred_class)),
        "precision": float(precision_score(y_true, y_pred_class, zero_division=0)),
        "recall":    float(recall_score(y_true, y_pred_class, zero_division=0)),
        "f1":        float(f1_score(y_true, y_pred_class, zero_division=0)),
        "roc_auc":   float(roc_auc_score(y_true, y_pred_prob)),
        "log_loss":  float(log_loss(y_true, y_pred_prob)),
    }


def _confusion_counts(y_true, y_pred_class):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred_class, labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def _weighted_log_loss(y_true, y_prob, fp_weight, fn_weight):
    weights = np.where(np.asarray(y_true) == 0, fp_weight, fn_weight)
    return float(log_loss(y_true, y_prob, sample_weight=weights))


def _run_logit(train_df, test_df, logit_module, fp_weight, fn_weight):
    train_model_df, numeric_features, feature_cols, _ = logit_module._prepare_model_data(
        train_df, logit_module.LAG_DEPTH
    )
    test_model_df, _, _, _ = logit_module._prepare_model_data(test_df, logit_module.LAG_DEPTH)

    X_train = train_model_df[feature_cols]
    y_train = train_model_df[logit_module.TARGET_COL].astype(int)
    X_test  = test_model_df[feature_cols]
    y_test  = test_model_df[logit_module.TARGET_COL].astype(int)

    preprocessor = logit_module._build_pipeline(numeric_features).named_steps["preprocessor"]
    sample_weight = np.where(y_train == 0, fp_weight, fn_weight).astype(float)
    model = LogisticRegression(
        penalty=None,
        solver="lbfgs",
        max_iter=5000,
        random_state=RANDOM_STATE,
    )
    pipeline = Pipeline([("preprocessor", preprocessor), ("model", model)])
    pipeline.fit(X_train, y_train, model__sample_weight=sample_weight)

    y_prob = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= CLASSIFICATION_THRESHOLD).astype(int)
    return y_test, y_pred, y_prob


def _run_lasso(train_df, test_df, lasso_module, chosen_c, fp_weight, fn_weight):
    train_model_df, numeric_features, feature_cols, _ = lasso_module._prepare_data(train_df)
    test_model_df,  _,               _,           _ = lasso_module._prepare_data(test_df)

    X_train = train_model_df[feature_cols]
    y_train = train_model_df[lasso_module.TARGET_COL].astype(int)
    X_test  = test_model_df[feature_cols]
    y_test  = test_model_df[lasso_module.TARGET_COL].astype(int)

    preprocessor = lasso_module._build_preprocessor(numeric_features)
    sample_weight = np.where(y_train == 0, fp_weight, fn_weight).astype(float)
    model = LogisticRegression(
        C=chosen_c,
        penalty="l1",
        solver="saga",
        max_iter=20000,
        random_state=RANDOM_STATE,
    )
    pipeline = Pipeline([("preprocessor", preprocessor), ("model", model)])
    pipeline.fit(X_train, y_train, model__sample_weight=sample_weight)

    y_prob = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= CLASSIFICATION_THRESHOLD).astype(int)
    return y_test, y_pred, y_prob


def _run_xgboost(train_df, test_df, xgb_module, best_params, fp_weight, fn_weight):
    train_model_df, _, all_features = xgb_module._prepare_model_data(train_df)
    test_model_df,  _,               _             = xgb_module._prepare_model_data(test_df)

    xgb_module._set_categorical_dtypes(train_model_df)
    xgb_module._set_categorical_dtypes(test_model_df)

    X_train = train_model_df[all_features]
    y_train = train_model_df[xgb_module.TARGET_COL].astype(int)
    X_test  = test_model_df[all_features]
    y_test  = test_model_df[xgb_module.TARGET_COL].astype(int)

    sample_weight = np.where(y_train == 0, fp_weight, fn_weight).astype(float)
    model = XGBClassifier(
        **best_params,
        min_child_weight=1,
        gamma=0.0,
        reg_alpha=0.0,
        subsample=1.0,
        objective="binary:logistic",
        eval_metric="logloss",
        enable_categorical=True,
        tree_method="hist",
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train, sample_weight=sample_weight)

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= CLASSIFICATION_THRESHOLD).astype(int)
    return y_test, y_pred, y_prob


def _plot_metrics(results_df, out_dir):
    scenario_labels = [s["label"] for s in WEIGHT_SCENARIOS]
    model_names = results_df["model"].unique()

    for metric in METRICS:
        fig, ax = plt.subplots(figsize=(10, 6))
        for model_name in model_names:
            sub = results_df[results_df["model"] == model_name]
            sub = sub.set_index("scenario_label").reindex(scenario_labels)
            ax.plot(scenario_labels, sub[metric].values, marker="o", linewidth=2, label=model_name)
        base_idx = [s["label"] for s in WEIGHT_SCENARIOS].index("Base case")
        ax.axvline(base_idx, color="gray", linestyle="--", linewidth=1, alpha=0.6, label="Base case")
        ax.set_xlabel("Scenario (FP weight → / FN weight ←)", fontsize=11)
        ax.set_ylabel(metric.replace("_", " ").title(), fontsize=11)
        ax.set_title(
            "Sensitivity Analysis — {0} by Weight Scenario\n"
            "(hyperparameters fixed; retrained under each weight preference)".format(metric.replace("_", " ").title()),
            fontsize=11,
        )
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        plt.xticks(rotation=15, ha="right")
        fig.tight_layout()
        fig.savefig(out_dir / "sensitivity_{0}.png".format(metric), dpi=300, bbox_inches="tight")
        plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet(TRAIN_PATH)
    test_df  = pd.read_parquet(TEST_PATH)

    logit_module = _load_module(LOGIT_SCRIPT,   "logit_model_b")
    lasso_module = _load_module(LASSO_SCRIPT,   "lasso_model_b")
    xgb_module   = _load_module(XGBOOST_SCRIPT, "xgboost_model")

    # Extract fixed hyperparameters from saved models
    saved_lasso  = joblib.load(LASSO_MODEL_PATH)
    chosen_c     = float(saved_lasso.named_steps["model"].C_[0])

    saved_xgb    = joblib.load(XGBOOST_MODEL_PATH)
    best_params  = {
        "n_estimators":    saved_xgb.n_estimators,
        "max_depth":       saved_xgb.max_depth,
        "learning_rate":   saved_xgb.learning_rate,
        "reg_lambda":      saved_xgb.reg_lambda,
        "colsample_bytree": saved_xgb.colsample_bytree,
    }

    print("Lasso chosen C: {0:.6f}".format(chosen_c))
    print("XGBoost best params: {0}".format(best_params))

    rows = []

    for scenario in WEIGHT_SCENARIOS:
        label      = scenario["label"]
        fp_weight  = scenario["fp_weight"]
        fn_weight  = scenario["fn_weight"]
        print("\nScenario: {0}  (fp={1}, fn={2})".format(label, fp_weight, fn_weight))

        model_runners = [
            ("baseline_logit", lambda fp=fp_weight, fn=fn_weight: _run_logit(train_df, test_df, logit_module, fp, fn)),
            ("lasso_logit_l1", lambda fp=fp_weight, fn=fn_weight: _run_lasso(train_df, test_df, lasso_module, chosen_c, fp, fn)),
            ("xgboost",        lambda fp=fp_weight, fn=fn_weight: _run_xgboost(train_df, test_df, xgb_module, best_params, fp, fn)),
        ]

        for model_name, runner in model_runners:
            y_test, y_pred, y_prob = runner()
            metrics = _compute_metrics(y_test, y_pred, y_prob)
            confusion = _confusion_counts(y_test, y_pred)
            wll = _weighted_log_loss(y_test, y_prob, fp_weight, fn_weight)
            rows.append({
                "scenario_label": label,
                "fp_weight":      fp_weight,
                "fn_weight":      fn_weight,
                "model":          model_name,
                **metrics,
                "weighted_log_loss": wll,
                **confusion,
            })
            print("  {0}: AUC={1:.4f}  recall={2:.4f}  precision={3:.4f}  F1={4:.4f}".format(
                model_name, metrics["roc_auc"], metrics["recall"], metrics["precision"], metrics["f1"]
            ))

    results_df = pd.DataFrame(rows)
    results_path = OUT_DIR / "sensitivity_results.csv"
    results_df.to_csv(results_path, index=False)

    _plot_metrics(results_df, OUT_DIR)

    summary_path = OUT_DIR / "sensitivity_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as fh:
        fh.write("Sensitivity Analysis — Weight Preference Scenarios\n\n")
        fh.write("Models retrained under each scenario with fixed hyperparameters.\n")
        fh.write("Lasso C: {0:.6f}\n".format(chosen_c))
        fh.write("XGBoost params: {0}\n".format(best_params))
        fh.write("Classification threshold: {0} (fixed)\n\n".format(CLASSIFICATION_THRESHOLD))
        fh.write("{:<22} {:>9} {:>9}\n".format("Scenario", "fp_weight", "fn_weight"))
        fh.write("-" * 42 + "\n")
        for s in WEIGHT_SCENARIOS:
            fh.write("{:<22} {:>9.2f} {:>9.2f}\n".format(s["label"], s["fp_weight"], s["fn_weight"]))
        fh.write("\n")

        for scenario in WEIGHT_SCENARIOS:
            label = scenario["label"]
            fh.write("Scenario: {0}  (fp={1}, fn={2})\n".format(
                label, scenario["fp_weight"], scenario["fn_weight"]
            ))
            fh.write("-" * 60 + "\n")
            sub = results_df[results_df["scenario_label"] == label]
            for _, row in sub.iterrows():
                fh.write("  Model: {0}\n".format(row["model"]))
                fh.write("    Accuracy:           {0:.6f}\n".format(row["accuracy"]))
                fh.write("    Precision:          {0:.6f}\n".format(row["precision"]))
                fh.write("    Recall:             {0:.6f}\n".format(row["recall"]))
                fh.write("    F1:                 {0:.6f}\n".format(row["f1"]))
                fh.write("    ROC AUC:            {0:.6f}\n".format(row["roc_auc"]))
                fh.write("    Log loss:           {0:.6f}\n".format(row["log_loss"]))
                fh.write("    Weighted log loss:  {0:.6f}\n".format(row["weighted_log_loss"]))
                fh.write("    TN={0}  FP={1}  FN={2}  TP={3}\n\n".format(
                    row["tn"], row["fp"], row["fn"], row["tp"]
                ))

        fh.write("\nNote: Holdout test set used for all evaluation.\n")
        fh.write("Hyperparameters held fixed — only class weights vary across scenarios.\n")

    print("\nSensitivity analysis complete.")
    print("Saved results to:  {0}".format(results_path))
    print("Saved summary to:  {0}".format(summary_path))
    print("Saved plots to:    {0}".format(OUT_DIR))


if __name__ == "__main__":
    main()
