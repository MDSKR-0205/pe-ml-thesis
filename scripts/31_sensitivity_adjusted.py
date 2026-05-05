"""
31.2_sensitivity_analysis.py

Sensitivity analysis identical in scope to 31_sensitivity_analysis.py, but
re-tunes all hyperparameters under each weight scenario rather than carrying
forward fixed parameters from the baseline training scripts.

Per-scenario tuning:
  - Baseline logit (no penalty): no tuning required; refitted with scenario class weights.
  - L1-penalized logit: C re-selected via LogisticRegressionCV under the
    scenario class weights (same C grid as script 22).
  - XGBoost: full grid search over n_estimators, max_depth, learning_rate,
    reg_alpha, and colsample_bytree under the scenario sample weights (same
    grid as script 23).

The base-case scenario (fp_weight=1.63, fn_weight=0.72) applies the balanced
class weights derived from the training data, matching the weighting used in
scripts 22 and 23, so base-case results are directly comparable to those scripts.

Run from terminal:

    python scripts/31.2_sensitivity_analysis.py
"""

from pathlib import Path
import importlib.util

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TRAIN_PATH = PROJECT_ROOT / "outputs" / "train_test" / "train.parquet"
TEST_PATH  = PROJECT_ROOT / "outputs" / "train_test" / "test.parquet"

LOGIT_SCRIPT   = PROJECT_ROOT / "scripts" / "21_logit_model_b.py"
LASSO_SCRIPT   = PROJECT_ROOT / "scripts" / "22_lasso_regularCV.py"
XGBOOST_SCRIPT = PROJECT_ROOT / "scripts" / "23_XGBoost_regularCV.py"

OUT_DIR = PROJECT_ROOT / "outputs" / "sensitivity_analysis_tuned"

CLASSIFICATION_THRESHOLD = 0.5
RANDOM_STATE = 42
CV_FOLDS = 5
N_JOBS = -1

# Same C grid as script 22
LASSO_CS = np.logspace(-3, 3, 20)

# Same param grid as script 23
XGB_PARAM_GRID = {
    "n_estimators":       [100, 200, 300, 500],
    "max_depth":          [2, 3, 4, 5],              
    "learning_rate":      [0.01, 0.05, 0.1, 0.3], 
    "reg_lambda":         [0.5, 1.0, 2.0, 3.0],
    "colsample_bytree":   [0.5, 0.7, 0.9, 1.0],
}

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
    return y_test, y_pred, y_prob, {}


def _tune_and_run_lasso(train_df, test_df, lasso_module, fp_weight, fn_weight):
    train_model_df, numeric_features, feature_cols, _ = lasso_module._prepare_data(train_df)
    test_model_df,  _,               _,           _ = lasso_module._prepare_data(test_df)

    X_train = train_model_df[feature_cols]
    y_train = train_model_df[lasso_module.TARGET_COL].astype(int)
    X_test  = test_model_df[feature_cols]
    y_test  = test_model_df[lasso_module.TARGET_COL].astype(int)

    cv_splits = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    preprocessor = lasso_module._build_preprocessor(numeric_features)
    sample_weight = np.where(y_train == 0, fp_weight, fn_weight).astype(float)
    cv_model = LogisticRegressionCV(
        Cs=LASSO_CS,
        cv=cv_splits,
        penalty="l1",
        solver="saga",
        scoring="neg_log_loss",
        max_iter=20000,
        random_state=RANDOM_STATE,
        refit=True,
        n_jobs=N_JOBS,
    )
    pipeline = Pipeline([("preprocessor", preprocessor), ("model", cv_model)])
    pipeline.fit(X_train, y_train, model__sample_weight=sample_weight)
    chosen_c = float(pipeline.named_steps["model"].C_[0])
    print("  Lasso chosen C: {0:.6f}".format(chosen_c))

    y_prob = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= CLASSIFICATION_THRESHOLD).astype(int)
    return y_test, y_pred, y_prob, {"chosen_C": chosen_c}


def _make_weighted_log_loss_scorer(fp_weight, fn_weight):
    def _scorer(y_true, y_prob):
        weights = np.where(np.asarray(y_true) == 0, fp_weight, fn_weight)
        return log_loss(y_true, y_prob, sample_weight=weights)
    return make_scorer(_scorer, needs_proba=True, greater_is_better=False)


def _tune_and_run_xgboost(train_df, test_df, xgb_module, fp_weight, fn_weight):
    train_model_df, _, all_features = xgb_module._prepare_model_data(train_df)
    test_model_df,  _, _            = xgb_module._prepare_model_data(test_df)

    xgb_module._set_categorical_dtypes(train_model_df)
    xgb_module._set_categorical_dtypes(test_model_df)

    X_train = train_model_df[all_features]
    y_train = train_model_df[xgb_module.TARGET_COL].astype(int)
    X_test  = test_model_df[all_features]
    y_test  = test_model_df[xgb_module.TARGET_COL].astype(int)

    sample_weight = np.where(y_train == 0, fp_weight, fn_weight).astype(float)
    scorer = _make_weighted_log_loss_scorer(fp_weight, fn_weight)

    base_model = XGBClassifier(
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
    outer_cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    gs = GridSearchCV(
        estimator=base_model,
        param_grid=XGB_PARAM_GRID,
        scoring=scorer,
        cv=outer_cv,
        n_jobs=N_JOBS,
        refit=True,
    )
    gs.fit(X_train, y_train, sample_weight=sample_weight)
    best_params = gs.best_params_
    print("  XGBoost best params: {0}".format(best_params))
    print("  XGBoost best CV weighted log loss: {0:.6f}".format(float(-gs.best_score_)))

    y_prob = gs.best_estimator_.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= CLASSIFICATION_THRESHOLD).astype(int)
    return y_test, y_pred, y_prob, {
        "best_params": best_params,
        "best_cv_score": float(-gs.best_score_),
    }


def _plot_metrics(results_df, out_dir):
    scenario_labels = [s["label"] for s in WEIGHT_SCENARIOS]
    model_names = results_df["model"].unique()
    base_idx = scenario_labels.index("Base case")

    for metric in METRICS:
        fig, ax = plt.subplots(figsize=(10, 6))
        for model_name in model_names:
            sub = results_df[results_df["model"] == model_name]
            sub = sub.set_index("scenario_label").reindex(scenario_labels)
            ax.plot(scenario_labels, sub[metric].values, marker="o", linewidth=2, label=model_name)
        ax.axvline(base_idx, color="gray", linestyle="--", linewidth=1, alpha=0.6, label="Base case")
        ax.set_xlabel("Scenario (FP weight → / FN weight ←)", fontsize=11)
        ax.set_ylabel(metric.replace("_", " ").title(), fontsize=11)
        ax.set_title(
            "Sensitivity Analysis — {0} by Weight Scenario\n"
            "(hyperparameters re-tuned per scenario)".format(metric.replace("_", " ").title()),
            fontsize=11,
        )
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        plt.xticks(rotation=15, ha="right")
        fig.tight_layout()
        fig.savefig(out_dir / "sensitivity_tuned_{0}.png".format(metric), dpi=300, bbox_inches="tight")
        plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet(TRAIN_PATH)
    test_df  = pd.read_parquet(TEST_PATH)

    logit_module = _load_module(LOGIT_SCRIPT,   "logit_model_b")
    lasso_module = _load_module(LASSO_SCRIPT,   "lasso_regularCV")
    xgb_module   = _load_module(XGBOOST_SCRIPT, "xgboost_regularCV")

    rows = []
    tuning_rows = []

    for scenario in WEIGHT_SCENARIOS:
        label     = scenario["label"]
        fp_weight = scenario["fp_weight"]
        fn_weight = scenario["fn_weight"]
        print("\nScenario: {0}  (fp={1}, fn={2})".format(label, fp_weight, fn_weight))

        model_runners = [
            ("baseline_logit", lambda fp=fp_weight, fn=fn_weight: _run_logit(
                train_df, test_df, logit_module, fp, fn)),
            ("lasso_logit_l1", lambda fp=fp_weight, fn=fn_weight: _tune_and_run_lasso(
                train_df, test_df, lasso_module, fp, fn)),
            ("xgboost",        lambda fp=fp_weight, fn=fn_weight: _tune_and_run_xgboost(
                train_df, test_df, xgb_module, fp, fn)),
        ]

        for model_name, runner in model_runners:
            print("  Running {0}...".format(model_name))
            y_test, y_pred, y_prob, tuning_info = runner()
            metrics   = _compute_metrics(y_test, y_pred, y_prob)
            confusion = _confusion_counts(y_test, y_pred)
            wll       = _weighted_log_loss(y_test, y_prob, fp_weight, fn_weight)

            rows.append({
                "scenario_label":    label,
                "fp_weight":         fp_weight,
                "fn_weight":         fn_weight,
                "model":             model_name,
                **metrics,
                "weighted_log_loss": wll,
                **confusion,
            })

            tuning_row = {
                "scenario_label": label,
                "fp_weight":      fp_weight,
                "fn_weight":      fn_weight,
                "model":          model_name,
            }
            if model_name == "lasso_logit_l1":
                tuning_row["lasso_chosen_C"] = tuning_info.get("chosen_C", np.nan)
            elif model_name == "xgboost":
                bp = tuning_info.get("best_params", {})
                tuning_row["xgb_n_estimators"]    = bp.get("n_estimators", np.nan)
                tuning_row["xgb_max_depth"]        = bp.get("max_depth", np.nan)
                tuning_row["xgb_learning_rate"]    = bp.get("learning_rate", np.nan)
                tuning_row["xgb_reg_lambda"]       = bp.get("reg_lambda", np.nan)
                tuning_row["xgb_colsample_bytree"] = bp.get("colsample_bytree", np.nan)
                tuning_row["xgb_best_cv_wll"]      = tuning_info.get("best_cv_score", np.nan)
            tuning_rows.append(tuning_row)

            print("  {0}: AUC={1:.4f}  recall={2:.4f}  precision={3:.4f}  F1={4:.4f}".format(
                model_name, metrics["roc_auc"], metrics["recall"], metrics["precision"], metrics["f1"]
            ))

    results_df = pd.DataFrame(rows)
    tuning_df  = pd.DataFrame(tuning_rows)

    results_path = OUT_DIR / "sensitivity_tuned_results.csv"
    tuning_path  = OUT_DIR / "sensitivity_tuned_hyperparameters.csv"
    summary_path = OUT_DIR / "sensitivity_tuned_summary.txt"

    results_df.to_csv(results_path, index=False)
    tuning_df.to_csv(tuning_path, index=False)

    _plot_metrics(results_df, OUT_DIR)

    with open(summary_path, "w", encoding="utf-8") as fh:
        fh.write("Sensitivity Analysis — Weight Preference Scenarios (Hyperparameters Re-Tuned Per Scenario)\n\n")
        fh.write("Models re-tuned and retrained under each scenario; no hyperparameters carried over from baseline.\n")
        fh.write("Lasso C: re-selected via LogisticRegressionCV (Cs=logspace(-3,3,20)) per scenario.\n")
        fh.write("XGBoost: full GridSearchCV over n_estimators, max_depth, learning_rate, reg_lambda,\n")
        fh.write("         colsample_bytree per scenario.\n")
        fh.write("Base case (fp=1.63, fn=0.72) uses balanced class weights from training data,\n")
        fh.write("matching scripts 22 and 23.\n")
        fh.write("Classification threshold: {0} (fixed)\n\n".format(CLASSIFICATION_THRESHOLD))

        fh.write("{:<22} {:>9} {:>9}\n".format("Scenario", "fp_weight", "fn_weight"))
        fh.write("-" * 42 + "\n")
        for s in WEIGHT_SCENARIOS:
            fh.write("{:<22} {:>9.2f} {:>9.2f}\n".format(s["label"], s["fp_weight"], s["fn_weight"]))
        fh.write("\n")

        fh.write("Chosen hyperparameters per scenario\n")
        fh.write("-" * 60 + "\n")
        for scenario in WEIGHT_SCENARIOS:
            label = scenario["label"]
            fh.write("Scenario: {0}\n".format(label))
            sub = tuning_df[tuning_df["scenario_label"] == label]

            lasso_row = sub[sub["model"] == "lasso_logit_l1"]
            if not lasso_row.empty:
                val = lasso_row.iloc[0].get("lasso_chosen_C", np.nan)
                if not pd.isna(val):
                    fh.write("  Lasso chosen C: {0:.6f}\n".format(float(val)))

            xgb_row = sub[sub["model"] == "xgboost"]
            if not xgb_row.empty:
                r = xgb_row.iloc[0]
                if not pd.isna(r.get("xgb_n_estimators", np.nan)):
                    fh.write("  XGBoost n_estimators:    {0}\n".format(int(r["xgb_n_estimators"])))
                    fh.write("  XGBoost max_depth:        {0}\n".format(int(r["xgb_max_depth"])))
                    fh.write("  XGBoost learning_rate:    {0}\n".format(r["xgb_learning_rate"]))
                    fh.write("  XGBoost reg_lambda:       {0}\n".format(r["xgb_reg_lambda"]))
                    fh.write("  XGBoost colsample_bytree: {0}\n".format(r["xgb_colsample_bytree"]))
                    fh.write("  XGBoost best CV weighted log loss: {0:.6f}\n".format(float(r["xgb_best_cv_wll"])))
            fh.write("\n")

        fh.write("Test-set metrics per scenario\n")
        fh.write("=" * 60 + "\n")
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
        fh.write("Hyperparameters re-tuned per scenario — both class weighting and regularisation vary.\n")

    print("\nSensitivity analysis (tuned) complete.")
    print("Saved results to:     {0}".format(results_path))
    print("Saved hyperparams to: {0}".format(tuning_path))
    print("Saved summary to:     {0}".format(summary_path))
    print("Saved plots to:       {0}".format(OUT_DIR))


if __name__ == "__main__":
    main()
