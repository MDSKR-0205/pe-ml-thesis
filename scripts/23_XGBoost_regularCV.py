"""
23_XGBoost_regularCV.py

Estimates the binary XGBoost model on the training sample using regular,
single-level cross-validation for hyperparameter selection. The script uses
the thesis binary target, includes fund-level controls together with all
available lagged macroeconomic and private equity market variables, tunes the
XGBoost hyperparameters through GridSearchCV, and exports feature importance,
cross-validation results, validation diagnostics, and the fitted model
object.

Run from terminal:

    python -m scripts.23_XGBoost_regularCV
"""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss, make_scorer, precision_score, recall_score, roc_auc_score, roc_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from xgboost import XGBClassifier, plot_tree


TRAIN_PATH = Path("outputs/train_test/train.parquet")
OUT_DIR = Path("outputs/xgboost_binary_regular_cv")

TARGET_COL = "NET IRR Binary"
SOURCE_TARGET_COL = "NET IRR (%)"
CV_FOLDS = 5
RANDOM_STATE = 42
N_JOBS = -1

XGB_PARAM_GRID = {
    "n_estimators":       [100, 200, 300, 500],
    "max_depth":          [2, 3, 4, 5],              
    "learning_rate":      [0.01, 0.05, 0.1, 0.3], 
    "reg_lambda":         [0.5, 1.0, 2.0, 3.0],
    "colsample_bytree":   [0.5, 0.7, 0.9, 1.0],
}

NORMALIZED_CONTROLS = [
    "FUND SIZE_NORMALIZED",
    "FUND MANAGER TOTAL AUM_NORMALIZED",
    "FUND OVERALL_NORMALIZED",
    "FUND SERIES_NORMALIZED",
]

LEVEL_CONTROLS = [
    "MGMT fee",
    "Carried interest",
    "Geographic diversification",
    "Industry diversification",
]

CATEGORICAL_CONTROLS = [
    "STRATEGY",
    "Primary industry",
    "Secondary industry",
    "GEOGRAPHIC FOCUS",
    "COUNTRY",
]

LAGGED_BASE_VARS = [
    "REAL_GDP_GROWTH_region",
    "Inflation_region",
    "Bond_yield_region",
    "Equity_returns_region",
    "Deal_count_region",
    "Capital_invested_region",
    "Fund_count_region",
    "Fund_size_sum_region",
    "Dry_powder_sum_region",
]


def _get_existing_lag_cols(df):
    cols = []
    for base in LAGGED_BASE_VARS:
        matching = [col for col in df.columns if col.startswith("{0}_lag".format(base))]
        matching = sorted(matching, key=lambda col: int(col.rsplit("lag", 1)[1]))
        cols.extend(matching)
    return cols


def _validate_columns(df, cols, label):
    missing = [col for col in cols if col not in df.columns]
    if missing:
        raise KeyError("Missing {0} columns: {1}".format(label, missing))


def _compute_classification_metrics(actual, predicted_class, predicted_prob):
    return {
        "accuracy": float(accuracy_score(actual, predicted_class)),
        "precision": float(precision_score(actual, predicted_class, zero_division=0)),
        "recall": float(recall_score(actual, predicted_class, zero_division=0)),
        "f1": float(f1_score(actual, predicted_class, zero_division=0)),
        "roc_auc": float(roc_auc_score(actual, predicted_prob)),
        "log_loss": float(log_loss(actual, predicted_prob)),
    }


def _prepare_model_data(df):
    lag_cols = _get_existing_lag_cols(df)
    _validate_columns(df, [TARGET_COL], "required")
    _validate_columns(df, NORMALIZED_CONTROLS, "normalized control")
    _validate_columns(df, LEVEL_CONTROLS, "level control")
    _validate_columns(df, CATEGORICAL_CONTROLS, "categorical control")
    if not lag_cols:
        raise KeyError("No lagged macro/PE columns were found in the loaded dataset.")

    out = df.copy()
    numeric_features = NORMALIZED_CONTROLS + LEVEL_CONTROLS + lag_cols
    all_features = numeric_features + CATEGORICAL_CONTROLS

    for col in [TARGET_COL] + numeric_features:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    # Log-transform skewed normalized fund variables
    for col in NORMALIZED_CONTROLS:
        out[col] = np.log(out[col])

    keep_cols = [TARGET_COL, SOURCE_TARGET_COL] + all_features if SOURCE_TARGET_COL in out.columns else [TARGET_COL] + all_features
    out = out[keep_cols].copy()
    out = out.dropna(subset=[TARGET_COL]).reset_index(drop=True)

    return out, numeric_features, all_features


def _set_categorical_dtypes(df):
    for col in CATEGORICAL_CONTROLS:
        df[col] = df[col].astype("category")


def _build_model():
    return XGBClassifier(
        # Fixed — not tuned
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


def _balanced_weighted_log_loss(y_true, y_prob, fp_weight, fn_weight):
    """Log loss weighted by (fp_weight, fn_weight) for class 0 and class 1.
    Consistent with the sample_weight used during training."""
    weights = np.where(np.asarray(y_true) == 0, fp_weight, fn_weight)
    return float(log_loss(y_true, y_prob, sample_weight=weights))


def _confusion_counts(y_true, y_pred_class):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred_class, labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def _plot_validation_roc(y_true, y_prob, out_path, model_label):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, linewidth=2, label="{0} (AUC = {1:.3f})".format(model_label, auc))
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1.5, color="gray", label="No-skill baseline")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("OOF Validation ROC Curve")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_validation_calibration(y_true, y_prob, out_path, n_bins=10):
    frac_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="uniform")

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(mean_pred, frac_pos, marker="o", linewidth=2, label="Model")
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1.5, color="gray", label="Perfect calibration")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Positive Rate")
    ax.set_title("OOF Validation Calibration Plot")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_confusion_matrix_heatmap(confusion_counts, out_path, title):
    matrix = np.array(
        [
            [confusion_counts["tn"], confusion_counts["fp"]],
            [confusion_counts["fn"], confusion_counts["tp"]],
        ]
    )

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks([0, 1], labels=["Predicted 0", "Predicted 1"])
    ax.set_yticks([0, 1], labels=["Actual 0", "Actual 1"])
    ax.set_title(title)

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", color="black", fontsize=12)

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_decision_tree(model, out_path, num_trees=0):
    """Plot a single tree from the fitted XGBoost ensemble and save it.
    num_trees=0 plots the first boosting round, which is the most readable."""
    try:
        fig, ax = plt.subplots(figsize=(24, 10))
        plot_tree(model, num_trees=num_trees, ax=ax)
        ax.set_title("XGBoost — Tree {0} (of {1} total boosting rounds)".format(
            num_trees, model.n_estimators
        ))
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    except Exception as e:
        print("Warning: decision tree plot skipped — {0}".format(e))


def _build_shared_cv_splits(X, y):
    splitter = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    return list(splitter.split(X, y))


def _make_weighted_log_loss_scorer(fp_weight, fn_weight):
    """Weighted log loss scorer aligned with the sample_weight used in training."""
    def _weighted_log_loss(y_true, y_prob):
        weights = np.where(np.asarray(y_true) == 0, fp_weight, fn_weight)
        return log_loss(y_true, y_prob, sample_weight=weights)
    return make_scorer(_weighted_log_loss, needs_proba=True, greater_is_better=False)


def _grid_search_and_cross_validate(X, y, cv_splits, fp_weight, fn_weight):
    """Select hyperparameters via GridSearchCV on all training data, then produce
    per-fold OOF predictions using those best params.  No nested CV loop is used;
    the CV folds serve both for hyperparameter selection and per-fold evaluation.
    Final held-out validation is reserved for the out-of-sample test set."""

    sample_weight = np.where(y == 0, fp_weight, fn_weight).astype(float)

    # Step 1: GridSearchCV across the outer folds to pick best hyperparameters.
    outer_cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scorer = _make_weighted_log_loss_scorer(fp_weight, fn_weight)
    gs = GridSearchCV(
        estimator=_build_model(),
        param_grid=XGB_PARAM_GRID,
        scoring=scorer,
        cv=outer_cv,
        n_jobs=N_JOBS,
        refit=True,
    )
    gs.fit(X, y, sample_weight=sample_weight)
    best_params = gs.best_params_
    print("Best params from GridSearchCV: {0}".format(best_params))
    print("Best CV log loss (GridSearchCV): {0:.6f}".format(float(-gs.best_score_)))

    # Step 2: Re-run outer folds with the fixed best params to collect per-fold
    # metrics and build OOF predictions.
    oof_prob = np.zeros(len(y), dtype=float)
    oof_pred = np.zeros(len(y), dtype=int)
    rows = []

    for fold_no, (train_idx, val_idx) in enumerate(cv_splits, start=1):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

        fold_model = _build_model()
        fold_model.set_params(**best_params)
        fold_model.fit(X_tr, y_tr, sample_weight=sample_weight[train_idx])

        val_prob = fold_model.predict_proba(X_val)[:, 1]
        val_pred = (val_prob >= 0.5).astype(int)
        oof_prob[val_idx] = val_prob
        oof_pred[val_idx] = val_pred

        fold_metrics = _compute_classification_metrics(y_val, val_pred, val_prob)
        rows.append({
            "fold": fold_no,
            "n_train": len(train_idx),
            "n_validation": len(val_idx),
            **fold_metrics,
        })
        print("Fold {0}/{1} complete.".format(fold_no, CV_FOLDS))

    cv_results = pd.DataFrame(rows)
    return gs, cv_results, oof_prob, oof_pred


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet(TRAIN_PATH)
    train_model_df, numeric_features, all_features = _prepare_model_data(train_df)
    _set_categorical_dtypes(train_model_df)

    if train_model_df.empty:
        raise ValueError("No training observations left after preprocessing.")

    X_train = train_model_df[all_features]
    y_train = train_model_df[TARGET_COL].astype(int)
    n_neg = float((y_train == 0).sum())
    n_pos = float((y_train == 1).sum())
    n_total = n_neg + n_pos
    fp_weight = n_total / (2 * n_neg)
    fn_weight = n_total / (2 * n_pos)
    print("Class weights (balanced): fp_weight={0:.4f}, fn_weight={1:.4f} (n_neg={2}, n_pos={3})".format(
        fp_weight, fn_weight, int(n_neg), int(n_pos)
    ))

    outer_splits = _build_shared_cv_splits(X_train, y_train)
    gs, cv_results, validation_pred_prob, validation_pred_class = _grid_search_and_cross_validate(
        X_train, y_train, outer_splits, fp_weight, fn_weight
    )
    validation_metrics = _compute_classification_metrics(y_train, validation_pred_class, validation_pred_prob)
    validation_metrics["weighted_log_loss"] = _balanced_weighted_log_loss(y_train, validation_pred_prob, fp_weight, fn_weight)

    # Final model is the GridSearchCV best estimator already refitted on all training data.
    model = gs.best_estimator_

    train_pred_class = model.predict(X_train)
    train_pred_prob = model.predict_proba(X_train)[:, 1]
    train_metrics = _compute_classification_metrics(y_train, train_pred_class, train_pred_prob)
    train_metrics["weighted_log_loss"] = _balanced_weighted_log_loss(y_train, train_pred_prob, fp_weight, fn_weight)

    fitted_xgb = model
    feature_names = X_train.columns
    importance_table = pd.DataFrame(
        {
            "term": feature_names,
            "importance": fitted_xgb.feature_importances_,
        }
    )
    importance_table = importance_table.sort_values("importance", ascending=False)

    validation_confusion = _confusion_counts(y_train, validation_pred_class)

    summary_path = OUT_DIR / "xgboost_binary_summary.txt"
    importance_path = OUT_DIR / "xgboost_binary_feature_importance.csv"
    metrics_path = OUT_DIR / "xgboost_binary_performance_metrics.csv"
    confusion_path = OUT_DIR / "xgboost_binary_confusion_matrix.csv"
    predictions_path = OUT_DIR / "xgboost_binary_validation_predictions.csv"
    cv_path = OUT_DIR / "xgboost_binary_cross_validation_metrics.csv"
    roc_plot_path = OUT_DIR / "xgboost_binary_validation_roc_curve.png"
    calibration_plot_path = OUT_DIR / "xgboost_binary_validation_calibration_plot.png"
    confusion_plot_path = OUT_DIR / "xgboost_binary_validation_confusion_matrix.png"
    tree_plot_path = OUT_DIR / "xgboost_binary_tree0.png"
    model_path = OUT_DIR / "xgboost_binary_model.joblib"

    with open(summary_path, "w", encoding="utf-8") as fh:
        fh.write("Binary XGBoost fitted on training data with GridSearchCV and single-level CV\n\n")
        fh.write("Training observations used: {0}\n".format(train_model_df.shape[0]))
        fh.write("CV folds: {0}\n".format(CV_FOLDS))
        fh.write("GridSearchCV over n_estimators, max_depth, learning_rate, reg_lambda, colsample_bytree (single-level, not nested)\n")
        n_combinations = len(gs.cv_results_["params"])
        fh.write("Grid search combinations: {0}\n".format(n_combinations))
        fh.write("Best CV weighted log loss (GridSearchCV): {0:.6f}\n".format(float(-gs.best_score_)))
        fh.write("Best parameters: {0}\n\n".format(gs.best_params_))
        fh.write("Selected XGBoost hyperparameters\n")
        fh.write("n_estimators: {0}\n".format(fitted_xgb.n_estimators))
        fh.write("min_child_weight: {0}\n".format(fitted_xgb.min_child_weight))
        fh.write("max_depth: {0}\n".format(fitted_xgb.max_depth))
        fh.write("learning_rate: {0}\n".format(fitted_xgb.learning_rate))
        fh.write("gamma: {0}\n".format(fitted_xgb.gamma))
        fh.write("reg_alpha: {0}\n".format(fitted_xgb.reg_alpha))
        fh.write("reg_lambda: {0}\n".format(fitted_xgb.reg_lambda))
        fh.write("subsample: {0}\n".format(fitted_xgb.subsample))
        fh.write("colsample_bytree: {0}\n\n".format(fitted_xgb.colsample_bytree))
        fh.write("Train metrics\n")
        fh.write("Accuracy: {0:.6f}\n".format(train_metrics["accuracy"]))
        fh.write("Precision: {0:.6f}\n".format(train_metrics["precision"]))
        fh.write("Recall: {0:.6f}\n".format(train_metrics["recall"]))
        fh.write("F1: {0:.6f}\n".format(train_metrics["f1"]))
        fh.write("ROC AUC: {0:.6f}\n".format(train_metrics["roc_auc"]))
        fh.write("Log loss: {0:.6f}\n".format(train_metrics["log_loss"]))
        fh.write("Weighted log loss: {0:.6f}\n\n".format(train_metrics["weighted_log_loss"]))
        fh.write("Cross-validation metrics on training data\n")
        fh.write("Mean CV log loss: {0:.6f}\n\n".format(float(cv_results["log_loss"].mean())))
        fh.write("Validation metrics from out-of-fold predictions\n")
        fh.write("Accuracy: {0:.6f}\n".format(validation_metrics["accuracy"]))
        fh.write("Precision: {0:.6f}\n".format(validation_metrics["precision"]))
        fh.write("Recall: {0:.6f}\n".format(validation_metrics["recall"]))
        fh.write("F1: {0:.6f}\n".format(validation_metrics["f1"]))
        fh.write("ROC AUC: {0:.6f}\n".format(validation_metrics["roc_auc"]))
        fh.write("Log loss: {0:.6f}\n".format(validation_metrics["log_loss"]))
        fh.write("Weighted log loss: {0:.6f}\n\n".format(validation_metrics["weighted_log_loss"]))
        fh.write("Validation confusion matrix at threshold 0.5\n")
        fh.write("TN: {0}\n".format(validation_confusion["tn"]))
        fh.write("FP: {0}\n".format(validation_confusion["fp"]))
        fh.write("FN: {0}\n".format(validation_confusion["fn"]))
        fh.write("TP: {0}\n".format(validation_confusion["tp"]))
        fh.write("\nNote: Holdout test evaluation is reserved for 30_test_validation.py.\n")

    importance_table.to_csv(importance_path, index=False)
    pd.DataFrame([{"sample": "validation_oof", **validation_confusion}]).to_csv(confusion_path, index=False)

    pd.DataFrame(
        [
            {
                "sample": "train",
                "n": train_model_df.shape[0],
                "accuracy": train_metrics["accuracy"],
                "precision": train_metrics["precision"],
                "recall": train_metrics["recall"],
                "f1": train_metrics["f1"],
                "roc_auc": train_metrics["roc_auc"],
                "log_loss": train_metrics["log_loss"],
                "weighted_log_loss": train_metrics["weighted_log_loss"],
            },
            {
                "sample": "validation_oof",
                "n": train_model_df.shape[0],
                "accuracy": validation_metrics["accuracy"],
                "precision": validation_metrics["precision"],
                "recall": validation_metrics["recall"],
                "f1": validation_metrics["f1"],
                "roc_auc": validation_metrics["roc_auc"],
                "log_loss": validation_metrics["log_loss"],
                "weighted_log_loss": validation_metrics["weighted_log_loss"],
            },
            {
                "sample": "cv_mean",
                "n": train_model_df.shape[0] / CV_FOLDS,
                "accuracy": np.nan,
                "precision": np.nan,
                "recall": np.nan,
                "f1": np.nan,
                "roc_auc": np.nan,
                "log_loss": float(cv_results["log_loss"].mean()),
                "weighted_log_loss": np.nan,
            },
        ]
    ).to_csv(metrics_path, index=False)

    pred_table = pd.DataFrame(
        {
            "actual_binary": y_train.values,
            "predicted_probability_validation": validation_pred_prob,
            "predicted_binary_default_threshold_validation": validation_pred_class,
        }
    )
    if SOURCE_TARGET_COL in train_model_df.columns:
        pred_table["actual_net_irr_pct"] = train_model_df[SOURCE_TARGET_COL].values
    pred_table.to_csv(predictions_path, index=False)

    cv_results.to_csv(cv_path, index=False)

    _plot_validation_roc(y_train, validation_pred_prob, roc_plot_path, "XGBoost")
    _plot_validation_calibration(y_train, validation_pred_prob, calibration_plot_path)
    _plot_confusion_matrix_heatmap(validation_confusion, confusion_plot_path, "OOF Validation Confusion Matrix")
    _plot_decision_tree(model, tree_plot_path, num_trees=0)

    joblib.dump(model, model_path)

    print("Binary XGBoost estimated on training data.")
    print("Training observations used: {0}".format(train_model_df.shape[0]))
    print("Grid search combinations: {0}".format(len(gs.cv_results_["params"])))
    print("Best CV weighted log loss (GridSearchCV): {0:.4f}".format(float(-gs.best_score_)))
    print("Best parameters: {0}".format(gs.best_params_))
    print("Train accuracy: {0:.4f}".format(train_metrics["accuracy"]))
    print("Train precision: {0:.4f}".format(train_metrics["precision"]))
    print("Train recall: {0:.4f}".format(train_metrics["recall"]))
    print("Train F1: {0:.4f}".format(train_metrics["f1"]))
    print("Train ROC AUC: {0:.4f}".format(train_metrics["roc_auc"]))
    print("CV mean log loss: {0:.4f}".format(float(cv_results["log_loss"].mean())))
    print("Validation accuracy (OOF): {0:.4f}".format(validation_metrics["accuracy"]))
    print("Validation precision (OOF): {0:.4f}".format(validation_metrics["precision"]))
    print("Validation recall (OOF): {0:.4f}".format(validation_metrics["recall"]))
    print("Validation F1 (OOF): {0:.4f}".format(validation_metrics["f1"]))
    print("Validation ROC AUC (OOF): {0:.4f}".format(validation_metrics["roc_auc"]))
    print("Validation log loss (OOF): {0:.4f}".format(validation_metrics["log_loss"]))
    print("Validation weighted log loss (OOF): {0:.4f}".format(validation_metrics["weighted_log_loss"]))
    print("Saved summary to: {0}".format(summary_path))
    print("Saved feature importance to: {0}".format(importance_path))
    print("Saved performance metrics to: {0}".format(metrics_path))
    print("Saved cross-validation metrics to: {0}".format(cv_path))
    print("Saved validation predictions to: {0}".format(predictions_path))
    print("Saved confusion matrix to: {0}".format(confusion_path))
    print("Saved ROC plot to: {0}".format(roc_plot_path))
    print("Saved calibration plot to: {0}".format(calibration_plot_path))
    print("Saved confusion matrix plot to: {0}".format(confusion_plot_path))
    print("Saved decision tree plot to: {0}".format(tree_plot_path))
    print("Saved model to: {0}".format(model_path))


if __name__ == "__main__":
    main()
