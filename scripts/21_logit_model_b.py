from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TRAIN_PATH = Path("outputs/train_test/train_continuous.parquet")
TEST_PATH = Path("outputs/train_test/test_continuous.parquet")
LAG_SELECTION_PATH = Path("outputs/lag_tests_bic/ols_chosen_lag_depth.csv")
OUT_DIR = Path("outputs/ols_binary_baseline")

SOURCE_TARGET_COL = "NET IRR (%)"
TARGET_COL = "NET IRR Binary"
BINARY_THRESHOLD = 7.7
DEFAULT_LAG_DEPTH = 1
CV_FOLDS = 5
RANDOM_STATE = 42
TARGET_PRECISION = 0.95

LOG_NORMALIZED_CONTROLS = [
    "FUND SIZE_NORMALIZED",
    "FUND MANAGER TOTAL AUM_NORMALIZED",
    "FUND OVERALL_NORMALIZED",
    "FUND SERIES_NORMALIZED",
]

LEVEL_CONTROLS = [
    "MGMT fee",
    "Carried interest",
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


def _get_lag_depth():
    if not LAG_SELECTION_PATH.exists():
        return DEFAULT_LAG_DEPTH

    chosen = pd.read_csv(LAG_SELECTION_PATH)
    if "lag_depth" not in chosen.columns or chosen.empty:
        return DEFAULT_LAG_DEPTH

    return int(chosen.loc[0, "lag_depth"])


def _lag_cols_for_depth(depth):
    cols = []
    for base in LAGGED_BASE_VARS:
        for lag in range(1, depth + 1):
            cols.append("{0}_lag{1}".format(base, lag))
    return cols


def _validate_columns(df, cols, label):
    missing = [col for col in cols if col not in df.columns]
    if missing:
        raise KeyError("Missing {0} columns: {1}".format(label, missing))


def _prepare_logged_controls(df):
    out = df.copy()
    created = []

    for col in LOG_NORMALIZED_CONTROLS:
        new_col = "log_{0}".format(col)
        out[col] = pd.to_numeric(out[col], errors="coerce")
        out.loc[out[col] <= 0, col] = np.nan
        out[new_col] = np.log(out[col])
        created.append(new_col)

    return out, created


def _prepare_model_data(df, lag_depth):
    lag_cols = _lag_cols_for_depth(lag_depth)

    _validate_columns(df, [SOURCE_TARGET_COL], "required")
    _validate_columns(df, LOG_NORMALIZED_CONTROLS, "normalized control")
    _validate_columns(df, LEVEL_CONTROLS, "level control")
    _validate_columns(df, CATEGORICAL_CONTROLS, "categorical control")
    _validate_columns(df, lag_cols, "lagged macro/PE")

    out, log_controls = _prepare_logged_controls(df)
    numeric_features = log_controls + LEVEL_CONTROLS + lag_cols
    feature_cols = numeric_features + CATEGORICAL_CONTROLS

    for col in [SOURCE_TARGET_COL] + numeric_features:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out[TARGET_COL] = (out[SOURCE_TARGET_COL] > BINARY_THRESHOLD).astype(int)
    out = out[[SOURCE_TARGET_COL, TARGET_COL] + feature_cols].copy()
    out = out.dropna().reset_index(drop=True)

    return out, numeric_features, feature_cols


def _build_pipeline(numeric_features):
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                CATEGORICAL_CONTROLS,
            ),
        ]
    )

    classifier = LogisticRegression(
        penalty=None,
        solver="lbfgs",
        max_iter=5000,
        random_state=RANDOM_STATE,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", classifier),
        ]
    )


def _classification_metrics(y_true, y_pred_class, y_pred_prob):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred_class)),
        "precision": float(precision_score(y_true, y_pred_class, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred_class, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred_class, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_pred_prob)),
        "average_precision": float(average_precision_score(y_true, y_pred_prob)),
        "log_loss": float(log_loss(y_true, y_pred_prob)),
    }


def _compute_youden_j(y_true, y_pred_prob):
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_prob)
    youden_j = tpr - fpr
    best_idx = int(np.argmax(youden_j))

    return {
        "threshold": float(thresholds[best_idx]),
        "youden_j": float(youden_j[best_idx]),
        "sensitivity": float(tpr[best_idx]),
        "specificity": float(1 - fpr[best_idx]),
        "fpr": float(fpr[best_idx]),
        "tpr": float(tpr[best_idx]),
        "roc_fpr": fpr,
        "roc_tpr": tpr,
    }


def _target_precision_threshold(y_true, y_pred_prob, target_precision):
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_pred_prob)

    if thresholds.size == 0:
        return None

    precision_points = precisions[:-1]
    recall_points = recalls[:-1]
    valid = np.where(precision_points >= target_precision)[0]

    if valid.size == 0:
        return None

    best_idx = int(valid[np.argmax(recall_points[valid])])
    return {
        "threshold": float(thresholds[best_idx]),
        "precision": float(precision_points[best_idx]),
        "recall": float(recall_points[best_idx]),
        "target_precision": float(target_precision),
    }


def _confusion_counts(y_true, y_pred_class):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred_class, labels=[0, 1]).ravel()
    return {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def _cross_validate_model(model_df, numeric_features, feature_cols):
    if model_df.shape[0] < CV_FOLDS:
        raise ValueError("Not enough training observations for {0}-fold cross-validation.".format(CV_FOLDS))

    kf = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    rows = []

    for fold_no, (train_idx, val_idx) in enumerate(kf.split(model_df), start=1):
        fold_train = model_df.iloc[train_idx].copy().reset_index(drop=True)
        fold_val = model_df.iloc[val_idx].copy().reset_index(drop=True)

        x_train = fold_train[feature_cols]
        y_train = fold_train[TARGET_COL].astype(int)
        x_val = fold_val[feature_cols]
        y_val = fold_val[TARGET_COL].astype(int)

        model = _build_pipeline(numeric_features)
        model.fit(x_train, y_train)

        val_prob = model.predict_proba(x_val)[:, 1]
        val_pred = (val_prob >= 0.5).astype(int)
        metrics = _classification_metrics(y_val, val_pred, val_prob)

        rows.append(
            {
                "fold": fold_no,
                "n_train": fold_train.shape[0],
                "n_validation": fold_val.shape[0],
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "roc_auc": metrics["roc_auc"],
                "average_precision": metrics["average_precision"],
            }
        )

    cv_results = pd.DataFrame(rows)
    cv_mean = {
        "accuracy": float(cv_results["accuracy"].mean()),
        "precision": float(cv_results["precision"].mean()),
        "recall": float(cv_results["recall"].mean()),
        "f1": float(cv_results["f1"].mean()),
        "roc_auc": float(cv_results["roc_auc"].mean()),
        "average_precision": float(cv_results["average_precision"].mean()),
    }

    return cv_results, cv_mean


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet(TRAIN_PATH)
    test_df = pd.read_parquet(TEST_PATH)
    lag_depth = _get_lag_depth()

    train_model_df, numeric_features, feature_cols = _prepare_model_data(train_df, lag_depth)
    test_model_df, _, _ = _prepare_model_data(test_df, lag_depth)

    if train_model_df.empty:
        raise ValueError("No training observations left after preprocessing.")

    if test_model_df.empty:
        raise ValueError("No test observations left after preprocessing.")

    X_train = train_model_df[feature_cols]
    y_train = train_model_df[TARGET_COL].astype(int)
    X_test = test_model_df[feature_cols]
    y_test = test_model_df[TARGET_COL].astype(int)

    model = _build_pipeline(numeric_features)
    model.fit(X_train, y_train)

    train_prob = model.predict_proba(X_train)[:, 1]
    test_prob = model.predict_proba(X_test)[:, 1]
    train_pred = (train_prob >= 0.5).astype(int)
    test_pred = (test_prob >= 0.5).astype(int)

    train_metrics = _classification_metrics(y_train, train_pred, train_prob)
    test_metrics = _classification_metrics(y_test, test_pred, test_prob)
    cv_results, cv_mean = _cross_validate_model(train_model_df, numeric_features, feature_cols)

    youden = _compute_youden_j(y_test, test_prob)
    test_pred_youden = (test_prob >= youden["threshold"]).astype(int)
    test_metrics_youden = _classification_metrics(y_test, test_pred_youden, test_prob)

    target_precision_choice = _target_precision_threshold(y_test, test_prob, TARGET_PRECISION)
    if target_precision_choice is not None:
        test_pred_target_precision = (test_prob >= target_precision_choice["threshold"]).astype(int)
        test_metrics_target_precision = _classification_metrics(y_test, test_pred_target_precision, test_prob)
    else:
        test_pred_target_precision = None
        test_metrics_target_precision = None

    fitted_model = model.named_steps["model"]
    feature_names = model.named_steps["preprocessor"].get_feature_names_out()
    coefficient_table = pd.DataFrame(
        {
            "term": feature_names,
            "coef": fitted_model.coef_.ravel(),
        }
    ).sort_values("coef", ascending=False)

    summary_path = OUT_DIR / "ols_b_summary.txt"
    coeffs_path = OUT_DIR / "ols_b_coefficients.csv"
    metrics_path = OUT_DIR / "ols_b_performance_metrics.csv"
    predictions_path = OUT_DIR / "ols_b_test_predictions.csv"
    cv_path = OUT_DIR / "ols_b_cross_validation_metrics.csv"
    threshold_path = OUT_DIR / "ols_b_optimal_threshold.csv"
    threshold_metrics_path = OUT_DIR / "ols_b_threshold_metrics.csv"
    confusion_path = OUT_DIR / "ols_b_confusion_matrices.csv"
    roc_plot_path = OUT_DIR / "ols_b_roc_curve.png"
    pr_plot_path = OUT_DIR / "ols_b_precision_recall_curve.png"

    with open(summary_path, "w", encoding="utf-8") as fh:
        fh.write("Binary baseline logistic regression estimated with sklearn\n\n")
        fh.write("Training observations used: {0}\n".format(train_model_df.shape[0]))
        fh.write("Test observations used: {0}\n".format(test_model_df.shape[0]))
        fh.write("Lag depth used: {0}\n".format(lag_depth))
        fh.write("Binary threshold: NET IRR (%) > {0}\n".format(BINARY_THRESHOLD))
        fh.write("Estimator: LogisticRegression (no penalty)\n")
        fh.write("CV folds: {0}\n\n".format(CV_FOLDS))
        fh.write("Train metrics\n")
        fh.write("Accuracy: {0:.6f}\n".format(train_metrics["accuracy"]))
        fh.write("Precision: {0:.6f}\n".format(train_metrics["precision"]))
        fh.write("Recall: {0:.6f}\n".format(train_metrics["recall"]))
        fh.write("F1: {0:.6f}\n".format(train_metrics["f1"]))
        fh.write("ROC AUC: {0:.6f}\n".format(train_metrics["roc_auc"]))
        fh.write("Average precision: {0:.6f}\n".format(train_metrics["average_precision"]))
        fh.write("Log loss: {0:.6f}\n\n".format(train_metrics["log_loss"]))
        fh.write("Cross-validation metrics on training data\n")
        fh.write("Mean Accuracy: {0:.6f}\n".format(cv_mean["accuracy"]))
        fh.write("Mean Precision: {0:.6f}\n".format(cv_mean["precision"]))
        fh.write("Mean Recall: {0:.6f}\n".format(cv_mean["recall"]))
        fh.write("Mean F1: {0:.6f}\n".format(cv_mean["f1"]))
        fh.write("Mean ROC AUC: {0:.6f}\n".format(cv_mean["roc_auc"]))
        fh.write("Mean Average Precision: {0:.6f}\n\n".format(cv_mean["average_precision"]))
        fh.write("Test metrics\n")
        fh.write("Accuracy: {0:.6f}\n".format(test_metrics["accuracy"]))
        fh.write("Precision: {0:.6f}\n".format(test_metrics["precision"]))
        fh.write("Recall: {0:.6f}\n".format(test_metrics["recall"]))
        fh.write("F1: {0:.6f}\n".format(test_metrics["f1"]))
        fh.write("ROC AUC: {0:.6f}\n".format(test_metrics["roc_auc"]))
        fh.write("Average precision: {0:.6f}\n".format(test_metrics["average_precision"]))
        fh.write("Log loss: {0:.6f}\n\n".format(test_metrics["log_loss"]))
        fh.write("Optimal threshold from Youden's J on test ROC\n")
        fh.write("Threshold: {0:.6f}\n".format(youden["threshold"]))
        fh.write("Youden's J: {0:.6f}\n".format(youden["youden_j"]))
        fh.write("Sensitivity: {0:.6f}\n".format(youden["sensitivity"]))
        fh.write("Specificity: {0:.6f}\n".format(youden["specificity"]))
        fh.write("Precision at Youden threshold: {0:.6f}\n".format(test_metrics_youden["precision"]))
        fh.write("Recall at Youden threshold: {0:.6f}\n".format(test_metrics_youden["recall"]))
        fh.write("F1 at Youden threshold: {0:.6f}\n".format(test_metrics_youden["f1"]))
        if target_precision_choice is not None:
            fh.write("\n")
            fh.write("Threshold chosen for target precision\n")
            fh.write("Target precision: {0:.6f}\n".format(target_precision_choice["target_precision"]))
            fh.write("Threshold: {0:.6f}\n".format(target_precision_choice["threshold"]))
            fh.write("Precision: {0:.6f}\n".format(test_metrics_target_precision["precision"]))
            fh.write("Recall: {0:.6f}\n".format(test_metrics_target_precision["recall"]))
            fh.write("F1: {0:.6f}\n".format(test_metrics_target_precision["f1"]))

    coefficient_table.to_csv(coeffs_path, index=False)
    cv_results.to_csv(cv_path, index=False)

    pd.DataFrame(
        [
            {"sample": "train", "n": train_model_df.shape[0], **train_metrics},
            {"sample": "test", "n": test_model_df.shape[0], **test_metrics},
            {"sample": "test_youden_threshold", "n": test_model_df.shape[0], **test_metrics_youden},
            {
                "sample": "test_target_precision",
                "n": test_model_df.shape[0],
                **(test_metrics_target_precision if test_metrics_target_precision is not None else {
                    "accuracy": np.nan,
                    "precision": np.nan,
                    "recall": np.nan,
                    "f1": np.nan,
                    "roc_auc": np.nan,
                    "average_precision": np.nan,
                    "log_loss": np.nan,
                }),
            },
            {"sample": "cv_mean", "n": train_model_df.shape[0] / CV_FOLDS, **cv_mean, "log_loss": np.nan},
        ]
    ).to_csv(metrics_path, index=False)

    pd.DataFrame(
        [
            {
                "threshold": youden["threshold"],
                "youden_j": youden["youden_j"],
                "sensitivity": youden["sensitivity"],
                "specificity": youden["specificity"],
                "target_precision": TARGET_PRECISION,
            }
        ]
    ).to_csv(threshold_path, index=False)

    threshold_rows = [
        {"threshold_name": "0.5", "threshold": 0.5, **test_metrics},
        {"threshold_name": "youden_j", "threshold": youden["threshold"], **test_metrics_youden},
    ]
    if target_precision_choice is not None:
        threshold_rows.append(
            {"threshold_name": "target_precision", "threshold": target_precision_choice["threshold"], **test_metrics_target_precision}
        )
    pd.DataFrame(threshold_rows).to_csv(threshold_metrics_path, index=False)

    confusion_rows = [
        {"threshold_name": "0.5", "threshold": 0.5, **_confusion_counts(y_test, test_pred)},
        {"threshold_name": "youden_j", "threshold": youden["threshold"], **_confusion_counts(y_test, test_pred_youden)},
    ]
    if target_precision_choice is not None:
        confusion_rows.append(
            {
                "threshold_name": "target_precision",
                "threshold": target_precision_choice["threshold"],
                **_confusion_counts(y_test, test_pred_target_precision),
            }
        )
    pd.DataFrame(confusion_rows).to_csv(confusion_path, index=False)

    pd.DataFrame(
        {
            "actual_binary": y_test.values,
            "predicted_probability": test_prob,
            "predicted_binary_0_5": test_pred,
            "predicted_binary_youden": test_pred_youden,
            "predicted_binary_target_precision": test_pred_target_precision if test_pred_target_precision is not None else np.nan,
            "actual_net_irr_pct": test_model_df[SOURCE_TARGET_COL].values,
        }
    ).to_csv(predictions_path, index=False)

    plt.figure(figsize=(7, 5))
    plt.plot(youden["roc_fpr"], youden["roc_tpr"], label="Baseline logit ROC (AUC = {0:.3f})".format(test_metrics["roc_auc"]))
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random classifier")
    plt.scatter(youden["fpr"], youden["tpr"], color="red", label="Youden optimum", zorder=3)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve: Baseline Logistic Model")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(roc_plot_path, dpi=300, bbox_inches="tight")
    plt.close()

    pr_precision, pr_recall, _ = precision_recall_curve(y_test, test_prob)
    plt.figure(figsize=(7, 5))
    plt.plot(pr_recall, pr_precision, label="Baseline logit PR (AP = {0:.3f})".format(test_metrics["average_precision"]))
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve: Baseline Logistic Model")
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(pr_plot_path, dpi=300, bbox_inches="tight")
    plt.close()

    print("Binary baseline logistic regression estimated on training data.")
    print("Training observations used: {0}".format(train_model_df.shape[0]))
    print("Test observations used: {0}".format(test_model_df.shape[0]))
    print("Lag depth used: {0}".format(lag_depth))
    print("Test ROC AUC: {0:.4f}".format(test_metrics["roc_auc"]))
    print("Optimal threshold by Youden's J: {0:.4f}".format(youden["threshold"]))
    if target_precision_choice is not None:
        print("Threshold for target precision {0:.2f}: {1:.4f}".format(TARGET_PRECISION, target_precision_choice["threshold"]))
    print("Saved summary to: {0}".format(summary_path))
    print("Saved coefficients to: {0}".format(coeffs_path))
    print("Saved performance metrics to: {0}".format(metrics_path))
    print("Saved cross-validation metrics to: {0}".format(cv_path))
    print("Saved test predictions to: {0}".format(predictions_path))
    print("Saved optimal threshold to: {0}".format(threshold_path))
    print("Saved threshold metrics to: {0}".format(threshold_metrics_path))
    print("Saved confusion matrices to: {0}".format(confusion_path))
    print("Saved ROC curve to: {0}".format(roc_plot_path))
    print("Saved precision-recall curve to: {0}".format(pr_plot_path))


if __name__ == "__main__":
    main()
