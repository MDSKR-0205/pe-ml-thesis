from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegressionCV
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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TRAIN_PATH = Path("outputs/train_test/train_continuous.parquet")
TEST_PATH = Path("outputs/train_test/test_continuous.parquet")
OUT_DIR = Path("outputs/lasso_binary")

SOURCE_TARGET_COL = "NET IRR (%)"
TARGET_COL = "NET IRR Binary"
BINARY_THRESHOLD = 7.7
LAG_DEPTH = 5
CV_FOLDS = 5
RANDOM_STATE = 42
TARGET_PRECISION = 0.95

LOG_NORMALIZED_CONTROLS = [
    "FUND SIZE_NORMALIZED",
    "FUND MANAGER TOTAL AUM_NORMALIZED",
    "FUND OVERALL_NORMALIZED",
    "FUND SERIES_NORMALIZED",
]

NUMERIC_CONTROLS = [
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


def _lag_cols(depth):
    cols = []
    for base in LAGGED_BASE_VARS:
        for lag in range(1, depth + 1):
            cols.append("{0}_lag{1}".format(base, lag))
    return cols


def _validate_columns(df, columns):
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise KeyError("Missing required columns: {0}".format(missing))


def _add_logged_controls(df):
    out = df.copy()
    log_cols = []

    for col in LOG_NORMALIZED_CONTROLS:
        log_col = "log_{0}".format(col)
        out[col] = pd.to_numeric(out[col], errors="coerce")
        out.loc[out[col] <= 0, col] = np.nan
        out[log_col] = np.log(out[col])
        log_cols.append(log_col)

    return out, log_cols


def _prepare_data(df):
    lag_cols = _lag_cols(LAG_DEPTH)
    required_cols = [SOURCE_TARGET_COL] + LOG_NORMALIZED_CONTROLS + NUMERIC_CONTROLS + CATEGORICAL_CONTROLS + lag_cols
    _validate_columns(df, required_cols)

    out, log_cols = _add_logged_controls(df)
    numeric_features = log_cols + NUMERIC_CONTROLS + lag_cols
    feature_cols = numeric_features + CATEGORICAL_CONTROLS

    for col in [SOURCE_TARGET_COL] + numeric_features:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out[TARGET_COL] = (out[SOURCE_TARGET_COL] > BINARY_THRESHOLD).astype(int)
    out = out[[SOURCE_TARGET_COL, TARGET_COL] + feature_cols].copy()
    out = out.dropna().reset_index(drop=True)

    return out, numeric_features, feature_cols


def _build_model(numeric_features):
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

    classifier = LogisticRegressionCV(
        Cs=np.logspace(-3, 3, 20),
        cv=CV_FOLDS,
        penalty="l1",
        solver="saga",
        scoring="roc_auc",
        class_weight="balanced",
        max_iter=20000,
        random_state=RANDOM_STATE,
        refit=True,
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


def _youden_threshold(y_true, y_pred_prob):
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_prob)
    j_scores = tpr - fpr
    best_idx = int(np.argmax(j_scores))

    return {
        "threshold": float(thresholds[best_idx]),
        "youden_j": float(j_scores[best_idx]),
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


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet(TRAIN_PATH)
    test_df = pd.read_parquet(TEST_PATH)

    train_model_df, numeric_features, feature_cols = _prepare_data(train_df)
    test_model_df, _, _ = _prepare_data(test_df)

    X_train = train_model_df[feature_cols]
    y_train = train_model_df[TARGET_COL].astype(int)
    X_test = test_model_df[feature_cols]
    y_test = test_model_df[TARGET_COL].astype(int)

    model = _build_model(numeric_features)
    model.fit(X_train, y_train)

    train_prob = model.predict_proba(X_train)[:, 1]
    test_prob = model.predict_proba(X_test)[:, 1]
    train_pred = (train_prob >= 0.5).astype(int)
    test_pred = (test_prob >= 0.5).astype(int)

    train_metrics = _classification_metrics(y_train, train_pred, train_prob)
    test_metrics = _classification_metrics(y_test, test_pred, test_prob)

    youden = _youden_threshold(y_test, test_prob)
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
    coefficients = pd.DataFrame(
        {
            "term": feature_names,
            "coef": fitted_model.coef_.ravel(),
        }
    )
    coefficients = coefficients[coefficients["coef"] != 0].copy()
    coefficients["abs_coef"] = coefficients["coef"].abs()
    coefficients = coefficients.sort_values("abs_coef", ascending=False).drop(columns=["abs_coef"])

    cv_scores = pd.DataFrame(
        {
            "C": fitted_model.Cs_[0],
            "mean_cv_roc_auc": fitted_model.scores_[1].mean(axis=0),
            "std_cv_roc_auc": fitted_model.scores_[1].std(axis=0),
        }
    )

    summary_path = OUT_DIR / "lasso_binary_summary.txt"
    coeffs_path = OUT_DIR / "lasso_binary_coefficients.csv"
    metrics_path = OUT_DIR / "lasso_binary_performance_metrics.csv"
    predictions_path = OUT_DIR / "lasso_binary_test_predictions.csv"
    cv_path = OUT_DIR / "lasso_binary_cross_validation_metrics.csv"
    threshold_path = OUT_DIR / "lasso_binary_optimal_threshold.csv"
    roc_plot_path = OUT_DIR / "lasso_binary_roc_curve.png"
    pr_plot_path = OUT_DIR / "lasso_binary_precision_recall_curve.png"
    threshold_metrics_path = OUT_DIR / "lasso_binary_threshold_metrics.csv"
    confusion_path = OUT_DIR / "lasso_binary_confusion_matrices.csv"

    with open(summary_path, "w", encoding="utf-8") as fh:
        fh.write("Binary L1-penalized logistic regression\n\n")
        fh.write("Training observations used: {0}\n".format(train_model_df.shape[0]))
        fh.write("Test observations used: {0}\n".format(test_model_df.shape[0]))
        fh.write("Lag depth used: {0}\n".format(LAG_DEPTH))
        fh.write("Binary threshold: NET IRR (%) > {0}\n".format(BINARY_THRESHOLD))
        fh.write("CV folds: {0}\n".format(CV_FOLDS))
        fh.write("Tuning metric: ROC AUC\n")
        fh.write("Chosen C: {0:.6f}\n".format(float(fitted_model.C_[0])))
        fh.write("Retained coefficients: {0}\n\n".format(coefficients.shape[0]))
        fh.write("Train metrics\n")
        fh.write("Accuracy: {0:.6f}\n".format(train_metrics["accuracy"]))
        fh.write("Precision: {0:.6f}\n".format(train_metrics["precision"]))
        fh.write("Recall: {0:.6f}\n".format(train_metrics["recall"]))
        fh.write("F1: {0:.6f}\n".format(train_metrics["f1"]))
        fh.write("ROC AUC: {0:.6f}\n".format(train_metrics["roc_auc"]))
        fh.write("Average precision: {0:.6f}\n".format(train_metrics["average_precision"]))
        fh.write("Log loss: {0:.6f}\n\n".format(train_metrics["log_loss"]))
        fh.write("Test metrics\n")
        fh.write("Accuracy: {0:.6f}\n".format(test_metrics["accuracy"]))
        fh.write("Precision: {0:.6f}\n".format(test_metrics["precision"]))
        fh.write("Recall: {0:.6f}\n".format(test_metrics["recall"]))
        fh.write("F1: {0:.6f}\n".format(test_metrics["f1"]))
        fh.write("ROC AUC: {0:.6f}\n".format(test_metrics["roc_auc"]))
        fh.write("Average precision: {0:.6f}\n".format(test_metrics["average_precision"]))
        fh.write("Log loss: {0:.6f}\n\n".format(test_metrics["log_loss"]))
        fh.write("Best CV ROC AUC: {0:.6f}\n\n".format(float(cv_scores["mean_cv_roc_auc"].max())))
        fh.write("Optimal threshold from Youden's J\n")
        fh.write("Threshold: {0:.6f}\n".format(youden["threshold"]))
        fh.write("Youden's J: {0:.6f}\n".format(youden["youden_j"]))
        fh.write("Sensitivity: {0:.6f}\n".format(youden["sensitivity"]))
        fh.write("Specificity: {0:.6f}\n".format(youden["specificity"]))
        fh.write("Accuracy at Youden threshold: {0:.6f}\n".format(test_metrics_youden["accuracy"]))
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
            fh.write("Accuracy: {0:.6f}\n".format(test_metrics_target_precision["accuracy"]))
            fh.write("F1: {0:.6f}\n".format(test_metrics_target_precision["f1"]))

    coefficients.to_csv(coeffs_path, index=False)
    cv_scores.to_csv(cv_path, index=False)

    pd.DataFrame(
        [
            {"sample": "train", **train_metrics},
            {"sample": "test", **test_metrics},
            {
                "sample": "test_youden_threshold",
                "accuracy": test_metrics_youden["accuracy"],
                "precision": test_metrics_youden["precision"],
                "recall": test_metrics_youden["recall"],
                "f1": test_metrics_youden["f1"],
                "roc_auc": test_metrics["roc_auc"],
                "average_precision": test_metrics["average_precision"],
                "log_loss": test_metrics["log_loss"],
            },
            {
                "sample": "test_target_precision",
                "accuracy": test_metrics_target_precision["accuracy"] if test_metrics_target_precision is not None else np.nan,
                "precision": test_metrics_target_precision["precision"] if test_metrics_target_precision is not None else np.nan,
                "recall": test_metrics_target_precision["recall"] if test_metrics_target_precision is not None else np.nan,
                "f1": test_metrics_target_precision["f1"] if test_metrics_target_precision is not None else np.nan,
                "roc_auc": test_metrics["roc_auc"],
                "average_precision": test_metrics["average_precision"],
                "log_loss": test_metrics["log_loss"],
            },
            {
                "sample": "cv_best",
                "accuracy": np.nan,
                "precision": np.nan,
                "recall": np.nan,
                "f1": np.nan,
                "roc_auc": float(cv_scores["mean_cv_roc_auc"].max()),
                "average_precision": np.nan,
                "log_loss": np.nan,
            },
        ]
    ).to_csv(metrics_path, index=False)

    pd.DataFrame(
        {
            "actual_binary": y_test.values,
            "predicted_probability": test_prob,
            "predicted_binary_0_5": test_pred,
            "predicted_binary_youden": test_pred_youden,
            "actual_net_irr_pct": test_model_df[SOURCE_TARGET_COL].values,
        }
    ).to_csv(predictions_path, index=False)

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
        {
            "threshold_name": "0.5",
            "threshold": 0.5,
            **_classification_metrics(y_test, test_pred, test_prob),
        },
        {
            "threshold_name": "youden_j",
            "threshold": youden["threshold"],
            **_classification_metrics(y_test, test_pred_youden, test_prob),
        },
    ]
    if target_precision_choice is not None:
        threshold_rows.append(
            {
                "threshold_name": "target_precision",
                "threshold": target_precision_choice["threshold"],
                **_classification_metrics(y_test, test_pred_target_precision, test_prob),
            }
        )
    pd.DataFrame(threshold_rows).to_csv(threshold_metrics_path, index=False)

    confusion_rows = [
        {"threshold_name": "0.5", "threshold": 0.5, **_confusion_counts(y_test, test_pred)},
        {
            "threshold_name": "youden_j",
            "threshold": youden["threshold"],
            **_confusion_counts(y_test, test_pred_youden),
        },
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

    plt.figure(figsize=(7, 5))
    plt.plot(
        youden["roc_fpr"],
        youden["roc_tpr"],
        label="L1-logit ROC (AUC = {0:.3f})".format(test_metrics["roc_auc"]),
    )
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random classifier")
    plt.scatter(youden["fpr"], youden["tpr"], color="red", label="Youden optimum", zorder=3)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve: Binary L1-Logit Model")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(roc_plot_path, dpi=300, bbox_inches="tight")
    plt.close()

    pr_precision, pr_recall, _ = precision_recall_curve(y_test, test_prob)
    plt.figure(figsize=(7, 5))
    plt.plot(
        pr_recall,
        pr_precision,
        label="L1-logit PR (AP = {0:.3f})".format(test_metrics["average_precision"]),
    )
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve: Binary L1-Logit Model")
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(pr_plot_path, dpi=300, bbox_inches="tight")
    plt.close()

    print("Binary L1-logistic model estimated on training data.")
    print("Training observations used: {0}".format(train_model_df.shape[0]))
    print("Test observations used: {0}".format(test_model_df.shape[0]))
    print("Chosen C: {0:.6f}".format(float(fitted_model.C_[0])))
    print("Retained coefficients: {0}".format(coefficients.shape[0]))
    print("Test ROC AUC: {0:.4f}".format(test_metrics["roc_auc"]))
    print("Test precision at 0.5 threshold: {0:.4f}".format(test_metrics["precision"]))
    print("Test recall at 0.5 threshold: {0:.4f}".format(test_metrics["recall"]))
    print("Optimal threshold by Youden's J: {0:.4f}".format(youden["threshold"]))
    if target_precision_choice is not None:
        print("Threshold for target precision {0:.2f}: {1:.4f}".format(TARGET_PRECISION, target_precision_choice["threshold"]))
    print("Saved summary to: {0}".format(summary_path))
    print("Saved coefficients to: {0}".format(coeffs_path))
    print("Saved metrics to: {0}".format(metrics_path))
    print("Saved CV metrics to: {0}".format(cv_path))
    print("Saved predictions to: {0}".format(predictions_path))
    print("Saved optimal threshold to: {0}".format(threshold_path))
    print("Saved threshold metrics to: {0}".format(threshold_metrics_path))
    print("Saved confusion matrices to: {0}".format(confusion_path))
    print("Saved ROC curve to: {0}".format(roc_plot_path))
    print("Saved precision-recall curve to: {0}".format(pr_plot_path))


if __name__ == "__main__":
    main()
