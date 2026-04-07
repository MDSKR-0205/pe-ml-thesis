from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import calibration_curve
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss, precision_score, recall_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TRAIN_PATH = Path("outputs/train_test/train_continuous.parquet")
TEST_PATH = Path("outputs/train_test/test_continuous.parquet")
OUT_DIR = Path("outputs/ols_binary_baseline")

SOURCE_TARGET_COL = "NET IRR (%)"
TARGET_COL = "NET IRR Binary"
# Threshold reflects the S&P 500 public-market-equivalent return over the investment period.
BINARY_THRESHOLD = 7.7
CLASSIFICATION_THRESHOLD = 0.5
# Fixed at 5 to match the LASSO specification, with L1 regularization handling variable selection there.
LAG_DEPTH = 5
CV_FOLDS = 5
RANDOM_STATE = 42

NORMALIZED_CONTROLS = [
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


def _prepare_model_data(df, lag_depth):
    lag_cols = _lag_cols_for_depth(lag_depth)

    _validate_columns(df, [SOURCE_TARGET_COL], "required")
    _validate_columns(df, NORMALIZED_CONTROLS, "normalized control")
    _validate_columns(df, LEVEL_CONTROLS, "level control")
    _validate_columns(df, CATEGORICAL_CONTROLS, "categorical control")
    _validate_columns(df, lag_cols, "lagged macro/PE")

    out = df.copy()
    numeric_features = NORMALIZED_CONTROLS + LEVEL_CONTROLS + lag_cols
    feature_cols = numeric_features + CATEGORICAL_CONTROLS

    for col in [SOURCE_TARGET_COL] + numeric_features:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out[TARGET_COL] = (out[SOURCE_TARGET_COL] > BINARY_THRESHOLD).astype(int)
    out = out[[SOURCE_TARGET_COL, TARGET_COL] + feature_cols].copy()
    rows_before_dropna = out.shape[0]
    out = out.dropna().reset_index(drop=True)
    rows_after_dropna = out.shape[0]

    prep_info = {
        "rows_before_dropna": int(rows_before_dropna),
        "rows_after_dropna": int(rows_after_dropna),
        "rows_dropped_dropna": int(rows_before_dropna - rows_after_dropna),
    }

    return out, numeric_features, feature_cols, prep_info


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

    # Unregularized by design to serve as the overfit-prone baseline against which the L1 model is compared.
    model = LogisticRegression(
        penalty=None,
        solver="lbfgs",
        max_iter=5000,
        random_state=RANDOM_STATE,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )


def _compute_metrics(y_true, y_pred_class, y_pred_prob):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred_class)),
        "precision": float(precision_score(y_true, y_pred_class, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred_class, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred_class, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_pred_prob)),
        "log_loss": float(log_loss(y_true, y_pred_prob)),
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

    kf = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    oof_prob = np.zeros(model_df.shape[0], dtype=float)
    oof_pred = np.zeros(model_df.shape[0], dtype=int)

    y_all = model_df[TARGET_COL].astype(int).values

    for fold_no, (train_idx, val_idx) in enumerate(kf.split(model_df, y_all), start=1):
        fold_train = model_df.iloc[train_idx].copy().reset_index(drop=True)
        fold_val = model_df.iloc[val_idx].copy().reset_index(drop=True)

        X_train = fold_train[feature_cols]
        y_train = fold_train[TARGET_COL].astype(int)
        X_val = fold_val[feature_cols]
        y_val = fold_val[TARGET_COL].astype(int)

        model = _build_pipeline(numeric_features)
        model.fit(X_train, y_train)

        val_prob = model.predict_proba(X_val)[:, 1]
        val_pred = (val_prob >= CLASSIFICATION_THRESHOLD).astype(int)
        oof_prob[val_idx] = val_prob
        oof_pred[val_idx] = val_pred
        metrics = _compute_metrics(y_val, val_pred, val_prob)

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
                "log_loss": metrics["log_loss"],
            }
        )

    cv_results = pd.DataFrame(rows)
    validation_y = model_df[TARGET_COL].astype(int)
    validation_metrics = _compute_metrics(validation_y, oof_pred, oof_prob)
    validation_confusion = _confusion_counts(validation_y, oof_pred)

    oof_predictions = pd.DataFrame(
        {
            "actual_binary": validation_y.values,
            "predicted_probability_validation": oof_prob,
            "predicted_binary_default_threshold_validation": oof_pred,
            "actual_net_irr_pct": model_df[SOURCE_TARGET_COL].values,
        }
    )

    return (
        cv_results,
        validation_metrics,
        validation_confusion,
        oof_predictions,
    )


def _sample_stats(df, sample_name):
    return {
        "sample": sample_name,
        "n": df.shape[0],
        "share_positive": float(df[TARGET_COL].mean()),
        "target_min": float(df[SOURCE_TARGET_COL].min()),
        "target_p25": float(df[SOURCE_TARGET_COL].quantile(0.25)),
        "target_median": float(df[SOURCE_TARGET_COL].median()),
        "target_mean": float(df[SOURCE_TARGET_COL].mean()),
        "target_p75": float(df[SOURCE_TARGET_COL].quantile(0.75)),
        "target_max": float(df[SOURCE_TARGET_COL].max()),
    }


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


def main(evaluate_test=False):
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet(TRAIN_PATH)
    lag_depth = LAG_DEPTH

    train_model_df, numeric_features, feature_cols, train_prep_info = _prepare_model_data(train_df, lag_depth)

    if train_model_df.empty:
        raise ValueError("No training observations left after preprocessing.")

    X_train = train_model_df[feature_cols]
    y_train = train_model_df[TARGET_COL].astype(int)

    model = _build_pipeline(numeric_features)
    model.fit(X_train, y_train)

    train_prob = model.predict_proba(X_train)[:, 1]
    train_pred = (train_prob >= CLASSIFICATION_THRESHOLD).astype(int)

    train_metrics = _compute_metrics(y_train, train_pred, train_prob)
    (
        cv_results,
        validation_metrics,
        validation_confusion,
        validation_predictions,
    ) = _cross_validate_model(train_model_df, numeric_features, feature_cols)

    fitted_model = model.named_steps["model"]
    feature_names = model.named_steps["preprocessor"].get_feature_names_out()
    coefficient_table = pd.DataFrame(
        {
            "term": feature_names,
            "coef": fitted_model.coef_.ravel(),
        }
    ).sort_values("coef", ascending=False)

    desc_rows = [_sample_stats(train_model_df, "train")]
    test_metrics = None
    test_confusion = None
    test_model_df = None
    test_prep_info = None
    test_prob = None
    test_pred = None

    if evaluate_test:
        test_df = pd.read_parquet(TEST_PATH)
        test_model_df, _, _, test_prep_info = _prepare_model_data(test_df, lag_depth)

        if test_model_df.empty:
            raise ValueError("No test observations left after preprocessing.")

        X_test = test_model_df[feature_cols]
        y_test = test_model_df[TARGET_COL].astype(int)
        test_prob = model.predict_proba(X_test)[:, 1]
        test_pred = (test_prob >= CLASSIFICATION_THRESHOLD).astype(int)
        test_metrics = _compute_metrics(y_test, test_pred, test_prob)
        test_confusion = _confusion_counts(y_test, test_pred)
        desc_rows.append(_sample_stats(test_model_df, "test"))

    desc_stats = pd.DataFrame(desc_rows)

    summary_path = OUT_DIR / "ols_b_summary.txt"
    coeffs_path = OUT_DIR / "ols_b_coefficients.csv"
    desc_path = OUT_DIR / "ols_b_descriptive_statistics.csv"
    metrics_path = OUT_DIR / "ols_b_performance_metrics.csv"
    confusion_path = OUT_DIR / "ols_b_confusion_matrix.csv"
    predictions_path = OUT_DIR / "ols_b_test_predictions.csv"
    cv_path = OUT_DIR / "ols_b_cross_validation_metrics.csv"
    validation_predictions_path = OUT_DIR / "ols_b_validation_predictions.csv"
    validation_roc_plot_path = OUT_DIR / "ols_b_validation_roc_curve.png"
    validation_calibration_plot_path = OUT_DIR / "ols_b_validation_calibration_plot.png"
    validation_confusion_plot_path = OUT_DIR / "ols_b_validation_confusion_matrix.png"

    with open(summary_path, "w", encoding="utf-8") as fh:
        fh.write("Binary baseline logistic regression estimated with sklearn\n\n")
        fh.write("Training observations used: {0}\n".format(train_model_df.shape[0]))
        fh.write("Lag depth used: {0}\n".format(lag_depth))
        fh.write("Binary threshold: NET IRR (%) > {0}\n".format(BINARY_THRESHOLD))
        fh.write("Estimator: LogisticRegression\n")
        fh.write("CV folds: {0}\n".format(CV_FOLDS))
        fh.write("Model tuning: none\n")
        fh.write("Diversification variables excluded: Geographic diversification, Industry diversification\n\n")
        fh.write("Data retained after preprocessing\n")
        fh.write(
            "Training rows before/after dropna: {0}/{1} (dropped: {2})\n".format(
                train_prep_info["rows_before_dropna"],
                train_prep_info["rows_after_dropna"],
                train_prep_info["rows_dropped_dropna"],
            )
        )
        fh.write(
            "\n"
        )
        fh.write("Training-fit metrics\n")
        fh.write("Accuracy: {0:.6f}\n".format(train_metrics["accuracy"]))
        fh.write("ROC AUC: {0:.6f}\n".format(train_metrics["roc_auc"]))
        fh.write("Log loss: {0:.6f}\n\n".format(train_metrics["log_loss"]))
        fh.write("Validation metrics from 5-fold out-of-fold predictions on training data\n")
        fh.write("Accuracy: {0:.6f}\n".format(validation_metrics["accuracy"]))
        fh.write("ROC AUC: {0:.6f}\n".format(validation_metrics["roc_auc"]))
        fh.write("Log loss: {0:.6f}\n".format(validation_metrics["log_loss"]))
        fh.write("Mean CV accuracy: {0:.6f}\n".format(float(cv_results["accuracy"].mean())))
        fh.write("Mean CV ROC AUC: {0:.6f}\n".format(float(cv_results["roc_auc"].mean())))
        fh.write("Mean CV log loss: {0:.6f}\n\n".format(float(cv_results["log_loss"].mean())))
        fh.write("Classification threshold used: {0:.1f} (fixed threshold)\n\n".format(CLASSIFICATION_THRESHOLD))
        fh.write("Validation confusion matrix at threshold {0:.1f}\n".format(CLASSIFICATION_THRESHOLD))
        fh.write("TN: {0}\n".format(validation_confusion["tn"]))
        fh.write("FP: {0}\n".format(validation_confusion["fp"]))
        fh.write("FN: {0}\n".format(validation_confusion["fn"]))
        fh.write("TP: {0}\n".format(validation_confusion["tp"]))

        if evaluate_test:
            fh.write("\n")
            fh.write(
                "Test rows before/after dropna: {0}/{1} (dropped: {2})\n\n".format(
                    test_prep_info["rows_before_dropna"],
                    test_prep_info["rows_after_dropna"],
                    test_prep_info["rows_dropped_dropna"],
                )
            )
            fh.write("Test set metrics at threshold {0:.1f}\n".format(CLASSIFICATION_THRESHOLD))
            fh.write("Accuracy: {0:.6f}\n".format(test_metrics["accuracy"]))
            fh.write("Precision: {0:.6f}\n".format(test_metrics["precision"]))
            fh.write("Recall: {0:.6f}\n".format(test_metrics["recall"]))
            fh.write("F1: {0:.6f}\n".format(test_metrics["f1"]))
            fh.write("ROC AUC: {0:.6f}\n".format(test_metrics["roc_auc"]))
            fh.write("Log loss: {0:.6f}\n".format(test_metrics["log_loss"]))
            fh.write("TN: {0}\n".format(test_confusion["tn"]))
            fh.write("FP: {0}\n".format(test_confusion["fp"]))
            fh.write("FN: {0}\n".format(test_confusion["fn"]))
            fh.write("TP: {0}\n\n".format(test_confusion["tp"]))
            fh.write("Note: Holdout test set used for final unbiased evaluation.\n")
        else:
            fh.write("\n\nNote: Holdout test evaluation is intentionally excluded from this script.\n")

    coefficient_table.to_csv(coeffs_path, index=False)
    cv_results.to_csv(cv_path, index=False)
    desc_stats.to_csv(desc_path, index=False)
    validation_predictions.to_csv(validation_predictions_path, index=False)
    _plot_validation_roc(
        validation_predictions["actual_binary"].values,
        validation_predictions["predicted_probability_validation"].values,
        validation_roc_plot_path,
        "Baseline logit",
    )
    _plot_validation_calibration(
        validation_predictions["actual_binary"].values,
        validation_predictions["predicted_probability_validation"].values,
        validation_calibration_plot_path,
    )
    _plot_confusion_matrix_heatmap(
        validation_confusion,
        validation_confusion_plot_path,
        "OOF Validation Confusion Matrix",
    )

    metrics_rows = pd.DataFrame(
        [
            {"sample": "train", **train_metrics},
            {"sample": "validation_oof", **validation_metrics},
            {
                "sample": "cv_mean",
                "accuracy": float(cv_results["accuracy"].mean()),
                "precision": float(cv_results["precision"].mean()),
                "recall": float(cv_results["recall"].mean()),
                "f1": float(cv_results["f1"].mean()),
                "roc_auc": float(cv_results["roc_auc"].mean()),
                "log_loss": float(cv_results["log_loss"].mean()),
            },
        ]
    )
    if evaluate_test:
        metrics_rows = pd.concat(
            [metrics_rows, pd.DataFrame([{"sample": "test_holdout", **test_metrics}])],
            ignore_index=True,
        )
    metrics_rows.to_csv(metrics_path, index=False)

    confusion_rows = pd.DataFrame([{"sample": "validation_oof", **validation_confusion}])
    if evaluate_test:
        confusion_rows = pd.concat(
            [confusion_rows, pd.DataFrame([{"sample": "test_holdout", **test_confusion}])],
            ignore_index=True,
        )
        pd.DataFrame([test_confusion]).to_csv(OUT_DIR / "ols_b_test_confusion_matrix.csv", index=False)
        pd.DataFrame(
            {
                "actual_binary": y_test.values,
                "predicted_probability": test_prob,
                "predicted_binary_default_threshold": test_pred,
                "actual_net_irr_pct": test_model_df[SOURCE_TARGET_COL].values,
            }
        ).to_csv(predictions_path, index=False)
    confusion_rows.to_csv(confusion_path, index=False)

    print("Binary baseline logistic regression estimated on training data.")
    print("Training observations used: {0}".format(train_model_df.shape[0]))
    print("Lag depth used: {0}".format(lag_depth))
    print("Validation log loss (OOF): {0:.4f}".format(validation_metrics["log_loss"]))
    print("Validation ROC AUC (OOF): {0:.4f}".format(validation_metrics["roc_auc"]))
    print("Mean CV log loss: {0:.4f}".format(float(cv_results["log_loss"].mean())))
    if evaluate_test:
        print("Test observations used: {0}".format(test_model_df.shape[0]))
        print("Test ROC AUC (holdout): {0:.4f}".format(test_metrics["roc_auc"]))
    print("Saved summary to: {0}".format(summary_path))
    print("Saved coefficients to: {0}".format(coeffs_path))
    print("Saved descriptive statistics to: {0}".format(desc_path))
    print("Saved performance metrics to: {0}".format(metrics_path))
    print("Saved confusion matrix to: {0}".format(confusion_path))
    print("Saved cross-validation metrics to: {0}".format(cv_path))
    print("Saved validation predictions to: {0}".format(validation_predictions_path))
    print("Saved validation ROC plot to: {0}".format(validation_roc_plot_path))
    print("Saved validation calibration plot to: {0}".format(validation_calibration_plot_path))
    print("Saved validation confusion matrix plot to: {0}".format(validation_confusion_plot_path))
    if evaluate_test:
        print("Saved test predictions to: {0}".format(predictions_path))
        print("Saved test confusion matrix to: {0}".format(OUT_DIR / "ols_b_test_confusion_matrix.csv"))


if __name__ == "__main__":
    main()
