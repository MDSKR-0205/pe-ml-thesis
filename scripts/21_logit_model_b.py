from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, log_loss, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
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


def _youden_threshold(y_true, y_pred_prob):
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_prob)
    youden_j = tpr - fpr
    best_idx = int(np.argmax(youden_j))
    return float(thresholds[best_idx]), float(youden_j[best_idx])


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
        val_pred = (val_prob >= 0.5).astype(int)
        oof_prob[val_idx] = val_prob
        oof_pred[val_idx] = val_pred
        metrics = _compute_metrics(y_val, val_pred, val_prob)

        rows.append(
            {
                "fold": fold_no,
                "n_train": fold_train.shape[0],
                "n_validation": fold_val.shape[0],
                "accuracy": metrics["accuracy"],
                "roc_auc": metrics["roc_auc"],
                "log_loss": metrics["log_loss"],
            }
        )

    cv_results = pd.DataFrame(rows)
    validation_y = model_df[TARGET_COL].astype(int)
    validation_metrics = _compute_metrics(validation_y, oof_pred, oof_prob)
    threshold_0_5_confusion = _confusion_counts(validation_y, oof_pred)
    youden_threshold, youden_j = _youden_threshold(validation_y, oof_prob)
    youden_pred = (oof_prob >= youden_threshold).astype(int)
    youden_metrics = _compute_metrics(validation_y, youden_pred, oof_prob)
    youden_confusion = _confusion_counts(validation_y, youden_pred)

    oof_predictions = pd.DataFrame(
        {
            "actual_binary": validation_y.values,
            "predicted_probability_validation": oof_prob,
            "predicted_binary_0_5_validation": oof_pred,
            "predicted_binary_youden_validation": youden_pred,
            "actual_net_irr_pct": model_df[SOURCE_TARGET_COL].values,
        }
    )

    threshold_info = {
        "threshold_0_5": 0.5,
        "youden_threshold": youden_threshold,
        "youden_j": youden_j,
    }

    return (
        cv_results,
        validation_metrics,
        threshold_0_5_confusion,
        oof_predictions,
        threshold_info,
        youden_metrics,
        youden_confusion,
    )


def _descriptive_stats(df):
    return pd.DataFrame(
        [
            {
                "sample": "train",
                "n": df["train"].shape[0],
                "share_positive": float(df["train"][TARGET_COL].mean()),
                "target_min": float(df["train"][SOURCE_TARGET_COL].min()),
                "target_p25": float(df["train"][SOURCE_TARGET_COL].quantile(0.25)),
                "target_median": float(df["train"][SOURCE_TARGET_COL].median()),
                "target_mean": float(df["train"][SOURCE_TARGET_COL].mean()),
                "target_p75": float(df["train"][SOURCE_TARGET_COL].quantile(0.75)),
                "target_max": float(df["train"][SOURCE_TARGET_COL].max()),
            },
            {
                "sample": "test",
                "n": df["test"].shape[0],
                "share_positive": float(df["test"][TARGET_COL].mean()),
                "target_min": float(df["test"][SOURCE_TARGET_COL].min()),
                "target_p25": float(df["test"][SOURCE_TARGET_COL].quantile(0.25)),
                "target_median": float(df["test"][SOURCE_TARGET_COL].median()),
                "target_mean": float(df["test"][SOURCE_TARGET_COL].mean()),
                "target_p75": float(df["test"][SOURCE_TARGET_COL].quantile(0.75)),
                "target_max": float(df["test"][SOURCE_TARGET_COL].max()),
            },
        ]
    )


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet(TRAIN_PATH)
    test_df = pd.read_parquet(TEST_PATH)
    lag_depth = _get_lag_depth()

    train_model_df, numeric_features, feature_cols, train_prep_info = _prepare_model_data(train_df, lag_depth)
    test_model_df, _, _, test_prep_info = _prepare_model_data(test_df, lag_depth)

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

    train_metrics = _compute_metrics(y_train, train_pred, train_prob)
    test_metrics = _compute_metrics(y_test, test_pred, test_prob)
    (
        cv_results,
        validation_metrics,
        validation_confusion,
        validation_predictions,
        threshold_info,
        youden_metrics,
        youden_confusion,
    ) = _cross_validate_model(train_model_df, numeric_features, feature_cols)

    fitted_model = model.named_steps["model"]
    feature_names = model.named_steps["preprocessor"].get_feature_names_out()
    coefficient_table = pd.DataFrame(
        {
            "term": feature_names,
            "coef": fitted_model.coef_.ravel(),
        }
    ).sort_values("coef", ascending=False)

    desc_stats = _descriptive_stats({"train": train_model_df, "test": test_model_df})

    summary_path = OUT_DIR / "ols_b_summary.txt"
    coeffs_path = OUT_DIR / "ols_b_coefficients.csv"
    desc_path = OUT_DIR / "ols_b_descriptive_statistics.csv"
    metrics_path = OUT_DIR / "ols_b_performance_metrics.csv"
    confusion_path = OUT_DIR / "ols_b_confusion_matrix.csv"
    predictions_path = OUT_DIR / "ols_b_test_predictions.csv"
    cv_path = OUT_DIR / "ols_b_cross_validation_metrics.csv"
    validation_predictions_path = OUT_DIR / "ols_b_validation_predictions.csv"

    with open(summary_path, "w", encoding="utf-8") as fh:
        fh.write("Binary baseline logistic regression estimated with sklearn\n\n")
        fh.write("Training observations used: {0}\n".format(train_model_df.shape[0]))
        fh.write("Test observations used: {0}\n".format(test_model_df.shape[0]))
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
            "Test rows before/after dropna: {0}/{1} (dropped: {2})\n\n".format(
                test_prep_info["rows_before_dropna"],
                test_prep_info["rows_after_dropna"],
                test_prep_info["rows_dropped_dropna"],
            )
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
        fh.write("Thresholds based on validation predictions\n")
        fh.write("Default threshold: 0.500000\n")
        fh.write("Youden threshold: {0:.6f}\n".format(threshold_info["youden_threshold"]))
        fh.write("Youden J: {0:.6f}\n\n".format(threshold_info["youden_j"]))
        fh.write("Validation confusion matrix at threshold 0.5\n")
        fh.write("TN: {0}\n".format(validation_confusion["tn"]))
        fh.write("FP: {0}\n".format(validation_confusion["fp"]))
        fh.write("FN: {0}\n".format(validation_confusion["fn"]))
        fh.write("TP: {0}\n".format(validation_confusion["tp"]))
        fh.write("\nValidation metrics at Youden threshold\n")
        fh.write("Accuracy: {0:.6f}\n".format(youden_metrics["accuracy"]))
        fh.write("ROC AUC: {0:.6f}\n".format(youden_metrics["roc_auc"]))
        fh.write("Log loss: {0:.6f}\n".format(youden_metrics["log_loss"]))
        fh.write("TN: {0}\n".format(youden_confusion["tn"]))
        fh.write("FP: {0}\n".format(youden_confusion["fp"]))
        fh.write("FN: {0}\n".format(youden_confusion["fn"]))
        fh.write("TP: {0}\n".format(youden_confusion["tp"]))
        fh.write("\nHoldout test set saved separately for final unbiased evaluation.\n")

    coefficient_table.to_csv(coeffs_path, index=False)
    cv_results.to_csv(cv_path, index=False)
    desc_stats.to_csv(desc_path, index=False)
    validation_predictions.to_csv(validation_predictions_path, index=False)

    pd.DataFrame(
        [
            {"sample": "train", **train_metrics},
            {"sample": "validation_oof_threshold_0_5", **validation_metrics},
            {"sample": "validation_oof_youden", **youden_metrics},
            {
                "sample": "cv_mean",
                "accuracy": float(cv_results["accuracy"].mean()),
                "roc_auc": float(cv_results["roc_auc"].mean()),
                "log_loss": float(cv_results["log_loss"].mean()),
            },
            {"sample": "test_holdout", **test_metrics},
        ]
    ).to_csv(metrics_path, index=False)

    pd.DataFrame([validation_confusion]).to_csv(confusion_path, index=False)

    pd.DataFrame(
        {
            "actual_binary": y_test.values,
            "predicted_probability": test_prob,
            "predicted_binary_0_5": test_pred,
            "actual_net_irr_pct": test_model_df[SOURCE_TARGET_COL].values,
        }
    ).to_csv(predictions_path, index=False)

    print("Binary baseline logistic regression estimated on training data.")
    print("Training observations used: {0}".format(train_model_df.shape[0]))
    print("Test observations used: {0}".format(test_model_df.shape[0]))
    print("Lag depth used: {0}".format(lag_depth))
    print("Validation log loss (OOF): {0:.4f}".format(validation_metrics["log_loss"]))
    print("Validation ROC AUC (OOF): {0:.4f}".format(validation_metrics["roc_auc"]))
    print("Youden threshold (validation): {0:.4f}".format(threshold_info["youden_threshold"]))
    print("Mean CV log loss: {0:.4f}".format(float(cv_results["log_loss"].mean())))
    print("Saved summary to: {0}".format(summary_path))
    print("Saved coefficients to: {0}".format(coeffs_path))
    print("Saved descriptive statistics to: {0}".format(desc_path))
    print("Saved performance metrics to: {0}".format(metrics_path))
    print("Saved confusion matrix to: {0}".format(confusion_path))
    print("Saved cross-validation metrics to: {0}".format(cv_path))
    print("Saved validation predictions to: {0}".format(validation_predictions_path))
    print("Saved test predictions to: {0}".format(predictions_path))


if __name__ == "__main__":
    main()
