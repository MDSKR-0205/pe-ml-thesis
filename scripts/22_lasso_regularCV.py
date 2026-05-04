"""
22_lasso_regularCV.py

Estimates the L1-penalized binary logistic regression model described in
section 5.2.2 of the thesis on the training sample using regular,
single-level cross-validation for hyperparameter selection. The script
applies the thesis binary target definition, uses all available lagged
macroeconomic and private equity market variables, selects the
regularization strength through cross-validation, and exports tuning
results, retained coefficients, validation diagnostics, and the fitted
model object.

Run from terminal:

    python -m scripts.22_lasso_regularCV
"""

from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, log_loss, precision_score, recall_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import joblib


TRAIN_PATH = Path("outputs/train_test/train.parquet")
OUT_DIR = Path("outputs/lasso_binary_regularCV")

SOURCE_TARGET_COL = "NET IRR (%)"
TARGET_COL = "NET IRR Binary"
BINARY_THRESHOLD = 7.7
CLASSIFICATION_THRESHOLD = 0.5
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
    "Geographic diversification",
    "Industry diversification",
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


def _validate_columns(df, columns):
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise KeyError("Missing required columns: {0}".format(missing))


def _prepare_data(df):
    lag_cols = _get_existing_lag_cols(df)
    if not lag_cols:
        raise KeyError("No lagged macro/PE columns were found in the loaded dataset.")
    required_cols = [SOURCE_TARGET_COL] + NORMALIZED_CONTROLS + LEVEL_CONTROLS + CATEGORICAL_CONTROLS
    _validate_columns(df, required_cols)

    out = df.copy()
    numeric_features = NORMALIZED_CONTROLS + LEVEL_CONTROLS + lag_cols
    feature_cols = numeric_features + CATEGORICAL_CONTROLS

    for col in [SOURCE_TARGET_COL] + numeric_features:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    # Log-transform skewed normalized fund variables
    for col in NORMALIZED_CONTROLS:
        out[col] = np.log(out[col])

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


def _build_preprocessor(numeric_features):
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(steps=[("scaler", StandardScaler())]),
                numeric_features,
            ),
            (
                "cat",
                Pipeline(steps=[("onehot", OneHotEncoder(handle_unknown="ignore"))]),
                CATEGORICAL_CONTROLS,
            ),
        ]
    )


def _build_model(numeric_features, cv_splits):
    """Pipeline with LogisticRegressionCV — C selected using the provided CV splits."""
    model = LogisticRegressionCV(
        Cs=np.logspace(-3, 3, 20),
        cv=cv_splits,
        penalty="l1",
        solver="saga",
        scoring="neg_log_loss",
        max_iter=20000,
        random_state=RANDOM_STATE,
        refit=True,
        n_jobs=-1,
        class_weight="balanced",
    )
    return Pipeline(steps=[("preprocessor", _build_preprocessor(numeric_features)), ("model", model)])


def _compute_metrics(y_true, y_pred_class, y_pred_prob):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred_class)),
        "precision": float(precision_score(y_true, y_pred_class, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred_class, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred_class, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_pred_prob)),
        "log_loss": float(log_loss(y_true, y_pred_prob)),
    }


def _balanced_weighted_log_loss(y_true, y_prob, spw):
    """Log loss with balanced class weights (w=spw for class 1, w=1 for class 0).
    Fixed weight used as a comparable evaluation standard across all models."""
    weights = np.where(np.asarray(y_true) == 1, spw, 1.0)
    return float(log_loss(y_true, y_prob, sample_weight=weights))


def _confusion_counts(y_true, y_pred_class):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred_class, labels=[0, 1]).ravel()
    return {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def _cross_validate(model_df, numeric_features, feature_cols, chosen_c, cv_splits):
    """OOF validation using the same CV splits used for C selection."""
    rows = []
    oof_prob = np.zeros(model_df.shape[0], dtype=float)
    oof_pred = np.zeros(model_df.shape[0], dtype=int)

    for fold_no, (train_idx, val_idx) in enumerate(cv_splits, start=1):
        fold_train = model_df.iloc[train_idx].reset_index(drop=True)
        fold_val = model_df.iloc[val_idx].reset_index(drop=True)

        X_fold_train = fold_train[feature_cols]
        y_fold_train = fold_train[TARGET_COL].astype(int)
        X_fold_val = fold_val[feature_cols]
        y_fold_val = fold_val[TARGET_COL].astype(int)

        # Fixed C — single level only, no nested CV.
        fold_model = Pipeline(steps=[
            ("preprocessor", _build_preprocessor(numeric_features)),
            ("model", LogisticRegression(
                C=chosen_c,
                penalty="l1",
                solver="saga",
                max_iter=20000,
                random_state=RANDOM_STATE,
                class_weight="balanced",
            )),
        ])
        fold_model.fit(X_fold_train, y_fold_train)

        val_prob = fold_model.predict_proba(X_fold_val)[:, 1]
        val_pred = (val_prob >= CLASSIFICATION_THRESHOLD).astype(int)
        oof_prob[val_idx] = val_prob
        oof_pred[val_idx] = val_pred

        metrics = _compute_metrics(y_fold_val, val_pred, val_prob)
        rows.append({
            "fold": fold_no,
            "n_train": fold_train.shape[0],
            "n_validation": fold_val.shape[0],
            **metrics,
        })

    cv_results = pd.DataFrame(rows)
    validation_y = model_df[TARGET_COL].astype(int)
    validation_metrics = _compute_metrics(validation_y, oof_pred, oof_prob)
    validation_confusion = _confusion_counts(validation_y, oof_pred)

    oof_predictions = pd.DataFrame({
        "actual_binary": validation_y.values,
        "predicted_probability_validation": oof_prob,
        "predicted_binary_default_threshold_validation": oof_pred,
        "actual_net_irr_pct": model_df[SOURCE_TARGET_COL].values,
    })

    return cv_results, validation_metrics, validation_confusion, oof_predictions


def _plot_tuning_path(fitted_model, tuning_results, out_dir):
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(tuning_results["C"], tuning_results["mean_cv_log_loss"],
            marker="o", linewidth=2, markersize=6, label="Mean CV log loss")

    chosen_c = float(fitted_model.C_[0])
    chosen_idx = np.argmin(np.abs(tuning_results["C"] - chosen_c))
    chosen_loss = tuning_results["mean_cv_log_loss"].iloc[chosen_idx]
    ax.plot(chosen_c, chosen_loss, "r*", markersize=20, label="Chosen C = {0:.6f}".format(chosen_c))

    ax.set_xlabel("C (inverse regularization strength, 1/λ)", fontsize=12)
    ax.set_ylabel("Mean CV Log Loss", fontsize=12)
    ax.set_title("L1 Logistic Regression: Tuning Path for C Selection", fontsize=14)
    ax.set_xscale("log")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)

    plot_path = out_dir / "lasso_regularCV_tuning_path.png"
    fig.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return plot_path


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
    matrix = np.array([
        [confusion_counts["tn"], confusion_counts["fp"]],
        [confusion_counts["fn"], confusion_counts["tp"]],
    ])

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


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet(TRAIN_PATH)
    train_model_df, numeric_features, feature_cols, train_prep_info = _prepare_data(train_df)

    if train_model_df.empty:
        raise ValueError("No training observations left after preprocessing.")

    X_train = train_model_df[feature_cols]
    y_train = train_model_df[TARGET_COL].astype(int)
    spw = float((y_train == 0).sum()) / float((y_train == 1).sum())

    # Single set of CV splits — used for both C selection and OOF validation.
    cv_splits = list(
        StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE).split(X_train, y_train)
    )

    # Fit LogisticRegressionCV using those splits — selects best C.
    model = _build_model(numeric_features, cv_splits)
    model.fit(X_train, y_train)
    fitted_cv_model = model.named_steps["model"]

    if np.max(fitted_cv_model.n_iter_) >= fitted_cv_model.max_iter:
        warnings.warn("LASSO solver hit max_iter - consider increasing it.", UserWarning)

    chosen_c = float(fitted_cv_model.C_[0])

    train_prob = model.predict_proba(X_train)[:, 1]
    train_pred = (train_prob >= CLASSIFICATION_THRESHOLD).astype(int)
    train_metrics = _compute_metrics(y_train, train_pred, train_prob)
    train_metrics["weighted_log_loss"] = _balanced_weighted_log_loss(y_train, train_prob, spw)

    # OOF validation using the same CV splits and the chosen C.
    cv_results, validation_metrics, validation_confusion, validation_predictions = _cross_validate(
        train_model_df, numeric_features, feature_cols, chosen_c, cv_splits
    )
    validation_metrics["weighted_log_loss"] = _balanced_weighted_log_loss(
        validation_predictions["actual_binary"].values,
        validation_predictions["predicted_probability_validation"].values,
        spw,
    )

    feature_names = model.named_steps["preprocessor"].get_feature_names_out()
    coefficient_table = pd.DataFrame({
        "term": feature_names,
        "coef": fitted_cv_model.coef_.ravel(),
    })
    coefficient_table = coefficient_table[coefficient_table["coef"] != 0].copy()
    coefficient_table["abs_coef"] = coefficient_table["coef"].abs()
    coefficient_table = coefficient_table.sort_values("abs_coef", ascending=False).drop(columns=["abs_coef"])

    positive_class = fitted_cv_model.classes_[1]
    tuning_scores = fitted_cv_model.scores_[positive_class]
    tuning_results = pd.DataFrame({
        "C": fitted_cv_model.Cs_,
        "mean_cv_neg_log_loss": tuning_scores.mean(axis=0),
        "mean_cv_log_loss": -tuning_scores.mean(axis=0),
        "std_cv_neg_log_loss": tuning_scores.std(axis=0),
    })

    desc_stats = pd.DataFrame([_sample_stats(train_model_df, "train")])
    tuning_plot_path = _plot_tuning_path(fitted_cv_model, tuning_results, OUT_DIR)

    summary_path = OUT_DIR / "lasso_regularCV_summary.txt"
    coeffs_path = OUT_DIR / "lasso_regularCV_coefficients.csv"
    desc_path = OUT_DIR / "lasso_regularCV_descriptive_statistics.csv"
    metrics_path = OUT_DIR / "lasso_regularCV_performance_metrics.csv"
    confusion_path = OUT_DIR / "lasso_regularCV_confusion_matrix.csv"
    cv_path = OUT_DIR / "lasso_regularCV_cross_validation_metrics.csv"
    validation_predictions_path = OUT_DIR / "lasso_regularCV_validation_predictions.csv"
    tuning_path = OUT_DIR / "lasso_regularCV_tuning_path.csv"
    validation_roc_plot_path = OUT_DIR / "lasso_regularCV_validation_roc_curve.png"
    validation_calibration_plot_path = OUT_DIR / "lasso_regularCV_validation_calibration_plot.png"
    validation_confusion_plot_path = OUT_DIR / "lasso_regularCV_validation_confusion_matrix.png"
    model_path = OUT_DIR / "lasso_regularCV_model.joblib"

    with open(summary_path, "w", encoding="utf-8") as fh:
        fh.write("Binary L1-penalized logistic regression with regular (single-level) CV\n\n")
        fh.write("Training observations used: {0}\n".format(train_model_df.shape[0]))
        fh.write("Lag depth used: all available\n")
        fh.write("Binary threshold: NET IRR (%) > {0}\n".format(BINARY_THRESHOLD))
        fh.write("CV folds: {0}\n".format(CV_FOLDS))
        fh.write("Note: same {0} folds used for C selection and OOF validation (not nested)\n".format(CV_FOLDS))
        fh.write("Chosen C: {0:.6f}\n".format(chosen_c))
        fh.write("Retained coefficients: {0}\n".format(coefficient_table.shape[0]))
        fh.write("Diversification variables: one-hot encoded as categorical\n\n")
        fh.write("Data retained after preprocessing\n")
        fh.write(
            "Training rows before/after dropna: {0}/{1} (dropped: {2})\n\n".format(
                train_prep_info["rows_before_dropna"],
                train_prep_info["rows_after_dropna"],
                train_prep_info["rows_dropped_dropna"],
            )
        )
        fh.write("Training-fit metrics\n")
        fh.write("Accuracy: {0:.6f}\n".format(train_metrics["accuracy"]))
        fh.write("Precision: {0:.6f}\n".format(train_metrics["precision"]))
        fh.write("Recall: {0:.6f}\n".format(train_metrics["recall"]))
        fh.write("F1: {0:.6f}\n".format(train_metrics["f1"]))
        fh.write("ROC AUC: {0:.6f}\n".format(train_metrics["roc_auc"]))
        fh.write("Log loss: {0:.6f}\n".format(train_metrics["log_loss"]))
        fh.write("Weighted log loss: {0:.6f}\n\n".format(train_metrics["weighted_log_loss"]))
        fh.write("Validation metrics from {0}-fold OOF predictions\n".format(CV_FOLDS))
        fh.write("Accuracy: {0:.6f}\n".format(validation_metrics["accuracy"]))
        fh.write("Precision: {0:.6f}\n".format(validation_metrics["precision"]))
        fh.write("Recall: {0:.6f}\n".format(validation_metrics["recall"]))
        fh.write("F1: {0:.6f}\n".format(validation_metrics["f1"]))
        fh.write("ROC AUC: {0:.6f}\n".format(validation_metrics["roc_auc"]))
        fh.write("Log loss: {0:.6f}\n".format(validation_metrics["log_loss"]))
        fh.write("Weighted log loss: {0:.6f}\n".format(validation_metrics["weighted_log_loss"]))
        fh.write("Mean CV accuracy: {0:.6f}\n".format(float(cv_results["accuracy"].mean())))
        fh.write("Mean CV precision: {0:.6f}\n".format(float(cv_results["precision"].mean())))
        fh.write("Mean CV recall: {0:.6f}\n".format(float(cv_results["recall"].mean())))
        fh.write("Mean CV F1: {0:.6f}\n".format(float(cv_results["f1"].mean())))
        fh.write("Mean CV ROC AUC: {0:.6f}\n".format(float(cv_results["roc_auc"].mean())))
        fh.write("Mean CV log loss: {0:.6f}\n\n".format(float(cv_results["log_loss"].mean())))
        fh.write("Classification threshold: {0:.1f}\n\n".format(CLASSIFICATION_THRESHOLD))
        fh.write("Validation confusion matrix at threshold {0:.1f}\n".format(CLASSIFICATION_THRESHOLD))
        fh.write("TN: {0}\n".format(validation_confusion["tn"]))
        fh.write("FP: {0}\n".format(validation_confusion["fp"]))
        fh.write("FN: {0}\n".format(validation_confusion["fn"]))
        fh.write("TP: {0}\n".format(validation_confusion["tp"]))
        fh.write("\nNote: Holdout test evaluation is reserved for 30_test_validation.py.\n")

    coefficient_table.to_csv(coeffs_path, index=False)
    desc_stats.to_csv(desc_path, index=False)
    cv_results.to_csv(cv_path, index=False)
    tuning_results.to_csv(tuning_path, index=False)
    validation_predictions.to_csv(validation_predictions_path, index=False)
    _plot_validation_roc(
        validation_predictions["actual_binary"].values,
        validation_predictions["predicted_probability_validation"].values,
        validation_roc_plot_path,
        "LASSO logit (regular CV)",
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

    metrics_rows = pd.DataFrame([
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
            "weighted_log_loss": np.nan,
        },
    ])
    metrics_rows.to_csv(metrics_path, index=False)
    pd.DataFrame([{"sample": "validation_oof", **validation_confusion}]).to_csv(confusion_path, index=False)

    joblib.dump(model, model_path)

    print("Binary L1-logistic model (regular CV) estimated on training data.")
    print("Training observations used: {0}".format(train_model_df.shape[0]))
    print("Chosen C: {0:.6f}".format(chosen_c))
    print("Validation accuracy (OOF): {0:.4f}".format(validation_metrics["accuracy"]))
    print("Validation precision (OOF): {0:.4f}".format(validation_metrics["precision"]))
    print("Validation recall (OOF): {0:.4f}".format(validation_metrics["recall"]))
    print("Validation F1 (OOF): {0:.4f}".format(validation_metrics["f1"]))
    print("Validation ROC AUC (OOF): {0:.4f}".format(validation_metrics["roc_auc"]))
    print("Validation log loss (OOF): {0:.4f}".format(validation_metrics["log_loss"]))
    print("Validation weighted log loss (OOF): {0:.4f}".format(validation_metrics["weighted_log_loss"]))
    print("Best CV log loss: {0:.4f}".format(float(tuning_results["mean_cv_log_loss"].min())))
    print("Saved model to: {0}".format(model_path))
    print("Saved summary to: {0}".format(summary_path))
    print("Saved coefficients to: {0}".format(coeffs_path))
    print("Saved performance metrics to: {0}".format(metrics_path))
    print("Saved cross-validation metrics to: {0}".format(cv_path))
    print("Saved tuning path to: {0}".format(tuning_path))
    print("Saved tuning path plot to: {0}".format(tuning_plot_path))
    print("Saved validation predictions to: {0}".format(validation_predictions_path))


if __name__ == "__main__":
    main()
