"""
30_test_validation.py

Evaluates the trained binary classification models on the held-out test set.
The script loads the saved baseline logit, L1-penalized logit, and XGBoost
models, applies each model's preprocessing logic to the test data, computes
out-of-sample classification metrics and confusion matrices, and exports a
comparative summary together with ROC, calibration, and confusion-matrix
plots.

Run from terminal:

    python -m scripts.30_test_validation
"""

from pathlib import Path
import importlib.util

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TEST_PATH = PROJECT_ROOT / "outputs" / "train_test" / "test.parquet"

LOGIT_SCRIPT = PROJECT_ROOT / "scripts" / "21_logit_model_b.py"
LASSO_SCRIPT = PROJECT_ROOT / "scripts" / "22_lasso_regularCV.py"
XGBOOST_SCRIPT = PROJECT_ROOT / "scripts" / "23_XGBoost_regularCV.py"

LOGIT_MODEL_PATH = PROJECT_ROOT / "outputs" / "logit_binary_baseline" / "logit_binary_model.joblib"
LASSO_MODEL_PATH = PROJECT_ROOT / "outputs" / "lasso_binary_regularCV" / "lasso_regularCV_model.joblib"
XGBOOST_MODEL_PATH = PROJECT_ROOT / "outputs" / "xgboost_binary_regular_cv" / "xgboost_binary_model.joblib"

OUT_DIR = PROJECT_ROOT / "outputs" / "test_validation"
SUMMARY_PATH = OUT_DIR / "test_validation_summary.csv"
SUMMARY_TXT_PATH = OUT_DIR / "test_validation_summary.txt"
PREDICTIONS_PATH = OUT_DIR / "test_validation_predictions.csv"
ROC_PLOT_PATH = OUT_DIR / "test_validation_roc_curve.png"
CALIBRATION_PLOT_PATH = OUT_DIR / "test_validation_calibration_plot.png"
CONFUSION_PLOT_PATH = OUT_DIR / "test_validation_confusion_matrices.png"

CLASSIFICATION_THRESHOLD = 0.5

# Base case weights derived from class_weight="balanced" in training
FP_WEIGHT = 1.63
FN_WEIGHT = 0.72


def _load_module(module_path, module_name):
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _compute_metrics(y_true, y_pred_class, y_pred_prob):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred_class)),
        "precision": float(precision_score(y_true, y_pred_class, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred_class, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred_class, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_pred_prob)),
        "log_loss": float(log_loss(y_true, y_pred_prob)),
    }


def _weighted_log_loss(y_true, y_prob, fp_weight, fn_weight):
    weights = np.where(np.asarray(y_true) == 0, fp_weight, fn_weight)
    return float(log_loss(y_true, y_prob, sample_weight=weights))


def _confusion_counts(y_true, y_pred_class):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred_class, labels=[0, 1]).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def _plot_roc_comparison(prediction_frames, out_path):
    fig, ax = plt.subplots(figsize=(8, 6))
    for frame in prediction_frames:
        y_true = frame["actual_binary"].values
        y_prob = frame["predicted_probability"].values
        model_name = frame["model"].iloc[0]
        auc = roc_auc_score(y_true, y_prob)
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        ax.plot(fpr, tpr, linewidth=2, label="{0} (AUC = {1:.3f})".format(model_name, auc))
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1.5, color="gray", label="No-skill baseline")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Holdout Test ROC Curve Comparison")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_calibration_comparison(prediction_frames, out_path, n_bins=10):
    fig, ax = plt.subplots(figsize=(8, 6))
    for frame in prediction_frames:
        y_true = frame["actual_binary"].values
        y_prob = frame["predicted_probability"].values
        model_name = frame["model"].iloc[0]
        frac_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="uniform")
        ax.plot(mean_pred, frac_pos, marker="o", linewidth=2, label=model_name)
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1.5, color="gray", label="Perfect calibration")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Positive Rate")
    ax.set_title("Holdout Test Calibration Plot")
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.3)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_confusion_matrices(prediction_frames, out_path):
    fig, axes = plt.subplots(1, len(prediction_frames), figsize=(6 * len(prediction_frames), 5))
    if len(prediction_frames) == 1:
        axes = [axes]
    for ax, frame in zip(axes, prediction_frames):
        model_name = frame["model"].iloc[0]
        y_true = frame["actual_binary"].values
        y_pred = frame["predicted_binary"].values
        matrix = np.array(
            [
                [int(((y_true == 0) & (y_pred == 0)).sum()), int(((y_true == 0) & (y_pred == 1)).sum())],
                [int(((y_true == 1) & (y_pred == 0)).sum()), int(((y_true == 1) & (y_pred == 1)).sum())],
            ]
        )
        im = ax.imshow(matrix, cmap="Blues")
        ax.set_xticks([0, 1], labels=["Predicted 0", "Predicted 1"])
        ax.set_yticks([0, 1], labels=["Actual 0", "Actual 1"])
        ax.set_title(model_name)
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                ax.text(j, i, str(matrix[i, j]), ha="center", va="center", color="black", fontsize=12)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Holdout Test Confusion Matrices", fontsize=14)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    test_df = pd.read_parquet(TEST_PATH)

    # Load model modules (for preprocessing functions only — no training is run)
    logit_module = _load_module(LOGIT_SCRIPT, "logit_model_b")
    lasso_module = _load_module(LASSO_SCRIPT, "lasso_model_b")
    xgb_module = _load_module(XGBOOST_SCRIPT, "xgboost_model")

    # Load trained models saved by scripts 21, 22, 23
    logit_model = joblib.load(LOGIT_MODEL_PATH)
    lasso_model = joblib.load(LASSO_MODEL_PATH)
    xgb_model = joblib.load(XGBOOST_MODEL_PATH)

    # Preprocess test data for each model using their own prepare functions
    logit_test_df, _, logit_feature_cols, _ = logit_module._prepare_model_data(test_df, logit_module.LAG_DEPTH)
    lasso_test_df, _, lasso_feature_cols, _ = lasso_module._prepare_data(test_df)
    xgb_test_df, _, xgb_feature_cols = xgb_module._prepare_model_data(test_df)
    xgb_module._set_categorical_dtypes(xgb_test_df)

    # Generate predictions on the held-out test set
    model_specs = [
        ("baseline_logit", logit_model, logit_test_df, logit_feature_cols, logit_module.TARGET_COL),
        ("lasso_logit_l1", lasso_model, lasso_test_df, lasso_feature_cols, lasso_module.TARGET_COL),
        ("xgboost", xgb_model, xgb_test_df, xgb_feature_cols, xgb_module.TARGET_COL),
    ]

    results = []
    prediction_frames = []

    for model_name, model, model_test_df, feature_cols, target_col in model_specs:
        X_test = model_test_df[feature_cols]
        y_test = model_test_df[target_col].astype(int)
        y_prob = model.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= CLASSIFICATION_THRESHOLD).astype(int)

        metrics = _compute_metrics(y_test, y_pred, y_prob)
        metrics["weighted_log_loss"] = _weighted_log_loss(y_test, y_prob, FP_WEIGHT, FN_WEIGHT)
        confusion = _confusion_counts(y_test, y_pred)
        results.append({"model": model_name, "n_test": len(y_test), **metrics, **confusion})

        prediction_frames.append(
            pd.DataFrame(
                {
                    "model": model_name,
                    "actual_binary": y_test.values,
                    "predicted_probability": y_prob,
                    "predicted_binary": y_pred,
                }
            )
        )

    summary_df = pd.DataFrame(results)
    summary_df.to_csv(SUMMARY_PATH, index=False)

    with open(SUMMARY_TXT_PATH, "w", encoding="utf-8") as fh:
        fh.write("Holdout test validation — all models\n\n")
        fh.write("Classification threshold: {0:.1f}\n\n".format(CLASSIFICATION_THRESHOLD))
        for row in results:
            fh.write("Model: {0}\n".format(row["model"]))
            fh.write("n_test: {0}\n".format(row["n_test"]))
            fh.write("Accuracy:  {0:.6f}\n".format(row["accuracy"]))
            fh.write("Precision: {0:.6f}\n".format(row["precision"]))
            fh.write("Recall:    {0:.6f}\n".format(row["recall"]))
            fh.write("F1:        {0:.6f}\n".format(row["f1"]))
            fh.write("ROC AUC:   {0:.6f}\n".format(row["roc_auc"]))
            fh.write("Log loss:          {0:.6f}\n".format(row["log_loss"]))
            fh.write("Weighted log loss: {0:.6f}  (fp={1}, fn={2})\n".format(
                row["weighted_log_loss"], FP_WEIGHT, FN_WEIGHT
            ))
            fh.write("TN: {0}  FP: {1}  FN: {2}  TP: {3}\n\n".format(
                row["tn"], row["fp"], row["fn"], row["tp"]
            ))

    pd.concat(prediction_frames, ignore_index=True).to_csv(PREDICTIONS_PATH, index=False)

    _plot_roc_comparison(prediction_frames, ROC_PLOT_PATH)
    _plot_calibration_comparison(prediction_frames, CALIBRATION_PLOT_PATH)
    _plot_confusion_matrices(prediction_frames, CONFUSION_PLOT_PATH)

    print("Holdout test validation complete.")
    for row in results:
        print(
            "{0}: n={1}, ROC AUC={2:.4f}, log loss={3:.4f}, weighted log loss={4:.4f}, "
            "accuracy={5:.4f}, precision={6:.4f}, recall={7:.4f}, F1={8:.4f}".format(
                row["model"], row["n_test"], row["roc_auc"], row["log_loss"],
                row["weighted_log_loss"], row["accuracy"], row["precision"],
                row["recall"], row["f1"]
            )
        )
    print("Saved summary to: {0}".format(SUMMARY_PATH))
    print("Saved summary to: {0}".format(SUMMARY_TXT_PATH))
    print("Saved predictions to: {0}".format(PREDICTIONS_PATH))
    print("Saved ROC plot to: {0}".format(ROC_PLOT_PATH))
    print("Saved calibration plot to: {0}".format(CALIBRATION_PLOT_PATH))
    print("Saved confusion matrices to: {0}".format(CONFUSION_PLOT_PATH))


if __name__ == "__main__":
    main()
