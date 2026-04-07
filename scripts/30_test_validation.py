from pathlib import Path
import importlib.util

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_auc_score, roc_curve


PROJECT_ROOT = Path(__file__).resolve().parents[1]

LOGIT_SCRIPT = PROJECT_ROOT / "scripts" / "21_logit_model_b.py"
LASSO_SCRIPT = PROJECT_ROOT / "scripts" / "22_Lasso_model_b.py"

LOGIT_METRICS_PATH = PROJECT_ROOT / "outputs" / "ols_binary_baseline" / "ols_b_performance_metrics.csv"
LASSO_METRICS_PATH = PROJECT_ROOT / "outputs" / "lasso_binary" / "lasso_binary_performance_metrics.csv"
LOGIT_PREDICTIONS_PATH = PROJECT_ROOT / "outputs" / "ols_binary_baseline" / "ols_b_test_predictions.csv"
LASSO_PREDICTIONS_PATH = PROJECT_ROOT / "outputs" / "lasso_binary" / "lasso_binary_test_predictions.csv"

OUT_DIR = PROJECT_ROOT / "outputs" / "test_validation"
SUMMARY_PATH = OUT_DIR / "test_validation_summary.csv"
ROC_PLOT_PATH = OUT_DIR / "test_validation_roc_curve.png"
CALIBRATION_PLOT_PATH = OUT_DIR / "test_validation_calibration_plot.png"
CONFUSION_PLOT_PATH = OUT_DIR / "test_validation_confusion_matrices.png"


def _load_module(module_path, module_name):
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _read_holdout_metrics(path, model_name):
    metrics = pd.read_csv(path)
    holdout = metrics.loc[metrics["sample"] == "test_holdout"].copy()
    if holdout.empty:
        raise ValueError("No 'test_holdout' row found in {0}".format(path))

    holdout.insert(0, "model", model_name)
    return holdout


def _read_test_predictions(path, model_name):
    preds = pd.read_csv(path)
    preds = preds.copy()

    rename_map = {}
    if "predicted_binary_0_5" in preds.columns and "predicted_binary_default_threshold" not in preds.columns:
        rename_map["predicted_binary_0_5"] = "predicted_binary_default_threshold"
    if "predicted_probability_test" in preds.columns and "predicted_probability" not in preds.columns:
        rename_map["predicted_probability_test"] = "predicted_probability"
    if rename_map:
        preds = preds.rename(columns=rename_map)

    required_cols = [
        "actual_binary",
        "predicted_probability",
        "predicted_binary_default_threshold",
    ]
    missing = [col for col in required_cols if col not in preds.columns]
    if missing:
        raise ValueError("Missing required prediction columns in {0}: {1}".format(path, missing))

    preds.insert(0, "model", model_name)
    return preds


def _plot_test_roc_comparison(prediction_frames, out_path):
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


def _plot_test_calibration_comparison(prediction_frames, out_path, n_bins=10):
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


def _plot_test_confusion_matrices(prediction_frames, out_path):
    fig, axes = plt.subplots(1, len(prediction_frames), figsize=(6 * len(prediction_frames), 5))
    if len(prediction_frames) == 1:
        axes = [axes]

    for ax, frame in zip(axes, prediction_frames):
        model_name = frame["model"].iloc[0]
        matrix = np.array(
            [
                [
                    int(((frame["actual_binary"] == 0) & (frame["predicted_binary_default_threshold"] == 0)).sum()),
                    int(((frame["actual_binary"] == 0) & (frame["predicted_binary_default_threshold"] == 1)).sum()),
                ],
                [
                    int(((frame["actual_binary"] == 1) & (frame["predicted_binary_default_threshold"] == 0)).sum()),
                    int(((frame["actual_binary"] == 1) & (frame["predicted_binary_default_threshold"] == 1)).sum()),
                ],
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

    logit_module = _load_module(LOGIT_SCRIPT, "logit_model_b")
    lasso_module = _load_module(LASSO_SCRIPT, "lasso_model_b")

    logit_module.main(evaluate_test=True)
    lasso_module.main(evaluate_test=True)

    holdout_metrics = pd.concat(
        [
            _read_holdout_metrics(LOGIT_METRICS_PATH, "baseline_logit"),
            _read_holdout_metrics(LASSO_METRICS_PATH, "lasso_logit_l1"),
        ],
        ignore_index=True,
    )

    holdout_metrics.to_csv(SUMMARY_PATH, index=False)

    test_prediction_frames = [
        _read_test_predictions(LOGIT_PREDICTIONS_PATH, "baseline_logit"),
        _read_test_predictions(LASSO_PREDICTIONS_PATH, "lasso_logit_l1"),
    ]

    _plot_test_roc_comparison(test_prediction_frames, ROC_PLOT_PATH)
    _plot_test_calibration_comparison(test_prediction_frames, CALIBRATION_PLOT_PATH)
    _plot_test_confusion_matrices(test_prediction_frames, CONFUSION_PLOT_PATH)

    print("Saved combined holdout test validation summary to: {0}".format(SUMMARY_PATH))
    print("Saved holdout test ROC comparison to: {0}".format(ROC_PLOT_PATH))
    print("Saved holdout test calibration comparison to: {0}".format(CALIBRATION_PLOT_PATH))
    print("Saved holdout test confusion matrices to: {0}".format(CONFUSION_PLOT_PATH))


if __name__ == "__main__":
    main()
