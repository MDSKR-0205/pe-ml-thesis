from pathlib import Path
import importlib.util

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

TEST_PATH = PROJECT_ROOT / "outputs" / "train_test" / "test.parquet"

LOGIT_SCRIPT   = PROJECT_ROOT / "scripts" / "21_logit_model_b.py"
LASSO_SCRIPT   = PROJECT_ROOT / "scripts" / "22_lasso_regularCV.py"
XGBOOST_SCRIPT = PROJECT_ROOT / "scripts" / "23_XGBoost_regularCV.py"

LOGIT_MODEL_PATH   = PROJECT_ROOT / "outputs" / "logit_binary_baseline"     / "logit_binary_model.joblib"
LASSO_MODEL_PATH   = PROJECT_ROOT / "outputs" / "lasso_binary_regularCV"    / "lasso_regularCV_model.joblib"
XGBOOST_MODEL_PATH = PROJECT_ROOT / "outputs" / "xgboost_binary_regular_cv" / "xgboost_binary_model.joblib"

OUT_DIR = PROJECT_ROOT / "outputs" / "sensitivity_analysis"

# Classification threshold is fixed at 0.5 — not varied.
# Risk appetite is captured by varying the weight on actual-negative observations
# in the log loss.  A higher FP weight penalises false-positive probability
# estimates more heavily, reflecting an investor who wants to avoid investing in
# underperforming funds.  FN weight (actual positives, y=1) is fixed at 1.
CLASSIFICATION_THRESHOLD = 0.5

FP_LOG_LOSS_WEIGHTS = [0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0]

RISK_LABELS = {
    0.25: "Very aggressive",
    0.5:  "Aggressive",
    1.0:  "Neutral",
    2.0:  "Moderately conservative",
    3.0:  "Conservative",
    5.0:  "Risk-averse",
    10.0: "Very risk-averse",
}


def _load_module(module_path, module_name):
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fixed_metrics(y_true, y_prob):
    """Standard metrics at the fixed 0.5 threshold — identical across all FP weights."""
    y_pred = (y_prob >= CLASSIFICATION_THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy":  float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall":    float(recall_score(y_true, y_pred, zero_division=0)),
        "f1":        float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc":   float(roc_auc_score(y_true, y_prob)),
        "log_loss":  float(log_loss(y_true, y_prob)),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def _weighted_log_loss(y_true, y_prob, fp_weight):
    """Log loss with asymmetric weights.
    Actual-negative observations (y=0) are weighted by fp_weight;
    actual-positive observations (y=1) are weighted by 1."""
    weights = np.where(np.asarray(y_true) == 0, fp_weight, 1.0)
    return float(log_loss(y_true, y_prob, sample_weight=weights))


def _run_sensitivity(model_name, y_true, y_prob):
    return [
        {
            "model":             model_name,
            "fp_weight":         float(w),
            "risk_label":        RISK_LABELS[w],
            "weighted_log_loss": _weighted_log_loss(y_true, y_prob, w),
        }
        for w in FP_LOG_LOSS_WEIGHTS
    ]


def _plot_weighted_log_loss(results_df, out_dir):
    """Weighted log loss per model across FP weights."""
    fig, ax = plt.subplots(figsize=(10, 6))
    for model_name in results_df["model"].unique():
        sub = results_df[results_df["model"] == model_name].sort_values("fp_weight")
        ax.plot(sub["fp_weight"], sub["weighted_log_loss"], marker="o", linewidth=2, label=model_name)
    ax.axvline(1.0, color="gray", linestyle="--", linewidth=1, alpha=0.6, label="Symmetric (w = 1)")
    ax.set_xlabel("FP Weight in Log Loss  (FN weight = 1)", fontsize=11)
    ax.set_ylabel("Weighted Log Loss", fontsize=11)
    ax.set_title(
        "Sensitivity Analysis — Weighted Log Loss by Risk Appetite\n"
        "(classification threshold fixed at {0}; models trained with fixed hyperparameters)".format(
            CLASSIFICATION_THRESHOLD
        ),
        fontsize=11,
    )
    ax.set_xscale("log")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax2 = ax.twiny()
    ax2.set_xscale("log")
    ax2.set_xlim(ax.get_xlim())
    ax2.set_xticks(FP_LOG_LOSS_WEIGHTS)
    ax2.set_xticklabels(
        [RISK_LABELS[w] for w in FP_LOG_LOSS_WEIGHTS],
        rotation=30,
        ha="left",
        fontsize=8,
    )
    fig.tight_layout()
    path = out_dir / "sensitivity_weighted_log_loss.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def _plot_ranking(results_df, out_dir):
    """Model ranking (by weighted log loss) across FP weights — rank 1 = best."""
    rows = []
    for fp_weight in FP_LOG_LOSS_WEIGHTS:
        sub = results_df[results_df["fp_weight"] == fp_weight].sort_values("weighted_log_loss")
        for rank, (_, row) in enumerate(sub.iterrows(), start=1):
            rows.append({"fp_weight": fp_weight, "model": row["model"], "rank": rank})
    rank_df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(10, 5))
    for model_name in rank_df["model"].unique():
        sub = rank_df[rank_df["model"] == model_name].sort_values("fp_weight")
        ax.plot(sub["fp_weight"], sub["rank"], marker="o", linewidth=2, label=model_name)
    ax.axvline(1.0, color="gray", linestyle="--", linewidth=1, alpha=0.6, label="Symmetric (w = 1)")
    ax.set_xlabel("FP Weight in Log Loss  (FN weight = 1)", fontsize=11)
    ax.set_ylabel("Rank  (1 = lowest weighted log loss)", fontsize=11)
    ax.set_title("Model Ranking by Weighted Log Loss Across Risk Appetites", fontsize=12)
    ax.set_xscale("log")
    ax.set_yticks([1, 2, 3])
    ax.invert_yaxis()
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    path = out_dir / "sensitivity_model_ranking.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    test_df = pd.read_parquet(TEST_PATH)

    logit_module = _load_module(LOGIT_SCRIPT, "logit_model_b")
    lasso_module = _load_module(LASSO_SCRIPT, "lasso_model_b")
    xgb_module   = _load_module(XGBOOST_SCRIPT, "xgboost_model")

    logit_model = joblib.load(LOGIT_MODEL_PATH)
    lasso_model = joblib.load(LASSO_MODEL_PATH)
    xgb_model   = joblib.load(XGBOOST_MODEL_PATH)

    logit_test_df, _, logit_feature_cols, _ = logit_module._prepare_model_data(test_df, logit_module.LAG_DEPTH)
    lasso_test_df, _, lasso_feature_cols, _ = lasso_module._prepare_data(test_df)
    xgb_test_df,   _, xgb_feature_cols     = xgb_module._prepare_model_data(test_df)
    xgb_module._set_categorical_dtypes(xgb_test_df)

    model_specs = [
        ("baseline_logit", logit_model, logit_test_df, logit_feature_cols, logit_module.TARGET_COL),
        ("lasso_logit_l1", lasso_model, lasso_test_df, lasso_feature_cols, lasso_module.TARGET_COL),
        ("xgboost",        xgb_model,   xgb_test_df,   xgb_feature_cols,   xgb_module.TARGET_COL),
    ]

    sensitivity_rows = []
    fixed_rows = []

    for model_name, model, model_test_df, feature_cols, target_col in model_specs:
        X_test = model_test_df[feature_cols]
        y_test = model_test_df[target_col].astype(int)
        y_prob = model.predict_proba(X_test)[:, 1]

        sensitivity_rows.extend(_run_sensitivity(model_name, y_test, y_prob))
        fixed_rows.append({"model": model_name, **_fixed_metrics(y_test, y_prob)})
        print("Done: {0}".format(model_name))

    results_df = pd.DataFrame(sensitivity_rows)
    fixed_df   = pd.DataFrame(fixed_rows)

    results_path = OUT_DIR / "sensitivity_weighted_log_loss.csv"
    fixed_path   = OUT_DIR / "sensitivity_fixed_metrics.csv"
    summary_path = OUT_DIR / "sensitivity_summary.txt"

    results_df.to_csv(results_path, index=False)
    fixed_df.to_csv(fixed_path, index=False)

    wll_plot  = _plot_weighted_log_loss(results_df, OUT_DIR)
    rank_plot = _plot_ranking(results_df, OUT_DIR)

    with open(summary_path, "w", encoding="utf-8") as fh:
        fh.write("Sensitivity Analysis: Risk Appetite via Weighted Log Loss\n\n")
        fh.write("Classification threshold: {0} (fixed)\n".format(CLASSIFICATION_THRESHOLD))
        fh.write("FN weight: 1 (fixed, numeraire)\n")
        fh.write("FP weight: varies — weight on actual-negative observations (y=0) in log loss\n\n")
        fh.write("{:<8} {}\n".format("FP wt", "Risk Appetite"))
        fh.write("-" * 36 + "\n")
        for w in FP_LOG_LOSS_WEIGHTS:
            fh.write("{:<8} {}\n".format(w, RISK_LABELS[w]))
        fh.write("\n")

        fh.write("Fixed classification metrics at threshold {0}\n".format(CLASSIFICATION_THRESHOLD))
        fh.write("-" * 60 + "\n")
        fh.write(fixed_df.to_string(index=False))
        fh.write("\n\n")

        fh.write("Weighted log loss by FP weight\n")
        fh.write("-" * 60 + "\n")
        pivot = results_df.pivot(index="fp_weight", columns="model", values="weighted_log_loss")
        fh.write(pivot.to_string())
        fh.write("\n\n")

        fh.write("Model ranking by weighted log loss (1 = best)\n")
        fh.write("-" * 60 + "\n")
        for w in FP_LOG_LOSS_WEIGHTS:
            sub = results_df[results_df["fp_weight"] == w].sort_values("weighted_log_loss")
            fh.write("FP weight = {0}  ({1})\n".format(w, RISK_LABELS[w]))
            for rank, (_, row) in enumerate(sub.iterrows(), start=1):
                fh.write("  {0}. {1}  ({2:.6f})\n".format(rank, row["model"], row["weighted_log_loss"]))
        fh.write("\nNote: Holdout test set. Models trained with fixed hyperparameters.\n")

    print("Sensitivity analysis complete.")
    print("FP log loss weights: {0}".format(FP_LOG_LOSS_WEIGHTS))
    print("Saved weighted log loss to: {0}".format(results_path))
    print("Saved fixed metrics to:     {0}".format(fixed_path))
    print("Saved summary to:           {0}".format(summary_path))
    print("Saved WLL plot to:          {0}".format(wll_plot))
    print("Saved ranking plot to:      {0}".format(rank_plot))


if __name__ == "__main__":
    main()
