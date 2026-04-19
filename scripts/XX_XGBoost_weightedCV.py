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
OUT_DIR = Path("outputs/xgboost_binary_weighted_cv")

TARGET_COL = "NET IRR Binary"
SOURCE_TARGET_COL = "NET IRR (%)"
CV_FOLDS = 5
RANDOM_STATE = 42
N_JOBS = -1

# Three models using the same scale_pos_weight framework as script 23.
# scale_pos_weight = n_neg / (n_pos * divisor)
#   divisor=1.00 => balanced (same as script 23)
#   divisor=1.25 => FP 1.25x more costly than FN (mild precision tilt)
#   divisor=1.50 => FP 1.50x more costly than FN (moderate precision tilt)
WEIGHT_DIVISORS = [
    ("balanced",    1.00),
    ("fp_mild",     1.25),
    ("fp_moderate", 1.50),
]

XGB_PARAM_GRID = {
    "n_estimators":       [100, 200, 300, 500],
    "max_depth":          [2, 3, 4, 5],
    "learning_rate":      [0.01, 0.05, 0.1, 0.2, 0.3],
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
        "accuracy":  float(accuracy_score(actual, predicted_class)),
        "precision": float(precision_score(actual, predicted_class, zero_division=0)),
        "recall":    float(recall_score(actual, predicted_class, zero_division=0)),
        "f1":        float(f1_score(actual, predicted_class, zero_division=0)),
        "roc_auc":   float(roc_auc_score(actual, predicted_prob)),
        "log_loss":  float(log_loss(actual, predicted_prob)),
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

    keep_cols = (
        [TARGET_COL, SOURCE_TARGET_COL] + all_features
        if SOURCE_TARGET_COL in out.columns
        else [TARGET_COL] + all_features
    )
    out = out[keep_cols].copy()
    out = out.dropna(subset=[TARGET_COL]).reset_index(drop=True)

    return out, numeric_features, all_features


def _set_categorical_dtypes(df):
    for col in CATEGORICAL_CONTROLS:
        df[col] = df[col].astype("category")


def _build_model(scale_pos_weight):
    return XGBClassifier(
        min_child_weight=1,
        gamma=0.0,
        reg_alpha=0.0,
        subsample=1.0,
        objective="binary:logistic",
        eval_metric="logloss",
        enable_categorical=True,
        tree_method="hist",
        random_state=RANDOM_STATE,
        scale_pos_weight=scale_pos_weight,
    )


def _make_weighted_log_loss_scorer(scale_pos_weight):
    """Weighted log-loss scorer aligned with the training objective.
    Mirrors script 23: positive-class samples are weighted by scale_pos_weight."""
    def _weighted_log_loss(y_true, y_prob):
        weights = np.where(np.asarray(y_true) == 1, scale_pos_weight, 1.0)
        return log_loss(y_true, y_prob, sample_weight=weights)
    return make_scorer(_weighted_log_loss, needs_proba=True, greater_is_better=False)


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
    ax.set_title("OOF Validation ROC Curve — {0}".format(model_label))
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_validation_calibration(y_true, y_prob, out_path, model_label, n_bins=10):
    frac_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="uniform")

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(mean_pred, frac_pos, marker="o", linewidth=2, label="Model")
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1.5, color="gray", label="Perfect calibration")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Positive Rate")
    ax.set_title("OOF Validation Calibration Plot — {0}".format(model_label))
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


def _plot_model_comparison_table(comparison_df, out_path):
    """Save a formatted table figure comparing the three models on key metrics."""
    metrics = ["val_log_loss", "val_precision", "val_f1", "val_roc_auc"]
    col_labels = ["Log Loss", "Precision", "F1", "ROC AUC"]
    row_labels = comparison_df["model"].tolist()

    cell_data = []
    for _, row in comparison_df.iterrows():
        cell_data.append(["{0:.4f}".format(row[m]) for m in metrics])

    fig, ax = plt.subplots(figsize=(8, 2.2))
    ax.axis("off")

    table = ax.table(
        cellText=cell_data,
        rowLabels=row_labels,
        colLabels=col_labels,
        cellLoc="center",
        rowLoc="center",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    table.scale(1.4, 1.8)

    # Header row styling
    for col_idx in range(len(col_labels)):
        table[0, col_idx].set_facecolor("#2c3e50")
        table[0, col_idx].set_text_props(color="white", fontweight="bold")

    # Row label styling
    for row_idx in range(1, len(row_labels) + 1):
        table[row_idx, -1].set_facecolor("#ecf0f1")
        table[row_idx, -1].set_text_props(fontweight="bold")

    # Alternating row shading
    for row_idx in range(1, len(row_labels) + 1):
        shade = "#f9f9f9" if row_idx % 2 == 0 else "#ffffff"
        for col_idx in range(len(col_labels)):
            table[row_idx, col_idx].set_facecolor(shade)

    ax.set_title(
        "OOF Validation Metrics — XGBoost Weight Comparison",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )

    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _build_shared_cv_splits(X, y):
    splitter = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    return list(splitter.split(X, y))


def _run_model(label, scale_pos_weight, X_train, y_train, outer_splits):
    print("\n" + "=" * 60)
    print("Model: {0}  (scale_pos_weight = {1:.4f})".format(label, scale_pos_weight))
    print("=" * 60)

    scorer = _make_weighted_log_loss_scorer(scale_pos_weight)
    outer_cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    gs = GridSearchCV(
        estimator=_build_model(scale_pos_weight=scale_pos_weight),
        param_grid=XGB_PARAM_GRID,
        scoring=scorer,
        cv=outer_cv,
        n_jobs=N_JOBS,
        refit=True,
    )
    gs.fit(X_train, y_train)
    best_params = gs.best_params_
    print("Best params: {0}".format(best_params))
    print("Best CV weighted log loss: {0:.6f}".format(float(-gs.best_score_)))

    oof_prob = np.zeros(len(y_train), dtype=float)
    oof_pred = np.zeros(len(y_train), dtype=int)
    fold_rows = []

    for fold_no, (train_idx, val_idx) in enumerate(outer_splits, start=1):
        X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
        y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]

        fold_model = _build_model(scale_pos_weight=scale_pos_weight)
        fold_model.set_params(**best_params)
        fold_model.fit(X_tr, y_tr)

        val_prob = fold_model.predict_proba(X_val)[:, 1]
        val_pred = (val_prob >= 0.5).astype(int)
        oof_prob[val_idx] = val_prob
        oof_pred[val_idx] = val_pred

        fold_metrics = _compute_classification_metrics(y_val, val_pred, val_prob)
        fold_rows.append({
            "fold": fold_no,
            "n_train": len(train_idx),
            "n_validation": len(val_idx),
            **fold_metrics,
        })
        print("  Fold {0}/{1} complete.".format(fold_no, CV_FOLDS))

    cv_results = pd.DataFrame(fold_rows)
    validation_metrics = _compute_classification_metrics(y_train, oof_pred, oof_prob)
    return gs, cv_results, oof_prob, oof_pred, validation_metrics


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet(TRAIN_PATH)
    train_model_df, numeric_features, all_features = _prepare_model_data(train_df)
    _set_categorical_dtypes(train_model_df)

    if train_model_df.empty:
        raise ValueError("No training observations left after preprocessing.")

    X_train = train_model_df[all_features]
    y_train = train_model_df[TARGET_COL].astype(int)

    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    balanced_spw = float(n_neg) / float(n_pos)
    print("Class counts: n_neg={0}, n_pos={1}".format(n_neg, n_pos))
    print("Balanced scale_pos_weight: {0:.4f}".format(balanced_spw))

    # Resolve scale_pos_weight for each model: n_neg / (n_pos * divisor)
    resolved_configs = [
        (label, balanced_spw / divisor)
        for label, divisor in WEIGHT_DIVISORS
    ]
    for label, spw in resolved_configs:
        print("  {0}: scale_pos_weight = {1:.4f}".format(label, spw))

    outer_splits = _build_shared_cv_splits(X_train, y_train)

    comparison_rows = []
    model_results = {}

    for label, spw in resolved_configs:
        gs, cv_results, oof_prob, oof_pred, val_metrics = _run_model(
            label, spw, X_train, y_train, outer_splits
        )
        model_results[label] = {
            "gs": gs,
            "cv_results": cv_results,
            "oof_prob": oof_prob,
            "oof_pred": oof_pred,
            "val_metrics": val_metrics,
            "spw": spw,
        }
        comparison_rows.append({
            "model":             label,
            "scale_pos_weight":  spw,
            "best_params":       str(gs.best_params_),
            "cv_weighted_logloss": float(-gs.best_score_),
            **{"val_" + k: v for k, v in val_metrics.items()},
        })

    # ------------------------------------------------------------------ #
    #  Comparison table                                                    #
    # ------------------------------------------------------------------ #
    comparison_df = pd.DataFrame(comparison_rows)
    comparison_path = OUT_DIR / "model_comparison_validation_metrics.csv"
    comparison_df.to_csv(comparison_path, index=False)

    comparison_table_path = OUT_DIR / "model_comparison_table.png"
    _plot_model_comparison_table(comparison_df, comparison_table_path)

    print("\n" + "=" * 60)
    print("OOF VALIDATION COMPARISON")
    print("=" * 60)
    display_cols = [
        "model", "scale_pos_weight",
        "val_accuracy", "val_precision", "val_recall",
        "val_f1", "val_roc_auc", "val_log_loss",
    ]
    print(comparison_df[display_cols].to_string(index=False))

    # ------------------------------------------------------------------ #
    #  Per-model outputs                                                   #
    # ------------------------------------------------------------------ #
    for label, res in model_results.items():
        gs          = res["gs"]
        cv_results  = res["cv_results"]
        oof_prob    = res["oof_prob"]
        oof_pred    = res["oof_pred"]
        val_metrics = res["val_metrics"]
        spw         = res["spw"]

        fitted_xgb       = gs.best_estimator_
        train_pred_class = fitted_xgb.predict(X_train)
        train_pred_prob  = fitted_xgb.predict_proba(X_train)[:, 1]
        train_metrics    = _compute_classification_metrics(y_train, train_pred_class, train_pred_prob)

        importance_table = pd.DataFrame({
            "term": X_train.columns,
            "importance": fitted_xgb.feature_importances_,
        }).sort_values("importance", ascending=False)

        val_confusion = _confusion_counts(y_train, oof_pred)
        prefix = OUT_DIR / "xgboost_{0}".format(label)

        # Summary text
        with open(str(prefix) + "_summary.txt", "w", encoding="utf-8") as fh:
            fh.write("Binary XGBoost — weight config: {0}\n".format(label))
            fh.write("scale_pos_weight: {0:.4f}\n\n".format(spw))
            fh.write("Training observations: {0}\n".format(train_model_df.shape[0]))
            fh.write("CV folds: {0}\n".format(CV_FOLDS))
            n_combinations = len(gs.cv_results_["params"])
            fh.write("Grid search combinations: {0}\n".format(n_combinations))
            fh.write("Best CV weighted log loss: {0:.6f}\n".format(float(-gs.best_score_)))
            fh.write("Best parameters: {0}\n\n".format(gs.best_params_))
            fh.write("Selected hyperparameters\n")
            fh.write("n_estimators:     {0}\n".format(fitted_xgb.n_estimators))
            fh.write("max_depth:        {0}\n".format(fitted_xgb.max_depth))
            fh.write("learning_rate:    {0}\n".format(fitted_xgb.learning_rate))
            fh.write("reg_lambda:       {0}\n".format(fitted_xgb.reg_lambda))
            fh.write("colsample_bytree: {0}\n\n".format(fitted_xgb.colsample_bytree))
            fh.write("Train metrics\n")
            for k, v in train_metrics.items():
                fh.write("{0}: {1:.6f}\n".format(k, v))
            fh.write("\nValidation metrics (OOF)\n")
            for k, v in val_metrics.items():
                fh.write("{0}: {1:.6f}\n".format(k, v))
            fh.write("\nValidation confusion matrix (threshold 0.5)\n")
            fh.write("TN: {0}  FP: {1}\n".format(val_confusion["tn"], val_confusion["fp"]))
            fh.write("FN: {0}  TP: {1}\n".format(val_confusion["fn"], val_confusion["tp"]))
            fh.write("\nNote: Holdout test evaluation is reserved for 30_test_validation.py.\n")

        # CSVs
        importance_table.to_csv(str(prefix) + "_feature_importance.csv", index=False)
        cv_results.to_csv(str(prefix) + "_cv_metrics.csv", index=False)
        pd.DataFrame([{"sample": "validation_oof", **val_confusion}]).to_csv(
            str(prefix) + "_confusion_matrix.csv", index=False
        )
        pd.DataFrame([
            {"sample": "train",          "n": train_model_df.shape[0], **train_metrics},
            {"sample": "validation_oof", "n": train_model_df.shape[0], **val_metrics},
        ]).to_csv(str(prefix) + "_performance_metrics.csv", index=False)

        pred_table = pd.DataFrame({
            "actual_binary":                    y_train.values,
            "predicted_binary_validation":      oof_pred,
            "predicted_probability_validation": oof_prob,
        })
        if SOURCE_TARGET_COL in train_model_df.columns:
            pred_table["actual_net_irr_pct"] = train_model_df[SOURCE_TARGET_COL].values
        pred_table.to_csv(str(prefix) + "_validation_predictions.csv", index=False)

        # Plots
        _plot_validation_roc(y_train, oof_prob, str(prefix) + "_roc_curve.png", label)
        _plot_validation_calibration(y_train, oof_prob, str(prefix) + "_calibration_plot.png", label)
        _plot_confusion_matrix_heatmap(
            val_confusion,
            str(prefix) + "_confusion_matrix.png",
            "OOF Validation Confusion Matrix — {0}".format(label),
        )
        _plot_decision_tree(fitted_xgb, str(prefix) + "_tree0.png", num_trees=0)
        joblib.dump(fitted_xgb, str(prefix) + "_model.joblib")

        print("\nModel {0}: results saved to {1}_*.".format(label, prefix))

    print("\nComparison table saved to: {0}".format(comparison_path))
    print("Comparison table plot saved to: {0}".format(comparison_table_path))


if __name__ == "__main__":
    main()
