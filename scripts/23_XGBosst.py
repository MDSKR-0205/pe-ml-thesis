from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score, roc_curve
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier


TRAIN_PATH = Path("outputs/train_test/train_binary.parquet")
TEST_PATH = Path("outputs/train_test/test_binary.parquet")
OUT_DIR = Path("outputs/xgboost_binary")

TARGET_COL = "NET IRR Binary"
SOURCE_TARGET_COL = "NET IRR (%)"
LAG_DEPTH = 5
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


def _compute_classification_metrics(actual, predicted_class, predicted_prob):
    return {
        "accuracy": float(accuracy_score(actual, predicted_class)),
        "f1": float(f1_score(actual, predicted_class, zero_division=0)),
        "roc_auc": float(roc_auc_score(actual, predicted_prob)),
        "log_loss": float(log_loss(actual, predicted_prob)),
    }


def _compute_youden_j(actual, predicted_prob):
    fpr, tpr, thresholds = roc_curve(actual, predicted_prob)
    youden_j = tpr - fpr
    best_idx = int(np.argmax(youden_j))

    return {
        "threshold": float(thresholds[best_idx]),
        "youden_j": float(youden_j[best_idx]),
        "sensitivity": float(tpr[best_idx]),
        "specificity": float(1 - fpr[best_idx]),
        "fpr": float(fpr[best_idx]),
        "tpr": float(tpr[best_idx]),
    }


def _prepare_model_data(df, lag_depth):
    lag_cols = _lag_cols_for_depth(lag_depth)

    _validate_columns(df, [TARGET_COL], "required")
    _validate_columns(df, LOG_NORMALIZED_CONTROLS, "normalized control")
    _validate_columns(df, LEVEL_CONTROLS, "level control")
    _validate_columns(df, CATEGORICAL_CONTROLS, "categorical control")
    _validate_columns(df, lag_cols, "lagged macro/PE")

    out, log_controls = _prepare_logged_controls(df)

    numeric_features = log_controls + LEVEL_CONTROLS + lag_cols
    all_features = numeric_features + CATEGORICAL_CONTROLS

    for col in [TARGET_COL] + numeric_features:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    keep_cols = [TARGET_COL, SOURCE_TARGET_COL] + all_features if SOURCE_TARGET_COL in out.columns else [TARGET_COL] + all_features
    out = out[keep_cols].copy()
    out = out.dropna(subset=[TARGET_COL]).reset_index(drop=True)

    return out, numeric_features, all_features


def _build_pipeline(numeric_features):
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, CATEGORICAL_CONTROLS),
        ]
    )

    model = XGBClassifier(
        n_estimators=150,
        max_depth=2,
        learning_rate=0.11,
        min_child_weight=8,
        gamma=1.0,
        reg_alpha=1.0,
        reg_lambda=5.0,
        subsample=0.7,
        colsample_bytree=0.7,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=RANDOM_STATE,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("xgb", model),
        ]
    )


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet(TRAIN_PATH)
    test_df = pd.read_parquet(TEST_PATH)

    train_model_df, numeric_features, all_features = _prepare_model_data(train_df, LAG_DEPTH)
    test_model_df, _, _ = _prepare_model_data(test_df, LAG_DEPTH)

    if train_model_df.empty:
        raise ValueError("No training observations left after preprocessing.")

    if test_model_df.empty:
        raise ValueError("No test observations left after preprocessing.")

    X_train = train_model_df[all_features]
    y_train = train_model_df[TARGET_COL].astype(int)
    X_test = test_model_df[all_features]
    y_test = test_model_df[TARGET_COL].astype(int)

    model = _build_pipeline(numeric_features)
    model.fit(X_train, y_train)

    train_pred_class = model.predict(X_train)
    test_pred_class = model.predict(X_test)
    train_pred_prob = model.predict_proba(X_train)[:, 1]
    test_pred_prob = model.predict_proba(X_test)[:, 1]

    train_metrics = _compute_classification_metrics(y_train, train_pred_class, train_pred_prob)
    test_metrics = _compute_classification_metrics(y_test, test_pred_class, test_pred_prob)
    youden_results = _compute_youden_j(y_test, test_pred_prob)

    optimal_test_pred_class = (test_pred_prob >= youden_results["threshold"]).astype(int)
    optimal_test_metrics = _compute_classification_metrics(
        y_test,
        optimal_test_pred_class,
        test_pred_prob,
    )

    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    cv_auc_scores = cross_val_score(
        _build_pipeline(numeric_features),
        X_train,
        y_train,
        cv=cv,
        scoring="roc_auc",
        n_jobs=None,
    )
    cv_results = pd.DataFrame(
        {
            "fold": list(range(1, len(cv_auc_scores) + 1)),
            "roc_auc": cv_auc_scores,
        }
    )

    fitted_xgb = model.named_steps["xgb"]
    feature_names = model.named_steps["preprocessor"].get_feature_names_out()
    importance_table = pd.DataFrame(
        {
            "term": feature_names,
            "importance": fitted_xgb.feature_importances_,
        }
    )
    importance_table = importance_table.sort_values("importance", ascending=False)

    summary_path = OUT_DIR / "xgboost_binary_summary.txt"
    importance_path = OUT_DIR / "xgboost_binary_feature_importance.csv"
    metrics_path = OUT_DIR / "xgboost_binary_performance_metrics.csv"
    predictions_path = OUT_DIR / "xgboost_binary_test_predictions.csv"
    cv_path = OUT_DIR / "xgboost_binary_cross_validation_metrics.csv"
    roc_plot_path = OUT_DIR / "xgboost_binary_roc_curve.png"
    threshold_path = OUT_DIR / "xgboost_binary_optimal_threshold.csv"

    with open(summary_path, "w", encoding="utf-8") as fh:
        fh.write("Binary XGBoost fitted on training data and evaluated on test data\n\n")
        fh.write("Training observations used: {0}\n".format(train_model_df.shape[0]))
        fh.write("Test observations used: {0}\n".format(test_model_df.shape[0]))
        fh.write("Lag depth used: {0}\n".format(LAG_DEPTH))
        fh.write("CV folds: {0}\n\n".format(CV_FOLDS))
        fh.write("Conservative hyperparameters\n")
        fh.write("n_estimators: {0}\n".format(fitted_xgb.n_estimators))
        fh.write("max_depth: {0}\n".format(fitted_xgb.max_depth))
        fh.write("learning_rate: {0}\n".format(fitted_xgb.learning_rate))
        fh.write("min_child_weight: {0}\n".format(fitted_xgb.min_child_weight))
        fh.write("gamma: {0}\n".format(fitted_xgb.gamma))
        fh.write("reg_alpha: {0}\n".format(fitted_xgb.reg_alpha))
        fh.write("reg_lambda: {0}\n".format(fitted_xgb.reg_lambda))
        fh.write("subsample: {0}\n".format(fitted_xgb.subsample))
        fh.write("colsample_bytree: {0}\n\n".format(fitted_xgb.colsample_bytree))
        fh.write("Train metrics\n")
        fh.write("Accuracy: {0:.6f}\n".format(train_metrics["accuracy"]))
        fh.write("F1: {0:.6f}\n".format(train_metrics["f1"]))
        fh.write("ROC AUC: {0:.6f}\n".format(train_metrics["roc_auc"]))
        fh.write("Log loss: {0:.6f}\n\n".format(train_metrics["log_loss"]))
        fh.write("Cross-validation metrics on training data\n")
        fh.write("Mean CV ROC AUC: {0:.6f}\n\n".format(float(cv_results["roc_auc"].mean())))
        fh.write("Test metrics\n")
        fh.write("Accuracy: {0:.6f}\n".format(test_metrics["accuracy"]))
        fh.write("F1: {0:.6f}\n".format(test_metrics["f1"]))
        fh.write("ROC AUC: {0:.6f}\n".format(test_metrics["roc_auc"]))
        fh.write("Log loss: {0:.6f}\n\n".format(test_metrics["log_loss"]))
        fh.write("Optimal threshold from Youden's J on test ROC\n")
        fh.write("Threshold: {0:.6f}\n".format(youden_results["threshold"]))
        fh.write("Youden's J: {0:.6f}\n".format(youden_results["youden_j"]))
        fh.write("Sensitivity: {0:.6f}\n".format(youden_results["sensitivity"]))
        fh.write("Specificity: {0:.6f}\n".format(youden_results["specificity"]))
        fh.write("Accuracy at optimal threshold: {0:.6f}\n".format(optimal_test_metrics["accuracy"]))
        fh.write("F1 at optimal threshold: {0:.6f}\n".format(optimal_test_metrics["f1"]))

    importance_table.to_csv(importance_path, index=False)

    pd.DataFrame(
        [
            {
                "sample": "train",
                "n": train_model_df.shape[0],
                "accuracy": train_metrics["accuracy"],
                "f1": train_metrics["f1"],
                "roc_auc": train_metrics["roc_auc"],
                "log_loss": train_metrics["log_loss"],
            },
            {
                "sample": "test",
                "n": test_model_df.shape[0],
                "accuracy": test_metrics["accuracy"],
                "f1": test_metrics["f1"],
                "roc_auc": test_metrics["roc_auc"],
                "log_loss": test_metrics["log_loss"],
            },
            {
                "sample": "test_optimal_threshold",
                "n": test_model_df.shape[0],
                "accuracy": optimal_test_metrics["accuracy"],
                "f1": optimal_test_metrics["f1"],
                "roc_auc": test_metrics["roc_auc"],
                "log_loss": test_metrics["log_loss"],
            },
            {
                "sample": "cv_mean",
                "n": train_model_df.shape[0] / CV_FOLDS,
                "accuracy": np.nan,
                "f1": np.nan,
                "roc_auc": float(cv_results["roc_auc"].mean()),
                "log_loss": np.nan,
            },
        ]
    ).to_csv(metrics_path, index=False)

    pred_table = pd.DataFrame(
        {
            "actual_binary": y_test.values,
            "predicted_binary": test_pred_class,
            "predicted_binary_optimal_threshold": optimal_test_pred_class,
            "predicted_probability": test_pred_prob,
        }
    )
    if SOURCE_TARGET_COL in test_model_df.columns:
        pred_table["actual_net_irr_pct"] = test_model_df[SOURCE_TARGET_COL].values
    pred_table.to_csv(predictions_path, index=False)

    cv_results.to_csv(cv_path, index=False)
    pd.DataFrame([youden_results]).to_csv(threshold_path, index=False)

    fpr, tpr, _ = roc_curve(y_test, test_pred_prob)
    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, label="XGBoost ROC (AUC = {0:.3f})".format(test_metrics["roc_auc"]))
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random classifier")
    plt.scatter(
        youden_results["fpr"],
        youden_results["tpr"],
        color="red",
        label="Youden J optimum",
        zorder=3,
    )
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve: Binary XGBoost Model")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(roc_plot_path, dpi=300, bbox_inches="tight")
    plt.close()

    print("Binary XGBoost estimated on training data.")
    print("Training observations used: {0}".format(train_model_df.shape[0]))
    print("Test observations used: {0}".format(test_model_df.shape[0]))
    print("Lag depth used: {0}".format(LAG_DEPTH))
    print("Train accuracy: {0:.4f}".format(train_metrics["accuracy"]))
    print("Train F1: {0:.4f}".format(train_metrics["f1"]))
    print("Train ROC AUC: {0:.4f}".format(train_metrics["roc_auc"]))
    print("CV mean ROC AUC: {0:.4f}".format(float(cv_results["roc_auc"].mean())))
    print("Test accuracy: {0:.4f}".format(test_metrics["accuracy"]))
    print("Test F1: {0:.4f}".format(test_metrics["f1"]))
    print("Test ROC AUC: {0:.4f}".format(test_metrics["roc_auc"]))
    print("Optimal threshold by Youden's J: {0:.4f}".format(youden_results["threshold"]))
    print("Youden's J: {0:.4f}".format(youden_results["youden_j"]))
    print("Saved summary to: {0}".format(summary_path))
    print("Saved feature importance to: {0}".format(importance_path))
    print("Saved performance metrics to: {0}".format(metrics_path))
    print("Saved cross-validation metrics to: {0}".format(cv_path))
    print("Saved test predictions to: {0}".format(predictions_path))
    print("Saved ROC curve to: {0}".format(roc_plot_path))
    print("Saved optimal threshold details to: {0}".format(threshold_path))


if __name__ == "__main__":
    main()
