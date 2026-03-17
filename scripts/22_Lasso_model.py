from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LassoCV
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TRAIN_PATH = Path("outputs/train_test/train_continuous.parquet")
TEST_PATH = Path("outputs/train_test/test_continuous.parquet")
OUT_DIR = Path("outputs/lasso")

TARGET_COL = "NET IRR (%)"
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


def _compute_performance_metrics(actual, predicted):
    actual_num = pd.to_numeric(actual, errors="coerce")
    mse = float(mean_squared_error(actual_num, predicted))
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(actual_num, predicted))

    return {
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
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

    out = out[[TARGET_COL] + all_features].copy()
    out = out.dropna(subset=[TARGET_COL]).reset_index(drop=True)

    return out, numeric_features, all_features


def _build_pipeline(numeric_features):
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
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

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "lasso",
                LassoCV(
                    cv=CV_FOLDS,
                    random_state=RANDOM_STATE,
                    max_iter=100000,
                ),
            ),
        ]
    )


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet(TRAIN_PATH)
    test_df = pd.read_parquet(TEST_PATH)
    lag_depth = LAG_DEPTH

    train_model_df, numeric_features, all_features = _prepare_model_data(train_df, lag_depth)
    test_model_df, _, _ = _prepare_model_data(test_df, lag_depth)

    if train_model_df.empty:
        raise ValueError("No training observations left after preprocessing.")

    if test_model_df.empty:
        raise ValueError("No test observations left after preprocessing.")

    X_train = train_model_df[all_features]
    y_train = train_model_df[TARGET_COL]
    X_test = test_model_df[all_features]
    y_test = test_model_df[TARGET_COL]

    model = _build_pipeline(numeric_features)
    model.fit(X_train, y_train)

    train_predictions = model.predict(X_train)
    test_predictions = model.predict(X_test)

    train_metrics = _compute_performance_metrics(y_train, train_predictions)
    test_metrics = _compute_performance_metrics(y_test, test_predictions)

    fitted_lasso = model.named_steps["lasso"]
    feature_names = model.named_steps["preprocessor"].get_feature_names_out()

    coefficient_table = pd.DataFrame(
        {
            "term": feature_names,
            "coef": fitted_lasso.coef_,
        }
    )
    coefficient_table = coefficient_table[coefficient_table["coef"] != 0].copy()
    coefficient_table["abs_coef"] = coefficient_table["coef"].abs()
    coefficient_table = coefficient_table.sort_values("abs_coef", ascending=False)
    coefficient_table = coefficient_table.drop(columns=["abs_coef"])

    cv_path_matrix = OUT_DIR / "lasso_cross_validation_metrics.csv"
    cv_results = pd.DataFrame(
        {
            "alpha": fitted_lasso.alphas_,
            "mean_cv_mse": fitted_lasso.mse_path_.mean(axis=1),
            "std_cv_mse": fitted_lasso.mse_path_.std(axis=1),
        }
    )

    summary_path = OUT_DIR / "lasso_summary.txt"
    coeffs_path = OUT_DIR / "lasso_coefficients.csv"
    metrics_path = OUT_DIR / "lasso_performance_metrics.csv"
    predictions_path = OUT_DIR / "lasso_test_predictions.csv"

    with open(summary_path, "w", encoding="utf-8") as fh:
        fh.write("Lasso fitted on training data and evaluated on test data\n\n")
        fh.write("Training observations used: {0}\n".format(train_model_df.shape[0]))
        fh.write("Test observations used: {0}\n".format(test_model_df.shape[0]))
        fh.write("Lag depth used: {0}\n".format(lag_depth))
        fh.write("CV folds: {0}\n".format(CV_FOLDS))
        fh.write("Chosen alpha: {0:.6f}\n".format(fitted_lasso.alpha_))
        fh.write("Non-zero coefficients: {0}\n\n".format(coefficient_table.shape[0]))
        fh.write("Train metrics\n")
        fh.write("MSE: {0:.6f}\n".format(train_metrics["mse"]))
        fh.write("RMSE: {0:.6f}\n".format(train_metrics["rmse"]))
        fh.write("MAE: {0:.6f}\n\n".format(train_metrics["mae"]))
        fh.write("Cross-validation metrics on training data\n")
        fh.write("Best CV MSE at chosen alpha: {0:.6f}\n\n".format(float(np.min(fitted_lasso.mse_path_.mean(axis=1)))))
        fh.write("Test metrics\n")
        fh.write("MSE: {0:.6f}\n".format(test_metrics["mse"]))
        fh.write("RMSE: {0:.6f}\n".format(test_metrics["rmse"]))
        fh.write("MAE: {0:.6f}\n".format(test_metrics["mae"]))

    coefficient_table.to_csv(coeffs_path, index=False)

    pd.DataFrame(
        [
            {
                "sample": "train",
                "n": train_model_df.shape[0],
                "mse": train_metrics["mse"],
                "rmse": train_metrics["rmse"],
                "mae": train_metrics["mae"],
            },
            {
                "sample": "test",
                "n": test_model_df.shape[0],
                "mse": test_metrics["mse"],
                "rmse": test_metrics["rmse"],
                "mae": test_metrics["mae"],
            },
            {
                "sample": "cv_best",
                "n": train_model_df.shape[0],
                "mse": float(np.min(fitted_lasso.mse_path_.mean(axis=1))),
                "rmse": float(np.sqrt(np.min(fitted_lasso.mse_path_.mean(axis=1)))),
                "mae": np.nan,
            },
        ]
    ).to_csv(metrics_path, index=False)

    pd.DataFrame(
        {
            "actual": y_test.values,
            "predicted": test_predictions,
            "error": y_test.values - test_predictions,
        }
    ).to_csv(predictions_path, index=False)

    cv_results.to_csv(cv_path_matrix, index=False)

    print("Lasso estimated on training data.")
    print("Training observations used: {0}".format(train_model_df.shape[0]))
    print("Test observations used: {0}".format(test_model_df.shape[0]))
    print("Lag depth used: {0}".format(lag_depth))
    print("Chosen alpha: {0:.6f}".format(fitted_lasso.alpha_))
    print("Non-zero coefficients: {0}".format(coefficient_table.shape[0]))
    print("Train MSE: {0:.4f}".format(train_metrics["mse"]))
    print("Train RMSE: {0:.4f}".format(train_metrics["rmse"]))
    print("Train MAE: {0:.4f}".format(train_metrics["mae"]))
    print("CV best MSE: {0:.4f}".format(float(np.min(fitted_lasso.mse_path_.mean(axis=1)))))
    print("Test MSE: {0:.4f}".format(test_metrics["mse"]))
    print("Test RMSE: {0:.4f}".format(test_metrics["rmse"]))
    print("Test MAE: {0:.4f}".format(test_metrics["mae"]))
    print("Saved summary to: {0}".format(summary_path))
    print("Saved coefficients to: {0}".format(coeffs_path))
    print("Saved performance metrics to: {0}".format(metrics_path))
    print("Saved cross-validation metrics to: {0}".format(cv_path_matrix))
    print("Saved test predictions to: {0}".format(predictions_path))


if __name__ == "__main__":
    main()
