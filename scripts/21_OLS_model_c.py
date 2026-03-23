from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TRAIN_PATH = Path("outputs/train_test/train_continuous.parquet")
TEST_PATH = Path("outputs/train_test/test_continuous.parquet")
LAG_SELECTION_PATH = Path("outputs/lag_tests_bic/ols_chosen_lag_depth.csv")
OUT_DIR = Path("outputs/ols_continuous_baseline")

TARGET_COL = "NET IRR (%)"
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


def _compute_metrics(actual, predicted):
    actual_num = pd.to_numeric(actual, errors="coerce")
    mse = float(mean_squared_error(actual_num, predicted))
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(actual_num, predicted))

    return {
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
    }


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

    _validate_columns(df, [TARGET_COL], "required")
    _validate_columns(df, LOG_NORMALIZED_CONTROLS, "normalized control")
    _validate_columns(df, LEVEL_CONTROLS, "level control")
    _validate_columns(df, CATEGORICAL_CONTROLS, "categorical control")
    _validate_columns(df, lag_cols, "lagged macro/PE")

    out, log_controls = _prepare_logged_controls(df)
    numeric_features = log_controls + LEVEL_CONTROLS + lag_cols
    feature_cols = numeric_features + CATEGORICAL_CONTROLS

    for col in [TARGET_COL] + numeric_features:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out = out[[TARGET_COL] + feature_cols].copy()
    out = out.dropna(subset=[TARGET_COL]).reset_index(drop=True)

    return out, numeric_features, feature_cols


def _build_preprocessor(numeric_features):
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                CATEGORICAL_CONTROLS,
            ),
        ]
    )


def _transform_features(preprocessor, x_df):
    transformed = preprocessor.transform(x_df)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    feature_names = preprocessor.get_feature_names_out()
    transformed_df = pd.DataFrame(transformed, columns=feature_names, index=x_df.index)
    transformed_df = sm.add_constant(transformed_df, has_constant="add")

    return transformed_df.astype(float)


def _fit_ols(train_df, test_df, numeric_features, feature_cols):
    preprocessor = _build_preprocessor(numeric_features)
    preprocessor.fit(train_df[feature_cols])

    x_train = _transform_features(preprocessor, train_df[feature_cols])
    x_test = _transform_features(preprocessor, test_df[feature_cols])
    y_train = train_df[TARGET_COL].astype(float)
    y_test = test_df[TARGET_COL].astype(float)

    model = sm.OLS(y_train, x_train).fit(cov_type="HC1")
    train_pred = model.predict(x_train)
    test_pred = model.predict(x_test)

    return {
        "model": model,
        "x_train": x_train,
        "x_test": x_test,
        "y_train": y_train,
        "y_test": y_test,
        "train_pred": train_pred,
        "test_pred": test_pred,
        "feature_names": x_train.columns,
    }


def _cross_validate_ols(model_df, numeric_features, feature_cols):
    if model_df.shape[0] < CV_FOLDS:
        raise ValueError("Not enough observations for {0}-fold CV.".format(CV_FOLDS))

    kf = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    rows = []

    for fold_no, (train_idx, val_idx) in enumerate(kf.split(model_df), start=1):
        fold_train = model_df.iloc[train_idx].copy().reset_index(drop=True)
        fold_val = model_df.iloc[val_idx].copy().reset_index(drop=True)

        fit = _fit_ols(fold_train, fold_val, numeric_features, feature_cols)
        fold_metrics = _compute_metrics(fit["y_test"], fit["test_pred"])

        rows.append(
            {
                "fold": fold_no,
                "n_train": fold_train.shape[0],
                "n_validation": fold_val.shape[0],
                "mse": fold_metrics["mse"],
                "rmse": fold_metrics["rmse"],
                "mae": fold_metrics["mae"],
            }
        )

    cv_results = pd.DataFrame(rows)
    cv_summary = {
        "mse": float(cv_results["mse"].mean()),
        "rmse": float(cv_results["rmse"].mean()),
        "mae": float(cv_results["mae"].mean()),
    }

    return cv_results, cv_summary


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet(TRAIN_PATH)
    test_df = pd.read_parquet(TEST_PATH)
    lag_depth = _get_lag_depth()

    train_model_df, numeric_features, feature_cols = _prepare_model_data(train_df, lag_depth)
    test_model_df, _, _ = _prepare_model_data(test_df, lag_depth)

    if train_model_df.empty:
        raise ValueError("No training observations left after preprocessing.")

    if test_model_df.empty:
        raise ValueError("No test observations left after preprocessing.")

    fit = _fit_ols(train_model_df, test_model_df, numeric_features, feature_cols)
    train_metrics = _compute_metrics(fit["y_train"], fit["train_pred"])
    test_metrics = _compute_metrics(fit["y_test"], fit["test_pred"])
    cv_results, cv_summary = _cross_validate_ols(train_model_df, numeric_features, feature_cols)

    model = fit["model"]
    coeff_table = pd.DataFrame(
        {
            "term": model.params.index,
            "coef": model.params.values,
            "std_err_hc1": model.bse.values,
            "t_value": model.tvalues.values,
            "p_value": model.pvalues.values,
        }
    )

    summary_path = OUT_DIR / "ols_c_summary.txt"
    coeffs_path = OUT_DIR / "ols_c_coefficients.csv"
    metrics_path = OUT_DIR / "ols_c_performance_metrics.csv"
    predictions_path = OUT_DIR / "ols_c_test_predictions.csv"
    cv_path = OUT_DIR / "ols_c_cross_validation_metrics.csv"

    with open(summary_path, "w", encoding="utf-8") as fh:
        fh.write("Continuous OLS with lasso-aligned preprocessing\n\n")
        fh.write("Training observations used: {0}\n".format(train_model_df.shape[0]))
        fh.write("Test observations used: {0}\n".format(test_model_df.shape[0]))
        fh.write("Lag depth used: {0}\n".format(lag_depth))
        fh.write("CV folds: {0}\n".format(CV_FOLDS))
        fh.write("Categorical handling: One-hot encoding with unknown-category protection\n")
        fh.write("Numeric handling: Median imputation + standardization\n\n")
        fh.write("Train metrics\n")
        fh.write("MSE: {0:.6f}\n".format(train_metrics["mse"]))
        fh.write("RMSE: {0:.6f}\n".format(train_metrics["rmse"]))
        fh.write("MAE: {0:.6f}\n\n".format(train_metrics["mae"]))
        fh.write("Cross-validation metrics on training data\n")
        fh.write("Mean MSE: {0:.6f}\n".format(cv_summary["mse"]))
        fh.write("Mean RMSE: {0:.6f}\n".format(cv_summary["rmse"]))
        fh.write("Mean MAE: {0:.6f}\n\n".format(cv_summary["mae"]))
        fh.write("Test metrics\n")
        fh.write("MSE: {0:.6f}\n".format(test_metrics["mse"]))
        fh.write("RMSE: {0:.6f}\n".format(test_metrics["rmse"]))
        fh.write("MAE: {0:.6f}\n\n".format(test_metrics["mae"]))
        fh.write(model.summary().as_text())

    coeff_table.to_csv(coeffs_path, index=False)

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
                "sample": "cv_mean",
                "n": train_model_df.shape[0] / CV_FOLDS,
                "mse": cv_summary["mse"],
                "rmse": cv_summary["rmse"],
                "mae": cv_summary["mae"],
            },
        ]
    ).to_csv(metrics_path, index=False)

    pd.DataFrame(
        {
            "actual": fit["y_test"].values,
            "predicted": fit["test_pred"].values,
            "error": fit["y_test"].values - fit["test_pred"].values,
        }
    ).to_csv(predictions_path, index=False)

    cv_results.to_csv(cv_path, index=False)

    print("Continuous OLS estimated on training data.")
    print("Training observations used: {0}".format(train_model_df.shape[0]))
    print("Test observations used: {0}".format(test_model_df.shape[0]))
    print("Lag depth used: {0}".format(lag_depth))
    print("Train MSE: {0:.4f}".format(train_metrics["mse"]))
    print("CV mean MSE: {0:.4f}".format(cv_summary["mse"]))
    print("Test MSE: {0:.4f}".format(test_metrics["mse"]))
    print("Saved summary to: {0}".format(summary_path))
    print("Saved coefficients to: {0}".format(coeffs_path))
    print("Saved performance metrics to: {0}".format(metrics_path))
    print("Saved cross-validation metrics to: {0}".format(cv_path))
    print("Saved test predictions to: {0}".format(predictions_path))


if __name__ == "__main__":
    main()
