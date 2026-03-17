from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.model_selection import KFold


TRAIN_PATH = Path("outputs/train_test/train_continuous.parquet")
TEST_PATH = Path("outputs/train_test/test_continuous.parquet")
LAG_SELECTION_PATH = Path("outputs/lag_tests_bic/ols_chosen_lag_depth.csv")
OUT_DIR = Path("outputs/ols")

TARGET_COL = "NET IRR (%)"
DEFAULT_LAG_DEPTH = 1
CV_FOLDS = 5
CV_RANDOM_STATE = 42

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


def _quote(name):
    return 'Q("{0}")'.format(name)


def _get_lag_depth():
    if not LAG_SELECTION_PATH.exists():
        return DEFAULT_LAG_DEPTH

    chosen = pd.read_csv(LAG_SELECTION_PATH)
    if "lag_depth" not in chosen.columns or chosen.empty:
        return DEFAULT_LAG_DEPTH

    return int(chosen.loc[0, "lag_depth"])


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


def _build_formula(target, log_controls, lag_depth):
    rhs_terms = []
    rhs_terms.extend(_quote(col) for col in log_controls)
    rhs_terms.extend(_quote(col) for col in LEVEL_CONTROLS)
    rhs_terms.extend("C({0})".format(_quote(col)) for col in CATEGORICAL_CONTROLS)
    rhs_terms.extend(_quote(col) for col in _lag_cols_for_depth(lag_depth))
    return "{0} ~ {1}".format(_quote(target), " + ".join(rhs_terms))


def _compute_performance_metrics(actual, predicted):
    errors = pd.to_numeric(actual, errors="coerce") - pd.to_numeric(predicted, errors="coerce")
    mse = float(np.mean(np.square(errors)))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(errors)))

    return {
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
    }


def _align_categorical_levels(train_df, test_df):
    train_out = train_df.copy()
    test_out = test_df.copy()

    for col in CATEGORICAL_CONTROLS:
        train_values = train_out[col].dropna().astype(str).tolist()
        test_values = test_out[col].dropna().astype(str).tolist()
        categories = sorted(set(train_values) | set(test_values))

        train_out[col] = pd.Categorical(train_out[col], categories=categories)
        test_out[col] = pd.Categorical(test_out[col], categories=categories)

    return train_out, test_out


def _prepare_model_data(df, lag_depth):
    lag_cols = _lag_cols_for_depth(lag_depth)

    _validate_columns(df, [TARGET_COL], "required")
    _validate_columns(df, LOG_NORMALIZED_CONTROLS, "normalized control")
    _validate_columns(df, LEVEL_CONTROLS, "level control")
    _validate_columns(df, CATEGORICAL_CONTROLS, "categorical control")
    _validate_columns(df, lag_cols, "lagged macro/PE")

    out, log_controls = _prepare_logged_controls(df)

    numeric_cols = [TARGET_COL] + LEVEL_CONTROLS + log_controls + lag_cols
    for col in numeric_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    required_cols = [TARGET_COL] + log_controls + LEVEL_CONTROLS + CATEGORICAL_CONTROLS + lag_cols
    out = out[required_cols].dropna().reset_index(drop=True)

    return out, log_controls


def _cross_validate_ols(model_df, log_controls, lag_depth, n_splits=CV_FOLDS):
    if model_df.shape[0] < n_splits:
        raise ValueError(
            "Not enough training observations for {0}-fold cross-validation.".format(n_splits)
        )

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=CV_RANDOM_STATE)
    rows = []

    for fold_no, (train_idx, val_idx) in enumerate(kf.split(model_df), start=1):
        fold_train = model_df.iloc[train_idx].copy().reset_index(drop=True)
        fold_val = model_df.iloc[val_idx].copy().reset_index(drop=True)

        fold_train, fold_val = _align_categorical_levels(fold_train, fold_val)
        formula = _build_formula(TARGET_COL, log_controls, lag_depth)
        fold_model = smf.ols(formula=formula, data=fold_train).fit()
        fold_pred = fold_model.predict(fold_val)
        fold_metrics = _compute_performance_metrics(fold_val[TARGET_COL], fold_pred)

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
    cv_mean = {
        "fold": "mean",
        "n_train": cv_results["n_train"].mean(),
        "n_validation": cv_results["n_validation"].mean(),
        "mse": cv_results["mse"].mean(),
        "rmse": cv_results["rmse"].mean(),
        "mae": cv_results["mae"].mean(),
    }

    return cv_results, cv_mean


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet(TRAIN_PATH)
    test_df = pd.read_parquet(TEST_PATH)
    lag_depth = _get_lag_depth()

    train_df, test_df = _align_categorical_levels(train_df, test_df)

    train_model_df, log_controls = _prepare_model_data(train_df, lag_depth)
    test_model_df, _ = _prepare_model_data(test_df, lag_depth)

    if train_model_df.empty:
        raise ValueError("No training observations left after preprocessing.")

    if test_model_df.empty:
        raise ValueError("No test observations left after preprocessing.")

    formula = _build_formula(TARGET_COL, log_controls, lag_depth)
    model = smf.ols(formula=formula, data=train_model_df).fit(cov_type="HC1")

    train_predictions = model.predict(train_model_df)
    test_predictions = model.predict(test_model_df)

    train_metrics = _compute_performance_metrics(train_model_df[TARGET_COL], train_predictions)
    test_metrics = _compute_performance_metrics(test_model_df[TARGET_COL], test_predictions)
    cv_results, cv_mean = _cross_validate_ols(train_model_df, log_controls, lag_depth)

    summary_path = OUT_DIR / "ols_summary.txt"
    coeffs_path = OUT_DIR / "ols_coefficients.csv"
    metrics_path = OUT_DIR / "ols_performance_metrics.csv"
    predictions_path = OUT_DIR / "ols_test_predictions.csv"
    cv_path = OUT_DIR / "ols_cross_validation_metrics.csv"

    with open(summary_path, "w", encoding="utf-8") as fh:
        fh.write("OLS fitted on training data and evaluated on test data\n\n")
        fh.write("Training observations used: {0}\n".format(int(model.nobs)))
        fh.write("Test observations used: {0}\n".format(test_model_df.shape[0]))
        fh.write("Lag depth used: {0}\n\n".format(lag_depth))
        fh.write("Train metrics\n")
        fh.write("MSE: {0:.6f}\n".format(train_metrics["mse"]))
        fh.write("RMSE: {0:.6f}\n".format(train_metrics["rmse"]))
        fh.write("MAE: {0:.6f}\n\n".format(train_metrics["mae"]))
        fh.write("Cross-validation metrics on training data\n")
        fh.write("CV folds: {0}\n".format(CV_FOLDS))
        fh.write("Mean MSE: {0:.6f}\n".format(cv_mean["mse"]))
        fh.write("Mean RMSE: {0:.6f}\n".format(cv_mean["rmse"]))
        fh.write("Mean MAE: {0:.6f}\n\n".format(cv_mean["mae"]))
        fh.write("Test metrics\n")
        fh.write("MSE: {0:.6f}\n".format(test_metrics["mse"]))
        fh.write("RMSE: {0:.6f}\n".format(test_metrics["rmse"]))
        fh.write("MAE: {0:.6f}\n\n".format(test_metrics["mae"]))
        fh.write(model.summary().as_text())

    pd.DataFrame(
        {
            "term": model.params.index,
            "coef": model.params.values,
            "std_err_hc1": model.bse.values,
            "t_value": model.tvalues.values,
            "p_value": model.pvalues.values,
        }
    ).to_csv(coeffs_path, index=False)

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
                "n": cv_mean["n_validation"],
                "mse": cv_mean["mse"],
                "rmse": cv_mean["rmse"],
                "mae": cv_mean["mae"],
            },
        ]
    ).to_csv(metrics_path, index=False)

    cv_results.to_csv(cv_path, index=False)

    pd.DataFrame(
        {
            "actual": test_model_df[TARGET_COL].values,
            "predicted": test_predictions.values,
            "error": test_model_df[TARGET_COL].values - test_predictions.values,
        }
    ).to_csv(predictions_path, index=False)

    print("OLS estimated on training data.")
    print("Training observations used: {0}".format(train_model_df.shape[0]))
    print("Test observations used: {0}".format(test_model_df.shape[0]))
    print("Lag depth used: {0}".format(lag_depth))
    print("Train MSE: {0:.4f}".format(train_metrics["mse"]))
    print("Train RMSE: {0:.4f}".format(train_metrics["rmse"]))
    print("Train MAE: {0:.4f}".format(train_metrics["mae"]))
    print("CV mean MSE: {0:.4f}".format(cv_mean["mse"]))
    print("CV mean RMSE: {0:.4f}".format(cv_mean["rmse"]))
    print("CV mean MAE: {0:.4f}".format(cv_mean["mae"]))
    print("Test MSE: {0:.4f}".format(test_metrics["mse"]))
    print("Test RMSE: {0:.4f}".format(test_metrics["rmse"]))
    print("Test MAE: {0:.4f}".format(test_metrics["mae"]))
    print("Saved summary to: {0}".format(summary_path))
    print("Saved coefficients to: {0}".format(coeffs_path))
    print("Saved performance metrics to: {0}".format(metrics_path))
    print("Saved cross-validation metrics to: {0}".format(cv_path))
    print("Saved test predictions to: {0}".format(predictions_path))


if __name__ == "__main__":
    main()
