"""
32_continuous_models.py

Robustness check for the thesis binary classification models using the
continuous Net IRR (%) target. The script builds an independent 80/20
train/test split from the processed modeling dataset, estimates continuous
analogues of the baseline logit, L1-logit, and XGBoost models, and exports a
compact performance table.

The continuous analogues are:

    Binary logit baseline      -> OLS linear regression
    L1-logistic regression     -> L1-penalized linear regression (LassoCV)
    Binary XGBoost classifier  -> XGBoost regressor

Run from terminal:

    python -m scripts.32_continuous_models
"""

from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Lasso, LassoCV, LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor


DATA_PATH = Path("data/processed/modeling_dataset.parquet")
OUT_DIR = Path("outputs/continuous_models")

TARGET_COL = "NET IRR (%)"
VINTAGE_COL = "Vintage Year"
MIN_VINTAGE = 1993
TEST_SIZE = 0.2
RANDOM_STATE = 42
CV_FOLDS = 5
LAG_DEPTH = 1
N_JOBS = 1

LASSO_ALPHAS = np.logspace(-3, 3, 20)

XGB_PARAM_GRID = {
    "n_estimators": [100, 300],
    "max_depth": [2, 4],
    "learning_rate": [0.05, 0.1],
    "reg_lambda": [1.0, 3.0],
    "colsample_bytree": [0.7, 1.0],
}

NORMALIZED_CONTROLS = [
    "FUND SIZE_NORMALIZED",
    "FUND MANAGER TOTAL AUM_NORMALIZED",
    "FUND OVERALL_NORMALIZED",
    "FUND SERIES_NORMALIZED",
]

LINEAR_LEVEL_CONTROLS = [
    "MGMT fee",
    "Carried interest",
]

LINEAR_CATEGORICAL_CONTROLS = [
    "STRATEGY",
    "Primary industry",
    "Secondary industry",
    "GEOGRAPHIC FOCUS",
    "COUNTRY",
    "Geographic diversification",
    "Industry diversification",
]

XGB_LEVEL_CONTROLS = [
    "MGMT fee",
    "Carried interest",
    "Geographic diversification",
    "Industry diversification",
]

XGB_CATEGORICAL_CONTROLS = [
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


def _lag_cols_for_depth(depth):
    cols = []
    for base in LAGGED_BASE_VARS:
        for lag in range(1, depth + 1):
            cols.append("{0}_lag{1}".format(base, lag))
    return cols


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


def _load_and_split_data():
    df = pd.read_parquet(DATA_PATH)
    _validate_columns(df, [TARGET_COL, VINTAGE_COL], "required")

    out = df.copy()
    out[VINTAGE_COL] = pd.to_numeric(out[VINTAGE_COL], errors="coerce")
    out[TARGET_COL] = pd.to_numeric(out[TARGET_COL], errors="coerce")
    out = out[out[VINTAGE_COL] >= MIN_VINTAGE].copy()
    out = out.dropna(subset=[TARGET_COL]).reset_index(drop=True)

    if out.empty:
        raise ValueError("No observations left after filtering the dataset.")

    train_df, test_df = train_test_split(
        out,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        shuffle=True,
    )

    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def _prepare_linear_data(df, lag_cols):
    required_cols = [TARGET_COL] + NORMALIZED_CONTROLS + LINEAR_LEVEL_CONTROLS + LINEAR_CATEGORICAL_CONTROLS + lag_cols
    _validate_columns(df, required_cols, "linear model")

    out = df.copy()
    numeric_features = NORMALIZED_CONTROLS + LINEAR_LEVEL_CONTROLS + lag_cols
    feature_cols = numeric_features + LINEAR_CATEGORICAL_CONTROLS

    for col in [TARGET_COL] + numeric_features:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    for col in NORMALIZED_CONTROLS:
        out[col] = np.log(out[col])

    out = out[[TARGET_COL] + feature_cols].copy()
    rows_before_dropna = out.shape[0]
    out = out.dropna().reset_index(drop=True)

    prep_info = {
        "rows_before_dropna": int(rows_before_dropna),
        "rows_after_dropna": int(out.shape[0]),
        "rows_dropped_dropna": int(rows_before_dropna - out.shape[0]),
    }

    return out, numeric_features, feature_cols, prep_info


def _prepare_xgb_data(df, lag_cols):
    required_cols = [TARGET_COL] + NORMALIZED_CONTROLS + XGB_LEVEL_CONTROLS + XGB_CATEGORICAL_CONTROLS + lag_cols
    _validate_columns(df, required_cols, "XGBoost model")

    out = df.copy()
    numeric_features = NORMALIZED_CONTROLS + XGB_LEVEL_CONTROLS + lag_cols
    feature_cols = numeric_features + XGB_CATEGORICAL_CONTROLS

    for col in [TARGET_COL] + numeric_features:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    for col in NORMALIZED_CONTROLS:
        out[col] = np.log(out[col])

    out = out[[TARGET_COL] + feature_cols].copy()
    rows_before_dropna = out.shape[0]
    out = out.dropna(subset=[TARGET_COL]).reset_index(drop=True)

    for col in XGB_CATEGORICAL_CONTROLS:
        out[col] = out[col].astype("category")

    prep_info = {
        "rows_before_dropna": int(rows_before_dropna),
        "rows_after_dropna": int(out.shape[0]),
        "rows_dropped_dropna": int(rows_before_dropna - out.shape[0]),
    }

    return out, numeric_features, feature_cols, prep_info


def _build_linear_preprocessor(numeric_features):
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
                LINEAR_CATEGORICAL_CONTROLS,
            ),
        ]
    )


def _build_ols_pipeline(numeric_features):
    return Pipeline(
        steps=[
            ("preprocessor", _build_linear_preprocessor(numeric_features)),
            ("model", LinearRegression()),
        ]
    )


def _build_lasso_cv_pipeline(numeric_features, cv_splits):
    return Pipeline(
        steps=[
            ("preprocessor", _build_linear_preprocessor(numeric_features)),
            (
                "model",
                LassoCV(
                    alphas=LASSO_ALPHAS,
                    cv=cv_splits,
                    max_iter=50000,
                    random_state=RANDOM_STATE,
                    n_jobs=N_JOBS,
                ),
            ),
        ]
    )


def _build_lasso_pipeline(numeric_features, alpha):
    return Pipeline(
        steps=[
            ("preprocessor", _build_linear_preprocessor(numeric_features)),
            (
                "model",
                Lasso(
                    alpha=alpha,
                    max_iter=50000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def _build_xgb_model():
    return XGBRegressor(
        min_child_weight=1,
        gamma=0.0,
        reg_alpha=0.0,
        subsample=1.0,
        objective="reg:squarederror",
        eval_metric="rmse",
        enable_categorical=True,
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=1,
    )


def _metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return {
        "mse": float(mse),
        "mae": float(mae),
        "r2": float(r2),
    }


def _cv_predictions(model, X, y, cv_splits):
    return cross_val_predict(model, X, y, cv=cv_splits, n_jobs=N_JOBS)


def _make_cv_splits(model_df):
    if model_df.shape[0] < CV_FOLDS:
        raise ValueError("Not enough training observations for {0}-fold cross-validation.".format(CV_FOLDS))

    splitter = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    return list(splitter.split(model_df))


def _fit_ols(train_df, test_df, lag_cols):
    train_model_df, numeric_features, feature_cols, train_prep = _prepare_linear_data(train_df, lag_cols)
    test_model_df, _, _, test_prep = _prepare_linear_data(test_df, lag_cols)
    cv_splits = _make_cv_splits(train_model_df)

    X_train = train_model_df[feature_cols]
    y_train = train_model_df[TARGET_COL]
    X_test = test_model_df[feature_cols]
    y_test = test_model_df[TARGET_COL]

    model = _build_ols_pipeline(numeric_features)
    oof_pred = _cv_predictions(model, X_train, y_train, cv_splits)
    cv_metrics = _metrics(y_train, oof_pred)

    model.fit(X_train, y_train)
    test_pred = model.predict(X_test)
    test_metrics = _metrics(y_test, test_pred)

    return {
        "model_label": "OLS linear regression",
        "model_key": "ols",
        "model": model,
        "train_df": train_model_df,
        "test_df": test_model_df,
        "feature_cols": feature_cols,
        "train_predictions": oof_pred,
        "test_predictions": test_pred,
        "cv_metrics": cv_metrics,
        "test_metrics": test_metrics,
        "best_params": {"lag_depth": LAG_DEPTH},
        "prep": {"train": train_prep, "test": test_prep},
    }


def _fit_lasso(train_df, test_df, lag_cols):
    train_model_df, numeric_features, feature_cols, train_prep = _prepare_linear_data(train_df, lag_cols)
    test_model_df, _, _, test_prep = _prepare_linear_data(test_df, lag_cols)
    cv_splits = _make_cv_splits(train_model_df)

    X_train = train_model_df[feature_cols]
    y_train = train_model_df[TARGET_COL]
    X_test = test_model_df[feature_cols]
    y_test = test_model_df[TARGET_COL]

    cv_model = _build_lasso_cv_pipeline(numeric_features, cv_splits)
    cv_model.fit(X_train, y_train)
    fitted_lasso_cv = cv_model.named_steps["model"]
    chosen_alpha = float(fitted_lasso_cv.alpha_)

    if np.max(fitted_lasso_cv.n_iter_) >= fitted_lasso_cv.max_iter:
        warnings.warn("LASSO solver hit max_iter - consider increasing it.", UserWarning)

    fixed_model = _build_lasso_pipeline(numeric_features, chosen_alpha)
    oof_pred = _cv_predictions(fixed_model, X_train, y_train, cv_splits)
    cv_metrics = _metrics(y_train, oof_pred)

    final_model = _build_lasso_pipeline(numeric_features, chosen_alpha)
    final_model.fit(X_train, y_train)
    test_pred = final_model.predict(X_test)
    test_metrics = _metrics(y_test, test_pred)

    feature_names = final_model.named_steps["preprocessor"].get_feature_names_out()
    coefs = final_model.named_steps["model"].coef_
    coefficient_table = pd.DataFrame({"term": feature_names, "coef": coefs})
    coefficient_table = coefficient_table[coefficient_table["coef"] != 0].copy()
    coefficient_table["abs_coef"] = coefficient_table["coef"].abs()
    coefficient_table = coefficient_table.sort_values("abs_coef", ascending=False).drop(columns=["abs_coef"])

    tuning_results = pd.DataFrame(
        {
            "alpha": fitted_lasso_cv.alphas_,
            "mean_cv_mse": fitted_lasso_cv.mse_path_.mean(axis=1),
            "std_cv_mse": fitted_lasso_cv.mse_path_.std(axis=1),
        }
    )

    return {
        "model_label": "L1 linear regression",
        "model_key": "lasso",
        "model": final_model,
        "train_df": train_model_df,
        "test_df": test_model_df,
        "feature_cols": feature_cols,
        "train_predictions": oof_pred,
        "test_predictions": test_pred,
        "cv_metrics": cv_metrics,
        "test_metrics": test_metrics,
        "best_params": {"alpha": chosen_alpha, "lags": "all available"},
        "prep": {"train": train_prep, "test": test_prep},
        "coefficient_table": coefficient_table,
        "tuning_results": tuning_results,
    }


def _fit_xgboost(train_df, test_df, lag_cols):
    train_model_df, _, feature_cols, train_prep = _prepare_xgb_data(train_df, lag_cols)
    test_model_df, _, _, test_prep = _prepare_xgb_data(test_df, lag_cols)
    cv_splits = _make_cv_splits(train_model_df)

    X_train = train_model_df[feature_cols]
    y_train = train_model_df[TARGET_COL]
    X_test = test_model_df[feature_cols]
    y_test = test_model_df[TARGET_COL]

    gs = GridSearchCV(
        estimator=_build_xgb_model(),
        param_grid=XGB_PARAM_GRID,
        scoring="neg_mean_squared_error",
        cv=cv_splits,
        n_jobs=N_JOBS,
        refit=True,
    )
    gs.fit(X_train, y_train)

    fixed_model = _build_xgb_model()
    fixed_model.set_params(**gs.best_params_)
    oof_pred = _cv_predictions(fixed_model, X_train, y_train, cv_splits)
    cv_metrics = _metrics(y_train, oof_pred)

    model = gs.best_estimator_
    test_pred = model.predict(X_test)
    test_metrics = _metrics(y_test, test_pred)

    importance_table = pd.DataFrame(
        {
            "term": feature_cols,
            "importance": model.feature_importances_,
        }
    ).sort_values("importance", ascending=False)

    tuning_results = pd.DataFrame(gs.cv_results_)

    return {
        "model_label": "XGBoost regression",
        "model_key": "xgboost",
        "model": model,
        "train_df": train_model_df,
        "test_df": test_model_df,
        "feature_cols": feature_cols,
        "train_predictions": oof_pred,
        "test_predictions": test_pred,
        "cv_metrics": cv_metrics,
        "test_metrics": test_metrics,
        "best_params": {**gs.best_params_, "lags": "all available"},
        "prep": {"train": train_prep, "test": test_prep},
        "importance_table": importance_table,
        "tuning_results": tuning_results,
        "best_cv_mse_gridsearch": float(-gs.best_score_),
    }


def _write_predictions(result, out_dir):
    test_path = out_dir / "{0}_test_predictions.csv".format(result["model_key"])

    pd.DataFrame(
        {
            "actual_net_irr_pct": result["test_df"][TARGET_COL].values,
            "predicted_net_irr_pct_test": result["test_predictions"],
        }
    ).to_csv(test_path, index=False)


def _format_table_for_latex(summary_df):
    table = summary_df[
        [
            "model",
            "test_mse",
            "test_mae",
            "test_r2",
        ]
    ].copy()
    rename = {
        "model": "Model",
        "test_mse": "Test MSE",
        "test_mae": "Test MAE",
        "test_r2": "Test R2",
    }
    return table.rename(columns=rename).to_latex(index=False, float_format="%.3f")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train_df, test_df = _load_and_split_data()
    ols_lag_cols = _lag_cols_for_depth(LAG_DEPTH)
    all_lag_cols = _get_existing_lag_cols(train_df)
    if not all_lag_cols:
        raise KeyError("No lagged macro/PE columns were found in the loaded dataset.")

    results = [
        _fit_ols(train_df, test_df, ols_lag_cols),
        _fit_lasso(train_df, test_df, all_lag_cols),
        _fit_xgboost(train_df, test_df, all_lag_cols),
    ]

    summary_rows = []
    for result in results:
        summary_rows.append(
            {
                "model": result["model_label"],
                "n_train": result["train_df"].shape[0],
                "n_test": result["test_df"].shape[0],
                "test_mse": result["test_metrics"]["mse"],
                "test_mae": result["test_metrics"]["mae"],
                "test_r2": result["test_metrics"]["r2"],
                "best_params": result["best_params"],
            }
        )

        joblib.dump(result["model"], OUT_DIR / "{0}_continuous_model.joblib".format(result["model_key"]))
        _write_predictions(result, OUT_DIR)

        if "coefficient_table" in result:
            result["coefficient_table"].to_csv(
                OUT_DIR / "{0}_continuous_coefficients.csv".format(result["model_key"]),
                index=False,
            )
        if "importance_table" in result:
            result["importance_table"].to_csv(
                OUT_DIR / "{0}_continuous_feature_importance.csv".format(result["model_key"]),
                index=False,
            )
        if "tuning_results" in result:
            result["tuning_results"].to_csv(
                OUT_DIR / "{0}_continuous_tuning_results.csv".format(result["model_key"]),
                index=False,
            )

    summary_df = pd.DataFrame(summary_rows)
    summary_path = OUT_DIR / "continuous_model_performance.csv"
    latex_path = OUT_DIR / "continuous_model_performance.tex"
    metadata_path = OUT_DIR / "continuous_model_summary.txt"

    summary_df.to_csv(summary_path, index=False)
    latex_path.write_text(_format_table_for_latex(summary_df), encoding="utf-8")

    with open(metadata_path, "w", encoding="utf-8") as fh:
        fh.write("Continuous robustness models\n\n")
        fh.write("Target: {0}\n".format(TARGET_COL))
        fh.write("Input dataset: {0}\n".format(DATA_PATH))
        fh.write("Minimum vintage year: {0}\n".format(MIN_VINTAGE))
        fh.write("Train/test split: {0:.0f}/{1:.0f}\n".format((1 - TEST_SIZE) * 100, TEST_SIZE * 100))
        fh.write("Random state: {0}\n".format(RANDOM_STATE))
        fh.write("CV folds: {0}\n".format(CV_FOLDS))
        fh.write("OLS lag depth: {0}\n".format(LAG_DEPTH))
        fh.write("L1 and XGBoost lag depth: all available lag columns\n")
        fh.write("XGBoost grid: compact robustness grid over the same hyperparameter families as script 23\n")
        fh.write("Performance output reports test-set MSE, MAE, and R2 only.\n")
        fh.write("No class weights or weighted classification losses are used because the target is continuous.\n\n")
        fh.write("Continuous analogues used:\n")
        fh.write("Binary logit baseline -> OLS linear regression\n")
        fh.write("L1-logistic regression -> L1-penalized linear regression (LassoCV)\n")
        fh.write("Binary XGBoost classifier -> XGBoost regressor\n\n")
        fh.write("Best parameters:\n")
        for row in summary_rows:
            fh.write("{0}: {1}\n".format(row["model"], row["best_params"]))

    print("Continuous robustness models complete.")
    print("Train observations before model-specific dropna: {0}".format(train_df.shape[0]))
    print("Test observations before model-specific dropna: {0}".format(test_df.shape[0]))
    print("Saved performance table to: {0}".format(summary_path))
    print(summary_df[["model", "test_mse", "test_mae", "test_r2"]].to_string(index=False))


if __name__ == "__main__":
    main()
