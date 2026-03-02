import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import SelectFromModel
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LassoCV, LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA_PATH = Path("data/processed/modeling_dataset.parquet")

TARGET_COL = "NET IRR (%)"
VINTAGE_COL = "VINTAGE / INCEPTION YEAR"

# You asked to exclude these features
DROP_COLS = [
    "ICE_BofA_US",
    "ICE_BofA_EU",
    "3M_US_TBILL",
    "3M_EU_TBILL",
    "3M_GER_TBILL",
    "Inflation_US",
    "Inflation_EU",
]

# You asked to log-transform these (scale + experience counts)
LOG_NUM_COLS = [
    "FUND SIZE (USD MN)",
    "FUND MANAGER TOTAL AUM (USD MN)",
    "FUND NUMBER (OVERALL)",
    "FUND NUMBER (SERIES)",
]

CATEGORICAL_COLS = [
    "STRATEGY",
    "GEOGRAPHIC FOCUS",
    "COUNTRY",
    "REGION",
]

MULTILABEL_COL = "CORE INDUSTRIES"


class IndustryMultiLabelBinarizer(BaseEstimator, TransformerMixin):
    """
    Turns a single column like:
      "Technology, Healthcare"
    into multiple binary columns.

    Works inside sklearn pipelines (expects numpy arrays).
    """

    def __init__(self, sep: str = ","):
        self.sep = sep
        self.classes_ = None

    def fit(self, X, y=None):
        try:
            s = self._to_series(X)
            tokens = s.apply(self._split_tokens)
            vocab = sorted({t for row in tokens for t in row})
            self.classes_ = np.array(vocab, dtype=object)
            return self
        except Exception as e:
            print(f"IndustryMultiLabelBinarizer.fit failed: {e}")
            raise

    def transform(self, X):
        try:
            s = self._to_series(X)
            tokens = s.apply(self._split_tokens)

            out = np.zeros((len(tokens), len(self.classes_)), dtype=float)
            class_to_idx = {c: i for i, c in enumerate(self.classes_)}

            for r, row_tokens in enumerate(tokens):
                for t in row_tokens:
                    idx = class_to_idx.get(t)
                    if idx is not None:
                        out[r, idx] = 1.0

            return out
        except Exception as e:
            print(f"IndustryMultiLabelBinarizer.transform failed: {e}")
            raise

    def get_feature_names_out(self, input_features=None):
        try:
            return np.array([f"{MULTILABEL_COL}__{c}" for c in self.classes_], dtype=object)
        except Exception:
            # fallback
            return None

    def _to_series(self, X):
        # X arrives as shape (n, 1) numpy array from ColumnTransformer
        if isinstance(X, pd.DataFrame):
            return X.iloc[:, 0].astype("string")
        if isinstance(X, pd.Series):
            return X.astype("string")
        arr = np.asarray(X)
        if arr.ndim == 2:
            arr = arr[:, 0]
        return pd.Series(arr, dtype="string")

    def _split_tokens(self, x):
        if x is None or pd.isna(x):
            return []
        parts = [p.strip() for p in str(x).split(self.sep)]
        parts = [p for p in parts if p != ""]
        return parts


def _winsorize_series(y: pd.Series, lower_q: float = 0.01, upper_q: float = 0.99) -> pd.Series:
    try:
        lo = y.quantile(lower_q)
        hi = y.quantile(upper_q)
        return y.clip(lower=lo, upper=hi)
    except Exception as e:
        print(f"Winsorization failed: {e}")
        raise


def _build_preprocessor(numeric_cols: list[str]) -> ColumnTransformer:
    try:
        # Split numeric into log and non-log sets
        log_cols = [c for c in numeric_cols if c in LOG_NUM_COLS]
        plain_cols = [c for c in numeric_cols if c not in LOG_NUM_COLS]

        numeric_log_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("log1p",  # safe for counts/positive scale (requires >= 0)
                 # if you ever have negative, you'll see it immediately
                 # (and we should handle it explicitly)
                 FunctionTransformerLog1p()),
                ("scaler", StandardScaler()),
            ]
        )

        numeric_plain_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )

        categorical_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]
        )

        industries_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("binarize", IndustryMultiLabelBinarizer(sep=",")),
            ]
        )

        preprocessor = ColumnTransformer(
            transformers=[
                ("num_log", numeric_log_pipe, log_cols),
                ("num", numeric_plain_pipe, plain_cols),
                ("cat", categorical_pipe, CATEGORICAL_COLS),
                ("industries", industries_pipe, [MULTILABEL_COL]),
            ],
            remainder="drop",
        )

        return preprocessor
    except Exception as e:
        print(f"Building preprocessor failed: {e}")
        raise


class FunctionTransformerLog1p(BaseEstimator, TransformerMixin):
    """log1p for numpy arrays, safe inside sklearn pipelines."""
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        try:
            X = np.asarray(X, dtype=float)
            if np.nanmin(X) < 0:
                raise ValueError("log1p transform received negative values. Fix data or change transform.")
            return np.log1p(X)
        except Exception as e:
            print(f"log1p transform failed: {e}")
            raise


@dataclass
class RegrResult:
    name: str
    cv_mse_mean: float
    cv_mse_sd: float
    cv_rmse_mean: float
    test_mse: float
    test_rmse: float
    test_r2: float


def _evaluate_regressor(name: str, model: Pipeline, X_train, y_train, X_test, y_test, cv) -> RegrResult:
    try:
        scoring = {
            "mse": "neg_mean_squared_error",
            "r2": "r2",
        }

        cv_res = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)

        cv_mse = -cv_res["test_mse"]
        cv_mse_mean = float(np.mean(cv_mse))
        cv_mse_sd = float(np.std(cv_mse))
        cv_rmse_mean = float(np.sqrt(cv_mse_mean))

        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        test_mse = float(mean_squared_error(y_test, preds))
        test_rmse = float(np.sqrt(test_mse))
        test_r2 = float(r2_score(y_test, preds))

        return RegrResult(
            name=name,
            cv_mse_mean=cv_mse_mean,
            cv_mse_sd=cv_mse_sd,
            cv_rmse_mean=cv_rmse_mean,
            test_mse=test_mse,
            test_rmse=test_rmse,
            test_r2=test_r2,
        )
    except Exception as e:
        print(f"_evaluate_regressor failed for '{name}': {e}")
        raise


def main() -> None:
    try:
        # Clean noisy sklearn warnings (your “ruins it for me” problem)
        warnings.filterwarnings("ignore", category=FutureWarning)
        warnings.filterwarnings("ignore", category=ConvergenceWarning)

        if not DATA_PATH.exists():
            raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

        df = pd.read_parquet(DATA_PATH)

        # Filter vintage year
        df = df[df[VINTAGE_COL] >= 1990].copy()

        # Fix experience logic: overall must be >= series
        if "FUND NUMBER (OVERALL)" in df.columns and "FUND NUMBER (SERIES)" in df.columns:
            mask = df["FUND NUMBER (OVERALL)"] < df["FUND NUMBER (SERIES)"]
            df.loc[mask, "FUND NUMBER (OVERALL)"] = df.loc[mask, "FUND NUMBER (SERIES)"]

        # Drop missing target
        df = df.dropna(subset=[TARGET_COL]).copy()

        # Drop the excluded macro features
        df = df.drop(columns=DROP_COLS, errors="ignore")

        # IMPORTANT: drop the rows where STRATEGY is missing (you had 1 NaN)
        df = df.dropna(subset=["STRATEGY"]).copy()

        y_raw = df[TARGET_COL].astype(float)

        # Outlier handling on target
        y = _winsorize_series(y_raw, lower_q=0.01, upper_q=0.99)

        print("\nTarget diagnostics (after vintage filter + target non-missing + outlier handling):")
        print(f"N: {len(y)}")
        print(f"Mean IRR: {y.mean():.4f}")
        print(f"Std IRR:  {y.std():.4f}")
        qs = {q: float(y.quantile(q)) for q in [0.01, 0.05, 0.5, 0.95, 0.99]}
        print(f"Quantiles: {qs}")
        print("Outlier method: winsorize at [1.00%, 99.00%]")

        X = df.drop(columns=[TARGET_COL]).copy()

        # Build numeric column list after exclusions
        numeric_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
        # Remove vintage from predictors (you usually don't want the ID-time variable as a predictor here)
        numeric_cols = [c for c in numeric_cols if c != VINTAGE_COL]

        preprocessor = _build_preprocessor(numeric_cols=numeric_cols)

        # Train/test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        cv = KFold(n_splits=5, shuffle=True, random_state=42)

        # 1) OLS
        ols = Pipeline(
            steps=[
                ("preprocess", preprocessor),
                ("model", LinearRegression()),
            ]
        )

        # 2) Lasso (CV tuned)
        lasso = Pipeline(
            steps=[
                ("preprocess", preprocessor),
                ("model", LassoCV(cv=cv, random_state=42, n_alphas=100, max_iter=10000)),
            ]
        )

        # Fit lasso once to get chosen alpha for post-lasso
        lasso.fit(X_train, y_train)
        best_alpha = float(lasso.named_steps["model"].alpha_)

        # 3) Post-Lasso OLS (select non-zero features from Lasso, then refit OLS)
        post_lasso = Pipeline(
            steps=[
                ("preprocess", preprocessor),
                ("select", SelectFromModel(Lasso(alpha=best_alpha, max_iter=10000), prefit=False)),
                ("model", LinearRegression()),
            ]
        )

        # 4) Random Forest
        from sklearn.ensemble import RandomForestRegressor

        rf = Pipeline(
            steps=[
                ("preprocess", preprocessor),
                ("model", RandomForestRegressor(
                    n_estimators=500,
                    random_state=42,
                    n_jobs=-1
                )),
            ]
        )

        results: list[RegrResult] = []

        print("\n" + "=" * 95)
        r1 = _evaluate_regressor("1) OLS (Linear Regression)", ols, X_train, y_train, X_test, y_test, cv)
        results.append(r1)
        print(f"{r1.name}")
        print(f"CV MSE:  {r1.cv_mse_mean:.4f} (sd {r1.cv_mse_sd:.4f})")
        print(f"CV RMSE: {r1.cv_rmse_mean:.4f}")
        print(f"TEST MSE:  {r1.test_mse:.4f}")
        print(f"TEST RMSE: {r1.test_rmse:.4f}")
        print(f"TEST R^2:  {r1.test_r2:.4f}")

        print("\n" + "=" * 95)
        r2 = _evaluate_regressor("2) Lasso (CV-tuned)", lasso, X_train, y_train, X_test, y_test, cv)
        results.append(r2)
        print(f"{r2.name}")
        print(f"Best alpha (lambda): {best_alpha:.6f}")
        print(f"CV MSE:  {r2.cv_mse_mean:.4f} (sd {r2.cv_mse_sd:.4f})")
        print(f"CV RMSE: {r2.cv_rmse_mean:.4f}")
        print(f"TEST MSE:  {r2.test_mse:.4f}")
        print(f"TEST RMSE: {r2.test_rmse:.4f}")
        print(f"TEST R^2:  {r2.test_r2:.4f}")

        print("\n" + "=" * 95)
        r3 = _evaluate_regressor("3) Post-Lasso OLS (refit on selected features)", post_lasso, X_train, y_train, X_test, y_test, cv)
        results.append(r3)
        print(f"{r3.name}")
        print(f"Using alpha from LassoCV: {best_alpha:.6f}")
        print(f"CV MSE:  {r3.cv_mse_mean:.4f} (sd {r3.cv_mse_sd:.4f})")
        print(f"CV RMSE: {r3.cv_rmse_mean:.4f}")
        print(f"TEST MSE:  {r3.test_mse:.4f}")
        print(f"TEST RMSE: {r3.test_rmse:.4f}")
        print(f"TEST R^2:  {r3.test_r2:.4f}")

        print("\n" + "=" * 95)
        r4 = _evaluate_regressor("4) Random Forest Regressor", rf, X_train, y_train, X_test, y_test, cv)
        results.append(r4)
        print(f"{r4.name}")
        print(f"CV MSE:  {r4.cv_mse_mean:.4f} (sd {r4.cv_mse_sd:.4f})")
        print(f"CV RMSE: {r4.cv_rmse_mean:.4f}")
        print(f"TEST MSE:  {r4.test_mse:.4f}")
        print(f"TEST RMSE: {r4.test_rmse:.4f}")
        print(f"TEST R^2:  {r4.test_r2:.4f}")

        print("\nDone.")

    except Exception as e:
        print(f"05_train_models_continuous failed: {e}")
        raise


if __name__ == "__main__":
    main()