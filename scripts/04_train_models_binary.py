from __future__ import annotations

import numpy as np
import pandas as pd

import warnings
warnings.filterwarnings("ignore")

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, MultiLabelBinarizer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate

from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, log_loss, confusion_matrix


# -------------------------
# Config
# -------------------------
TARGET_CONT = "NET IRR (%)"
VINTAGE_COL = "VINTAGE / INCEPTION YEAR"
MIN_VINTAGE = 1990

THRESHOLD = 8.0
MULTILABEL_COL = "CORE INDUSTRIES"

EXCLUDE_COLS = [
    "ICE_BoFA_US",
    "ICE_BoFA_EU",
    "3M_US_TBILL",
    "3M_EU_TBILL",
    "3M_GER_TBILL",
    "Inflation_US",
    "Inflation_EU",
]

LOG_COLS = [
    "FUND SIZE (USD MN)",
    "FUND MANAGER TOTAL AUM (USD MN)",
    "FUND NUMBER (OVERALL)",
    "FUND NUMBER (SERIES)",
]


def _apply_vintage_filter(df: pd.DataFrame) -> pd.DataFrame:
    try:
        if VINTAGE_COL not in df.columns:
            raise KeyError(f"Missing required column: {VINTAGE_COL}")
        df = df.copy()
        df[VINTAGE_COL] = pd.to_numeric(df[VINTAGE_COL], errors="coerce")
        return df[df[VINTAGE_COL] >= MIN_VINTAGE].copy()
    except Exception as e:
        print(f"_apply_vintage_filter failed: {e}")
        raise


def _apply_option_a_consistency(df: pd.DataFrame) -> pd.DataFrame:
    """
    If SERIES > OVERALL, set OVERALL = SERIES.
    """
    try:
        out = df.copy()
        s = "FUND NUMBER (SERIES)"
        o = "FUND NUMBER (OVERALL)"

        if s in out.columns and o in out.columns:
            out[s] = pd.to_numeric(out[s], errors="coerce")
            out[o] = pd.to_numeric(out[o], errors="coerce")
            mask = out[o] < out[s]
            out.loc[mask, o] = out.loc[mask, s]
        return out
    except Exception as e:
        print(f"_apply_option_a_consistency failed: {e}")
        raise


def _winsorize_target(df: pd.DataFrame, col: str, p_low: float = 0.01, p_high: float = 0.99) -> pd.DataFrame:
    """
    Winsorize target column at given percentiles.
    """
    try:
        out = df.copy()
        lo = out[col].quantile(p_low)
        hi = out[col].quantile(p_high)
        out[col] = out[col].clip(lower=lo, upper=hi)
        return out
    except Exception as e:
        print(f"_winsorize_target failed: {e}")
        raise


def _safe_log_transform(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """
    Applies log(1+x) to specified columns if present.
    """
    try:
        out = df.copy()
        for c in cols:
            if c in out.columns:
                out[c] = pd.to_numeric(out[c], errors="coerce")
                out[c] = np.log1p(out[c])
        return out
    except Exception as e:
        print(f"_safe_log_transform failed: {e}")
        raise


def _split_multilabel_column(df: pd.DataFrame, col: str, sep: str = ",") -> pd.DataFrame:
    """
    CORE INDUSTRIES like "Technology, Healthcare" -> multiple binary columns.
    """
    try:
        if col not in df.columns:
            return df

        labels = (
            df[col]
            .fillna("")
            .astype(str)
            .apply(lambda x: [t.strip() for t in x.split(sep) if t.strip()])
        )

        mlb = MultiLabelBinarizer()
        mat = mlb.fit_transform(labels)

        new_cols = [f"{col}__{c}" for c in mlb.classes_]
        out = df.drop(columns=[col]).copy()
        out[new_cols] = mat
        return out
    except Exception as e:
        print(f"_split_multilabel_column failed: {e}")
        raise


def _build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    try:
        num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
        cat_cols = X.select_dtypes(include=["object", "string"]).columns.tolist()

        return ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), num_cols),
                ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ]
        )
    except Exception as e:
        print(f"_build_preprocessor failed: {e}")
        raise


def _evaluate_classifier(name: str, model: Pipeline, X_train, y_train, X_test, y_test, cv) -> None:
    try:
        print("\n" + "=" * 88)
        print(name)

        # ----------------------------
        # CV ON TRAIN (EXPLICIT)
        # ----------------------------
        scoring = {"acc": "accuracy", "auc": "roc_auc", "neg_ll": "neg_log_loss"}
        cv_res = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)

        print(f"CV accuracy: {cv_res['test_acc'].mean():.3f} (sd {cv_res['test_acc'].std():.3f})")
        print(f"CV AUC:      {cv_res['test_auc'].mean():.3f} (sd {cv_res['test_auc'].std():.3f})")
        print(f"CV log-loss: {-cv_res['test_neg_ll'].mean():.3f} (sd {(-cv_res['test_neg_ll']).std():.3f})")

        # ----------------------------
        # FIT ON FULL TRAIN
        # ----------------------------
        model.fit(X_train, y_train)

        # ----------------------------
        # TEST EVALUATION (EXPLICIT)
        # ----------------------------
        pred = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]

        print(f"TEST accuracy: {accuracy_score(y_test, pred):.3f}")
        print(f"TEST AUC:      {roc_auc_score(y_test, proba):.3f}")
        print(f"TEST log-loss: {log_loss(y_test, proba):.3f}")
        print("TEST confusion matrix:\n", confusion_matrix(y_test, pred))

    except Exception as e:
        print(f"_evaluate_classifier failed for '{name}': {e}")
        raise


def main() -> None:
    try:
        df = pd.read_parquet("data/processed/modeling_dataset.parquet")

        # 1) Filter vintage >= 1990
        df = _apply_vintage_filter(df)

        # 2) Option A fix
        df = _apply_option_a_consistency(df)

        # 3) Drop missing target
        df = df.dropna(subset=[TARGET_CONT]).copy()

        # 3b) Winsorize target BEFORE creating binary y
        df = _winsorize_target(df, TARGET_CONT, p_low=0.01, p_high=0.99)

        # 3c) Keep your existing global dropna (unchanged) + create binary y
        df = df.dropna()
        df["y_bin"] = (df[TARGET_CONT] >= THRESHOLD).astype(int)

        # 4) Multi-label industries -> binary columns
        df = _split_multilabel_column(df, MULTILABEL_COL, sep=",")

        # 5) Log transforms
        df = _safe_log_transform(df, LOG_COLS)

        # 6) Build X/y and exclude macro columns
        X = df.drop(columns=[TARGET_CONT, "y_bin"], errors="ignore")
        y = df["y_bin"].astype(int)
        X = X.drop(columns=[c for c in EXCLUDE_COLS if c in X.columns])

        print(y.mean())

        # 7) Preprocessor
        preprocessor = _build_preprocessor(X)

        # 8) Train/test split (EXPLICIT)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=42, stratify=y
        )

        # 9) CV (EXPLICIT) on TRAIN only
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

        # Model 1: Baseline logistic
        baseline_logit = Pipeline(steps=[
            ("prep", preprocessor),
            ("model", LogisticRegression(max_iter=5000))
        ])
        _evaluate_classifier("1) Baseline Logistic Regression", baseline_logit, X_train, y_train, X_test, y_test, cv)

        # Model 2: Lasso logistic (CV-tuned)
        lasso_logit = Pipeline(steps=[
            ("prep", preprocessor),
            ("model", LogisticRegressionCV(
                penalty="l1",
                solver="saga",
                max_iter=5000,
                cv=cv,
                scoring="roc_auc",
                n_jobs=-1,
                refit=True
            ))
        ])
        _evaluate_classifier("2) Lasso Logistic (L1, CV-tuned)", lasso_logit, X_train, y_train, X_test, y_test, cv)

        # Model 3: Post-lasso logistic
        try:
            lasso_logit.fit(X_train, y_train)
            X_train_mat = lasso_logit.named_steps["prep"].fit_transform(X_train)
            X_test_mat = lasso_logit.named_steps["prep"].transform(X_test)

            coef = lasso_logit.named_steps["model"].coef_.ravel()
            selected_mask = np.abs(coef) > 1e-8

            X_train_sel = X_train_mat[:, selected_mask]
            X_test_sel = X_test_mat[:, selected_mask]

            post = LogisticRegression(max_iter=5000)

            cv_acc, cv_auc, cv_ll = [], [], []
            for tr_idx, va_idx in cv.split(X_train_sel, y_train):
                post.fit(X_train_sel[tr_idx], y_train.iloc[tr_idx])
                p = post.predict(X_train_sel[va_idx])
                pr = post.predict_proba(X_train_sel[va_idx])[:, 1]
                cv_acc.append(accuracy_score(y_train.iloc[va_idx], p))
                cv_auc.append(roc_auc_score(y_train.iloc[va_idx], pr))
                cv_ll.append(log_loss(y_train.iloc[va_idx], pr))

            print("\n" + "=" * 88)
            print("3) Post-Lasso Logistic (refit on selected features)")
            print(f"Selected features: {int(selected_mask.sum())}")
            print(f"CV accuracy: {np.mean(cv_acc):.3f} (sd {np.std(cv_acc):.3f})")
            print(f"CV AUC:      {np.mean(cv_auc):.3f} (sd {np.std(cv_auc):.3f})")
            print(f"CV log-loss: {np.mean(cv_ll):.3f} (sd {np.std(cv_ll):.3f})")

            post.fit(X_train_sel, y_train)
            pred = post.predict(X_test_sel)
            proba = post.predict_proba(X_test_sel)[:, 1]

            print(f"TEST accuracy: {accuracy_score(y_test, pred):.3f}")
            print(f"TEST AUC:      {roc_auc_score(y_test, proba):.3f}")
            print(f"TEST log-loss: {log_loss(y_test, proba):.3f}")
            print("TEST confusion matrix:\n", confusion_matrix(y_test, pred))

        except Exception as e:
            print(f"Post-Lasso step failed: {e}")
            raise

        # Model 4: Random Forest
        rf = Pipeline(steps=[
            ("prep", preprocessor),
            ("model", RandomForestClassifier(
                n_estimators=500,
                random_state=42,
                n_jobs=-1,
                min_samples_leaf=5
            ))
        ])
        _evaluate_classifier("4) Random Forest Classifier", rf, X_train, y_train, X_test, y_test, cv)

    except Exception as e:
        print(f"Binary training script failed: {e}")
        raise


if __name__ == "__main__":
    main()