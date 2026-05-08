# Private Equity Fund Performance Prediction

This repository contains the empirical code for a Master's thesis at Copenhagen
Business School on whether machine learning methods can help predict private
equity fund performance. The project builds a fund-level modeling dataset,
constructs macroeconomic and private equity market predictors, estimates the
main binary classification models, and produces the tables, figures, validation
results, and robustness checks used in the thesis.

The repository is intended to make the empirical workflow transparent and
reproducible for supervisors, examiners, and co-authors. Starting from the raw
Excel files in `data/raw/`, the pipeline can rebuild the processed dataset,
rerun the exploratory analysis, estimate the models, evaluate holdout
performance, and generate robustness outputs.

## Research Purpose

The thesis studies the prediction of private equity fund performance using
fund characteristics, macroeconomic variables, and private equity market
conditions observed around each fund's vintage year.

The main empirical framework is a binary classification problem:

- Target: whether a fund's `NET IRR (%)` exceeds the thesis threshold of 7.7%.
- Main models: baseline logistic regression, L1-penalized logistic regression,
  and XGBoost classification.
- Evaluation: five-fold cross-validation during training and final comparison
  on a held-out 20% test set.

The repository also includes robustness and supporting analyses:

- Lag-depth diagnostics for macroeconomic and market variables.
- Diebold-Mariano-style predictive loss comparisons.
- Sensitivity analysis under alternative false-positive and false-negative
  weighting schemes.
- Continuous Net IRR robustness models using OLS, L1-penalized linear
  regression, and XGBoost regression.

## Repository Structure

```text
pe-ml-thesis/
├── data/
│   ├── raw/                  # Raw Excel input files
│   └── processed/            # Generated processed modeling dataset
├── outputs/                  # Generated tables, figures, models, and diagnostics
├── scripts/                  # Reproducible workflow scripts
│   ├── 00_setup_environment.py
│   ├── 01_build.py
│   ├── 02_align_region_variables.py
│   ├── 10_eda_target.py
│   ├── 11_generate_data_overview.py
│   ├── 12_eda_desc.py
│   ├── 13_eda_pe_market_hist.py
│   ├── 14_macro_timeseries_plots.py
│   ├── 15_lag_tests.py
│   ├── 20_train_test.py
│   ├── 21_logit_model_b.py
│   ├── 22_lasso_regularCV.py
│   ├── 23_XGBoost_regularCV.py
│   ├── 24_Diebold.py
│   ├── 30_test_validation.py
│   ├── 31_sensitivity_analysis.py
│   ├── 32_continuous_models.py
│   ├── 99_preview_dataset.py
│   ├── XX_elasticnet_model_b.py
│   ├── run_pipeline.py
│   └── README.md
├── src/                      # Shared dataset-building and validation utilities
├── notebooks/                # Scratch exploration
├── requirements.txt
└── README.md
```

The script-specific README in `scripts/README.md` gives a more detailed
description of each script and the recommended run sequences.

## Required Input Data

The pipeline expects the following raw files in `data/raw/`:

- `Fund_data.xlsx`
- `Macro_data.xlsx`
- `PE_market_data.xlsx`

These files provide the fund-level observations, macroeconomic variables, and
private equity market variables used to construct the final modeling dataset.

The main generated dataset is:

```text
data/processed/modeling_dataset.parquet
```

Most downstream scripts assume this processed file already exists.

## How To Reproduce The Analysis

Run commands from the repository root.

1. Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. Install dependencies:

```bash
python -m scripts.00_setup_environment
```

3. Run the full empirical pipeline:

```bash
python -m scripts.run_pipeline
```

The full runner executes dataset construction, EDA outputs, train/test split,
model estimation, holdout validation, Diebold-Mariano comparison, sensitivity
analysis, and continuous robustness models. It stops immediately if any step
fails.

## Main Workflow

The empirical workflow is organized as follows:

1. Build the processed fund-level modeling dataset from raw Excel inputs.
2. Align macroeconomic and private equity market variables by vintage year and
   geographic region.
3. Generate descriptive statistics, target diagnostics, and time-series plots.
4. Create an 80/20 train/test split and define the binary Net IRR target.
5. Estimate the three main binary models:
   - baseline logistic regression,
   - L1-penalized logistic regression,
   - XGBoost classification.
6. Evaluate the trained models on the held-out test set.
7. Run robustness checks and supporting comparisons.

## Key Outputs

Generated outputs are written to `outputs/`. Important output groups include:

- `outputs/eda/`: descriptive tables and figures for the data section and appendices.
- `outputs/train_test/`: train/test datasets and target summary statistics.
- `outputs/logit_binary_baseline/`: baseline logistic regression outputs.
- `outputs/lasso_binary_regularCV/`: L1-logistic regression tuning, coefficients, and diagnostics.
- `outputs/xgboost_binary_regular_cv/`: XGBoost tuning, feature importance, and diagnostics.
- `outputs/test_validation/`: held-out test-set comparison of the main binary models.
- `outputs/sensitivity_analysis_tuned/`: sensitivity analysis under alternative weighting schemes.
- `outputs/diebold_mariano/`: predictive loss comparison outputs.
- `outputs/continuous_models/`: continuous Net IRR robustness results.

## Notes For Reviewers

- The scripts are designed to be run from the repository root using
  `python -m scripts.<script_name>`.
- The main binary model workflow is independent of the continuous robustness
  script; `32_continuous_models.py` does not alter the processed dataset or the
  binary model outputs.
- Files prefixed with `XX_` are supporting or experimental scripts, not part of
  the main pipeline.
- Because the models are estimated from scratch, running the full pipeline can
  take time, especially the XGBoost grid search and sensitivity analysis.

## Authors

Mads Sogaard Kristensen and Erik Sverker Nilsson  
MSc Applied Economics and Finance  
Copenhagen Business School
