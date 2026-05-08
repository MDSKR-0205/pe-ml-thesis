# Scripts Overview

This folder contains the reproducible thesis workflow, from environment setup
and dataset construction to exploratory analysis, binary model estimation,
holdout validation, robustness checks, and supporting diagnostics.

All scripts should be run from the project root using module syntax:

```bash
python -m scripts.<script_name>
```

Example:

```bash
python -m scripts.01_build
```

To run the full workflow in one go:

```bash
python -m scripts.run_pipeline
```

## Main Pipeline

The full pipeline runner executes the scripts in this order:

1. `00_setup_environment.py`
2. `01_build.py`
3. `02_align_region_variables.py`
4. `10_eda_target.py`
5. `11_generate_data_overview.py`
6. `12_eda_desc.py`
7. `13_eda_pe_market_hist.py`
8. `14_macro_timeseries_plots.py`
9. `15_lag_tests.py`
10. `20_train_test.py`
11. `21_logit_model_b.py`
12. `22_lasso_regularCV.py`
13. `23_XGBoost_regularCV.py`
14. `24_Diebold.py`
15. `30_test_validation.py`
16. `31_sensitivity_analysis.py`
17. `32_continuous_models.py`

The runner stops immediately if any script fails.

## Script Groups

### 00-02: Setup and Data Construction

- `00_setup_environment.py`: Installs the Python dependencies listed in `requirements.txt`.
- `01_build.py`: Builds the processed modeling dataset from the raw input files.
- `02_align_region_variables.py`: Creates region-aligned macroeconomic and private equity market variables and updates the processed modeling dataset.

### 10-15: Exploratory Analysis and Descriptive Outputs

- `10_eda_target.py`: Produces target-variable summary outputs used in thesis section 4.2.1.
- `11_generate_data_overview.py`: Produces descriptive tables for the thesis data overview section.
- `12_eda_desc.py`: Produces raw and `ln`-transformed histogram diagnostics for selected fund-level variables used in Appendix A.1.
- `13_eda_pe_market_hist.py`: Produces raw and log-difference time-series plots for private equity market variables used in Appendix A.2.
- `14_macro_timeseries_plots.py`: Produces time-series plots for macroeconomic variables used in Appendix A.3.
- `15_lag_tests.py`: Selects the lag depth for the continuous OLS benchmark analysis used in thesis section 4.2.4.

These scripts mainly support the thesis write-up, tables, figures, and data
diagnostics. They are not all required to estimate the final binary models.

### 20-24: Train/Test Split and Main Binary Models

- `20_train_test.py`: Creates the train and test datasets from the processed modeling dataset and defines the binary Net IRR target.
- `21_logit_model_b.py`: Estimates the baseline binary logistic regression model described in section 5.2.1 using lag depth 1.
- `22_lasso_regularCV.py`: Estimates the L1-penalized binary logistic regression model described in section 5.2.2 using regular single-level cross-validation.
- `23_XGBoost_regularCV.py`: Estimates the binary XGBoost model using regular single-level cross-validation.
- `24_Diebold.py`: Runs Diebold-Mariano-style predictive loss comparisons for the main model forecasts.

### 30-32: Holdout Validation and Robustness

- `30_test_validation.py`: Compares the trained binary models on the held-out test set.
- `31_sensitivity_analysis.py`: Re-estimates and compares the binary models under alternative false-positive and false-negative weighting schemes.
- `32_continuous_models.py`: Estimates continuous Net IRR robustness models using OLS, L1-penalized linear regression, and XGBoost regression; reports test-set MSE, MAE, and R2.

### Supporting and Experimental Scripts

- `99_preview_dataset.py`: Quick utility for previewing the processed Parquet modeling dataset.
- `run_pipeline.py`: Sequential runner for the full thesis script pipeline listed above.
- `XX_elasticnet_model_b.py`: Elastic net comparison used to assess whether L1 or L2 regularization was more appropriate for the classification model.

Files prefixed with `XX_` should generally be treated as supporting or
experimental scripts rather than part of the core pipeline.

## Minimal Binary Model Sequence

If you only want to reproduce the main binary model workflow, run:

```bash
python -m scripts.00_setup_environment
python -m scripts.01_build
python -m scripts.02_align_region_variables
python -m scripts.20_train_test
python -m scripts.21_logit_model_b
python -m scripts.22_lasso_regularCV
python -m scripts.23_XGBoost_regularCV
python -m scripts.30_test_validation
```

## Robustness Sequence

After the main binary models have been estimated, the robustness and comparison
scripts can be run with:

```bash
python -m scripts.24_Diebold
python -m scripts.31_sensitivity_analysis
python -m scripts.32_continuous_models
```

## Notes

- Run scripts from the repository root so relative paths resolve correctly.
- Most scripts assume that outputs from earlier scripts already exist.
- The `10`-`15` scripts are primarily for thesis tables, figures, and diagnostic analysis.
- `32_continuous_models.py` is intentionally isolated from the binary framework and does not change the processed dataset or binary model outputs.
