# Scripts Overview

This folder contains the full thesis workflow, from environment setup and
dataset construction to exploratory analysis, model estimation, holdout test
validation, and sensitivity analysis.

All scripts are intended to be run from the project root using module syntax:

```bash
python -m scripts.<script_name>
```

Example:

```bash
python -m scripts.01_build
```

To run the full script pipeline in one go, use:

```bash
python -m scripts.run_pipeline
```

## Recommended Order

The main empirical pipeline is:

1. `00_setup_environment.py`
2. `01_build.py`
3. `02_align_region_variables.py`
4. `20_train_test.py`
5. `21_logit_model_b.py`
6. `22_lasso_regularCV.py`
7. `23_XGBoost_regularCV.py`
8. `30_test_validation.py`
9. `31_sensitivity_analysis.py`

This sequence installs dependencies, builds the modeling dataset, aligns the
region-specific explanatory variables, creates train/test splits, estimates
the main binary classification models, evaluates them on the held-out test
set, and runs the sensitivity analysis.

## Script Groups

### 00-02: Setup and Data Construction

- `00_setup_environment.py`: Installs the Python dependencies listed in `requirements.txt`.
- `01_build.py`: Builds the processed modeling dataset from the raw input files.
- `02_align_region_variables.py`: Creates region-aligned macroeconomic and private equity market variables and updates the processed modeling dataset.

### 10-15: Exploratory Data Analysis and Descriptive Outputs

- `10_eda_target.py`: Produces target-variable summary outputs used in thesis section 4.2.1.
- `11_generate_data_overview.py`: Produces the descriptive tables used in the thesis data overview section.
- `12_eda_desc.py`: Produces raw and `ln`-transformed histogram diagnostics for selected fund-level variables used in Appendix A.1.
- `13_eda_pe_market_hist.py`: Produces raw and log-difference time-series plots for private equity market variables used in Appendix A.2.
- `14_macro_timeseries_plots.py`: Produces time-series plots for macroeconomic variables used in Appendix A.3.
- `15_lag_tests.py`: Selects the lag depth for the OLS benchmark model used in thesis section 4.2.4.

These scripts support the thesis write-up and diagnostics, but they are not
all required to estimate the final binary classification models.

### 20-31: Train/Test Split, Main Models, and Evaluation

- `20_train_test.py`: Creates the train and test datasets from the processed modeling dataset.
- `21_logit_model_b.py`: Estimates the baseline binary logistic regression model described in section 5.2.1.
- `22_lasso_regularCV.py`: Estimates the L1-penalized binary logistic regression model described in section 5.2.2 using regular single-level cross-validation.
- `23_XGBoost_regularCV.py`: Estimates the binary XGBoost model using regular single-level cross-validation.
- `30_test_validation.py`: Compares the trained models on the held-out test set.
- `31_sensitivity_analysis.py`: Re-estimates the models under alternative false-positive and false-negative weighting schemes and compares holdout-test performance.

### Supporting and Experimental Scripts

- `99_preview_dataset.py`: Quick utility for previewing the processed Parquet modeling dataset.
- `run_pipeline.py`: Sequential runner for the full thesis script pipeline from `00` through `31`, including the EDA scripts in the `10`-`15` range.
- `XX_elasticnet_model_b.py`: Elastic net comparison used to assess whether L1 or L2 regularization was more appropriate; this process is discussed in thesis section 5.2.2.

Files prefixed with `XX_` should generally be treated as supporting or
experimental scripts rather than part of the core pipeline.

## Minimal Run Sequence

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
python -m scripts.31_sensitivity_analysis
```

## Full Pipeline Runner

If you want to execute the entire script workflow in sequence, including the
EDA and descriptive scripts, run:

```bash
python -m scripts.run_pipeline
```

This runs:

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
14. `30_test_validation.py`
15. `31_sensitivity_analysis.py`

The runner stops immediately if any script fails.

## Notes

- Run scripts from the repository root so relative paths resolve correctly.
- Most scripts assume that earlier pipeline outputs already exist.
- The EDA scripts in the `10`-`15` range are mainly for thesis tables, figures,
  and diagnostic analysis.
