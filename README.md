# Private Equity Fund Performance - Machine Learning Thesis

This repository contains the data pipeline, exploratory analysis, model
estimation scripts, and evaluation code used in the Master's thesis on
predicting private equity fund performance using machine learning.

The project is organized so the thesis workflow can be reproduced from raw
input files through final model comparison and sensitivity analysis.

## Quick Start

1. Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

2. Install dependencies:

```bash
python -m scripts.00_setup_environment
```

3. Run the full pipeline:

```bash
python -m scripts.run_pipeline
```

## Project Structure

```text
pe-ml-thesis/
├── data/
│   ├── raw/                  # Input Excel files placed here manually
│   └── processed/            # Generated processed dataset
├── notebooks/
│   └── scratch.py            # Temporary exploration code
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
│   ├── 30_test_validation.py
│   ├── 31_sensitivity_analysis.py
│   ├── 99_preview_dataset.py
│   ├── XX_elasticnet_model_b.py
│   ├── run_pipeline.py
│   └── README.md
├── src/                      # Shared utility and dataset-building modules
│   ├── __init__.py
│   ├── build_dataset.py
│   ├── config.py
│   ├── io.py
│   ├── main.py
│   └── validate.py
├── requirements.txt
└── README.md
```

## Required Input Data

Place the following files in `data/raw/`:

- `Fund_data.xlsx`
- `Macro_data.xlsx`
- `PE_market_data.xlsx`

These raw files are included in the repository.

## Main Workflow

The core workflow is:

1. Set up the Python environment
2. Build the processed modeling dataset
3. Align region-specific macroeconomic and PE market variables
4. Produce EDA tables and figures
5. Create train and test datasets
6. Estimate the binary classification models
7. Compare the models on the held-out test set
8. Run sensitivity analysis

## Full Pipeline

To run the full script sequence in order:

```bash
python -m scripts.run_pipeline
```

This executes:

1. `scripts.00_setup_environment`
2. `scripts.01_build`
3. `scripts.02_align_region_variables`
4. `scripts.10_eda_target`
5. `scripts.11_generate_data_overview`
6. `scripts.12_eda_desc`
7. `scripts.13_eda_pe_market_hist`
8. `scripts.14_macro_timeseries_plots`
9. `scripts.15_lag_tests`
10. `scripts.20_train_test`
11. `scripts.21_logit_model_b`
12. `scripts.22_lasso_regularCV`
13. `scripts.23_XGBoost_regularCV`
14. `scripts.30_test_validation`
15. `scripts.31_sensitivity_analysis`

The pipeline stops immediately if any script fails.

## Manual Run Order

If you prefer to run the workflow step by step, use:

```bash
python -m scripts.00_setup_environment
python -m scripts.01_build
python -m scripts.02_align_region_variables
python -m scripts.10_eda_target
python -m scripts.11_generate_data_overview
python -m scripts.12_eda_desc
python -m scripts.13_eda_pe_market_hist
python -m scripts.14_macro_timeseries_plots
python -m scripts.15_lag_tests
python -m scripts.20_train_test
python -m scripts.21_logit_model_b
python -m scripts.22_lasso_regularCV
python -m scripts.23_XGBoost_regularCV
python -m scripts.30_test_validation
python -m scripts.31_sensitivity_analysis
```

## Script Categories

### Data Construction

- `00_setup_environment.py`: Installs dependencies from `requirements.txt`.
- `01_build.py`: Builds the processed modeling dataset.
- `02_align_region_variables.py`: Adds region-aligned macroeconomic and PE market variables.

### Exploratory Analysis and Thesis Outputs

- `10_eda_target.py`: Target-variable summary table and scatter plots used in thesis section 4.2.1.
- `11_generate_data_overview.py`: Descriptive tables for the thesis data overview section.
- `12_eda_desc.py`: Raw and `ln`-transformed histograms for fund-level variables used in Appendix A.1.
- `13_eda_pe_market_hist.py`: Raw and log-difference PE market time-series plots used in Appendix A.2.
- `14_macro_timeseries_plots.py`: Macroeconomic time-series plots used in Appendix A.3.
- `15_lag_tests.py`: Lag-depth selection for the OLS benchmark model used in thesis section 4.2.4.

### Model Estimation and Evaluation

- `20_train_test.py`: Creates the train/test split and target summary outputs.
- `21_logit_model_b.py`: Baseline binary logistic regression model described in thesis section 5.2.1.
- `22_lasso_regularCV.py`: L1-penalized binary logistic regression described in thesis section 5.2.2.
- `23_XGBoost_regularCV.py`: Binary XGBoost model estimated with regular single-level cross-validation.
- `30_test_validation.py`: Holdout test evaluation across the trained models.
- `31_sensitivity_analysis.py`: Sensitivity analysis under alternative FP/FN weighting schemes.

### Supporting Scripts

- `99_preview_dataset.py`: Quick preview of the processed Parquet dataset.
- `XX_elasticnet_model_b.py`: Elastic net comparison used to assess whether L1 or L2 regularization was more appropriate for the classification model.

## Main Dataset

The main processed dataset used throughout the project is:

```text
data/processed/modeling_dataset.parquet
```

Most scripts assume this file already exists.

## Notes

- Run commands from the repository root.
- Many scripts depend on outputs created by earlier scripts.
- The `scripts/README.md` file contains a script-focused overview of the same pipeline.

## Author

Mads Sogaard Kristensen and Erik Sverker Nilsson  
MSc Applied Economics and Finance  
Copenhagen Business School
