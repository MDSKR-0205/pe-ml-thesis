# Private Equity Fund Performance – Machine Learning Thesis

This repository contains the full data pipeline and analysis code for the Master's thesis on predicting private equity fund performance using machine learning.

The project is structured so that another user can reproduce all results by placing the raw datasets in the correct folder and running the scripts in the specified order.

## Quick start

1. Create and activate a virtual environment

```
python3 -m venv .venv
source .venv/bin/activate
```

2. Install required Python packages

```
python -m scripts.00_setup_environment
```

3. Run the data pipeline

```
python -m scripts.01_build
python -m scripts.02_align_region_variables
python -m scripts.03_add_fee_variables
python -m scripts.04_generate_data_overview
```

---

# Project Structure

```
pe-ml-thesis/

├── data/
│   ├── raw/                # Original input datasets
│   └── processed/          # Final modeling dataset (generated)

├── notebooks/
│   └── scratch.py          # Temporary exploration code

├── outputs/
│   ├── eda/                # Figures and tables used in the thesis
│   └── models/             # Model outputs

├── scripts/                # Reproducible pipeline scripts
│
│   01_build.py
│   02_align_region_variables.py
│   03_add_fee_variables.py
│   04_generate_data_overview.py
│
│   10_eda_target.py
│   11_eda_desc.py
│   12_eda_table.py
│   13_eda_pe_market_hist.py
│   14_macro_timeseries_plots.py
│   15_lag_tests.py
│
│   99_preview_dataset.py

├── src/                    # Reusable project modules
│   build_dataset.py
│   add_fee_variables.py
│   config.py
│   io.py
│   validate.py

└── README.md
```

---

# Required Input Data

Place the following files inside:

```
data/raw/
```

Required datasets:

- `Fund_data.xlsx`
- `Macro_data.xlsx`
- `PE_market_data.xlsx`
- `PE_anonymized_data.xlsx`

These files are not included in the repository.

---

# Full Reproducible Pipeline

Run the scripts in the following order.

## 1. Build base dataset

```
python -m scripts.01_build
```

Creates:

```
data/processed/modeling_dataset.parquet
```

---

## 2. Align macro and PE market variables to fund region

```
python -m scripts.02_align_region_variables
```

Creates region‑aligned variables such as:

- `REAL_GDP_GROWTH_region`
- `Inflation_region`
- `Bond_yield_region`
- `Deal_count_region`

---

## 3. Add management fee and carry variables

```
python -m scripts.03_add_fee_variables
```

Adds:

- `mgmt_fee`
- `carry`

These are constructed from an anonymized dataset using average values by:

```
STRATEGY × REGION
```

---

## 4. Generate descriptive statistics table

```
python -m scripts.04_generate_data_overview
```

Creates:

```
outputs/eda/tables/table_4_4_data_overview.tex
```

This table is used in the thesis Data Overview section.

---

# Optional Exploratory Analysis

These scripts generate additional diagnostics and figures.

```
python -m scripts.10_eda_target
python -m scripts.11_eda_desc
python -m scripts.13_eda_pe_market_hist
python -m scripts.14_macro_timeseries_plots
python -m scripts.15_lag_tests
```

---

# Dataset Preview Tool

To quickly inspect the dataset:

```
python -m scripts.99_preview_dataset
```

This prints:

- dataset shape
- column names
- missing values
- aligned variables
- sample rows

---

# Key Output File

The main dataset used throughout the project is:

```
data/processed/modeling_dataset.parquet
```

All scripts operate on this dataset.

---

# Environment Setup

This project uses a `requirements.txt` file to define all required Python packages.

Create and activate a virtual environment:

```
python3 -m venv .venv
source .venv/bin/activate
```

Then install all dependencies automatically using the setup script:

```
python -m scripts.00_setup_environment
```

The script reads `requirements.txt` and installs all required packages using pip.

---

# Replication

To fully reproduce the thesis results:

1. Place raw data files in `data/raw/`
2. Run scripts **01–04 in order**
3. Run optional EDA scripts if desired

All tables and figures will be generated in the `outputs/` folder.

---

# Author

Mads Søgaard Kristensen & Erik Sverker Nilsson
MSc Applied Economics & Finance
Copenhagen Business School

Master's Thesis Project