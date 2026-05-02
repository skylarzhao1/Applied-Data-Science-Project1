## Project 1 — Data Acquisition, Cleaning, EDA, Preprocessing & Feature Engineering

This repo contains an end-to-end, **reproducible** pipeline that:
- acquires data from **multiple sources** (local CSV + Yahoo Finance via `yfinance` + FRED macro series via `pandas-datareader`)
- cleans and standardizes formats / types / labels
- handles duplicates, outliers, and missing values
- performs EDA (summary tables + saved plots)
- performs preprocessing + feature engineering (returns, spreads, rolling vol, lags, scaling, encoding)

### Files
- `finance_economics_dataset.csv`: provided dataset (index-level + macro + forex; 2000–2008)
- `market_data.csv`: provided Yahoo-style OHLCV export for `DX-Y.NYB`, `TLT`, `^VIX` (2020–2023)
- `src/project1_pipeline.py`: main pipeline (run this)

### Quickstart

1) Create environment + install deps

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

2) Run pipeline

```bash
python src/project1_pipeline.py
```

### Outputs (generated)
- `data/raw/`:
  - copies of provided CSVs
  - downloaded `^IXIC` (and optionally FX) cached as CSV
- `data/processed/`:
  - `finance_panel_clean.csv` (cleaned version of `finance_economics_dataset.csv` with disallowed columns dropped)
  - `market_macro_features_daily.parquet` (final daily modeling table for 2020–2023 with OHLC, FX, macro, engineered features)
  - `market_macro_features_daily.csv` (same as parquet, for convenience)
- `reports/figures/`: EDA plots (png)

### Notes on “do not use” columns
Per project notes, the following fields from `finance_economics_dataset.csv` are **dropped**:
- `Bankruptcy Rate (%)`
- `Mergers & Acquisitions Deals`
- `Venture Capital Funding (Billion USD)`

Reason: daily frequency is not economically plausible / hard to interpret at daily level.

