# Univariate Forecast Agent — Project Summary

## What This Project Is

You have built an **AI-powered univariate time series forecasting system**. It takes an Excel dataset containing time series data (e.g., monthly sales volumes per country), accepts a **natural language query** (e.g., *"Forecast France ice cream volume till Dec 2028"*), and automatically:

1. Parses the query to identify the target column(s) and forecast horizon
2. Runs diagnostics on the series (trend, seasonality, outliers, missing data)
3. Selects and runs the best statistical forecasting model(s)
4. Generates an Excel report with forecast tables and confidence intervals
5. Optionally produces backtest/forecast charts and a plain-English explanation

The system is exposed via a **FastAPI REST API** (`api.py`) and also has a **Jupyter Notebook** (`main.ipynb`) for interactive use. It is designed to be consumed by **Microsoft Copilot Studio** as a Custom Connector.

---

## Architecture Overview

```
User / Copilot Studio
        │
        ▼
   api.py  (FastAPI)
        │
        ▼
agent/system_controller.py   ← orchestrates the whole pipeline
        │
   ┌────┴────────────────────────────────┐
   │                                     │
ingestion/                           agent/
  loader.py          ←  load file     forecast_agent.py   ← run models
  registry.py        ←  build index   gemini_interpreter.py ← AI (Gemini)
  schema_detector.py ←  detect layout intent_mapper.py     ← column matching
                                       horizon.py           ← date parsing
diagnostics/                           export_agent.py      ← Excel output
  full_diagnostics.py
  decomposition.py
  frequency.py
  outliers.py
  missing.py

models/
  naive.py · arima.py · sarima.py · ets.py · prophet.py · selector.py

visualization/
  forecast_plots.py · diagnostic_plots.py
```

---

## File-by-File Breakdown

---

### `api.py` — FastAPI Server

The main entry point for external API consumers (Copilot Studio, REST clients).

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | Health check — confirms the API is running |
| `/upload` | POST | Upload an `.xlsx` dataset; returns an `upload_id` for subsequent calls |
| `/columns` | GET | List all forecastable column names in a dataset |
| `/forecast/single` | POST | Forecast one specific column |
| `/forecast/multi` | POST | Forecast a semantic group of columns (AI-selected or explicit list) |
| `/forecast/all` | POST | Forecast every numeric column in the dataset |

**Key Functions:**
- `_dataset_path(upload_id)` — resolves which dataset file to use: either a previously uploaded file (by `upload_id`) or the server default from `DATASET_PATH` env variable
- `health_check()` — returns `{"status": "ok"}`
- `upload_dataset(file)` — saves file to `./uploads/`, auto-detects columns, returns `upload_id`
- `list_columns(upload_id)` — loads file and returns all numeric column names
- `forecast_single(request)` — calls `run_forecasting_system()` for one column
- `forecast_multi(request)` — calls `run_forecasting_system()` for a group of columns
- `forecast_all(request)` — calls `run_forecasting_system()` for all columns

**Pydantic Models (Request/Response schemas):**
- `SingleForecastRequest` — `user_query`, `target_column`, `use_ensemble`, `include_ci`, `include_plots`, `include_explanation`, `evaluation_horizon`
- `MultiForecastRequest` — same plus `target_columns` list
- `AllForecastRequest` — same minus column selection
- `SingleForecastResponse`, `MultiForecastResponse`, `AllForecastResponse`, `ColumnResult`, `UploadResponse`, `ColumnsResponse`

---

### `agent/system_controller.py` — Pipeline Orchestrator

The brain of the system. `run_forecasting_system()` is the single function that drives the entire pipeline from file → forecast → export.

**Key Function:**
- `run_forecasting_system(file_path, user_query, forecast_mode, ...)` — full pipeline:
  1. Load dataset via `load_excel()`
  2. Detect frequency via `detect_frequency()`
  3. Use Gemini AI to parse intent and identify column(s)
  4. Run diagnostics per column
  5. Run model selection and forecasting
  6. Optionally run ensemble
  7. Export to Excel
  8. Optionally generate plots and AI explanation
  9. Return structured result dict

---

### `agent/forecast_agent.py` — Forecasting Coordinator

Wraps `select_and_run_models()` from `models/selector.py` and adds ensemble support.

**Key Functions:**
- `run_forecast_for_column(series_df, column, forecast_horizon, freq, diagnostics, use_ensemble)` — runs all candidate models for a single column and returns the best result
- `run_ensemble_forecast(...)` — combines the top-3 models by averaging their forecast values and confidence intervals

---

### `agent/gemini_interpreter.py` — Google Gemini AI Interface

Calls the Google Gemini LLM to interpret user queries.

**Key Functions:**
- `call_gemini(prompt)` — sends a prompt to Gemini API and returns the raw text response
- `parse_column_from_query(user_query, available_columns)` — asks Gemini to match a natural language description to the closest column name (semantic matching beyond fuzzy text)
- `parse_multi_columns_from_query(user_query, available_columns)` — asks Gemini to identify a group of columns matching a semantic concept (e.g., "all asian countries")
- `generate_model_explanation(model_name, diagnostics_summary, mape, rmse)` — asks Gemini to produce a plain-English explanation of why a model was chosen and how to interpret the results

---

### `agent/intent_mapper.py` — Column Matching

Maps user intent to actual column names using fuzzy matching as a first pass before Gemini.

**Key Functions:**
- `fuzzy_match_column(user_query, available_columns)` — uses `rapidfuzz` to find the closest column name match by string similarity
- `map_intent_to_column(user_query, available_columns)` — runs fuzzy match + falls back to Gemini AI if confidence is low
- `map_intent_to_multi_columns(user_query, available_columns)` — identifies multiple columns for a group query; tries explicit list first, then Gemini

---

### `agent/horizon.py` — Forecast Horizon Detection

Parses the forecast horizon (number of periods) from the user's natural language query.

**Key Functions:**
- `parse_horizon_from_query(user_query, freq, last_date)` — extracts the target end date or period count from queries like "till Dec 2028" or "next 6 months"; returns an integer number of steps to forecast
- `_months_between(start, end)` — helper: computes the number of months between two dates
- `_weeks_between(start, end)` — helper: computes the number of weeks between two dates

---

### `agent/export_agent.py` — Excel Report Generator

Creates `.xlsx` output files with structured forecast results.

**Key Functions:**
- `export_single_forecast(result_dict, column, freq, output_path, include_ci)` — writes a single-column forecast to Excel with sheets: **Summary**, **Forecast**, **Backtest**
- `export_multi_forecast(results_list, freq, output_path, include_ci)` — writes multi-column forecast to one Excel file, one sheet per column
- `_write_forecast_sheet(writer, sheet_name, result_dict, column, freq, include_ci)` — internal helper that formats and writes a single sheet

---

### `diagnostics/full_diagnostics.py` — Master Diagnostics Runner

Runs all diagnostic checks and returns a consolidated report dict.

**Key Function:**
- `run_full_diagnostics(series_df, column, freq)` — runs frequency check, decomposition, trend/seasonality strength, outlier detection, and missing data check; returns:
  ```python
  {
    "trend_strength": float,        # -1 to 1
    "seasonality_strength": float,  # 0 to 1
    "outlier_count": int,
    "missing_timestamps": int,
    "missing_numeric_values": dict
  }
  ```

---

### `diagnostics/frequency.py` — Frequency Detection

**Key Function:**
- `detect_frequency(series_df)` — infers the time frequency (`"MS"`, `"M"`, `"W"`, `"D"`) from the gaps between consecutive `Period` values using the mode of date differences

---

### `diagnostics/decomposition.py` — Seasonal Decomposition

Uses `statsmodels.tsa.seasonal.seasonal_decompose` for additive decomposition.

**Key Functions:**
- `_get_seasonal_period(freq)` — maps frequency string to seasonal period integer (e.g., `"M"` → 12)
- `decompose_series(series_df, column, freq)` — performs seasonal decomposition; returns the decomposition object (or `None` if series is too short < 24 points)
- `detect_trend_strength(decomposition)` — computes Pearson correlation of the trend component with time; returns float between -1 and 1
- `detect_seasonality_strength(decomposition)` — computes `Var(seasonal) / (Var(seasonal) + Var(residual))`; returns float between 0 and 1

---

### `diagnostics/outliers.py` — Outlier Detection

**Key Function:**
- `detect_outliers_residual(series_df, column, freq, threshold=3.0)` — decomposes the series, computes z-scores on the residual component, and flags any points with `|z| > threshold` as outliers; returns:
  ```python
  {
    "outlier_count": int,
    "outlier_details": [
      {"date", "actual_value", "expected_value", "residual_value", "z_score"}
    ]
  }
  ```

---

### `diagnostics/missing.py` — Missing Data Check

**Key Function:**
- `check_missing_and_continuity(series_df, freq)` — checks for missing timestamps (gaps in the date range) and missing numeric values per column; returns:
  ```python
  {
    "missing_timestamps": int,
    "missing_timestamp_values": list,
    "missing_numeric_values": {col: count}
  }
  ```

---

### `ingestion/loader.py` — Excel File Loader

**Key Functions:**
- `_detect_date_column(df)` — auto-detects the date/period column by checking dtype, parseability, and name hints
- `_clean_dataframe(df)` — repairs the loaded DataFrame in four steps:
  1. **Drop rows with missing/unparseable dates** (NaT) — rows that cannot be placed on the timeline are removed entirely
  2. **Drop fully empty rows** — rows where every value column is NaN are removed
  3. **Sort by Period ascending** — handles jumbled or out-of-order date sequences automatically
  4. **Linear interpolation for interior NaN gaps** — fills gaps that are surrounded by valid values on both sides; leading/trailing NaNs (before first or after last valid observation) are left for the model layer (`_prepare_series_window`) to trim. Linear interpolation is used instead of mean (which ignores trend) or forward-fill (which creates flat steps that mislead stationarity checks)
- `load_excel(file_path)` — loads an Excel file, auto-detects and normalizes the date column to `"Period"`, then calls `_clean_dataframe()`; supports two layouts:
  - **Canonical**: `Period` column + `"Entity - Metric"` value columns
  - **Flexible**: any date-like column + plain numeric columns

---

### `ingestion/registry.py` — Entity Registry Builder

**Key Functions:**
- `normalize_entity_name(name)` — lowercases, removes underscores/special characters, normalizes whitespace
- `build_entity_registry(df)` — converts a wide-format DataFrame into a nested dict keyed by normalized entity name:
  ```python
  {
    "france": {
      "display_name": "France",
      "data": DataFrame(Period, Volume, Value, ...),
      "available_metrics": ["Volume", "Value"]
    }
  }
  ```

---

### `ingestion/schema_detector.py` — Schema Detection

**Key Functions:**
- `detect_date_column(df)` — detects the most likely date column (datetime dtype → parseable object column → name hint)
- `detect_numeric_columns(df, exclude_columns)` — returns list of numeric column names
- `detect_categorical_columns(df, exclude_columns)` — returns list of object/categorical column names
- `classify_schema(df, date_col, numeric_cols, categorical_cols)` — classifies data layout as `"single_series"`, `"wide_format"`, `"long_format"`, or `"unknown"`
- `detect_schema_info(df)` — master function: runs all above detections and returns a combined schema info dict

---

### `models/selector.py` — Model Selection Engine

Controls which models are tried based on diagnostics and picks the best by MAPE.

**Key Functions:**
- `get_seasonal_period(freq)` — returns seasonal period integer for a frequency string (monthly=12, weekly=52, daily=365)
- `get_candidate_models(diagnostics)` — selects candidate model list based on `seasonality_strength`:
  - High seasonality (> 0.6) → `SeasonalNaive, SARIMA, ETS, Prophet`
  - Medium (0.3–0.6) → `SARIMA, ETS, ARIMA, Prophet`
  - Low (< 0.3) → `Naive, ARIMA, AutoARIMA, ETS`
- `select_and_run_models(series_df, column, forecast_horizon, freq, diagnostics, allow_seasonal)` — runs all candidate models safely (with guards for minimum data length and seasonal gating), ranks by MAPE, returns best model name + result + full comparison table

**Model Registry:** maps model names to their runner functions for dynamic dispatch.

---

### `models/naive.py` — Naive Models

**Shared Utilities:**
- `_evaluate_forecast(y_true, y_pred)` — computes RMSE and MAPE
- `_failed_result(name)` — returns a result dict with `inf` metrics and empty DataFrames (safe fallback)
- `_prepare_series_window(series_df, column)` — trims the series to its first–last valid observation, drops internal NaNs, and requires ≥ 10 points
- `_generate_future_dates(last_date, forecast_horizon, freq)` — generates future date range

**Model Functions:**
- `run_naive(series_df, column, forecast_horizon, freq)` — **Simple Naive**: forecasts by repeating the last observed value; confidence intervals from residual std
- `run_seasonal_naive(series_df, column, forecast_horizon, freq, seasonal_period)` — **Seasonal Naive**: repeats the value from the same period one seasonal cycle ago; falls back to simple naive if series is too short

---

### `models/arima.py` — ARIMA Models

**Model Functions:**
- `run_arima(series_df, column, forecast_horizon, freq, order=(1,1,1))` — **ARIMA**: fits a fixed-order ARIMA model; backtests on last 25% of data (max 12 periods); refits on full series for final forecast; returns summary/forecast/backtest tables
- `run_auto_arima(series_df, column, forecast_horizon, freq)` — **AutoARIMA**: uses `pmdarima.auto_arima` to automatically search for the best ARIMA order (non-seasonal); same backtest + refit pattern

---

### `models/sarima.py` — SARIMA Models

**Model Functions:**
- `run_sarima(series_df, column, forecast_horizon, freq, seasonal_period, order=(1,1,1), seasonal_order=(1,1,1))` — **SARIMA**: fits a fixed-order seasonal ARIMA using `statsmodels.SARIMAX`; requires `len(series) ≥ 2 × seasonal_period`; returns confidence intervals from `get_forecast()`
- `run_auto_sarima(series_df, column, forecast_horizon, freq, seasonal_period)` — **AutoSARIMA**: uses `pmdarima.auto_arima` with `seasonal=True` to auto-search SARIMA orders

---

### `models/ets.py` — ETS (Exponential Smoothing)

**Model Function:**
- `run_ets(series_df, column, forecast_horizon, freq, seasonal_period)` — **ETS**: uses `statsmodels.tsa.holtwinters.ExponentialSmoothing` with trend; automatically adds seasonal component if `len(series) ≥ 2 × seasonal_period`; backtests and refits for final forecast

---

### `models/prophet.py` — Facebook/Meta Prophet

**Model Function:**
- `run_prophet(series_df, column, forecast_horizon, freq)` — **Prophet**: fits Meta's Prophet model; converts `Period` to `ds` and column values to `y`; backtests on last 25%; refits on full series; extracts `yhat`, `yhat_lower`, `yhat_upper` for forecast and confidence intervals; handles dynamic frequency via `freq` parameter

---

### `visualization/forecast_plots.py` — Forecast Charts

Two sets of functions: **file-saving** (for API) and **interactive** (for notebook).

**File-saving functions (no `plt.show()`, saves PNG):**
- `save_backtest_plot(series_df, column, result_dict, save_path)` — saves train/actual/predicted backtest comparison chart
- `save_forecast_plot(series_df, column, result_dict, freq, save_path)` — saves historical + future forecast chart with shaded confidence interval band

**Interactive functions (calls `plt.show()`):**
- `plot_backtest(series_df, column, result_dict)` — displays backtest chart inline (notebook use)
- `plot_future_forecast(series_df, column, result_dict, freq)` — displays future forecast chart with confidence interval inline (notebook use)

---

### `visualization/diagnostic_plots.py` — Diagnostic Charts

**Functions:**
- `plot_time_series(series_df, column)` — simple time series line plot
- `plot_decomposition(series_df, column, freq)` — shows trend/seasonal/residual decomposition subplots using `statsmodels`
- `plot_outliers(series_df, column, freq)` — plots time series with detected outliers highlighted as red scatter points

---

## Data Flow Summary

```
1. User sends: "Forecast France ice cream volume till Dec 2028"
   │
2. api.py → run_forecasting_system()
   │
3. load_excel() loads the .xlsx → DataFrame with Period + columns
   │
4. detect_frequency() infers "MS" (monthly)
   │
5. intent_mapper → fuzzy_match + Gemini identifies column: "France - Ice Cream Volume"
   │
6. horizon.py parses "till Dec 2028" → forecast_horizon = N months from today
   │
7. run_full_diagnostics() → {trend_strength, seasonality_strength, outlier_count, ...}
   │
8. select_and_run_models() runs: SeasonalNaive, SARIMA, ETS, Prophet (based on seasonality)
   │   Each model: backtest on last 12 periods → compute RMSE + MAPE → refit on full → forecast
   │
9. Best model selected by lowest MAPE
   │
10. export_agent.py writes Excel: Summary | Forecast | Backtest sheets
    │
11. (Optional) save_forecast_plot() + save_backtest_plot() → PNG files
    │
12. (Optional) Gemini generates plain-English explanation
    │
13. API returns: best_model, confidence_score, export_path, plot_paths, explanation
```

---

## Key Design Decisions

- **All models return the same 3-table structure** (`summary`, `forecast`, `backtest`) so they are interchangeable and composable
- **Production hardening**: every model runner has silent `try/except` fallbacks; `_failed_result()` returns `inf` metrics so failed models rank last and are safely skipped
- **Seasonal gating**: seasonal models only run if `len(series) ≥ 2 × seasonal_period` to avoid crashes on short data
- **Flexible ingestion**: `loader.py` supports both canonical (`Entity - Metric` columns) and flexible (any numeric columns) Excel layouts, auto-detecting the date column
- **Dual visualization**: separate file-saving vs. interactive plot functions keep the API and notebook cleanly separated
- **Gemini as semantic layer**: fuzzy matching handles exact/close names cheaply; Gemini handles grouping concepts ("all asian countries") that require world knowledge

---

## How to Run

**API (FastAPI):**
```bash
uvicorn api:app --reload --host 0.0.0.0 --port 8000
# Interactive docs: http://localhost:8000/docs
```

**Notebook:**  
Open `main.ipynb` in VS Code or Jupyter and run cells interactively.

**Environment variables** (set in `.env`):
```
GEMINI_API_KEY=your_google_gemini_api_key
DATASET_PATH=data/sample/canonical_master_dataset.xlsx
```


THE STL ENSEMBLE IS ALSO GIVING QUARTERLY ZERO GROWTH RATES, yOU ARE BUILDING A FORECASTING AGENT FOR TIME SERIES DATA, IT WOULD BE USELESS TO THE CLIENTS IF THE SAME DATA IS BEING FORECASTED FOR MULTIPLE YEARS RIGHT, HOW CAN WE COMBINE MODELS, RESEARCH THROUGH EXISTING METHODS AND MAKE A PLAN WHICH WORKS ACCURATELY FOR ALL TYPES OF TIME SERIES DATA FOR FORECASTING, GO THROUGH ALL THE FILES IN OUR MODEL FOLDER AND DIAGNOSTICS FOLDER AND UNDERSTAND THE GAP BEWTEEN MAKING THIS AGENT AN ACCURATE AGENT AND PROPOSE A PLAN WHICH WOULD GIVE GOOD RESULTS, THINK OF IT FROM THE BUSINESS CLIENTS PERSPECTIVE





Time Series Forecasting for FMCG: Classical Models to AI Demand Planning

take this as reference for forecasting fmcg time series data, so, i want to implement lightgbm, and try combining existing models based o the diagnostics and the suitable combination of models  and improve the ensemble model

i also want to perform cross validation, i want you to plan what our agent should work as for datasets like these, give me a proper plan from researching through multiple sources of time series forecasting, these are the files i already have, understand all of them completely and bring my vision to life by rewriting all the files