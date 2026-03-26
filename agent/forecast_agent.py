import pandas as pd
import numpy as np
from concurrent.futures import ThreadPoolExecutor

from diagnostics.full_diagnostics import run_full_diagnostics
from diagnostics.frequency import detect_frequency

from models.selector import (
    select_and_run_models,
    run_forced_model,
    get_seasonal_period,
    MODEL_REGISTRY as _SELECTOR_REGISTRY,
    composite_score,
    _directional_accuracy,
    _mae,
    _smape,
    _mase,
)

from models.flat_check import is_flat_or_constant_rate as _pipeline_flat_check, is_explosive as _pipeline_explosive
from models.naive import run_naive, run_seasonal_naive
from models.arima import run_arima, run_auto_arima, run_seasonal_auto_arima
from models.sarima import run_sarima, run_auto_sarima
from models.ets import run_ets
from models.prophet import run_prophet
from models.stl_ensemble import run_stl_ensemble
from models.seasonal_linear import run_seasonal_linear

try:
    from models.lightgbm_model import run_lightgbm
except ImportError:
    def run_lightgbm(*a, **k):
        import pandas as pd, numpy as np
        return {"summary": pd.DataFrame({"Model":["LightGBM"],"RMSE":[np.inf],"MAPE":[np.inf]}),
                "forecast": pd.DataFrame(columns=["Future Period Dates","Forecast","Lower_CI","Upper_CI"]),
                "backtest": pd.DataFrame(columns=["Period","Actual","Predicted"])}

try:
    from models.smart_ensemble import run_smart_ensemble
except ImportError:
    def run_smart_ensemble(*a, **k):
        import pandas as pd, numpy as np
        return {"summary": pd.DataFrame({"Model":["SmartEnsemble"],"RMSE":[np.inf],"MAPE":[np.inf]}),
                "forecast": pd.DataFrame(columns=["Future Period Dates","Forecast","Lower_CI","Upper_CI"]),
                "backtest": pd.DataFrame(columns=["Period","Actual","Predicted"])}

from agent.horizon import (
    parse_horizon_from_query,
    compute_horizon_from_date
)


# -------------------------------------------------
# MODEL REGISTRY
# -------------------------------------------------

MODEL_REGISTRY = {
    "Naive":             run_naive,
    "SeasonalNaive":     run_seasonal_naive,
    "ARIMA":             run_arima,
    "AutoARIMA":         run_auto_arima,
    "SeasonalAutoARIMA": run_seasonal_auto_arima,
    "SARIMA":            run_sarima,
    "AutoSARIMA":        run_auto_sarima,
    "ETS":               run_ets,
    "Prophet":           run_prophet,
    "STLEnsemble":       run_stl_ensemble,
    "SeasonalLinear":    run_seasonal_linear,
    "LightGBM":         run_lightgbm,
    "SmartEnsemble":    run_smart_ensemble,
}


# -------------------------------------------------
# MODEL EXPLAINABILITY
# -------------------------------------------------

def generate_model_explanation(
    comparison_df,
    diagnostics,
    best_model,
    confidence_score,
    forecast_table=None,
    analyst_mode=False
):
    """
    Generates production-ready explanation.

    analyst_mode:
        False → executive-friendly summary
        True  → includes metrics + technical details
    """

    explanation_parts = []

    # ------------------------------
    # 1️⃣ Pattern Detection
    # ------------------------------

    seasonality = diagnostics.get("seasonality_strength", 0)
    trend_strength = diagnostics.get("trend_strength", 0)

    if seasonality > 0.6:
        explanation_parts.append(
            "Historical data exhibits a strong recurring seasonal pattern."
        )
    elif seasonality > 0.3:
        explanation_parts.append(
            "Moderate seasonal behavior is present in the historical data."
        )
    else:
        explanation_parts.append(
            "No strong seasonal patterns were detected in the historical series."
        )

    if trend_strength > 0.5:
        explanation_parts.append(
            "A noticeable trend is also present across periods."
        )

    # ------------------------------
    # 2️⃣ Model Selection Logic
    # ------------------------------

    best_row = comparison_df.iloc[0]
    best_mape = best_row["MAPE"]
    best_rmse = best_row["RMSE"]

    explanation_parts.append(
        "Among the evaluated models, "
        f"{best_model} demonstrated the most stable and accurate "
        "backtest performance."
    )

    # ------------------------------
    # 3️⃣ Confidence Layer
    # ------------------------------

    if confidence_score >= 85:
        reliability_statement = "Forecast reliability is high based on historical validation."
    elif confidence_score >= 65:
        reliability_statement = "Forecast reliability is moderate; results should be interpreted with reasonable caution."
    else:
        reliability_statement = "Forecast reliability is relatively low; results should be used with caution."

    explanation_parts.append(reliability_statement)

    # ------------------------------
    # 4️⃣ Forecast Behavior Insight
    # ------------------------------

    if forecast_table is not None and len(forecast_table) > 1:
        forecast_values = forecast_table["Forecast"].values

        growth = (forecast_values[-1] - forecast_values[0]) / max(abs(forecast_values[0]), 1)

        if growth > 0.15:
            explanation_parts.append(
                "The projected values indicate a strong upward trajectory over the forecast horizon."
            )
        elif growth > 0.05:
            explanation_parts.append(
                "The forecast suggests a moderate upward trend over the upcoming periods."
            )
        elif growth < -0.10:
            explanation_parts.append(
                "The forecast indicates a downward trend across the projected horizon."
            )
        else:
            explanation_parts.append(
                "The forecast indicates relatively stable movement over the projected horizon."
            )

    # ------------------------------
    # 5️⃣ Analyst Metrics (Optional)
    # ------------------------------

    if analyst_mode:
        explanation_parts.append(
            f"(Analyst Details: MAPE={best_mape:.2f}%, RMSE={best_rmse:,.0f})"
        )

    return " ".join(explanation_parts)


# -------------------------------------------------
# CONFIDENCE SCORING
# -------------------------------------------------

def compute_confidence_score(mape):
    """
    Converts MAPE into intuitive confidence score (0–100).
    Lower MAPE → Higher confidence.
    Capped at 95 to avoid false certainty.
    """
    score = max(0, min(95, 100 - mape))
    return round(score, 2)


# -------------------------------------------------
# WALK-FORWARD CROSS-VALIDATION
# -------------------------------------------------

def _walk_forward_cv(series, n_folds=3, test_size=None):
    """
    Generate (train_idx, test_idx) pairs for walk-forward CV.

    n_folds  : number of rolling windows
    test_size: periods per fold; defaults to min(12, len//5)

    Returns list of (train_array, test_array) tuples.
    Works for any length series ≥ 12 observations.
    """
    n = len(series)
    if test_size is None:
        test_size = max(3, min(12, n // 5))

    min_train = max(10, test_size * 2)
    # Earliest point where we can start the first test window
    first_test_start = n - n_folds * test_size

    if first_test_start < min_train:
        # Not enough data for n_folds — reduce
        n_folds = max(1, (n - min_train) // test_size)
        first_test_start = n - n_folds * test_size

    folds = []
    for i in range(n_folds):
        test_start = first_test_start + i * test_size
        test_end   = test_start + test_size
        train      = series[:test_start]
        test       = series[test_start:test_end]
        if len(train) >= min_train and len(test) == test_size:
            folds.append((train, test))

    return folds


def _run_model_cv(model_name, series_df, column, freq,
                  seasonal_period, allow_seasonal, n_folds=3):
    """
    Evaluate a single model using walk-forward CV.
    Returns (mean_mape, mean_rmse, mean_dir_acc) or None on failure.
    """
    from models.arima import _prepare_series_window

    df = series_df.copy()
    df = df.sort_values("Period").reset_index(drop=True)
    first_idx = df[column].first_valid_index()
    last_idx  = df[column].last_valid_index()
    if first_idx is None or last_idx is None:
        return None
    df     = df.loc[first_idx:last_idx].dropna(subset=[column]).reset_index(drop=True)
    series = df[column].values

    # Seasonal gate
    if model_name in ["SeasonalNaive", "SARIMA", "AutoSARIMA"]:
        if not allow_seasonal or seasonal_period is None:
            return None
        if len(series) < seasonal_period * 2:
            return None

    folds = _walk_forward_cv(series, n_folds=n_folds)
    if not folds:
        return None

    mapes, rmses, dirs = [], [], []

    for train_arr, test_arr in folds:
        # Build a minimal series_df for the train window
        train_df = df.iloc[:len(train_arr)].copy()
        h = len(test_arr)

        try:
            model_fn = MODEL_REGISTRY[model_name]

            if model_name == "Prophet":
                res = model_fn(train_df, column, h, freq)
            elif model_name in ["SARIMA", "AutoSARIMA"]:
                res = model_fn(train_df, column, h, freq, seasonal_period)
            elif model_name in ["SeasonalNaive"]:
                res = model_fn(train_df, column, h, freq, seasonal_period)
            elif model_name in ["ETS", "STLEnsemble", "SeasonalLinear",
                                "LightGBM", "SmartEnsemble"]:
                res = model_fn(train_df, column, h, freq, seasonal_period)
            else:
                res = model_fn(train_df, column, h, freq)

            if res is None or res["forecast"].empty:
                continue

            pred = np.array(res["forecast"]["Forecast"])
            if len(pred) != h:
                continue

            rmse = float(np.sqrt(np.mean((test_arr - pred) ** 2)))
            with np.errstate(divide="ignore", invalid="ignore"):
                mape = float(np.mean(np.abs((test_arr - pred) / np.where(test_arr == 0, 1, test_arr))) * 100)
            dir_acc = _directional_accuracy(test_arr, pred)

            if not (np.isfinite(mape) and np.isfinite(rmse)):
                continue

            mapes.append(mape)
            rmses.append(rmse)
            dirs.append(dir_acc)

        except Exception:
            continue

    if not mapes:
        return None

    return float(np.mean(mapes)), float(np.mean(rmses)), float(np.mean(dirs))


# -------------------------------------------------
# TREND-SEASONAL BLEND
# -------------------------------------------------

# Models grouped by what they capture
_SEASONAL_MODELS = {"STLEnsemble", "SeasonalLinear", "ETS", "AutoSARIMA",
                    "SARIMA", "SeasonalAutoARIMA", "SeasonalNaive", "Prophet",
                    "SmartEnsemble"}
_TREND_MODELS    = {"ARIMA", "AutoARIMA", "SeasonalLinear", "Prophet",
                    "STLEnsemble", "LightGBM", "SmartEnsemble"}


def build_trend_seasonal_blend(series_df, column, comparison_df, freq,
                               seasonal_period, allow_seasonal, horizon,
                               diagnostics, _exec_fn):
    """
    Blend the best trend-carrying forecast with the best seasonal-shape
    forecast.  The blend ratio is driven by seasonality_strength from
    diagnostics:

        blended = alpha * seasonal_fc + (1 - alpha) * trend_fc

    where alpha = clamped seasonality_strength (0.3 – 0.8).

    Returns (blended_array, blend_info_str) or (None, "") if blending
    is not possible (e.g. only 1 model survived).
    """
    seas_str = float((diagnostics or {}).get("seasonality_strength", 0) or 0)
    # Don't blend if no seasonality detected
    if seas_str < 0.15 or not allow_seasonal:
        return None, ""

    alpha = max(0.3, min(seas_str, 0.8))

    models_ranked = [str(r["Model"]) for _, r in comparison_df.iterrows()]

    # Find best seasonal model and best trend model (they can be different)
    best_seas_name = next((m for m in models_ranked if m in _SEASONAL_MODELS), None)
    best_trend_name = next((m for m in models_ranked if m in _TREND_MODELS), None)

    if best_seas_name is None or best_trend_name is None:
        return None, ""
    # If same model is both best trend and best seasonal, no blend needed
    if best_seas_name == best_trend_name:
        return None, ""

    try:
        seas_result = _exec_fn(best_seas_name)
        if seas_result is None:
            return None, ""
        seas_fc = np.array(seas_result["forecast"]["Forecast"])
        if len(seas_fc) != horizon:
            return None, ""
    except Exception:
        return None, ""

    try:
        trend_result = _exec_fn(best_trend_name)
        if trend_result is None:
            return None, ""
        trend_fc = np.array(trend_result["forecast"]["Forecast"])
        if len(trend_fc) != horizon:
            return None, ""
    except Exception:
        return None, ""

    blended = alpha * seas_fc + (1.0 - alpha) * trend_fc
    info = (f"Blend: {alpha:.0%} {best_seas_name} (seasonal) + "
            f"{1-alpha:.0%} {best_trend_name} (trend)")
    print(f"   [pipeline] {info}")
    return blended.tolist(), info


# -------------------------------------------------
# MAIN FORECAST PIPELINE
# -------------------------------------------------

def run_forecast_pipeline(
    series_df,
    column,
    user_query,
    evaluation_horizon=12,
    use_ensemble=False,
    forecast_horizon_override=None,   # explicit steps; skips query re-parse when set
    target_date_override=None,        # target end-date (str/Timestamp); steps computed
                                      # from THIS column's last date so every column
                                      # ends at the same calendar point regardless of
                                      # when its own data ends
    precomputed_diagnostics=None,     # skip STL decomposition if already computed
    forced_model=None                 # user-chosen model name; skips auto-selection
):
    """
    Enterprise-Grade Forecast Pipeline

    Features:
    - Per-column dynamic trimming (first to last valid)
    - Robust frequency detection
    - Safe evaluation horizon capping
    - Intelligent horizon parsing
    - Graceful fallback if target date already exists
    - Seasonal gating
    - Optional ensemble
    - Structured output for UI layer
    """

    # =====================================================
    # 1️⃣ Dynamic Per-Column Series Window
    # =====================================================

    df = series_df.copy()
    df = df.sort_values("Period").reset_index(drop=True)

    first_idx = df[column].first_valid_index()
    last_idx = df[column].last_valid_index()

    if first_idx is None or last_idx is None:
        raise ValueError(f"No valid observations found for '{column}'.")

    model_df = (
        df.loc[first_idx:last_idx]
        .dropna(subset=[column])
        .reset_index(drop=True)
    )

    usable_length = len(model_df)

    if usable_length < 6:
        raise ValueError(
            f"Insufficient data for '{column}'. "
            f"Need at least 6 observations, got {usable_length}."
        )

    # =====================================================
    # 2️⃣ Frequency Detection
    # =====================================================

    freq = detect_frequency(model_df)

    if freq is None:
        raise ValueError("Unable to detect time frequency.")

    # =====================================================
    # 3️⃣ Diagnostics
    # =====================================================

    if precomputed_diagnostics:
        diagnostics = precomputed_diagnostics
        print(f"   Using pre-computed diagnostics for '{column}'")
    else:
        diagnostics = run_full_diagnostics(model_df, column)

    # =====================================================
    # 4️⃣ Seasonal Eligibility Gate
    # =====================================================

    seasonal_period = get_seasonal_period(freq)

    allow_seasonal = (
        seasonal_period is not None
        and usable_length >= 2 * seasonal_period
    )

    # =====================================================
    # 5️⃣ Safe Evaluation Horizon
    # =====================================================

    max_eval_horizon = max(3, usable_length // 3)
    evaluation_horizon = min(evaluation_horizon, max_eval_horizon)

    if evaluation_horizon >= usable_length:
        evaluation_horizon = max(3, usable_length - 2)

    # =====================================================
    # 6️⃣ Model Selection — Walk-Forward CV ranking
    # =====================================================

    if forced_model:
        # User chose a specific model — skip auto-selection entirely.
        print(f"   [pipeline] Forced model: {forced_model}")
        try:
            selection = run_forced_model(
                series_df=model_df,
                column=column,
                forecast_horizon=evaluation_horizon,
                freq=freq,
                diagnostics=diagnostics,
                model_name=forced_model,
                allow_seasonal=allow_seasonal
            )
        except Exception as _forced_err:
            print(f"   [pipeline] Warning: forced model '{forced_model}' failed "
                  f"({_forced_err}) — falling back to auto-selection")
            selection = select_and_run_models(
                series_df=model_df,
                column=column,
                forecast_horizon=evaluation_horizon,
                freq=freq,
                diagnostics=diagnostics,
                allow_seasonal=allow_seasonal
            )
    else:
        # First pass: run all eligible models once (single holdout) to get
        # candidate pool and a rough ordering quickly.
        selection = select_and_run_models(
            series_df=model_df,
            column=column,
            forecast_horizon=evaluation_horizon,
            freq=freq,
            diagnostics=diagnostics,
            allow_seasonal=allow_seasonal
        )

    if selection is None or selection["all_model_summaries"].empty:
        # Last resort: force Prophet rather than raising and skipping the column.
        print(f"   [pipeline] All models failed for '{column}' — forcing Prophet as last resort")
        try:
            selection = run_forced_model(
                series_df=model_df,
                column=column,
                forecast_horizon=evaluation_horizon,
                freq=freq,
                diagnostics=diagnostics,
                model_name="Prophet",
                allow_seasonal=allow_seasonal
            )
        except Exception as _pe:
            raise ValueError(f"No models successfully evaluated (Prophet also failed: {_pe}).")
        if selection is None or selection["all_model_summaries"].empty:
            raise ValueError("No models successfully evaluated (Prophet returned empty result).")

    detected_regime = selection.get("regime", "unknown")
    print(f"   Series regime : {detected_regime}")
 
    try:
        rmse_ref = max(abs(model_df[column].mean()), 1.0)
    except Exception:
        rmse_ref = 1.0
 
    import os as _os
 
    # =====================================================
    # FIX: FAST_MODE — skip CV for large column counts.
    #
    # CV adds 2-3 extra model fits per column on top of the 3 selector
    # fits.  For 50 columns this means ~250 extra SARIMAX/ARIMA fits.
    # Set FORECAST_FAST_MODE=1 (done automatically by system_controller
    # when >8 columns are being forecasted) to use selector MAPE directly
    # as the ranking metric instead.  For ≤8 columns, CV still runs.
    # =====================================================
    _fast_mode = _os.environ.get("FORECAST_FAST_MODE", "0") == "1"
 
    _first_pass = selection["all_model_summaries"].copy()
    if "MAPE" in _first_pass.columns:
        _first_pass = _first_pass.sort_values("MAPE")
 
    if forced_model:
        # Forced model — skip CV and prophet fallback entirely.
        comparison_df = _first_pass.copy()
        if "RankMAPE" not in comparison_df.columns:
            comparison_df["RankMAPE"] = comparison_df["MAPE"]
        comparison_df["Rank"] = 1
        best_model_name = forced_model
    elif _fast_mode:
        # Skip CV — use first-pass MAPE ranking directly.
        # The selector already ran 3 models with single holdout; that is
        # sufficient for large-batch jobs where speed matters more than
        # CV stability.
        comparison_df = _first_pass.copy()
        if "RankMAPE" not in comparison_df.columns:
            comparison_df["RankMAPE"] = comparison_df["MAPE"]
        comparison_df = (
            comparison_df
            .sort_values(by=["RankMAPE", "RMSE"], ascending=[True, True])
            .reset_index(drop=True)
        )
        comparison_df["Rank"] = comparison_df.index + 1
        best_model_name = comparison_df.iloc[0]["Model"]
    else:
        # Standard path: 2-fold walk-forward CV on top-3 candidates.
        def _cv_task(row_dict):
            model_name = str(row_dict["Model"])
            cv_result  = _run_model_cv(
                model_name, model_df, column, freq,
                seasonal_period, allow_seasonal, n_folds=2
            )
            if cv_result is None:
                return row_dict
            cv_mape, cv_rmse, cv_dir = cv_result
            cs = composite_score(cv_mape, cv_rmse, cv_dir, rmse_ref=rmse_ref)
            return {
                "Model":          model_name,
                "MAPE":           round(cv_mape, 4),
                "RMSE":           round(cv_rmse, 4),
                "DirectionalAcc": round(cv_dir, 4),
                "CompositeScore": round(cs, 4),
                "RankMAPE":       round(cv_mape, 4),
            }
 
        top3     = _first_pass.head(3)
        all_rows = [row.to_dict() for _, row in top3.iterrows()]
        n_workers = min(len(all_rows), 3)
        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            summary_rows_cv = list(executor.map(_cv_task, all_rows))
 
        comparison_df = pd.DataFrame(summary_rows_cv)
        if "RankMAPE" not in comparison_df.columns:
            comparison_df["RankMAPE"] = comparison_df["MAPE"]
        comparison_df = (
            comparison_df
            .sort_values(by=["RankMAPE", "RMSE"], ascending=[True, True])
            .reset_index(drop=True)
        )
        comparison_df["Rank"] = comparison_df.index + 1
        best_model_name = comparison_df.iloc[0]["Model"]

    # =====================================================
    # 6b. Prophet lazy fallback (skipped when model is forced)
    # =====================================================
    _best_mape = comparison_df.iloc[0]["MAPE"]
    if not forced_model and _best_mape > 15 and allow_seasonal:
        try:
            from models.prophet import run_prophet
            from models.selector import composite_score as _cs, _is_flat_forecast
            print(f"   [pipeline] Best MAPE={_best_mape:.2f}% > 15% — trying Prophet as fallback…")
            prophet_result = run_prophet(model_df, column, evaluation_horizon, freq)
            if prophet_result is not None and "summary" in prophet_result:
                p_summary = prophet_result["summary"]
                p_mape = float(p_summary["MAPE"].iloc[0])
                p_rmse = float(p_summary["RMSE"].iloc[0])

                # Only reject truly flat Prophet forecasts
                p_fc = prophet_result.get("forecast", pd.DataFrame())
                p_bt = prophet_result.get("backtest", pd.DataFrame())
                hist_vals = model_df[column].dropna().values
                _prophet_rejected = False
                if not p_fc.empty and "Forecast" in p_fc.columns:
                    if _is_flat_forecast(p_fc["Forecast"].values, hist_vals):
                        print("   [pipeline] Prophet REJECTED: forecast is flat/constant")
                        _prophet_rejected = True

                if not _prophet_rejected and np.isfinite(p_mape) and p_mape < 500:
                    p_dir = 0.5
                    if p_bt is not None and not p_bt.empty and "Actual" in p_bt.columns:
                        from models.selector import _directional_accuracy
                        p_dir = _directional_accuracy(p_bt["Actual"].values, p_bt["Predicted"].values)
                    p_cs = _cs(p_mape, p_rmse, p_dir, rmse_ref=rmse_ref)
                    prophet_row = {
                        "Model": "Prophet", "MAPE": round(p_mape, 4),
                        "RMSE": round(p_rmse, 4), "DirectionalAcc": round(p_dir, 4),
                        "CompositeScore": round(p_cs, 4), "RankMAPE": round(p_mape, 4),
                    }
                    comparison_df = pd.concat([comparison_df, pd.DataFrame([prophet_row])], ignore_index=True)
                    comparison_df = comparison_df.sort_values("RankMAPE").reset_index(drop=True)
                    comparison_df["Rank"] = comparison_df.index + 1
                    if comparison_df.iloc[0]["Model"] == "Prophet":
                        best_model_name = "Prophet"
                        print(f"   [pipeline] Prophet wins fallback (MAPE={p_mape:.2f}% vs {_best_mape:.2f}%)")
                    else:
                        print(f"   [pipeline] Prophet tried but not better (MAPE={p_mape:.2f}%)")
        except Exception as _pe:
            print(f"   [pipeline] Prophet fallback failed: {_pe}")

    # =====================================================
    # 7️⃣ Horizon Parsing (Robust)
    # =====================================================

    last_date = pd.to_datetime(model_df["Period"]).max()

    if target_date_override is not None:
        # Per-column: compute how many steps this column needs to reach the target date.
        # Columns whose data ends earlier get more steps so all columns align at the
        # same calendar endpoint (e.g. France ending Feb-2027 gets 22 months to
        # reach Dec-2028, while Mexico ending Dec-2027 gets 12).
        try:
            td = pd.to_datetime(target_date_override)
            user_forecast_horizon = compute_horizon_from_date(last_date, td, freq)
            if user_forecast_horizon <= 0:
                print(f"⚠️ Target date is at/before this column's last date — using evaluation horizon.")
                user_forecast_horizon = evaluation_horizon
        except Exception:
            user_forecast_horizon = evaluation_horizon
            print("⚠️ Could not compute per-column horizon from target date — using evaluation horizon.")

    elif forecast_horizon_override is not None:
        # Caller already resolved the horizon (e.g. from interactive confirmation)
        user_forecast_horizon = int(forecast_horizon_override)
    else:
        horizon_info = parse_horizon_from_query(user_query, last_date=last_date, freq=freq)

        if horizon_info["mode"] == "steps":
            user_forecast_horizon = horizon_info["steps"]

        elif horizon_info["mode"] == "date":
            target_date = horizon_info["target_date"]

            user_forecast_horizon = compute_horizon_from_date(
                last_date,
                target_date,
                freq
            )
        else:
            user_forecast_horizon = evaluation_horizon
            print("⚠️ No horizon detected. Using default evaluation horizon.")

    # -----------------------------------------------------
    # Smart Fallback If Date Already Exists
    # -----------------------------------------------------

    if user_forecast_horizon <= 0:
        print("⚠️ Requested target date already exists in data.")
        print(f"Auto-extending forecast by {evaluation_horizon} periods.")
        user_forecast_horizon = evaluation_horizon

    # Hard upper bound for safety
    user_forecast_horizon = min(user_forecast_horizon, 5 * seasonal_period if seasonal_period else 60)

    # =====================================================
    # 8️⃣ Final Model Execution
    # =====================================================

    def _exec_model(name):
        fn = MODEL_REGISTRY[name]
        if name == "Prophet":
            return fn(model_df, column, user_forecast_horizon, freq)
        elif name in ["SARIMA", "AutoSARIMA"] and allow_seasonal:
            return fn(model_df, column, user_forecast_horizon, freq, seasonal_period)
        elif name == "ETS":
            return fn(model_df, column, user_forecast_horizon, freq,
                      seasonal_period if allow_seasonal else None)
        elif name in ["STLEnsemble", "SeasonalLinear", "LightGBM", "SmartEnsemble"]:
            return fn(model_df, column, user_forecast_horizon, freq,
                      seasonal_period if allow_seasonal else None)
        elif name == "SeasonalNaive" and allow_seasonal:
            return fn(model_df, column, user_forecast_horizon, freq, seasonal_period)
        else:
            return fn(model_df, column, user_forecast_horizon, freq)

    from models.selector import _is_flat_forecast

    hist_vals = model_df[column].dropna().values
    final_result = None

    # Try best model first; if its long-horizon forecast is flat, try
    # the next-ranked models from comparison_df as fallback.
    models_to_try = [best_model_name]
    if not forced_model and len(comparison_df) > 1:
        models_to_try += [
            str(r["Model"]) for _, r in comparison_df.iloc[1:].iterrows()
            if str(r["Model"]) != best_model_name
        ]

    for candidate in models_to_try:
        try:
            result = _exec_model(candidate)
            if result is None:
                continue
            fc = result.get("forecast", pd.DataFrame())
            # Skip models that returned _fail() (empty forecast)
            if fc.empty or "Forecast" not in fc.columns:
                print(f"   [pipeline] {candidate} returned empty forecast — trying next model")
                continue
            if not forced_model:
                fv = fc["Forecast"].values
                # Only reject truly zero-growth; stable constant-rate growth is valid
                if (_pipeline_explosive(fv, hist_vals) or
                        _pipeline_flat_check(fv, hist_vals, std_threshold=0.0, cv_threshold=0.0)):
                    print(f"   [pipeline] {candidate} final forecast is flat/explosive — trying next model")
                    continue
            final_result = result
            best_model_name = candidate
            break
        except Exception:
            continue

    if final_result is None:
        # Last resort: accept whatever the original best produced
        try:
            final_result = _exec_model(models_to_try[0])
        except Exception as e:
            raise ValueError(f"Final model execution failed: {str(e)}")

    # =====================================================
    # 9️⃣ Trend-Seasonal Blend
    # =====================================================

    blend_fc, blend_info = build_trend_seasonal_blend(
        model_df, column, comparison_df, freq,
        seasonal_period if allow_seasonal else None,
        allow_seasonal,
        user_forecast_horizon,
        diagnostics,
        _exec_model,
    )

    # If the blend passes the flat-check, promote it to primary forecast
    ensemble_forecast = blend_fc
    if blend_fc is not None:
        blend_arr = np.array(blend_fc)
        if (_pipeline_explosive(blend_arr, hist_vals) or
                _pipeline_flat_check(blend_arr, hist_vals, std_threshold=0.0, cv_threshold=0.0)):
            print("   [pipeline] Blended forecast is flat — keeping single best")
            ensemble_forecast = None
        else:
            # Overwrite primary forecast with the richer blend
            fc_df = final_result.get("forecast", pd.DataFrame()).copy()
            if not fc_df.empty and len(blend_arr) == len(fc_df):
                fc_df["Forecast"] = blend_arr
                final_result = {**final_result, "forecast": fc_df}
                best_model_name = f"Blend({best_model_name})"
                print(f"   [pipeline] Using blended forecast as primary: {blend_info}")

    # =====================================================
    # 🔟 Confidence & Explainability
    # =====================================================
    confidence_score = compute_confidence_score(
        comparison_df.iloc[0]["MAPE"]
    )
    explanation = generate_model_explanation(
        comparison_df,
        diagnostics,
        best_model_name,
        confidence_score
    )

    

    # =====================================================
    # Structured Output (UI Safe)
    # =====================================================

    return {
        "best_model_name": best_model_name,
        "best_result": final_result,
        "forecast_table": final_result.get("forecast", pd.DataFrame()),
        "backtest_table": final_result.get("backtest", pd.DataFrame()),
        "comparison_table": comparison_df,
        "frequency": freq,
        "forecast_horizon": user_forecast_horizon,
        "model_explanation": explanation,
        "confidence_score": confidence_score,
        "ensemble_forecast": ensemble_forecast,
        "diagnostics": diagnostics,
        "clean_series_df": model_df,
        "regime": detected_regime,
    }