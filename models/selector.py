"""
selector.py  —  Model selection, scoring, and orchestration.

Key fixes vs prior versions
----------------------------
1. _is_flat_forecast now uses the updated is_flat_or_constant_rate (Gate 0
   explosive + per-year YoY Gate 2 + tighter std threshold Gate 4).

2. Prophet is triggered when ALL fast models are rejected (flat, constant-rate,
   or explosive) regardless of MAPE, AND when best MAPE > 8%.

3. _quarterly_trend_flat wrapper updated to use the new flat_check.

4. Decomposition quality: trend_strength/seasonality_strength come from
   full_diagnostics (STL). Those are correct. The selector now correctly
   handles the SIGNED trend_strength (uses abs() — unchanged).
"""

import numpy as np
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed

from models.naive import run_naive, run_seasonal_naive
from models.arima import run_arima, run_auto_arima, run_seasonal_auto_arima
from models.sarima import run_sarima, run_auto_sarima
from models.ets import run_ets
from models.prophet import run_prophet
from models.stl_ensemble import run_stl_ensemble
from models.seasonal_linear import run_seasonal_linear

try:
    from models.flat_check import (is_flat_or_constant_rate,
                                   is_explosive,
                                   quarterly_trend_constant)
except ImportError:
    from flat_check import (is_flat_or_constant_rate,
                            is_explosive,
                            quarterly_trend_constant)


# ── Helpers ───────────────────────────────────────────────────────────────────

def get_seasonal_period(freq):
    if freq is None: return None
    if freq.startswith("M") or freq.startswith("MS"): return 12
    elif freq.startswith("Q"):  return 4
    elif freq.startswith("W"):  return 52
    elif freq.startswith("D"):  return 7
    return None


def _mae(y_true, y_pred):
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def _smape(y_true, y_pred):
    a, p  = np.asarray(y_true, float), np.asarray(y_pred, float)
    denom = np.where((np.abs(a) + np.abs(p)) == 0, 1.0, np.abs(a) + np.abs(p))
    return float(np.mean(2.0 * np.abs(a - p) / denom) * 100)


def _mase(y_true, y_pred, y_train, seasonal_period=1):
    a, p = np.asarray(y_true, float), np.asarray(y_pred, float)
    t    = np.asarray(y_train, float)
    m    = max(1, seasonal_period or 1)
    if len(t) <= m: return float('inf')
    scale = np.mean(np.abs(t[m:] - t[:-m]))
    if scale < 1e-9: return float('inf')
    return float(np.mean(np.abs(a - p)) / scale)


def composite_score(mape, rmse, directional_acc,
                    w_mape=0.60, w_rmse=0.25, w_dir=0.15, rmse_ref=1.0):
    rmse_norm   = (rmse / rmse_ref) * 100 if rmse_ref > 0 else rmse
    dir_penalty = (1.0 - directional_acc) * 100
    return w_mape * mape + w_rmse * rmse_norm + w_dir * dir_penalty


def _directional_accuracy(y_true, y_pred):
    if len(y_true) < 2: return 0.5
    return float(np.mean(np.sign(np.diff(y_true)) == np.sign(np.diff(y_pred))))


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
}


# ── Model recommendation ──────────────────────────────────────────────────────

def recommend_models(diagnostics, allow_seasonal, usable_length, seasonal_period):
    """
    Return 4 candidate model names based on data diagnostics.
    Prophet is NOT in the initial candidates — it is triggered lazily.
    """
    seas          = diagnostics.get("seasonality_strength", 0.0) or 0.0
    trend         = abs(diagnostics.get("trend_strength",    0.0) or 0.0)
    is_stationary = diagnostics.get("is_stationary", False)
    acf_info      = diagnostics.get("acf_info", {})
    has_seasonal_acf = acf_info.get("has_seasonal_acf", False)

    has_seas = (allow_seasonal and seasonal_period is not None
                and usable_length >= 2 * seasonal_period)

    if usable_length < 24:
        return (["ETS","AutoARIMA","AutoSARIMA","ARIMA"] if has_seas
                else ["ETS","AutoARIMA","ARIMA","AutoSARIMA"])

    if seas > 0.60 and has_seas:
        return ["STLEnsemble", "SeasonalLinear", "ETS", "AutoSARIMA"]

    if seas > 0.30 and has_seas:
        return ["STLEnsemble", "ETS", "SeasonalLinear", "AutoSARIMA"]

    if has_seasonal_acf and has_seas:
        return ["ETS","AutoSARIMA","AutoARIMA","SeasonalAutoARIMA"]

    if trend > 0.50:
        return (["AutoARIMA","ARIMA","ETS","SeasonalAutoARIMA"] if has_seas
                else ["AutoARIMA","ARIMA","ETS","AutoSARIMA"])

    if is_stationary:
        return ["AutoARIMA","ETS","ARIMA","AutoSARIMA"]

    return ["AutoARIMA","ARIMA","ETS","AutoSARIMA"]


# ── Flat / explosive detection ────────────────────────────────────────────────

def _quarterly_trend_flat(forecast_values, hist_values=None):
    """Wrapper: returns True if forecast is flat, constant-rate, or explosive."""
    fc   = np.asarray(forecast_values, dtype=float)
    hist = (np.asarray(hist_values, dtype=float)
            if hist_values is not None else np.array([]))
    if is_explosive(fc, hist): return True
    return is_flat_or_constant_rate(fc, hist)


def _forecast_flatness(forecast_values, hist_values):
    """IQR-based detrended-std ratio: ~0 = flat, ~1 = like history."""
    fc   = np.asarray(forecast_values, dtype=float)
    hist = np.asarray(hist_values,     dtype=float)
    fc   = fc[np.isfinite(fc)]
    hist = hist[np.isfinite(hist)]
    if len(fc) < 2 or len(hist) < 4: return 1.0

    def _ds(v):
        x = np.arange(len(v), dtype=float)
        try:
            sl, ic = np.polyfit(x, v, 1)
            det = v - (sl * x + ic)
        except Exception:
            det = v - np.mean(v)
        iqr   = float(np.percentile(v, 75) - np.percentile(v, 25))
        scale = max(iqr, abs(np.mean(v)) * 0.01, 1.0)
        return float(np.std(det) / scale)

    hs = _ds(hist)
    fs = _ds(fc)
    return 1.0 if hs < 0.005 else fs / max(hs, 1e-9)


# ── Time-series Cross-Validation ──────────────────────────────────────────────

# Models too slow or trivially simple to benefit from CV; use their single-split
# backtest MAPE directly.
_CV_SKIP_MODELS = {"Prophet", "Naive", "SeasonalNaive"}


def _cv_score(model_name, series_df, column, forecast_horizon,
              freq, seasonal_period, allow_seasonal, n_splits=3):
    """
    Expanding-window time-series cross-validation.

    Returns the average backtest MAPE across up to n_splits folds.
    Each fold slices the series at a different endpoint, runs the model
    (which does its own internal train/test split → backtest), and records
    the returned MAPE.

    cv_window  = max(6, min(12, n // 8))  periods per test fold
    min_train  = max(2 × seasonal_period, 18)  minimum training rows

    Returns np.inf for skipped models (Prophet / Naive) or on failure.
    """
    if model_name in _CV_SKIP_MODELS:
        return np.inf

    y_sorted = series_df.sort_values("Period")
    n        = len(y_sorted)
    sp       = seasonal_period if allow_seasonal else None
    cv_win   = max(6, min(12, n // 8))
    min_tr   = max((sp or 12) * 2, cv_win * 3, 18)

    mapes = []
    for fold in range(n_splits):
        cut = n - fold * cv_win
        if cut - cv_win < min_tr:
            break
        fold_df = y_sorted.iloc[:cut].copy().reset_index(drop=True)
        try:
            fn = MODEL_REGISTRY[model_name]
            if model_name in ("ETS", "STLEnsemble", "SeasonalLinear"):
                res = fn(fold_df, column, cv_win, freq, sp)
            elif model_name in ("SARIMA", "AutoSARIMA"):
                if sp is None:
                    continue
                res = fn(fold_df, column, cv_win, freq, sp)
            else:
                res = fn(fold_df, column, cv_win, freq)
            if res is None:
                continue
            m = float(res["summary"]["MAPE"].iloc[0])
            if np.isfinite(m) and m < 500:
                mapes.append(m)
        except Exception:
            continue

    return float(np.mean(mapes)) if mapes else np.inf


def _is_flat_forecast(forecast_values, hist_values):
    """
    True if forecast is flat, constant-rate, or explosive.

    Gate 1 — IQR-based cyclical variation ratio < 0.20
    Gate 2 — absolute range < 10% of historical range
    Gate 3+ — full flat_check (per-year YoY, rolling QoQ, explosive)
    """
    fc   = np.asarray(forecast_values, dtype=float)
    hist = np.asarray(hist_values,     dtype=float)
    fc   = fc[np.isfinite(fc)]
    hist = hist[np.isfinite(hist)]
    if len(fc) < 2 or len(hist) < 4: return False

    # Explosive is an instant reject
    if is_explosive(fc, hist): return True

    gate1 = _forecast_flatness(fc, hist) < 0.05   # truly horizontal only

    hist_range = float(np.max(hist) - np.min(hist))
    fc_range   = float(np.max(fc)   - np.min(fc))
    gate2 = (fc_range / hist_range) < 0.10 if hist_range > 1e-9 else False

    gate3 = is_flat_or_constant_rate(fc, hist)

    return gate1 or gate2 or gate3


# ── Single-model runner for selection ─────────────────────────────────────────

def _run_model_for_selection(model_name, series_df, column, forecast_horizon,
                             freq, seasonal_period, allow_seasonal, rmse_ref,
                             diagnostics=None, forced=False):
    """
    Run one model; return (summary_row, result) or None.
    forced=True: user-chosen model — skip flat/constant-rate rejection.
    """
    try:
        model_fn = MODEL_REGISTRY[model_name]

        if model_name == "Prophet":
            result = model_fn(series_df, column, forecast_horizon, freq)
        elif model_name in ("SARIMA", "AutoSARIMA"):
            result = model_fn(series_df, column, forecast_horizon, freq, seasonal_period)
        elif model_name in ("SeasonalNaive", "ETS", "STLEnsemble", "SeasonalLinear"):
            result = model_fn(series_df, column, forecast_horizon, freq, seasonal_period)
        else:
            result = model_fn(series_df, column, forecast_horizon, freq)

        if result is None or "summary" not in result:
            return None

        fc_df     = result.get("forecast", pd.DataFrame())
        bt        = result.get("backtest", pd.DataFrame())
        hist_vals = series_df[column].dropna().values

        # ── Reject bad forecasts (unless user forced this model) ──────────────
        if not forced and not fc_df.empty and "Forecast" in fc_df.columns:
            fc_vals = fc_df["Forecast"].values
            if _is_flat_forecast(fc_vals, hist_vals):
                print(f"   [selector] REJECTED {model_name}: flat/constant-rate/explosive")
                return None

        # ── Compute backtest metrics ───────────────────────────────────────────
        dir_acc = smape_val = mae_val = mase_val = None
        if (bt is not None and not bt.empty
                and "Actual" in bt.columns and "Predicted" in bt.columns):
            yt, yp = bt["Actual"].values, bt["Predicted"].values
            dir_acc   = _directional_accuracy(yt, yp)
            mae_val   = _mae(yt, yp)
            smape_val = _smape(yt, yp)
            sp        = seasonal_period if seasonal_period and seasonal_period > 0 else 1
            mase_val  = _mase(yt, yp, series_df[column].dropna().values, sp)

        row      = result["summary"].copy()
        mape_val = float(row["MAPE"].iloc[0])
        rmse_val = float(row["RMSE"].iloc[0])

        if np.isinf(mape_val) or np.isnan(mape_val) or mape_val > 500:
            return None

        row["DirectionalAcc"] = round(dir_acc,   4) if dir_acc   is not None else 0.5
        row["MAE"]            = round(mae_val,   4) if mae_val   is not None else None
        row["SMAPE"]          = round(smape_val, 4) if smape_val is not None else None
        row["MASE"]           = round(mase_val,  4) if mase_val  is not None else None

        fc_vals_chk = (fc_df["Forecast"].values
                       if not fc_df.empty and "Forecast" in fc_df.columns
                       else np.array([]))
        flatness  = _forecast_flatness(fc_vals_chk, hist_vals)
        seas_str  = (diagnostics or {}).get("seasonality_strength", 0) or 0
        rank_mape = mape_val

        if not forced:
            if flatness < 0.05 or _quarterly_trend_flat(fc_vals_chk, hist_vals):
                print(f"   [selector] REJECTED {model_name} (flatness={flatness:.3f})")
                return None
            elif flatness < 0.20 and seas_str > 0.20:
                rank_mape = mape_val * 2.0
                print(f"   [selector] {model_name}: penalty 2× "
                      f"(flatness={flatness:.3f}, seas={seas_str:.2f})")
            elif flatness < 0.40 and seas_str > 0.20:
                rank_mape = mape_val * 3.0
                print(f"   [selector] {model_name}: penalty 3× "
                      f"(flatness={flatness:.3f}, seas={seas_str:.2f})")

        # ── 3-fold expanding-window cross-validation ──────────────────────────
        cv_mape = _cv_score(model_name, series_df, column, forecast_horizon,
                            freq, seasonal_period, allow_seasonal)
        if np.isfinite(cv_mape):
            row["CV_MAPE"] = round(cv_mape, 4)
            # Blend single-split and CV MAPE; CV is more robust across time windows
            rank_mape = 0.65 * rank_mape + 0.35 * cv_mape
            print(f"   [selector] {model_name}: CV_MAPE={cv_mape:.2f}%  "
                  f"rank_mape={rank_mape:.2f}%")
        else:
            row["CV_MAPE"] = None

        row["RankMAPE"]       = round(rank_mape, 4)
        row["CompositeScore"] = round(
            composite_score(mape_val, rmse_val,
                            dir_acc if dir_acc is not None else 0.5,
                            rmse_ref=rmse_ref), 4)
        result["summary"] = row
        return row, result

    except Exception:
        return None


# ── Main selection pipeline ───────────────────────────────────────────────────

def select_and_run_models(series_df, column, forecast_horizon, freq,
                          diagnostics, allow_seasonal=True):
    """
    Run 4 recommended models in parallel; escalate to Prophet when needed.

    Prophet trigger conditions (any one is sufficient):
      (a) ALL fast models rejected (flat / constant-rate / explosive)
      (b) Best MAPE of accepted models > 8%
    """
    seasonal_period = get_seasonal_period(freq)
    usable_length   = len(series_df)

    candidates = recommend_models(diagnostics, allow_seasonal,
                                  usable_length, seasonal_period)
    print(f"   [selector] candidates={candidates} "
          f"(seas={diagnostics.get('seasonality_strength',0):.0%}, "
          f"trend={diagnostics.get('trend_strength',0):.2f}, "
          f"stationary={diagnostics.get('is_stationary','?')})")

    try:
        rmse_ref = max(abs(series_df[column].mean()), 1.0)
    except Exception:
        rmse_ref = 1.0

    def _eligible(name):
        if name in ("SeasonalNaive", "SARIMA", "AutoSARIMA", "SeasonalAutoARIMA",
                    "STLEnsemble", "SeasonalLinear"):
            return (seasonal_period is not None
                    and usable_length >= 2 * seasonal_period)
        return True

    eligible = [m for m in candidates if _eligible(m)]
    for bf in ["AutoARIMA","ETS","ARIMA","AutoSARIMA"]:
        if len(eligible) >= 3: break
        if bf not in eligible: eligible.append(bf)

    import os as _os
    _max_workers = int(_os.environ.get("FORECAST_MODEL_WORKERS", 4))
    with ThreadPoolExecutor(max_workers=min(len(eligible), _max_workers)) as ex:
        futures = {
            ex.submit(_run_model_for_selection, name, series_df, column,
                      forecast_horizon, freq, seasonal_period, allow_seasonal,
                      rmse_ref, diagnostics): name
            for name in eligible
        }
        results, summary_rows = [], []
        for future in as_completed(futures):
            scored = future.result()
            if scored is not None:
                row, res = scored
                summary_rows.append(row)
                results.append(res)

    # ── Prophet trigger ────────────────────────────────────────────────────────
    all_rejected     = len(results) == 0
    best_mape_so_far = (float(pd.concat(summary_rows, ignore_index=True)
                              .sort_values("RankMAPE").iloc[0]["MAPE"])
                        if summary_rows else np.inf)
    should_try_prophet = allow_seasonal and (
        all_rejected or best_mape_so_far > 8.0)

    if should_try_prophet:
        reason = ("all fast models flat/constant/explosive"
                  if all_rejected else f"MAPE={best_mape_so_far:.1f}%>8%")
        try:
            print(f"   [selector] Trying Prophet ({reason})…")
            ps = _run_model_for_selection(
                "Prophet", series_df, column, forecast_horizon,
                freq, seasonal_period, allow_seasonal, rmse_ref, diagnostics)
            if ps is not None:
                p_row, p_res = ps
                summary_rows.append(p_row)
                results.append(p_res)
                print(f"   [selector] Prophet MAPE={float(p_row['MAPE'].iloc[0]):.2f}%")
        except Exception as _pe:
            print(f"   [selector] Prophet failed: {_pe}")

    # ── Hard fallback — Prophet first, then ETS/AutoSARIMA ──────────────────────
    if not results:
        print("   [selector] all models rejected — defaulting to Prophet")
        fallbacks = (["Prophet","ETS","AutoSARIMA"]
                     if allow_seasonal else ["Prophet","ETS","AutoARIMA"])
        for fb in fallbacks:
            if not _eligible(fb): continue
            scored = _run_model_for_selection(
                fb, series_df, column, forecast_horizon,
                freq, seasonal_period, allow_seasonal, rmse_ref, diagnostics)
            if scored is not None:
                row, res = scored
                summary_rows.append(row); results.append(res)
                break

    if not results: return None

    all_summaries = (
        pd.concat(summary_rows, ignore_index=True)
        .sort_values(by=["RankMAPE","RMSE"], ascending=[True,True])
        .reset_index(drop=True)
    )
    if "MAPE" not in all_summaries.columns: return None

    best_model_name = all_summaries.iloc[0]["Model"]
    best_result     = next(r for r in results
                           if r["summary"]["Model"].iloc[0] == best_model_name)
    return {
        "best_model_name":     best_model_name,
        "best_result":         best_result,
        "all_model_summaries": all_summaries,
        "regime":              "recommended",
    }


# ── Forced-model runner ────────────────────────────────────────────────────────

def run_forced_model(series_df, column, forecast_horizon, freq,
                     diagnostics, model_name, allow_seasonal=True):
    if model_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{model_name}'. "
                         f"Available: {list(MODEL_REGISTRY.keys())}")
    seasonal_period = get_seasonal_period(freq)
    try:
        rmse_ref = max(abs(series_df[column].mean()), 1.0)
    except Exception:
        rmse_ref = 1.0

    scored = _run_model_for_selection(
        model_name, series_df, column, forecast_horizon,
        freq, seasonal_period, allow_seasonal, rmse_ref, diagnostics,
        forced=True)
    if scored is None:
        raise ValueError(
            f"Model '{model_name}' failed for '{column}'. Try a different model.")

    row, result = scored
    summary = pd.DataFrame([row]) if isinstance(row, dict) else row
    summary["Rank"] = 1
    return {
        "best_model_name":     model_name,
        "best_result":         result,
        "all_model_summaries": summary,
        "regime":              "forced",
    }