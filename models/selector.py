"""
selector.py  —  Model selection, scoring, and orchestration.

CHANGES vs prior version
-------------------------
FIX 1 — recommend_models() is now diagnostics-driven instead of returning
         the same three approved models every time.  Routing:
           • Short series (< 2×sp or < 30 obs) → ETS + AutoARIMA + SeasonalLinear
           • High seasonality (≥ 0.55)         → STLEnsemble + SmartEnsemble + SeasonalAutoARIMA
           • Strong trend (|t| ≥ 0.60) + seas  → STLEnsemble + LightGBM + SmartEnsemble
           • Stationary + weak seas/trend       → ETS + AutoARIMA + SmartEnsemble
           • Default                            → LightGBM + SmartEnsemble + STLEnsemble

FIX 2 — compute_confidence_score() now uses four components:
           ① Backtest MAPE accuracy  (0–50 pts)
           ② CI width vs forecast level (0–15 pts)
           ③ CV fold MAPE stability   (0–15 pts)
           ④ Data quality penalty     (0–15 pts)
         Cap: 85.  Previously was just 100 − mape, which was arithmetic nonsense.

FIX 3 — build_trend_seasonal_blend() now blends at the STL COMPONENT level
         (trend + seasonal decomposed from each forecast array) rather than
         averaging two raw forecast arrays.  Falls back to array blend when
         horizon < 2×sp.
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
    from models.lightgbm_model import run_lightgbm as _run_lightgbm
    _LIGHTGBM_AVAILABLE = True
except ImportError:
    _LIGHTGBM_AVAILABLE = False
    def _run_lightgbm(*a, **k):
        import pandas as pd, numpy as np
        return {"summary": pd.DataFrame({"Model": ["LightGBM"], "RMSE": [np.inf], "MAPE": [np.inf]}),
                "forecast": pd.DataFrame(columns=["Future Period Dates","Forecast","Lower_CI","Upper_CI"]),
                "backtest": pd.DataFrame(columns=["Period","Actual","Predicted"])}

try:
    from models.smart_ensemble import run_smart_ensemble as _run_smart_ensemble
    _SMART_ENSEMBLE_AVAILABLE = True
except ImportError:
    _SMART_ENSEMBLE_AVAILABLE = False
    def _run_smart_ensemble(*a, **k):
        import pandas as pd, numpy as np
        return {"summary": pd.DataFrame({"Model": ["SmartEnsemble"], "RMSE": [np.inf], "MAPE": [np.inf]}),
                "forecast": pd.DataFrame(columns=["Future Period Dates","Forecast","Lower_CI","Upper_CI"]),
                "backtest": pd.DataFrame(columns=["Period","Actual","Predicted"])}

def run_lightgbm(*args, **kwargs): return _run_lightgbm(*args, **kwargs)
def run_smart_ensemble(*args, **kwargs): return _run_smart_ensemble(*args, **kwargs)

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
    "LightGBM":         run_lightgbm,
    "SmartEnsemble":    run_smart_ensemble,
}

# Fallback set — used when recommended candidates all fail
_APPROVED_MODELS = ["LightGBM", "SmartEnsemble", "STLEnsemble"]


# ── FIX 1: Diagnostics-driven model recommendation ───────────────────────────

def recommend_models(diagnostics, allow_seasonal, usable_length, seasonal_period):
    """
    Select the 3-model candidate set based on series characteristics.
    All diagnostic signals from full_diagnostics are now used to route.
    """
    sp   = seasonal_period or 12
    diag = diagnostics or {}
    seas       = float(diag.get("seasonality_strength", 0) or 0)
    trend      = float(diag.get("trend_strength", 0) or 0)
    stationary = bool(diag.get("is_stationary", False))

    # Rule 1: short series — skip decomposition models
    if not allow_seasonal or usable_length < max(2 * sp, 30):
        return ["ETS", "AutoARIMA", "SeasonalLinear"]

    # Rule 2: dominant seasonality
    if seas >= 0.55:
        return ["STLEnsemble", "SmartEnsemble", "SeasonalAutoARIMA"]

    # Rule 3: strong trend with seasonality
    if abs(trend) >= 0.60 and allow_seasonal:
        return ["STLEnsemble", "LightGBM", "SmartEnsemble"]

    # Rule 4: stationary / flat-trend, low seasonality
    if stationary and seas < 0.30 and abs(trend) < 0.20:
        return ["ETS", "AutoARIMA", "SmartEnsemble"]

    # Rule 5: default
    return list(_APPROVED_MODELS)


# ── FIX 2: Multi-factor confidence score ─────────────────────────────────────

def compute_confidence_score(mape, forecast_df=None, hist_series=None,
                              cv_mapes=None, data_quality=None):
    """
    Multi-factor confidence score (0–85).

    ① Accuracy   (0–50): 50 × max(0, 1 − mape/50)
    ② CI width   (0–15): narrow CIs relative to forecast level
    ③ CV stability(0–15): low std of fold MAPEs = stable model
    ④ Data quality(0–15): penalise missing data

    Cap at 85 to prevent false certainty.
    """
    # ① Accuracy
    accuracy_pts = 50.0 * max(0.0, 1.0 - float(mape) / 50.0)

    # ② CI width
    ci_pts = 15.0
    if forecast_df is not None and not forecast_df.empty:
        if all(c in forecast_df.columns for c in ("Forecast", "Lower_CI", "Upper_CI")):
            fc_vals  = forecast_df["Forecast"].values
            ci_width = forecast_df["Upper_CI"].values - forecast_df["Lower_CI"].values
            fc_mean  = float(np.mean(np.abs(fc_vals))) if len(fc_vals) > 0 else 1.0
            if fc_mean > 1e-9:
                avg_width_pct = float(np.mean(ci_width)) / fc_mean * 100
                # CIs < 20% of level → 15 pts; > 80% → 0 pts
                ci_pts = max(0.0, min(15.0, 15.0 * (1.0 - (avg_width_pct - 20.0) / 60.0)))

    # ③ CV fold stability
    cv_pts = 10.0
    if cv_mapes is not None and len(cv_mapes) >= 2:
        cv_arr = np.asarray(cv_mapes, dtype=float)
        cv_arr = cv_arr[np.isfinite(cv_arr)]
        if len(cv_arr) >= 2:
            rel_std = float(np.std(cv_arr)) / max(float(np.mean(cv_arr)), 1e-9) * 100
            cv_pts  = max(0.0, min(15.0, 15.0 * (1.0 - (rel_std - 10.0) / 40.0)))

    # ④ Data quality
    dq_pts = 15.0
    if data_quality is not None:
        missing_pct = float(data_quality.get("missing_pct", 0) or 0)
        dq_pts = max(0.0, 15.0 - (missing_pct / 10.0) * 5.0)

    return round(min(85.0, accuracy_pts + ci_pts + cv_pts + dq_pts), 1)


# ── Flat / explosive detection (unchanged) ────────────────────────────────────

def _quarterly_trend_flat(forecast_values, hist_values=None):
    fc   = np.asarray(forecast_values, dtype=float)
    hist = (np.asarray(hist_values, dtype=float)
            if hist_values is not None else np.array([]))
    if is_explosive(fc, hist): return True
    return is_flat_or_constant_rate(fc, hist)


def _forecast_flatness(forecast_values, hist_values):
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


# ── Time-series Cross-Validation (unchanged) ──────────────────────────────────

_CV_SKIP_MODELS = {"Prophet", "Naive", "SeasonalNaive", "SmartEnsemble"}


def _cv_score(model_name, series_df, column, forecast_horizon,
              freq, seasonal_period, allow_seasonal, n_splits=3):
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
            if model_name in ("ETS", "STLEnsemble", "SeasonalLinear", "LightGBM"):
                res = fn(fold_df, column, cv_win, freq, sp)
            elif model_name in ("SARIMA", "AutoSARIMA", "SeasonalAutoARIMA"):
                if sp is None: continue
                res = fn(fold_df, column, cv_win, freq, sp)
            else:
                res = fn(fold_df, column, cv_win, freq)
            if res is None: continue
            m = float(res["summary"]["MAPE"].iloc[0])
            if np.isfinite(m) and m < 500:
                mapes.append(m)
        except Exception:
            continue

    return float(np.mean(mapes)) if mapes else np.inf


def _is_flat_forecast(forecast_values, hist_values):
    fc   = np.asarray(forecast_values, dtype=float)
    hist = np.asarray(hist_values,     dtype=float)
    fc   = fc[np.isfinite(fc)]
    hist = hist[np.isfinite(hist)]
    if len(fc) < 2 or len(hist) < 4: return False
    if is_explosive(fc, hist): return True
    if len(fc) < 24: return False
    gate1 = _forecast_flatness(fc, hist) < 0.02
    hist_range = float(np.max(hist) - np.min(hist))
    fc_range   = float(np.max(fc)   - np.min(fc))
    gate2 = (fc_range / hist_range) < 0.03 if hist_range > 1e-9 else False
    gate3 = is_flat_or_constant_rate(fc, hist)
    return gate1 or gate2 or gate3


# ── Single-model runner for selection (unchanged except SeasonalAutoARIMA added) ─

def _run_model_for_selection(model_name, series_df, column, forecast_horizon,
                             freq, seasonal_period, allow_seasonal, rmse_ref,
                             diagnostics=None, forced=False):
    try:
        model_fn = MODEL_REGISTRY[model_name]

        if model_name == "Prophet":
            result = model_fn(series_df, column, forecast_horizon, freq)
        elif model_name in ("SARIMA", "AutoSARIMA", "SeasonalAutoARIMA"):
            result = model_fn(series_df, column, forecast_horizon, freq, seasonal_period)
        elif model_name in ("SeasonalNaive", "ETS", "STLEnsemble", "SeasonalLinear",
                            "LightGBM", "SmartEnsemble"):
            result = model_fn(series_df, column, forecast_horizon, freq, seasonal_period)
        else:
            result = model_fn(series_df, column, forecast_horizon, freq)

        if result is None or "summary" not in result:
            return None

        fc_df     = result.get("forecast", pd.DataFrame())
        bt        = result.get("backtest", pd.DataFrame())
        hist_vals = series_df[column].dropna().values

        if not forced and not fc_df.empty and "Forecast" in fc_df.columns:
            fc_vals = fc_df["Forecast"].values
            if _is_flat_forecast(fc_vals, hist_vals):
                print(f"   [selector] REJECTED {model_name}: flat/constant-rate/explosive")
                return None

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
            if len(fc_vals_chk) >= 24 and (flatness < 0.02 or _quarterly_trend_flat(fc_vals_chk, hist_vals)):
                print(f"   [selector] REJECTED {model_name} (flatness={flatness:.3f})")
                return None
            elif flatness < 0.10 and seas_str > 0.30 and len(fc_vals_chk) >= 24:
                rank_mape = mape_val * 1.5

        cv_mape = _cv_score(model_name, series_df, column, forecast_horizon,
                            freq, seasonal_period, allow_seasonal)
        if np.isfinite(cv_mape):
            row["CV_MAPE"] = round(cv_mape, 4)
            rank_mape = 0.65 * rank_mape + 0.35 * cv_mape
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
        if name in ("LightGBM", "SmartEnsemble"):
            return usable_length >= 24
        return True

    eligible = [m for m in candidates if _eligible(m)]
    for bf in _APPROVED_MODELS:
        if len(eligible) >= 3: break
        if bf not in eligible and _eligible(bf):
            eligible.append(bf)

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

    if not results:
        print("   [selector] all recommended models rejected — retrying forced (no flat check)")
        for fb in _APPROVED_MODELS:
            if not _eligible(fb): continue
            scored = _run_model_for_selection(
                fb, series_df, column, forecast_horizon,
                freq, seasonal_period, allow_seasonal, rmse_ref, diagnostics,
                forced=True)
            if scored is not None:
                row, res = scored
                summary_rows.append(row)
                results.append(res)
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


# ── FIX 3: Component-level trend-seasonal blend ───────────────────────────────

def build_trend_seasonal_blend(series_df, column, comparison_df, freq,
                               seasonal_period, allow_seasonal, horizon,
                               diagnostics, _exec_fn):
    """
    Blend at the STL COMPONENT level.

    Instead of averaging two raw forecast arrays (which can cancel each other's
    seasonal peaks or produce incoherent shapes), we:
    1. STL-decompose each model's forecast array into (trend, seasonal).
    2. Blend trend components and seasonal components separately.
    3. Recompose the blended components.

    Falls back to the old array-level blend when horizon < 2×sp.
    """
    seas_str = float((diagnostics or {}).get("seasonality_strength", 0) or 0)
    if seas_str < 0.15 or not allow_seasonal or seasonal_period is None:
        return None, ""

    sp    = seasonal_period
    alpha = max(0.3, min(seas_str, 0.8))

    _SEASONAL_MODELS = {"STLEnsemble", "SeasonalLinear", "ETS", "AutoSARIMA",
                        "SARIMA", "SeasonalAutoARIMA", "SeasonalNaive", "Prophet",
                        "SmartEnsemble"}
    _TREND_MODELS    = {"ARIMA", "AutoARIMA", "SeasonalLinear", "Prophet",
                        "STLEnsemble", "LightGBM", "SmartEnsemble"}

    models_ranked   = [str(r["Model"]) for _, r in comparison_df.iterrows()]
    best_seas_name  = next((m for m in models_ranked if m in _SEASONAL_MODELS), None)
    best_trend_name = next((m for m in models_ranked if m in _TREND_MODELS), None)

    if best_seas_name is None or best_trend_name is None:
        return None, ""
    if best_seas_name == best_trend_name:
        return None, ""

    try:
        seas_result = _exec_fn(best_seas_name)
        if seas_result is None: return None, ""
        seas_fc = np.array(seas_result["forecast"]["Forecast"])
        if len(seas_fc) != horizon: return None, ""
    except Exception:
        return None, ""

    try:
        trend_result = _exec_fn(best_trend_name)
        if trend_result is None: return None, ""
        trend_fc = np.array(trend_result["forecast"]["Forecast"])
        if len(trend_fc) != horizon: return None, ""
    except Exception:
        return None, ""

    # ── Component-level blend (preferred) ────────────────────────────────────
    if horizon >= 2 * sp:
        try:
            from statsmodels.tsa.seasonal import STL as _STL

            def _stl_decompose_fc(fc_arr):
                r = _STL(fc_arr, period=sp, robust=False).fit()
                return r.trend, r.seasonal

            trend_s, seas_s = _stl_decompose_fc(seas_fc)
            trend_t, seas_t = _stl_decompose_fc(trend_fc)

            # alpha weights the seasonal model; (1-alpha) weights the trend model
            blended = (alpha * trend_s + (1.0 - alpha) * trend_t) + \
                      (alpha * seas_s  + (1.0 - alpha) * seas_t)

            info = (f"Component blend: {alpha:.0%} {best_seas_name} + "
                    f"{1-alpha:.0%} {best_trend_name} [STL component level]")
            print(f"   [pipeline] {info}")
            return blended.tolist(), info

        except Exception as e:
            print(f"   [pipeline] Component blend failed ({e}) — falling back to array blend")

    # ── Array-level fallback ──────────────────────────────────────────────────
    blended = alpha * seas_fc + (1.0 - alpha) * trend_fc
    info    = (f"Array blend: {alpha:.0%} {best_seas_name} + "
               f"{1-alpha:.0%} {best_trend_name}")
    print(f"   [pipeline] {info}")
    return blended.tolist(), info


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