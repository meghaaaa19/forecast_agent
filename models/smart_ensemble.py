"""
smart_ensemble.py  -  Multi-Model Smart Ensemble

DESIGN PHILOSOPHY
-----------------
Run COMPLETE individual models, each specialising in a different aspect of
the series, then blend with backtest-driven inverse-MAPE^2 weights.

  Model            | Strength
  -----------------+--------------------------------------------
  Seasonal Naive   | Exact peak shape (copies last year)
  Holt-Winters ETS | Trend x seasonal amplitude (mul or add)
  Holt ETS         | Pure trend projection, no seasonal noise
  ARIMA            | Autoregressive trend (best order by AIC)
  SARIMA           | Seasonal ARIMA (when series long enough)
  Prophet          | Changepoints + Fourier seasonality

BLENDING
--------
Each model is backtested on a held-out window (last min(12, n//4) periods).
Final forecast = (1/MAPE^2)-weighted average of all models that succeed.
Models with high backtest MAPE get near-zero weight automatically.

FMCG BEHAVIOUR
--------------
Declining trend + seasonal peaks (Chocolate, Premium):
  HW-mul scores best -> dominant weight -> trend preserved + peaks scaled.
  Seasonal Naive adds peak sharpness with lower weight.
Near-stationary + seasonal (Nut Spreads):
  HW and Seasonal Naive both score well -> roughly equal blend.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.holtwinters import ExponentialSmoothing as _ES
import threading
import warnings

warnings.filterwarnings("ignore")

_SMART_PROPHET_LOCK = threading.Lock()


# -- Utilities -----------------------------------------------------------------

def _fail(name="SmartEnsemble"):
    return {
        "summary":  pd.DataFrame({"Model": [name], "RMSE": [np.inf], "MAPE": [np.inf]}),
        "forecast": pd.DataFrame(columns=["Future Period Dates", "Forecast",
                                          "Lower_CI", "Upper_CI"]),
        "backtest": pd.DataFrame(columns=["Period", "Actual", "Predicted"]),
    }


def _prep(series_df, column):
    df = series_df.copy().sort_values("Period").reset_index(drop=True)
    fi = df[column].first_valid_index()
    li = df[column].last_valid_index()
    if fi is None or li is None:
        return None
    df = df.loc[fi:li].dropna(subset=[column]).reset_index(drop=True)
    return df if len(df) >= 24 else None


def _future_dates(last_date, horizon, freq):
    return pd.date_range(start=last_date, periods=horizon + 1, freq=freq)[1:]


def _eval(y_true, y_pred):
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    denom = np.where(np.abs(y_true) < 1e-9, 1.0, np.abs(y_true))
    mape = float(np.mean(np.abs(y_true - y_pred) / denom) * 100)
    return rmse, mape


# -- Individual model helpers --------------------------------------------------

def _seasonal_naive(values, horizon, sp):
    """
    Seasonal Naive: f(t+h) = y(t + h - sp).
    Preserves exact peak shape from the last cycle.
    Gets low ensemble weight on trending series (its backtest MAPE reflects that).
    """
    n = len(values)
    if n < sp:
        return np.full(horizon, float(values[-1]))
    result = np.empty(horizon, dtype=float)
    for h in range(horizon):
        result[h] = float(values[n - sp + (h % sp)])
    return result


def _ets_hw(values, horizon, sp):
    """
    Holt-Winters triple ETS: optimised trend + seasonal component.
    Tries mul-mul first (best for FMCG multiplicative peaks),
    then add-mul, then add-add as fallbacks.
    """
    all_pos = bool(np.all(np.asarray(values) > 0))
    combos = [("mul", "mul"), ("add", "mul"), ("add", "add")] if all_pos \
             else [("add", "add")]
    for trend_t, seas_t in combos:
        for init in ("estimated", "heuristic"):
            try:
                m = _ES(
                    values, trend=trend_t, seasonal=seas_t,
                    seasonal_periods=sp, initialization_method=init,
                ).fit(optimized=True)
                fc = np.array(m.forecast(horizon))
                if np.all(np.isfinite(fc)):
                    return fc
            except Exception:
                pass
    return None


def _ets_holt(values, horizon):
    """Holt double ETS: trend only (no seasonal component)."""
    all_pos = bool(np.all(np.asarray(values) > 0))
    for trend_t in (["mul", "add"] if all_pos else ["add"]):
        try:
            m = _ES(
                values, trend=trend_t, initialization_method="estimated",
            ).fit(optimized=True)
            fc = np.array(m.forecast(horizon))
            if np.all(np.isfinite(fc)):
                return fc
        except Exception:
            pass
    return None


def _arima_fc(values, horizon):
    """
    Best ARIMA by AIC.
    Tries both integrated (d=1) and stationary (d=0) candidates.
    Stationary d=0 with trend='c' produces mean-reverting / gently drifting
    forecasts — prevents d=1 from monopolising when the series is not strongly
    non-stationary, which was causing unrealistically steep long-run declines.
    trend param: d=0 → 'c'; d=1 → 't' (avoids statsmodels ValueError).
    """
    best_fc  = None
    best_aic = np.inf
    candidates = [
        # d=1 — differenced; use trend='t' (= constant drift)
        ((1, 1, 1), 't'), ((0, 1, 1), 't'), ((1, 1, 0), 't'),
        ((2, 1, 0), 't'), ((0, 1, 2), 't'),
        # d=0 — stationary; mean-reverting, won't collapse at long horizons
        ((1, 0, 1), 'c'), ((2, 0, 0), 'c'), ((0, 0, 1), 'c'),
        ((1, 0, 0), 'c'),
    ]
    for order, tr in candidates:
        try:
            m = ARIMA(values, order=order, trend=tr).fit()
            fc = np.array(m.forecast(steps=horizon))
            if np.all(np.isfinite(fc)) and m.aic < best_aic:
                best_aic = m.aic
                best_fc  = fc
        except Exception:
            pass
    return best_fc


def _sarima_fc(values, horizon, sp):
    """
    SARIMA: select best model by AIC across multiple orders.
    Candidates include both D=1 (seasonal differencing) and D=0 variants.
    D=1 models use trend='n' to avoid the extra deterministic drift term that
    gets added by 'trend=t' when both d=1 and D=1 are active — that drift
    causes unrealistically steep long-run declines on mildly-trending series.
    D=0 models use trend='c' (gentle constant drift from regular differencing).
    Skipped when series has fewer than 2 full cycles + 6 extra points.
    """
    if len(values) < 2 * sp + 6:
        return None
    best_fc  = None
    best_aic = np.inf
    candidates = [
        # D=1: strongly seasonal
        ((1, 1, 1), (1, 1, 1, sp), 'n'),
        ((2, 1, 1), (1, 1, 1, sp), 'n'),
        ((0, 1, 1), (0, 1, 1, sp), 'n'),
        ((1, 1, 0), (0, 1, 1, sp), 'n'),
        ((1, 1, 2), (0, 1, 1, sp), 'n'),
        # D=0: conservative
        ((1, 1, 1), (1, 0, 0, sp), 'c'),
        ((2, 1, 0), (1, 0, 0, sp), 'c'),
        ((1, 1, 2), (0, 0, 1, sp), 'c'),
    ]
    for o, so, tr in candidates:
        try:
            m  = SARIMAX(values, order=o, seasonal_order=so, trend=tr).fit(disp=False)
            fc = np.array(m.forecast(steps=horizon))
            if np.all(np.isfinite(fc)) and m.aic < best_aic:
                best_aic = m.aic
                best_fc  = fc
        except Exception:
            pass
    return best_fc


def _prophet_fc(dates, values, horizon, freq):
    """Prophet with multiplicative seasonality. Silently skipped if not installed."""
    try:
        import logging
        from prophet import Prophet
        logging.getLogger("prophet").setLevel(logging.WARNING)
        logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
        all_pos = bool(np.all(values > 0))
        df_p = pd.DataFrame({"ds": pd.to_datetime(dates), "y": values.astype(float)})
        m = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=False,
            daily_seasonality=False,
            seasonality_mode="multiplicative" if all_pos else "additive",
        )
        with _SMART_PROPHET_LOCK:
            m.fit(df_p)
        future = m.make_future_dataframe(periods=horizon, freq=freq)
        fc = m.predict(future)["yhat"].values[-horizon:]
        if np.all(np.isfinite(fc)):
            return fc
    except Exception:
        pass
    return None


# -- Public Entry Point --------------------------------------------------------

def run_smart_ensemble(series_df, column, forecast_horizon, freq, seasonal_period=None):
    """
    Multi-model smart ensemble: backtest-weighted blend.

    Models attempted (each backtested on a held-out window):
      Seasonal Naive   - exact last-cycle peak replay
      Holt-Winters ETS - multiplicative/additive trend + seasonal
      Holt ETS         - trend-only (no seasonal noise)
      ARIMA            - autoregressive trend (best order by AIC)
      SARIMA           - seasonal ARIMA (if series >= 2 cycles + 6 months)
      Prophet          - changepoint trend + Fourier seasonal (if installed)

    Blend weight = 1 / max(backtest_MAPE^2, 0.25)
    Poor models self-attenuate; no model is artificially excluded.
    """
    if seasonal_period is None:
        seasonal_period = 12
    sp = seasonal_period

    df = _prep(series_df, column)
    if df is None:
        return _fail()

    series = df[column].values.astype(float)
    dates  = df["Period"].values
    n      = len(series)

    # -- Evaluation Folds (Rolling-Origin Backtest) ---------------------
    # We use 2 folds (last cycle + cycle before) for weight stability.
    test_size = min(12, n // 5)
    folds = [
        # Fold 1: last 12 months
        (series[:-test_size], series[-test_size:]),
        # Fold 2: 12 months prior
        (series[:-2*test_size], series[-2*test_size:-test_size])
    ] if n >= 3 * test_size else [(series[:-test_size], series[-test_size:])]

    full_fcs = {}
    mapes    = {}
    bt_blend_list = [] # needed for final MAPE

    def _register(name, model_fn, *args):
        f_mapes = []
        try:
            full_fc = model_fn(series, forecast_horizon, *args)
            if full_fc is None or not np.all(np.isfinite(full_fc)): return
            for f_train, f_test in folds:
                bt_fc = model_fn(f_train, len(f_test), *args)
                if bt_fc is not None and np.all(np.isfinite(bt_fc)):
                    _, m_ = _eval(f_test, bt_fc)
                    f_mapes.append(m_)
            if f_mapes:
                mean_mape = float(np.mean(f_mapes))
                if 0 < mean_mape < 500:
                    full_fcs[name] = full_fc
                    mapes[name]    = mean_mape
        except Exception: pass

    _register("SeasonalNaive", _seasonal_naive, sp)
    _register("HoltWinters",   _ets_hw, sp)
    _register("Holt",          _ets_holt)
    _register("ARIMA",         _arima_fc)

    if n >= 2 * sp + 10:
        _register("SARIMA",    _sarima_fc, sp)

    try:
        p_dates = pd.to_datetime(dates)
        p_fc = _prophet_fc(p_dates, series, forecast_horizon, freq)
        if p_fc is not None:
             p_mapes = []
             for f_t, f_v in folds:
                 p_bt = _prophet_fc(p_dates[:len(f_t)], f_t, len(f_v), freq)
                 if p_bt is not None:
                     _, m_ = _eval(f_v, p_bt)
                     p_mapes.append(m_)
             if p_mapes:
                 full_fcs["Prophet"] = p_fc
                 mapes["Prophet"]    = float(np.mean(p_mapes))
    except Exception: pass

    if not mapes:
        return _fail()

    # Seasonal floor: for strongly seasonal series, ensure seasonal models
    # collectively dominate.
    _s_range = float(np.max(series) - np.min(series))
    _s_mean  = float(np.mean(np.abs(series)))
    # Relax threshold from 0.4 to 0.25 to catch more categories with real seasonal peaks
    _strong_seasonal = _s_mean > 1e-9 and (_s_range / _s_mean) > 0.25

    # Inverse-MAPE^2 weights
    weights = {name: 1.0 / max(mape ** 2, 0.25) for name, mape in mapes.items()}

    # Seasonal dominance: if the series is seasonal, we ensure seasonal models
    # have at least 75% of total weight. Otherwise the 'smooth' ARIMA/Holt
    # will average-away the peaks that clients value most.
    if _strong_seasonal:
        _seas_names = [n for n in weights if n in ("SeasonalNaive", "HoltWinters", "Prophet", "SARIMA")]
        _non_seas   = [n for n in weights if n not in _seas_names]
        if _seas_names and _non_seas:
            w_seas    = sum(weights[n] for n in _seas_names)
            w_nonseas = sum(weights[n] for n in _non_seas)
            # Target weight S / (S + N) = 0.75  =>  S = 3 * N
            target_seas = 3.0 * w_nonseas
            if w_seas < target_seas:
                scale = target_seas / max(w_seas, 1e-12)
                for nm in _seas_names:
                    weights[nm] *= scale

    total_w = sum(weights.values())
    full_blend = np.asarray(
        sum(weights[nm] * full_fcs[nm] for nm in weights) / total_w, dtype=float)

    # Re-run backtest on THE most recent window for the summary plot/MAPE
    f_train, f_test = folds[0]
    bt_preds = []
    for nm, w in weights.items():
        try:
             # Find model fn
             if nm == "SeasonalNaive": m_fn, args = _seasonal_naive, (sp,)
             elif nm == "HoltWinters": m_fn, args = _ets_hw, (sp,)
             elif nm == "Holt":        m_fn, args = _ets_holt, ()
             elif nm == "ARIMA":       m_fn, args = _arima_fc, ()
             elif nm == "SARIMA":      m_fn, args = _sarima_fc, (sp,)
             elif nm == "Prophet":     m_fn, args = _prophet_fc, (p_dates[:len(f_train)], freq)
             else: continue
             
             p = m_fn(f_train, len(f_test), *args)
             if p is not None: bt_preds.append(w * p)
             else: total_w -= w # model failed on this specific window
        except Exception: pass
        
    if not bt_preds or total_w <= 0: return _fail()
    bt_blend = np.asarray(sum(bt_preds) / total_w, dtype=float)

    rmse, mape = _eval(f_test, bt_blend)
    if not np.isfinite(mape) or mape > 500: return _fail()

    res_std  = float(np.std(f_test - bt_blend, ddof=1)) if len(f_test) > 1 else 0.0
    h_arr    = np.arange(1, forecast_horizon + 1, dtype=float)
    margin   = 1.96 * res_std * np.sqrt(h_arr)
    lower_ci = full_blend - margin
    upper_ci = full_blend + margin
    if np.all(series > 0): lower_ci = np.maximum(lower_ci, 0.0)

    fd = _future_dates(df["Period"].iloc[-1], forecast_horizon, freq)
    td = df.iloc[-len(f_test):].reset_index(drop=True)

    return {
        "summary": pd.DataFrame({"Model":["SmartEnsemble"],"RMSE":[round(rmse,4)],"MAPE":[round(mape,4)]}),
        "forecast": pd.DataFrame({
            "Future Period Dates": fd,
            "Forecast":  full_blend.tolist(),
            "Lower_CI":  lower_ci.tolist(),
            "Upper_CI":  upper_ci.tolist()
        }),
        "backtest": pd.DataFrame({
            "Period":    td["Period"].values,
            "Actual":    td[column].values,
            "Predicted": bt_blend
        }),
    }
