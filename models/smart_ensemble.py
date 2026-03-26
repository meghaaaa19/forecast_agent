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
import warnings

warnings.filterwarnings("ignore")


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
        # D=1: seasonal differencing — good for strongly seasonal data
        ((1, 1, 1), (1, 1, 0, sp), 'n'),
        ((0, 1, 1), (0, 1, 1, sp), 'n'),
        ((1, 1, 0), (0, 1, 1, sp), 'n'),
        # D=0: no seasonal differencing — more conservative, avoids quadratic drift
        ((1, 1, 1), (1, 0, 0, sp), 'c'),
        ((1, 1, 0), (1, 0, 0, sp), 'c'),
        ((0, 1, 1), (0, 0, 1, sp), 'c'),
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

    test_size = min(12, n // 4)
    if test_size < 3:
        return _fail()

    train     = series[:-test_size]
    test_vals = series[-test_size:]

    bt_fcs   = {}
    full_fcs = {}
    mapes    = {}

    def _register(name, bt_fc, full_fc):
        if bt_fc is None or full_fc is None:
            return
        bt_fc   = np.asarray(bt_fc,   dtype=float)
        full_fc = np.asarray(full_fc, dtype=float)
        if len(bt_fc) != test_size or len(full_fc) != forecast_horizon:
            return
        if not (np.all(np.isfinite(bt_fc)) and np.all(np.isfinite(full_fc))):
            return
        _, mape_ = _eval(test_vals, bt_fc)
        if np.isfinite(mape_) and 0 < mape_ < 500:
            bt_fcs[name]   = bt_fc
            full_fcs[name] = full_fc
            mapes[name]    = mape_

    _register("SeasonalNaive",
              _seasonal_naive(train, test_size, sp),
              _seasonal_naive(series, forecast_horizon, sp))

    _register("HoltWinters",
              _ets_hw(train, test_size, sp),
              _ets_hw(series, forecast_horizon, sp))

    _register("Holt",
              _ets_holt(train, test_size),
              _ets_holt(series, forecast_horizon))

    _register("ARIMA",
              _arima_fc(train, test_size),
              _arima_fc(series, forecast_horizon))

    if n >= 2 * sp + 10:
        _register("SARIMA",
                  _sarima_fc(train, test_size, sp),
                  _sarima_fc(series, forecast_horizon, sp))

    _register("Prophet",
              _prophet_fc(dates[:-test_size], train, test_size, freq),
              _prophet_fc(dates, series, forecast_horizon, freq))

    if not mapes:
        return _fail()

    # ── Seasonal strength check ───────────────────────────────────────────
    # If the series has strong seasonality, ensure seasonal models are never
    # overwhelmed by non-seasonal ARIMA/Holt.  We measure seasonality as the
    # peak-to-trough range relative to the series mean.
    _s_range = float(np.max(series) - np.min(series))
    _s_mean  = float(np.mean(np.abs(series)))
    _strong_seasonal = _s_mean > 1e-9 and (_s_range / _s_mean) > 0.40

    # Inverse-MAPE^2 weighted blend.
    # Squaring more aggressively separates good from bad models.
    # Floor of 0.25 guards against near-zero MAPE edge cases.
    weights = {name: 1.0 / max(mape ** 2, 0.25) for name, mape in mapes.items()}

    # Seasonal floor: for strongly seasonal series, seasonal models collectively
    # receive at least 40% of the total weight so their peaks aren't diluted away.
    # Correct formula: target S / (S + N) = 0.40  =>  S = (0.40/0.60) * N
    if _strong_seasonal:
        _seas_names = [n for n in weights if n in ("SeasonalNaive", "HoltWinters")]
        _non_seas   = [n for n in weights if n not in _seas_names]
        if _seas_names and _non_seas:
            w_seas    = sum(weights[n] for n in _seas_names)
            w_nonseas = sum(weights[n] for n in _non_seas)
            # After scaling seasonal weights by `scale`, new total = scale*w_seas + w_nonseas
            # Target: scale*w_seas / (scale*w_seas + w_nonseas) = 0.40
            # => scale = 0.40 * w_nonseas / (0.60 * w_seas)
            target_seas = (0.40 / 0.60) * w_nonseas  # = (2/3) * w_nonseas
            if w_seas < target_seas:
                scale = target_seas / max(w_seas, 1e-12)
                for nm in _seas_names:
                    weights[nm] *= scale

    total_w = sum(weights.values())

    bt_blend   = np.asarray(
        sum(weights[nm] * bt_fcs[nm]   for nm in weights) / total_w, dtype=float)
    full_blend = np.asarray(
        sum(weights[nm] * full_fcs[nm] for nm in weights) / total_w, dtype=float)

    if not np.all(np.isfinite(full_blend)):
        return _fail()

    rmse, mape = _eval(test_vals, bt_blend)
    if not np.isfinite(mape) or mape > 500:
        return _fail()

    res_std  = float(np.std(test_vals - bt_blend, ddof=1)) if test_size > 1 else 0.0
    h_arr    = np.arange(1, forecast_horizon + 1, dtype=float)
    margin   = 1.96 * res_std * np.sqrt(h_arr)
    lower_ci = full_blend - margin
    upper_ci = full_blend + margin
    # Sales cannot be negative: floor CI at 0 for all-positive series
    if np.all(series > 0):
        lower_ci = np.maximum(lower_ci, 0.0)

    fd = _future_dates(df["Period"].iloc[-1], forecast_horizon, freq)
    td = df.iloc[-test_size:].reset_index(drop=True)

    return {
        "summary": pd.DataFrame({
            "Model": ["SmartEnsemble"],
            "RMSE":  [round(rmse, 4)],
            "MAPE":  [round(mape, 4)],
        }),
        "forecast": pd.DataFrame({
            "Future Period Dates": fd,
            "Forecast":  full_blend.tolist(),
            "Lower_CI":  lower_ci.tolist(),
            "Upper_CI":  upper_ci.tolist(),
        }),
        "backtest": pd.DataFrame({
            "Period":    td["Period"].values,
            "Actual":    td[column].values,
            "Predicted": bt_blend,
        }),
    }
