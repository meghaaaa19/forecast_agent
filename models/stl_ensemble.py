"""
stl_ensemble.py  —  STL Decomposition Ensemble

Decomposes historical data using STL (Seasonal-Trend decomposition via LOESS),
forecasts the deseasonalized series (trend + residual) with ARIMA(1,1,1), then
replays the historical seasonal shape — scaled by the trend growth ratio — for the
forecast horizon.

WHY THIS MODEL
--------------
The historical seasonal component is *extracted directly from your data*, so the
forecast always shows peaks in the correct months with the correct shape, just
scaled forward by the projected trend growth.  This is the most reliable way to
guarantee that sharp FMCG confectionery peaks (e.g. Christmas, Easter) reappear
in the forecast.

MULTIPLICATIVE AUTO-DETECTION
------------------------------
If all historical values are strictly positive AND the seasonal amplitude is more
than 15% of the mean trend level, the model uses a multiplicative decomposition:
the seasonal component is stored as a ratio (series / trend - 1) rather than an
absolute offset.  At forecast time the ratio is multiplied back onto the trend,
which correctly scales peaks up as the overall level grows.

OUTPUT
------
Returns the standard {summary, forecast, backtest} dict used by every other model
so it integrates with the selector, export, and plot pipeline without any special
handling.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing as _ES
import warnings

warnings.filterwarnings("ignore")


# ── Utilities ─────────────────────────────────────────────────────────────────

def _fail(name="STLEnsemble"):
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
    return df if len(df) >= 24 else None   # need at least 2 full seasonal cycles


def _future_dates(last_date, horizon, freq):
    return pd.date_range(start=last_date, periods=horizon + 1, freq=freq)[1:]


def _eval(y_true, y_pred):
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    denom = np.where(np.abs(y_true) < 1e-9, 1.0, np.abs(y_true))
    mape  = float(np.mean(np.abs(y_true - y_pred) / denom) * 100)
    return rmse, mape


# ── Core helpers ──────────────────────────────────────────────────────────────

def _is_multiplicative(series, seasonal_comp, trend_comp):
    """Auto-detect: use multiplicative mode when all positive and seasonal
    peak-to-trough > 15% of trend mean (typical for FMCG data)."""
    if not bool(np.all(series > 0)):
        return False
    seas_amp   = float(np.max(seasonal_comp) - np.min(seasonal_comp))
    trend_mean = float(np.mean(np.abs(trend_comp)))
    return trend_mean > 1e-9 and (seas_amp / trend_mean) > 0.15


def _arima_trend(d):
    """Return statsmodels-compatible trend string for ARIMA with integration d.
    d=0 → 'c' (constant level); d=1 → 't' (constant drift); d≥2 → 'n'.
    Rule: trend order must equal or exceed d to survive differencing.
    """
    if d == 0: return 'c'
    if d == 1: return 't'
    return 'n'


def _best_trend_forecast(trend_series, horizon):
    """
    Collect ALL candidate trend forecasts, validate each on a held-out window,
    return WEIGHTED BLEND of the top-2 (inverse-MAE weights).

    Candidates:
      A) ARIMA variants  — autoregressive + drift; trend param correct per d
      B) Holt undamped   — current slope extrapolated (no flattening)
      C) Linear poly-fit — full-history slope; always finite fallback
      C2) Recent-window linear (last 18 / 24 months) — current momentum slope
      D) Velocity AR(1)  — AR on monthly increments → dynamic QoQ rates

    NOTE: Damped Holt is intentionally EXCLUDED.  For the STL trend (a smooth
    signal) damped Holt always converges phi ≈ 0.99 (nearly undamped), yet at
    long horizons (3+ years) its slope does decay toward zero, producing flat
    forecasts.  On the STL trend there is no benefit over undamped Holt.
    """
    n        = len(trend_series)
    val_size = max(3, min(8, n // 8))
    if n <= val_size + 4:
        val_size = max(2, n // 5)

    train_t = trend_series[:-val_size]
    val_t   = trend_series[-val_size:]
    all_pos = bool(np.all(trend_series > 0))

    if len(train_t) < 4:
        x = np.arange(n, dtype=float)
        p = np.polyfit(x, trend_series, 1)
        return np.polyval(p, np.arange(n, n + horizon, dtype=float))

    candidates = []   # list of (validation_MAE, full_forecast_array)

    def _try(fit_fn, fc_fn):
        try:
            m_tr = fit_fn(train_t)
            pred = np.asarray(fc_fn(m_tr, val_size))
            if not np.all(np.isfinite(pred)):
                return
            err = float(np.mean(np.abs(val_t - pred)))
            m_full = fit_fn(trend_series)
            fc = np.asarray(fc_fn(m_full, horizon))
            if np.all(np.isfinite(fc)):
                candidates.append((err, fc))
        except Exception:
            pass

    # A) ARIMA variants — trend param matched to d so statsmodels doesn't reject
    for order in [(1,1,1), (0,1,1), (1,1,0), (2,1,1), (1,0,0), (0,1,2)]:
        d = order[1]
        _try(
            lambda data, o=order, tr=_arima_trend(order[1]): ARIMA(data, order=o, trend=tr).fit(),
            lambda m, s: np.array(m.forecast(steps=s)),
        )

    # B) Holt undamped — smooth linear extrapolation of current slope
    for tt in (["add", "mul"] if all_pos else ["add"]):
        _try(
            lambda d, t=tt: _ES(
                d, trend=t, damped_trend=False, initialization_method="estimated"
            ).fit(optimized=True),
            lambda m, s: np.array(m.forecast(s)),
        )

    # C) Linear poly-fit over full history
    try:
        xtr   = np.arange(len(train_t), dtype=float)
        ptr   = np.polyfit(xtr, train_t, 1)
        pred_v = np.polyval(ptr, np.arange(len(train_t), len(train_t) + val_size, dtype=float))
        err = float(np.mean(np.abs(val_t - pred_v)))
        xf  = np.arange(n, dtype=float)
        pf  = np.polyfit(xf, trend_series, 1)
        fc  = np.polyval(pf, np.arange(n, n + horizon, dtype=float))
        if np.all(np.isfinite(fc)):
            candidates.append((err, fc))
    except Exception:
        pass

    # C2) Recent-window linear (18 / 24 months) — captures current momentum
    for win in [18, 24]:
        if len(train_t) > win + val_size:
            try:
                recent_tr = train_t[-win:]
                xtr = np.arange(len(recent_tr), dtype=float)
                ptr = np.polyfit(xtr, recent_tr, 1)
                pred_v = np.polyval(
                    ptr, np.arange(len(recent_tr), len(recent_tr) + val_size, dtype=float))
                err = float(np.mean(np.abs(val_t - pred_v)))
                recent_full = trend_series[-win:]
                xf  = np.arange(len(recent_full), dtype=float)
                pf  = np.polyfit(xf, recent_full, 1)
                fc  = trend_series[-1] + pf[0] * np.arange(1, horizon + 1, dtype=float)
                if np.all(np.isfinite(fc)):
                    candidates.append((err, fc))
            except Exception:
                pass

    # D) Velocity model — AR(1) on monthly increments → dynamic QoQ rates
    try:
        velocity_tr  = np.diff(train_t)
        n_vel = len(velocity_tr)
        v_val_size = max(2, val_size - 1)
        if n_vel >= 8 and n_vel > v_val_size + 4:
            v_train = velocity_tr[:-v_val_size]
            v_val   = velocity_tr[-v_val_size:]
            best_vel_fc  = None
            best_vel_err = np.inf
            for v_order in [(1, 0, 0), (2, 0, 0), (1, 0, 1)]:
                try:
                    mv = ARIMA(v_train, order=v_order, trend="c").fit()
                    pv = np.array(mv.forecast(steps=v_val_size))
                    ev = float(np.mean(np.abs(v_val - pv)))
                    if ev < best_vel_err:
                        best_vel_err = ev
                        mv2 = ARIMA(velocity_tr, order=v_order, trend="c").fit()
                        best_vel_fc = np.array(mv2.forecast(steps=horizon))
                except Exception:
                    pass
            if best_vel_fc is not None and np.all(np.isfinite(best_vel_fc)):
                level_start = float(train_t[-1])
                integrated_val = level_start + np.cumsum(best_vel_fc[:v_val_size])
                n_cmp = min(len(integrated_val), len(val_t))
                err_level = float(np.mean(np.abs(val_t[:n_cmp] - integrated_val[:n_cmp])))
                fc_vel = trend_series[-1] + np.cumsum(best_vel_fc[:horizon])
                last = abs(trend_series[-1]) if abs(trend_series[-1]) > 1e-9 else 1.0
                fc_vel = np.clip(fc_vel, -4 * last, 4 * last)
                if np.all(np.isfinite(fc_vel)):
                    candidates.append((err_level, fc_vel))
    except Exception:
        pass

    if not candidates:
        return np.full(horizon, float(trend_series[-1]))

    # Sort by validation MAE; blend top-2 with inverse-MAE weights.
    candidates.sort(key=lambda x: x[0])
    top = candidates[:2]
    if len(top) == 1 or top[0][0] < 1e-12:
        return top[0][1]
    w1 = 1.0 / max(top[0][0], 1e-9)
    w2 = 1.0 / max(top[1][0], 1e-9)
    total = w1 + w2
    blended = (w1 * top[0][1] + w2 * top[1][1]) / total

    # Ensure trend doesn't 'crash' into negative/zero if the history was positive
    if np.all(trend_series > 0):
        # Allow it to drop, but set a floor at 1% of the mean level to keep it plausible
        floor = 0.01 * float(np.mean(trend_series))
        blended = np.maximum(blended, floor)

    return blended


def _weighted_seasonal_cycle(seas_comp, seasonal_period):
    """90 % most-recent cycle + 10 % prior cycle to preserve peak amplitude."""
    if len(seas_comp) >= 2 * seasonal_period:
        recent = seas_comp[-seasonal_period:]
        prior  = seas_comp[-2 * seasonal_period:-seasonal_period]
        return 0.90 * recent + 0.10 * prior
    return seas_comp[-seasonal_period:].copy()


def _stl_decompose(series, seasonal_period):
    """
    Run STL; return (trend, seasonal, residual).
    We use a very long trend window (4 * seasonal_period + 1 = 49 months) to
    ensure the trend remains a stable, strategic baseline that ignores
    all seasonal and local fluctuations.
    """
    n = len(series)
    t_win = min(max(2 * seasonal_period + 1, 49), n if n % 2 == 1 else n - 1)
    stl = STL(series, period=seasonal_period, trend=t_win, robust=False)
    res = stl.fit()
    return res.trend, res.seasonal, res.resid


def _project_seasonal_additive(seas_comp, trend_comp, trend_fc, horizon, seasonal_period):
    """Tile weighted 2-cycle seasonal forward, SCALED by trend growth ratio."""
    last_cycle = _weighted_seasonal_cycle(seas_comp, seasonal_period)
    hist_trend_level = float(np.mean(np.abs(trend_comp[-seasonal_period:])))
    if hist_trend_level < 1e-9:
        hist_trend_level = 1.0

    projected = np.zeros(horizon, dtype=float)
    for i in range(horizon):
        cycle_idx = i % seasonal_period
        fc_trend_level = abs(float(trend_fc[i]))
        growth_ratio   = fc_trend_level / hist_trend_level if hist_trend_level > 1e-9 else 1.0
        growth_ratio   = max(0.5, min(growth_ratio, 3.0))
        projected[i]   = last_cycle[cycle_idx] * growth_ratio
    return projected


def _project_seasonal_multiplicative(series, trend_comp, trend_fc, horizon, seasonal_period):
    """Use weighted 2-cycle ratio blend for smoother multiplicative seasonal."""
    with np.errstate(divide="ignore", invalid="ignore"):
        tf_safe = np.where(np.abs(trend_comp) > 1e-9, trend_comp, 1.0)
        ratios  = series / tf_safe - 1.0
    last_ratios = _weighted_seasonal_cycle(ratios, seasonal_period)

    hist_trend_level = float(np.mean(np.abs(trend_comp[-seasonal_period:])))
    if hist_trend_level < 1e-9:
        hist_trend_level = 1.0

    projected = np.zeros(horizon, dtype=float)
    for i in range(horizon):
        cycle_idx = i % seasonal_period
        fc_trend_level = abs(float(trend_fc[i]))
        
        # HYBRID SCALING: In strategic 5-year forecasts, peaks often maintain
        # their absolute 'Mountain' size even if the 'Valley' sinks.
        # We blend the multiplicative ratio (which drops with trend)
        # with an absolute baseline (which stays constant).
        
        # Multiplicative part (shrinks with trend)
        m_scale = (fc_trend_level / hist_trend_level) ** 0.85
        
        # Additive part (protects absolute size)
        a_scale = 1.0 # 100% of historical absolute amplitude
        
        # Blend: more additive for long-horizon declines
        blend_factor = 0.5 if fc_trend_level < hist_trend_level else 0.8
        amp_scale = blend_factor * m_scale + (1.0 - blend_factor) * a_scale
        
        amp_scale = max(0.9, min(amp_scale, 2.5))
        projected[i] = last_ratios[cycle_idx] * amp_scale
    return projected


# ── Public entry point ────────────────────────────────────────────────────────

def run_stl_ensemble(series_df, column, forecast_horizon, freq, seasonal_period=None):
    """
    STL Decomposition Ensemble forecast.

    1. STL decompose → trend + seasonal + residual
    2. ARIMA(1,1,1) on deseasonalized series (trend + residual)
    3. Project seasonal forward by tiling the last seasonal cycle,
       scaled by trend growth (multiplicative) or unchanged (additive)
    4. Recombine: trend_fc + seas_proj (additive) or trend_fc×(1+ratio_proj) (multiplicative)
    5. 95 % CI from residual std × √h
    """
    if seasonal_period is None:
        seasonal_period = 12

    df = _prep(series_df, column)
    if df is None:
        return _fail()

    series = df[column].values.astype(float)
    n      = len(series)
    test_size = min(12, n // 4)
    if test_size < 3:
        return _fail()

    train = series[:-test_size]
    test  = series[-test_size:]

    # ── Step 1: Backtest ──────────────────────────────────────────────────────
    try:
        trend_bt, seas_bt, resid_bt = _stl_decompose(train, seasonal_period)
        mult = _is_multiplicative(train, seas_bt, trend_bt)

        # Forecast the SMOOTH STL trend only (not trend+residual).
        # The residual is noise — forecasting it adds error, not signal.
        # Residual variance is used for CI at the end.
        trend_fc_bt = _best_trend_forecast(trend_bt, test_size)

        if mult:
            ratio_proj_bt = _project_seasonal_multiplicative(
                train, trend_bt, trend_fc_bt, test_size, seasonal_period)
            bt_forecast = trend_fc_bt * (1.0 + ratio_proj_bt)
        else:
            seas_proj_bt = _project_seasonal_additive(
                seas_bt, trend_bt, trend_fc_bt, test_size, seasonal_period)
            bt_forecast  = trend_fc_bt + seas_proj_bt

        bt_forecast = np.asarray(bt_forecast, dtype=float)
        rmse, mape  = _eval(test, bt_forecast)
        if not np.isfinite(mape) or mape > 500:
            return _fail()

    except Exception:
        return _fail()

    # ── Step 2: Full fit on complete series ───────────────────────────────────
    try:
        trend_full, seas_full, resid_full = _stl_decompose(series, seasonal_period)
        mult_full = _is_multiplicative(series, seas_full, trend_full)

        # Forecast smooth STL trend on full series
        trend_fc_full = _best_trend_forecast(trend_full, forecast_horizon)

        if mult_full:
            ratio_proj_full = _project_seasonal_multiplicative(
                series, trend_full, trend_fc_full, forecast_horizon, seasonal_period)
            future_forecast = np.asarray(
                trend_fc_full * (1.0 + ratio_proj_full), dtype=float)
        else:
            seas_proj_full  = _project_seasonal_additive(
                seas_full, trend_full, trend_fc_full, forecast_horizon, seasonal_period)
            future_forecast = np.asarray(
                trend_fc_full + seas_proj_full, dtype=float)

        if not np.all(np.isfinite(future_forecast)):
            return _fail()

        # 95 % CI from full-series residual std
        res_std  = float(np.std(resid_full, ddof=1)) if len(resid_full) > 1 else 0.0
        h_arr    = np.arange(1, forecast_horizon + 1, dtype=float)
        margin   = 1.96 * res_std * np.sqrt(h_arr)
        lower_ci = future_forecast - margin
        upper_ci = future_forecast + margin
        # Sales cannot be negative: floor CI at 0 for all-positive series
        if np.all(series > 0):
            lower_ci = np.maximum(lower_ci, 0.0)

    except Exception:
        return _fail()

    fd = _future_dates(df["Period"].iloc[-1], forecast_horizon, freq)
    td = df.iloc[-test_size:].reset_index(drop=True)

    return {
        "summary":  pd.DataFrame({"Model": ["STLEnsemble"],
                                  "RMSE":  [round(rmse, 4)],
                                  "MAPE":  [round(mape, 4)]}),
        "forecast": pd.DataFrame({
            "Future Period Dates": fd,
            "Forecast":  future_forecast.tolist(),
            "Lower_CI":  lower_ci.tolist(),
            "Upper_CI":  upper_ci.tolist(),
        }),
        "backtest": pd.DataFrame({
            "Period":    td["Period"].values,
            "Actual":    td[column].values,
            "Predicted": bt_forecast,
        }),
    }
