"""
ets.py  —  Holt-Winters Exponential Smoothing (ETS).

Key fixes vs prior versions
----------------------------
1. val_size was 12 steps, meaning only 3 QoQ rates were available during
   grid search, so Gate 4 (CV / std of QoQ) NEVER fired. Now val_size is
   at least 15 steps so Gate 4 can actually reject constant-rate configs.

2. The constant-rate penalty in _best_hw_config now also uses std_threshold
   (absolute), not just CV, so lightly varying rates (1%, 1.4%, 1.5%) are
   penalised before being selected.

3. In the flat/constant-rate retry, undamped trend variants are tried first
   (damping is the primary cause of constant-rate lock-in at long horizons).
   Multiplicative seasonal variants are tried for positive series.

4. Updated to use is_flat_or_constant_rate from flat_check (Gate 0 explosive
   + per-year YoY Gate 2 + tighter std Gate 4).
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from statsmodels.tsa.holtwinters import ExponentialSmoothing
import warnings
warnings.filterwarnings("ignore")

try:
    from models.flat_check import is_flat_or_constant_rate as _bad_fc, is_explosive
except ImportError:
    from flat_check import is_flat_or_constant_rate as _bad_fc, is_explosive


# ── Utilities ─────────────────────────────────────────────────────────────────

def _eval(y_true, y_pred):
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.where(y_true == 0, 1, y_true))) * 100)
    return rmse, mape


def _fail(name):
    return {
        "summary":  pd.DataFrame({"Model":[name],"RMSE":[np.inf],"MAPE":[np.inf]}),
        "forecast": pd.DataFrame(columns=["Future Period Dates","Forecast","Lower_CI","Upper_CI"]),
        "backtest": pd.DataFrame(columns=["Period","Actual","Predicted"])
    }


def _prep(series_df, column):
    df = series_df.copy().sort_values("Period").reset_index(drop=True)
    fi = df[column].first_valid_index()
    li = df[column].last_valid_index()
    if fi is None or li is None: return None
    df = df.loc[fi:li].dropna(subset=[column]).reset_index(drop=True)
    return df if len(df) >= 10 else None


def _future_dates(last_date, horizon, freq):
    return pd.date_range(start=last_date, periods=horizon + 1, freq=freq)[1:]


def _make_hw(data, error, trend, seasonal, sp, damped=None):
    """Build and fit a Holt-Winters model.
    damped=None → auto (True if trend is not None for backward compat).
    damped=True/False → explicit override."""
    if damped is None:
        damped = (trend is not None)
    kwargs = dict(trend=trend, damped_trend=damped,
                  initialization_method="estimated")
    if seasonal:
        kwargs["seasonal"]         = seasonal
        kwargs["seasonal_periods"] = sp
    return ExponentialSmoothing(data, **kwargs).fit(optimized=True, remove_bias=True)


def _hw_ci(fit, steps, alpha=0.05):
    import scipy.stats as stats
    fc  = fit.forecast(steps)
    std = np.std(fit.resid, ddof=1)
    z   = stats.norm.ppf(1 - alpha / 2)
    mg  = z * std * np.sqrt(np.arange(1, steps + 1))
    return np.array(fc), fc - mg, fc + mg


# ── Grid search for best HW config ────────────────────────────────────────────

def _best_hw_config(train, seasonal_period):
    """
    Grid-search over Holt-Winters configs ranked by VALIDATION-SET MAPE.

    val_size is now at least 15 steps (was 12) so that Gate 4 (requiring
    4 QoQ rates, i.e. 5 quarter sums, i.e. 15 steps) actually fires and
    penalises constant-rate configs during the grid search.

    Configs that produce flat/constant-rate validation forecasts are scored
    5× worse (instead of just being skipped) so they lose but don't prevent
    all configs from being tried.
    """
    train = np.asarray(train, dtype=float)
    sp    = seasonal_period

    # FIX: minimum 15 steps so Gate 4 can fire (needs 5 quarter-sums → 15 steps)
    val_size = max(15, min(sp or 15, max(3, len(train) // 5)))
    if len(train) <= val_size + (sp or 12):
        val_size = max(3, len(train) // 6)
    tr  = train[:-val_size]
    val = train[-val_size:]

    add_seas_ok  = sp is not None and len(tr) >= sp * 2
    mult_seas_ok = add_seas_ok and bool(np.all(train > 0))

    if mult_seas_ok:
        candidate_configs = [
            # (error, trend, seasonal, damped)
            # Undamped first — these produce growing forecasts
            ("add", "add", "add", False), ("mul", "add", "mul", False),
            ("add", "add", "mul", False), ("mul", "add", "add", False),
            # Damped variants
            ("add", "add", "add", True),  ("mul", "add", "mul", True),
            ("add", "add", "mul", True),  ("mul", "add", "add", True),
            # No-trend variants
            ("add", None,  "add", False), ("mul", None,  "mul", False),
            ("add", "add", None,  False), ("mul", "add", None,  False),
            ("add", None,  None,  False), ("mul", None,  None,  False),
        ]
    elif add_seas_ok:
        candidate_configs = [
            ("add", "add", "add", False), ("add", "add", "add", True),
            ("add", None, "add", False),
            ("add", "add", None, False),  ("add", None, None, False),
        ]
    else:
        candidate_configs = [
            ("add", "add", None, False), ("mul", "add", None, False),
            ("add", "add", None, True),  ("mul", "add", None, True),
            ("add", None, None, False),  ("mul", None, None, False),
        ]

    best_score = np.inf
    best_config = None

    for error, trend, seasonal, damped in candidate_configs:
        try:
            f        = _make_hw(tr, error, trend, seasonal, sp, damped=damped)
            val_pred = np.array(f.forecast(val_size))

            denom = np.where(np.abs(val) < 1e-9, 1.0, np.abs(val))
            score = float(np.mean(np.abs(val - val_pred) / denom) * 100)

            # Penalise zero-growth or explosive configs during grid search
            if _bad_fc(val_pred, train):
                score *= 5.0

            if score < best_score:
                best_score  = score
                best_config = (error, trend, seasonal, damped)
        except Exception:
            continue

    if best_config is None:
        try:
            return ExponentialSmoothing(
                train, trend=None, damped_trend=False,
                initialization_method="estimated"
            ).fit(optimized=True, remove_bias=True)
        except Exception:
            return None
    try:
        error, trend, seasonal, damped = best_config
        return _make_hw(train, error, trend, seasonal, sp, damped=damped)
    except Exception:
        return None


# ── Main ETS entry point ──────────────────────────────────────────────────────

def run_ets(series_df, column, forecast_horizon, freq, seasonal_period=None):
    df = _prep(series_df, column)
    if df is None: return _fail("ETS")

    series    = df[column].values.astype(float)
    test_size = min(12, len(series) // 4)
    if test_size == 0: return _fail("ETS")
    train = series[:-test_size]
    test  = series[-test_size:]

    # ── Backtest ──────────────────────────────────────────────────────────────
    try:
        bt_fit = _best_hw_config(train, seasonal_period)
        if bt_fit is None: return _fail("ETS")
        test_forecast = bt_fit.forecast(test_size)
        rmse, mape    = _eval(test, test_forecast)
    except Exception:
        return _fail("ETS")

    # ── Final fit on full series ───────────────────────────────────────────────
    try:
        final_fit = _best_hw_config(series, seasonal_period)
        if final_fit is None: return _fail("ETS")
        future_forecast, lower_ci, upper_ci = _hw_ci(final_fit, forecast_horizon)
    except Exception:
        return _fail("ETS")

    # ── Full-horizon flat / constant-rate / explosive check ────────────────────
    # NOTE: Use relaxed thresholds (std=0, cv=0) so only truly zero-growth or
    # explosive forecasts are rejected.  ETS with a stable linear trend
    # legitimately produces near-constant growth rates — that is correct
    # behaviour, not a failure mode.  Constant-rate detection via CV is
    # handled by the grid-search penalty, not by the final-forecast gate.
    if is_explosive(future_forecast, series):
        print("   [ETS] explosive forecast — returning failure")
        return _fail("ETS")

    if _bad_fc(future_forecast, series, std_threshold=0.0, cv_threshold=0.0):
        print("   [ETS] flat/constant-rate — forcing seasonal retries")
        resolved   = False
        all_pos    = bool(np.all(series > 0))

        # Retry order: undamped first (damping = main cause of constant-rate lock-in)
        # then damped, both with additive and (if all-positive) multiplicative seasonal
        retry_configs = []
        if seasonal_period and len(series) >= seasonal_period * 2:
            if all_pos:
                retry_configs = [
                    ("add", False, "mul"),   # undamped + multiplicative seasonal
                    ("mul", False, "mul"),
                    ("add", False, "add"),   # undamped + additive seasonal
                    ("mul", False, "add"),
                    ("add", True,  "mul"),   # damped + multiplicative
                    ("add", True,  "add"),   # damped + additive
                ]
            else:
                retry_configs = [
                    ("add", False, "add"),
                    ("add", True,  "add"),
                ]

        for t_type, damped, s_type in retry_configs:
            try:
                forced = ExponentialSmoothing(
                    series, trend=t_type, damped_trend=damped,
                    seasonal=s_type, seasonal_periods=seasonal_period,
                    initialization_method="estimated",
                ).fit(optimized=True, remove_bias=True)
                fc_f, lo_f, hi_f = _hw_ci(forced, forecast_horizon)
                if not is_explosive(fc_f, series) and not _bad_fc(fc_f, series, std_threshold=0.0, cv_threshold=0.0):
                    future_forecast, lower_ci, upper_ci = fc_f, lo_f, hi_f
                    print(f"   [ETS] retry resolved: trend={t_type} "
                          f"damped={damped} seasonal={s_type}")
                    resolved = True
                    break
            except Exception:
                continue

        if not resolved:
            print("   [ETS] all retries failed — escalating to Prophet")
            return _fail("ETS")

    fd = _future_dates(df["Period"].iloc[-1], forecast_horizon, freq)
    td = df.iloc[-test_size:].reset_index(drop=True)
    return {
        "summary":  pd.DataFrame({"Model":["ETS"],"RMSE":[rmse],"MAPE":[mape]}),
        "forecast": pd.DataFrame({"Future Period Dates":fd,
                                   "Forecast":future_forecast.tolist(),
                                   "Lower_CI":lower_ci.tolist(),
                                   "Upper_CI":upper_ci.tolist()}),
        "backtest": pd.DataFrame({"Period":td["Period"].values,
                                   "Actual":td[column].values,
                                   "Predicted":test_forecast})
    }