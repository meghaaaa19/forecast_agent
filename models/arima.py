import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from pmdarima import auto_arima
import warnings

warnings.filterwarnings("ignore")

# Shared flat / constant-rate detection (Gates 1-4)
try:
    from models.flat_check import is_flat_or_constant_rate as _is_flat_fc
except ImportError:
    from flat_check import is_flat_or_constant_rate as _is_flat_fc


# -------------------------------------------------
# Utilities
# -------------------------------------------------

def _evaluate_forecast(y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    return rmse, mape


def _failed_result(name):
    return {
        "summary":  pd.DataFrame({"Model": [name], "RMSE": [np.inf], "MAPE": [np.inf]}),
        "forecast": pd.DataFrame(columns=["Future Period Dates", "Forecast", "Lower_CI", "Upper_CI"]),
        "backtest": pd.DataFrame(columns=["Period", "Actual", "Predicted"])
    }


def _prepare_series_window(series_df, column):
    df = series_df.copy().sort_values("Period").reset_index(drop=True)
    first_idx = df[column].first_valid_index()
    last_idx  = df[column].last_valid_index()
    if first_idx is None or last_idx is None:
        return None
    df = df.loc[first_idx:last_idx].dropna(subset=[column]).reset_index(drop=True)
    return df if len(df) >= 10 else None


def _generate_future_dates(last_date, forecast_horizon, freq):
    return pd.date_range(start=last_date, periods=forecast_horizon + 1, freq=freq)[1:]


def _seasonal_period_from_freq(freq):
    if freq is None:
        return None
    f = freq.upper()
    if f.startswith("M") or f.startswith("MS"): return 12
    if f.startswith("Q"):  return 4
    if f.startswith("W"):  return 52
    if f.startswith("D"):  return 7
    return None


# -------------------------------------------------
# 1. Manual ARIMA  (via SARIMAX for correct drift)
# -------------------------------------------------

def run_arima(series_df, column, forecast_horizon, freq, order=(2, 1, 2)):
    df = _prepare_series_window(series_df, column)
    if df is None:
        return _failed_result("ARIMA")

    series    = df[column].values
    test_size = min(12, len(series) // 4)
    if test_size == 0:
        return _failed_result("ARIMA")

    train = series[:-test_size]
    test  = series[-test_size:]

    # ── CRITICAL FIX: _fit_arima_order was previously dead code ──────────────
    # The function body was placed after `return False` inside the old _is_flat,
    # making it unreachable (NameError when called → silently caught → failed).
    def _fit_arima_order(ord_, ser_train, ser_full, fc_steps, ts_steps):
        od = ord_[1]
        if od >= 1:
            bt = SARIMAX(ser_train, order=ord_, seasonal_order=(0, 0, 0, 0),
                         trend='c', enforce_stationarity=False,
                         enforce_invertibility=False).fit(disp=False)
        else:
            bt = ARIMA(ser_train, order=ord_, trend='c').fit()
        bt_fc = np.array(bt.forecast(steps=ts_steps))
        r, m  = _evaluate_forecast(test, bt_fc)
        if od >= 1:
            ff = SARIMAX(ser_full, order=ord_, seasonal_order=(0, 0, 0, 0),
                         trend='c', enforce_stationarity=False,
                         enforce_invertibility=False).fit(disp=False)
        else:
            ff = ARIMA(ser_full, order=ord_, trend='c').fit()
        fres  = ff.get_forecast(steps=fc_steps)
        fvals = np.array(fres.predicted_mean)
        ci    = fres.conf_int()
        lo    = ci.iloc[:, 0].values if isinstance(ci, pd.DataFrame) else np.array(ci[:, 0])
        hi    = ci.iloc[:, 1].values if isinstance(ci, pd.DataFrame) else np.array(ci[:, 1])
        return bt_fc, fvals, lo, hi, r, m

    ARIMA_FALLBACKS = [(2, 1, 2), (1, 1, 1), (2, 1, 1), (1, 1, 2), (0, 1, 1), (1, 0, 1)]
    orders_to_try   = [order] + [o for o in ARIMA_FALLBACKS if o != order]

    test_forecast = future_forecast = lower_ci = upper_ci = None
    rmse = mape = np.inf

    for try_order in orders_to_try:
        try:
            bt_fc, fvals, lo, hi, r, m = _fit_arima_order(
                try_order, train, series, forecast_horizon, test_size)
            if _is_flat_fc(fvals, series):
                print(f"   [ARIMA] order={try_order} flat/constant-rate — retrying")
                continue
            test_forecast, future_forecast = bt_fc, fvals
            lower_ci, upper_ci = lo, hi
            rmse, mape = r, m
            break
        except Exception:
            continue

    if future_forecast is None:
        return _failed_result("ARIMA")

    future_dates = _generate_future_dates(df["Period"].iloc[-1], forecast_horizon, freq)
    test_df      = df.iloc[-test_size:].reset_index(drop=True)

    return {
        "summary":  pd.DataFrame({"Model": ["ARIMA"], "RMSE": [float(rmse)], "MAPE": [float(mape)]}),
        "forecast": pd.DataFrame({"Future Period Dates": future_dates,
                                   "Forecast": future_forecast.tolist(),
                                   "Lower_CI": lower_ci.tolist(),
                                   "Upper_CI": upper_ci.tolist()}),
        "backtest": pd.DataFrame({"Period":    test_df["Period"].values,
                                   "Actual":    test_df[column].values,
                                   "Predicted": test_forecast})
    }


# -------------------------------------------------
# 2. Auto ARIMA (Non-Seasonal)
# -------------------------------------------------

def run_auto_arima(series_df, column, forecast_horizon, freq):
    df = _prepare_series_window(series_df, column)
    if df is None:
        return _failed_result("AutoARIMA")

    series    = df[column].values
    test_size = min(12, len(series) // 4)
    if test_size == 0:
        return _failed_result("AutoARIMA")

    train = series[:-test_size]
    test  = series[-test_size:]

    try:
        scout = auto_arima(train, seasonal=False, max_p=4, max_q=4, max_d=1,
                           max_order=6, stepwise=True, with_intercept=True,
                           information_criterion="aicc", error_action="ignore",
                           suppress_warnings=True, n_jobs=1)
        order = scout.order if scout.order != (0, 0, 0) else (1, 1, 0)
    except Exception:
        order = (1, 1, 1)

    def _fit_and_forecast(ord_, ser_train, ser_full, fc_steps, ts_steps):
        od = ord_[1]
        if od >= 1:
            bt = SARIMAX(ser_train, order=ord_, seasonal_order=(0, 0, 0, 0),
                         trend='c', enforce_stationarity=False,
                         enforce_invertibility=False).fit(disp=False)
        else:
            bt = ARIMA(ser_train, order=ord_, trend='c').fit()
        bt_fc = np.array(bt.forecast(steps=ts_steps))
        r, m  = _evaluate_forecast(test, bt_fc)
        if od >= 1:
            ff = SARIMAX(ser_full, order=ord_, seasonal_order=(0, 0, 0, 0),
                         trend='c', enforce_stationarity=False,
                         enforce_invertibility=False).fit(disp=False)
        else:
            ff = ARIMA(ser_full, order=ord_, trend='c').fit()
        fres  = ff.get_forecast(steps=fc_steps)
        fvals = np.array(fres.predicted_mean)
        ci    = fres.conf_int()
        lo    = ci.iloc[:, 0].values if isinstance(ci, pd.DataFrame) else np.array(ci[:, 0])
        hi    = ci.iloc[:, 1].values if isinstance(ci, pd.DataFrame) else np.array(ci[:, 1])
        return bt_fc, fvals, lo, hi, r, m

    FALLBACKS     = [(1, 1, 1), (2, 1, 1), (1, 1, 2), (2, 1, 2)]
    orders_to_try = [order] + [o for o in FALLBACKS if o != order]

    test_forecast = future_forecast = lower_ci = upper_ci = None
    rmse = mape = np.inf

    for try_order in orders_to_try:
        try:
            bt_fc, fvals, lo, hi, r, m = _fit_and_forecast(
                try_order, train, series, forecast_horizon, test_size)
            if _is_flat_fc(fvals, series):
                print(f"   [AutoARIMA] order={try_order} flat/constant-rate — retrying")
                continue
            test_forecast, future_forecast = bt_fc, fvals
            lower_ci, upper_ci = lo, hi
            rmse, mape = r, m
            break
        except Exception:
            continue

    if future_forecast is None:
        # Last resort — accept even if slightly flat rather than total failure
        try:
            bt_fc, fvals, lo, hi, r, m = _fit_and_forecast(
                (1, 1, 1), train, series, forecast_horizon, test_size)
            test_forecast, future_forecast = bt_fc, fvals
            lower_ci, upper_ci = lo, hi
            rmse, mape = r, m
        except Exception:
            return _failed_result("AutoARIMA")

    future_dates = _generate_future_dates(df["Period"].iloc[-1], forecast_horizon, freq)
    test_df      = df.iloc[-test_size:].reset_index(drop=True)

    return {
        "summary":  pd.DataFrame({"Model": ["AutoARIMA"], "RMSE": [float(rmse)], "MAPE": [float(mape)]}),
        "forecast": pd.DataFrame({"Future Period Dates": future_dates,
                                   "Forecast": future_forecast.tolist(),
                                   "Lower_CI": lower_ci.tolist(),
                                   "Upper_CI": upper_ci.tolist()}),
        "backtest": pd.DataFrame({"Period":    test_df["Period"].values,
                                   "Actual":    test_df[column].values,
                                   "Predicted": test_forecast})
    }


# -------------------------------------------------
# 3. Seasonal Auto ARIMA  (auto-detects m from freq)
# -------------------------------------------------

def run_seasonal_auto_arima(series_df, column, forecast_horizon, freq):
    df = _prepare_series_window(series_df, column)
    if df is None:
        return _failed_result("SeasonalAutoARIMA")

    series        = df[column].values
    m             = _seasonal_period_from_freq(freq)
    use_seasonal  = m is not None and len(series) >= m * 2
    test_size     = min(12, len(series) // 4)
    if test_size == 0:
        return _failed_result("SeasonalAutoARIMA")

    train = series[:-test_size]
    test  = series[-test_size:]

    try:
        scout = auto_arima(train, seasonal=use_seasonal, m=m if use_seasonal else 1,
                           max_p=3, max_q=3, max_d=1, max_P=1, max_Q=1, max_D=1,
                           max_order=5, stepwise=True, with_intercept=True,
                           information_criterion="aicc", error_action="ignore",
                           suppress_warnings=True, n_jobs=1)
        p_ord = scout.order
        s_ord = scout.seasonal_order
        if p_ord[1] >= 1 and s_ord[1] >= 1:
            s_ord = (s_ord[0], 0, s_ord[2], s_ord[3])
        if p_ord == (0, 0, 0) and all(s_ord[i] == 0 for i in range(3)):
            p_ord = (1, 1, 0)
            s_ord = (1, 0, 0, m or 12)
    except Exception:
        p_ord = (1, 1, 1)
        s_ord = (1, 0, 0, m or 1) if use_seasonal else (0, 0, 0, 0)

    try:
        bt_fit = SARIMAX(train, order=p_ord, seasonal_order=s_ord,
                         enforce_stationarity=False, enforce_invertibility=False,
                         trend='c').fit(disp=False)
        test_forecast = np.array(bt_fit.forecast(steps=test_size))
        rmse, mape    = _evaluate_forecast(test, test_forecast)
    except Exception:
        return _failed_result("SeasonalAutoARIMA")

    try:
        ff = SARIMAX(series, order=p_ord, seasonal_order=s_ord,
                     enforce_stationarity=False, enforce_invertibility=False,
                     trend='c').fit(disp=False)
        fres            = ff.get_forecast(steps=forecast_horizon)
        future_forecast = np.array(fres.predicted_mean)
        ci              = fres.conf_int()
        lower_ci = ci.iloc[:, 0].values if isinstance(ci, pd.DataFrame) else np.array(ci[:, 0])
        upper_ci = ci.iloc[:, 1].values if isinstance(ci, pd.DataFrame) else np.array(ci[:, 1])
    except Exception:
        return _failed_result("SeasonalAutoARIMA")

    if _is_flat_fc(future_forecast, series):
        print("   [SeasonalAutoARIMA] flat/constant-rate — signalling failure for Prophet escalation")
        return _failed_result("SeasonalAutoARIMA")

    future_dates = _generate_future_dates(df["Period"].iloc[-1], forecast_horizon, freq)
    test_df      = df.iloc[-test_size:].reset_index(drop=True)

    return {
        "summary":  pd.DataFrame({"Model": ["SeasonalAutoARIMA"], "RMSE": [float(rmse)], "MAPE": [float(mape)]}),
        "forecast": pd.DataFrame({"Future Period Dates": future_dates,
                                   "Forecast": future_forecast.tolist(),
                                   "Lower_CI": lower_ci.tolist(),
                                   "Upper_CI": upper_ci.tolist()}),
        "backtest": pd.DataFrame({"Period":    test_df["Period"].values,
                                   "Actual":    test_df[column].values,
                                   "Predicted": test_forecast})
    }