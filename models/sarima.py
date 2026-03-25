import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from statsmodels.tsa.statespace.sarimax import SARIMAX
from pmdarima import auto_arima
import warnings

warnings.filterwarnings("ignore")


# -------------------------------------------------
# Utilities
# -------------------------------------------------

def _evaluate_forecast(y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    return rmse, mape


def _failed_result(name):
    summary_table = pd.DataFrame({
        "Model": [name],
        "RMSE": [np.inf],
        "MAPE": [np.inf]
    })
    forecast_table = pd.DataFrame(columns=[
        "Future Period Dates", "Forecast", "Lower_CI", "Upper_CI"
    ])
    backtest_table = pd.DataFrame(columns=[
        "Period", "Actual", "Predicted"
    ])
    return {
        "summary": summary_table,
        "forecast": forecast_table,
        "backtest": backtest_table
    }


def _prepare_series_window(series_df, column):
    df = series_df.copy()
    df = df.sort_values("Period").reset_index(drop=True)
    first_idx = df[column].first_valid_index()
    last_idx = df[column].last_valid_index()
    if first_idx is None or last_idx is None:
        return None
    df = df.loc[first_idx:last_idx].copy()
    df = df.dropna(subset=[column]).reset_index(drop=True)
    if len(df) < 10:
        return None
    return df


def _generate_future_dates(last_date, forecast_horizon, freq):
    return pd.date_range(
        start=last_date,
        periods=forecast_horizon + 1,
        freq=freq
    )[1:]


# -------------------------------------------------
# 1. Manual SARIMA
# -------------------------------------------------

def run_sarima(series_df, column, forecast_horizon, freq,
               seasonal_period,
               order=(1, 1, 1),
               seasonal_order=(1, 1, 1)):
    df = _prepare_series_window(series_df, column)
    if df is None:
        return _failed_result("SARIMA")

    series = df[column].values
    if seasonal_period is None or len(series) < seasonal_period * 2:
        return _failed_result("SARIMA")

    test_size = min(12, len(series) // 4)
    if test_size == 0:
        return _failed_result("SARIMA")

    train = series[:-test_size]
    test  = series[-test_size:]

    # FIX: Cap total differencing at 1.  If d=1 is requested alongside D=1,
    # force D=0 to avoid double-differencing which causes flat long-horizon
    # forecasts.  The seasonal pattern is still captured by the SAR/SMA terms.
    d = order[1]
    D = seasonal_order[1]
    if d >= 1 and D >= 1:
        D = 0  # drop seasonal differencing to prevent double-differencing
    full_seasonal_order = (seasonal_order[0], D, seasonal_order[2], seasonal_period)

    # trend='c' on SARIMAX correctly adds an intercept/drift regardless of d
    try:
        model = SARIMAX(
            train, order=order, seasonal_order=full_seasonal_order,
            enforce_stationarity=False, enforce_invertibility=False,
            trend='c',
        )
        fitted = model.fit(disp=False)
        test_forecast = np.array(fitted.forecast(steps=test_size))
        rmse, mape = _evaluate_forecast(test, test_forecast)
    except Exception:
        return _failed_result("SARIMA")

    try:
        final_model = SARIMAX(
            series, order=order, seasonal_order=full_seasonal_order,
            enforce_stationarity=False, enforce_invertibility=False,
            trend='c',
        )
        final_fit   = final_model.fit(disp=False)
        future_res  = final_fit.get_forecast(steps=forecast_horizon)
        future_forecast = np.array(future_res.predicted_mean)
        conf_int = future_res.conf_int()
        if isinstance(conf_int, pd.DataFrame):
            lower_ci = conf_int.iloc[:, 0].values
            upper_ci = conf_int.iloc[:, 1].values
        else:
            lower_ci = np.array(conf_int[:, 0])
            upper_ci = np.array(conf_int[:, 1])
    except Exception:
        return _failed_result("SARIMA")

    # Flat-forecast guard: retry with fallback orders if any year shows zero YoY
    hist_range_s = float(np.max(series) - np.min(series))

    def _sarima_flat(fv):
        fv = np.asarray(fv, dtype=float)
        if len(fv) < 2 or hist_range_s < 1e-9:
            return False
        if (np.max(fv) - np.min(fv)) / hist_range_s < 0.08:
            return True
        if len(fv) >= 12:
            wins = [np.asarray(series[-12:], dtype=float)]
            for yr in range(len(fv) // 12):
                wins.append(fv[yr*12:(yr+1)*12])
            for i in range(1, len(wins)):
                yoy = [
                    (np.sum(wins[i][q*3:(q+1)*3]) / np.sum(wins[i-1][q*3:(q+1)*3]) - 1.0
                     if abs(np.sum(wins[i-1][q*3:(q+1)*3])) > 1e-9 else 0.0)
                    for q in range(4)
                ]
                if all(abs(r) <= 0.005 for r in yoy):
                    return True
        # Constant-rate convergence: after step m=12, SARIMA seasonal AR is fed
        # by its own forecasts. Every future year becomes the SAME scalar multiple
        # of the previous year (e.g. exactly -1% every quarter every year).
        # The seasonal SHAPE is preserved so old gates don't catch this. We detect
        # it by checking if annual YoY rates for years 2+ are all identical.
        if len(fv) >= 36:
            n_yrs = len(fv) // 12
            ref = np.asarray(series[-12:], dtype=float)
            ann_yoy = []
            for yr in range(n_yrs):
                curr = fv[yr*12:(yr+1)*12]
                r_s, c_s = float(np.sum(ref)), float(np.sum(curr))
                if abs(r_s) > 1e-9:
                    ann_yoy.append(c_s / r_s - 1.0)
                ref = curr
            if len(ann_yoy) >= 3 and float(np.std(ann_yoy[1:])) < 0.002:
                return True
        # 4-consecutive-quarters constant trend: same check at quarterly granularity.
        # Catches the case where even the first forecast year shows constant -4%
        # per quarter because the memory exhaustion happens before step m=12.
        # Requires 8 consecutive quarters (2 full years) to avoid false-positives
        # from legitimate ETS models where each full year has a uniform but
        # different growth rate from the next (damped trend).
        if len(fv) >= 36:
            h_qtrs = [float(np.sum(series[-12:][q*3:(q+1)*3])) for q in range(4)]
            f_qtrs = [float(np.sum(fv[q*3:(q+1)*3])) for q in range(len(fv) // 3)]
            aq = h_qtrs + f_qtrs
            if len(aq) >= 8:
                qyoy = []
                for i in range(4, len(aq)):
                    p, c = aq[i-4], aq[i]
                    if abs(p) > 1e-9:
                        qyoy.append(c / p - 1.0)
                for s in range(4, len(qyoy) - 7):
                    w = qyoy[s:s+8]
                    if len(w) == 8 and float(np.std(w)) < 0.002:
                        return True
        return False

    if _sarima_flat(future_forecast):
        print(f"   [SARIMA] flat/constant-rate forecast — retrying with fallback orders")
        sp = seasonal_period
        SARIMA_FALLBACKS = [
            ((1,1,1), (1,0,0, sp)),
            ((1,1,1), (0,0,1, sp)),
            ((2,1,1), (1,0,0, sp)),
            ((1,1,2), (1,0,0, sp)),
            # D=1 models: seasonal differencing anchors the seasonal pattern at
            # ALL forecast horizons, not just the first m=12 steps. Each step
            # predicts a seasonal difference rather than the level directly, so
            # the shape does not converge to a constant scalar multiplier.
            ((1,0,1), (1,1,1, sp)),  # d=0, D=1
            ((0,0,1), (0,1,1, sp)),  # d=0, D=1 — airline-like
            ((1,0,0), (1,1,0, sp)),  # d=0, D=1 — SAR only
        ]
        for fb_p, fb_s in SARIMA_FALLBACKS:
            if fb_p == order and fb_s == full_seasonal_order:
                continue
            try:
                fb_fit = SARIMAX(series, order=fb_p, seasonal_order=fb_s,
                                 enforce_stationarity=False,
                                 enforce_invertibility=False,
                                 trend='c').fit(disp=False)
                fb_res = fb_fit.get_forecast(steps=forecast_horizon)
                fb_fc  = np.array(fb_res.predicted_mean)
                if not _sarima_flat(fb_fc):
                    future_forecast = fb_fc
                    ci_fb = fb_res.conf_int()
                    lower_ci = ci_fb.iloc[:, 0].values if isinstance(ci_fb, pd.DataFrame) else np.array(ci_fb[:, 0])
                    upper_ci = ci_fb.iloc[:, 1].values if isinstance(ci_fb, pd.DataFrame) else np.array(ci_fb[:, 1])
                    print(f"   [SARIMA] fallback {fb_p}/{fb_s} resolved constant-rate")
                    break
            except Exception:
                continue

    # Safety net: if no fallback resolved the constant-rate pattern, return failure
    # so the selector can escalate to ETS (multiplicative) or Prophet.
    if _sarima_flat(future_forecast):
        return _failed_result("SARIMA")

    last_date    = df["Period"].iloc[-1]
    future_dates = _generate_future_dates(last_date, forecast_horizon, freq)

    summary_table = pd.DataFrame({
        "Model": ["SARIMA"],
        "RMSE":  [float(rmse)],
        "MAPE":  [float(mape)]
    })
    forecast_table = pd.DataFrame({
        "Future Period Dates": future_dates,
        "Forecast":  future_forecast.tolist(),
        "Lower_CI":  lower_ci.tolist(),
        "Upper_CI":  upper_ci.tolist()
    })
    test_df = df.iloc[-test_size:].reset_index(drop=True)
    backtest_table = pd.DataFrame({
        "Period":    test_df["Period"].values,
        "Actual":    test_df[column].values,
        "Predicted": test_forecast
    })
    return {
        "summary":  summary_table,
        "forecast": forecast_table,
        "backtest": backtest_table
    }


# -------------------------------------------------
# 2. Auto SARIMA
# -------------------------------------------------

def run_auto_sarima(series_df, column, forecast_horizon, freq, seasonal_period):
    df = _prepare_series_window(series_df, column)
    if df is None:
        return _failed_result("AutoSARIMA")

    series = df[column].values
    if seasonal_period is None or len(series) < seasonal_period * 2:
        return _failed_result("AutoSARIMA")

    test_size = min(12, len(series) // 4)
    if test_size == 0:
        return _failed_result("AutoSARIMA")

    train = series[:-test_size]
    test  = series[-test_size:]

    # FIX: max_d=1, max_D=1, and explicit double-differencing guard.
    # The root cause of flat AutoSARIMA forecasts was d=1 + D=1 = two
    # differences applied.  After double-differencing, the series is
    # nearly white noise and the long-horizon forecast converges to a
    # constant.  We hard-cap total differencing at max 1 level total.
    try:
        scout = auto_arima(
            train,
            seasonal=True,
            m=seasonal_period,
            max_p=3, max_q=3,
            max_d=1,    # FIX: no over-differencing
            max_P=1, max_Q=1,
            max_D=1,    # FIX: cap seasonal differencing
            max_order=5,
            stepwise=True,
            with_intercept=True,
            information_criterion="aicc",  # FIX: aicc better for samples <200
            error_action="ignore",
            suppress_warnings=True,
            n_jobs=1,
        )
        p_ord = scout.order
        s_ord = scout.seasonal_order

        # Guard: if pmdarima selected d=1 + D=1 (double differencing), cap D=0
        # and re-scout with D fixed to find the best P,Q for the corrected model.
        # Double-differencing removes both trend and seasonal structure, causing
        # the long-horizon forecast to converge to a constant drift line.
        if p_ord[1] >= 1 and s_ord[1] >= 1:
            try:
                scout2 = auto_arima(
                    train,
                    seasonal=True, m=seasonal_period,
                    d=p_ord[1], D=0,          # fix d, hard-cap D=0
                    start_p=1, start_q=1, start_P=1, start_Q=1,
                    max_p=3, max_q=3, max_P=2, max_Q=2,
                    max_order=6,
                    stepwise=True,
                    with_intercept=True,
                    information_criterion="aicc",
                    error_action="ignore",
                    suppress_warnings=True,
                    n_jobs=1,
                )
                p_ord = scout2.order
                s_ord = (scout2.seasonal_order[0], 0,
                         scout2.seasonal_order[2], scout2.seasonal_order[3])
                print(f"   [AutoSARIMA] re-scouted D=0: {p_ord}/{s_ord}")
            except Exception:
                s_ord = (s_ord[0], 0, s_ord[2], s_ord[3])  # fallback: just cap D

        if p_ord == (0, 0, 0) and s_ord[0] == 0 and s_ord[1] == 0 and s_ord[2] == 0:
            p_ord = (1, 1, 0)
            s_ord = (1, 0, 0, seasonal_period)
    except Exception:
        p_ord = (1, 1, 1)
        s_ord = (1, 0, 0, seasonal_period)  # FIX: default to D=0 not D=1

    try:
        bt_fit = SARIMAX(
            train, order=p_ord, seasonal_order=s_ord,
            enforce_stationarity=False, enforce_invertibility=False,
            trend='c',
        ).fit(disp=False)
        test_forecast = np.array(bt_fit.forecast(steps=test_size))
        rmse, mape = _evaluate_forecast(test, test_forecast)
    except Exception:
        return _failed_result("AutoSARIMA")

    try:
        final_fit = SARIMAX(
            series, order=p_ord, seasonal_order=s_ord,
            enforce_stationarity=False, enforce_invertibility=False,
            trend='c',
        ).fit(disp=False)
        future_res      = final_fit.get_forecast(steps=forecast_horizon)
        future_forecast = np.array(future_res.predicted_mean)
        conf_int_df     = future_res.conf_int()
        if isinstance(conf_int_df, pd.DataFrame):
            lower_ci = conf_int_df.iloc[:, 0].values
            upper_ci = conf_int_df.iloc[:, 1].values
        else:
            lower_ci = np.array(conf_int_df[:, 0])
            upper_ci = np.array(conf_int_df[:, 1])
    except Exception:
        return _failed_result("AutoSARIMA")

    # Flat-forecast guard: retry with fallback orders if any year shows zero YoY
    hist_range_s = float(np.max(series) - np.min(series))

    def _sarima_flat(fv):
        fv = np.asarray(fv, dtype=float)
        if len(fv) < 2 or hist_range_s < 1e-9:
            return False
        if (np.max(fv) - np.min(fv)) / hist_range_s < 0.08:
            return True
        if len(fv) >= 12:
            wins = [np.asarray(series[-12:], dtype=float)]
            for yr in range(len(fv) // 12):
                wins.append(fv[yr*12:(yr+1)*12])
            for i in range(1, len(wins)):
                yoy = [
                    (np.sum(wins[i][q*3:(q+1)*3]) / np.sum(wins[i-1][q*3:(q+1)*3]) - 1.0
                     if abs(np.sum(wins[i-1][q*3:(q+1)*3])) > 1e-9 else 0.0)
                    for q in range(4)
                ]
                if all(abs(r) <= 0.005 for r in yoy):
                    return True
        # Constant-rate convergence: after step m=12, seasonal AR terms are fed
        # by forecast outputs, collapsing to an identical annual scalar every year.
        if len(fv) >= 36:
            n_yrs = len(fv) // 12
            ref = np.asarray(series[-12:], dtype=float)
            ann_yoy = []
            for yr in range(n_yrs):
                curr = fv[yr*12:(yr+1)*12]
                r_s, c_s = float(np.sum(ref)), float(np.sum(curr))
                if abs(r_s) > 1e-9:
                    ann_yoy.append(c_s / r_s - 1.0)
                ref = curr
            if len(ann_yoy) >= 3 and float(np.std(ann_yoy[1:])) < 0.002:
                return True
        # 4-consecutive-quarters constant trend check (granular version).
        # 8 contiguous quarters spanning 2 full forecast years required to
        # avoid false positives from ETS year-level damped compounding.
        if len(fv) >= 36:
            h_qtrs = [float(np.sum(series[-12:][q*3:(q+1)*3])) for q in range(4)]
            f_qtrs = [float(np.sum(fv[q*3:(q+1)*3])) for q in range(len(fv) // 3)]
            aq = h_qtrs + f_qtrs
            if len(aq) >= 8:
                qyoy = []
                for i in range(4, len(aq)):
                    p, c = aq[i-4], aq[i]
                    if abs(p) > 1e-9:
                        qyoy.append(c / p - 1.0)
                for s in range(4, len(qyoy) - 7):
                    w = qyoy[s:s+8]
                    if len(w) == 8 and float(np.std(w)) < 0.002:
                        return True
        return False

    if _sarima_flat(future_forecast):
        print(f"   [AutoSARIMA] order={p_ord}/{s_ord} flat/constant-rate — retrying")
        sp = seasonal_period
        # d=0, D=1 models anchor the seasonal pattern at ALL horizons:
        # each step predicts a seasonal difference, so the shape doesn't
        # collapse to a constant scalar after the first m=12 steps.
        SARIMA_FALLBACKS = [
            ((1,1,1), (1,0,0, sp)),
            ((1,1,1), (0,0,1, sp)),
            ((2,1,1), (1,0,0, sp)),
            ((1,1,2), (1,0,0, sp)),
            ((2,0,1), (1,0,1, sp)),   # d=0, D=0
            ((1,0,1), (2,0,0, sp)),   # d=0, D=0
            ((2,0,2), (1,0,1, sp)),   # d=0, D=0
            ((1,0,1), (1,1,1, sp)),   # d=0, D=1 — seasonal diff preserves amplitude
            ((0,0,1), (0,1,1, sp)),   # d=0, D=1 — airline-like, simplest
            ((1,0,0), (1,1,0, sp)),   # d=0, D=1 — SAR only
        ]
        for fb_p, fb_s in SARIMA_FALLBACKS:
            if (fb_p, fb_s) == (p_ord, s_ord):
                continue
            try:
                fb_fit = SARIMAX(series, order=fb_p, seasonal_order=fb_s,
                                 enforce_stationarity=False,
                                 enforce_invertibility=False,
                                 trend='c').fit(disp=False)
                fb_res = fb_fit.get_forecast(steps=forecast_horizon)
                fb_fc  = np.array(fb_res.predicted_mean)
                if not _sarima_flat(fb_fc):
                    future_forecast = fb_fc
                    ci_fb = fb_res.conf_int()
                    lower_ci = ci_fb.iloc[:, 0].values if isinstance(ci_fb, pd.DataFrame) else np.array(ci_fb[:, 0])
                    upper_ci = ci_fb.iloc[:, 1].values if isinstance(ci_fb, pd.DataFrame) else np.array(ci_fb[:, 1])
                    print(f"   [AutoSARIMA] fallback {fb_p}/{fb_s} resolved constant-rate")
                    break
            except Exception:
                continue

    # Safety net: escalate to ETS / Prophet if all fallbacks still constant-rate.
    if _sarima_flat(future_forecast):
        return _failed_result("AutoSARIMA")

    last_date    = df["Period"].iloc[-1]
    future_dates = _generate_future_dates(last_date, forecast_horizon, freq)

    summary_table = pd.DataFrame({
        "Model": ["AutoSARIMA"],
        "RMSE":  [float(rmse)],
        "MAPE":  [float(mape)]
    })
    forecast_table = pd.DataFrame({
        "Future Period Dates": future_dates,
        "Forecast":  future_forecast.tolist(),
        "Lower_CI":  lower_ci.tolist(),
        "Upper_CI":  upper_ci.tolist()
    })
    test_df = df.iloc[-test_size:].reset_index(drop=True)
    backtest_table = pd.DataFrame({
        "Period":    test_df["Period"].values,
        "Actual":    test_df[column].values,
        "Predicted": test_forecast
    })
    return {
        "summary":  summary_table,
        "forecast": forecast_table,
        "backtest": backtest_table
    }