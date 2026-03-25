import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error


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
    """Dynamically trim series from first to last valid observation."""
    df = series_df.copy()
    df = df.sort_values("Period").reset_index(drop=True)

    first_idx = df[column].first_valid_index()
    last_idx  = df[column].last_valid_index()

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
# 1. Simple Naive Model
# -------------------------------------------------

def run_naive(series_df, column, forecast_horizon, freq):
    df = _prepare_series_window(series_df, column)

    if df is None:
        return _failed_result("Naive")

    series = df[column].values
    test_size = min(12, len(series) // 4)

    if test_size == 0:
        return _failed_result("Naive")

    train = series[:-test_size]
    test  = series[-test_size:]

    last_train_value = train[-1]
    test_forecast    = np.repeat(last_train_value, test_size)

    rmse, mape = _evaluate_forecast(test, test_forecast)

    residuals    = test - test_forecast
    residual_std = np.std(residuals)
    z = 1.96

    final_last_value = series[-1]
    future_forecast  = np.repeat(final_last_value, forecast_horizon)

    lower_ci = future_forecast - z * residual_std
    upper_ci = future_forecast + z * residual_std

    last_date    = df["Period"].iloc[-1]
    future_dates = _generate_future_dates(last_date, forecast_horizon, freq)

    test_df = df.iloc[-test_size:].reset_index(drop=True)

    backtest_table = pd.DataFrame({
        "Period":    test_df["Period"].values,
        "Actual":    test_df[column].values,
        "Predicted": test_forecast
    })
    summary_table = pd.DataFrame({
        "Model": ["Naive"],
        "RMSE":  [float(rmse)],
        "MAPE":  [float(mape)]
    })
    forecast_table = pd.DataFrame({
        "Future Period Dates": future_dates,
        "Forecast":  future_forecast.tolist(),
        "Lower_CI":  lower_ci.tolist(),
        "Upper_CI":  upper_ci.tolist()
    })

    return {
        "summary":  summary_table,
        "forecast": forecast_table,
        "backtest": backtest_table
    }


# -------------------------------------------------
# 2. Seasonal Naive Model
# -------------------------------------------------

def run_seasonal_naive(series_df,
                       column,
                       forecast_horizon,
                       freq,
                       seasonal_period):

    df = _prepare_series_window(series_df, column)

    if df is None:
        return _failed_result("SeasonalNaive")

    series = df[column].values

    if seasonal_period is None or len(series) < seasonal_period + 5:
        return run_naive(series_df, column, forecast_horizon, freq)

    test_size = min(12, len(series) // 4)

    if test_size == 0:
        return _failed_result("SeasonalNaive")

    train = series[:-test_size]
    test  = series[-test_size:]

    # Backtesting — pull from last complete season in train
    test_forecast = np.array([
        train[-(seasonal_period - (i % seasonal_period))]
        if (i % seasonal_period) != 0
        else train[-seasonal_period]
        for i in range(test_size)
    ])

    # Simpler and correct: use modulo to wrap within the last season
    test_forecast = np.array([
        train[-seasonal_period + (i % seasonal_period)]
        for i in range(test_size)
    ])

    rmse, mape = _evaluate_forecast(test, test_forecast)

    residuals    = test - test_forecast
    residual_std = np.std(residuals)
    z = 1.96

    # FIX: Multi-year horizon wrap-around.
    #
    # OLD (broken):
    #   series[-seasonal_period + i] for i in range(forecast_horizon)
    #   When forecast_horizon > seasonal_period, e.g. i=12 on monthly data:
    #   series[-12 + 12] = series[0]  ← valid
    #   series[-12 + 13] = series[1]  ← valid for 2nd year
    #   BUT series[-12 + 38] = series[26] — out of bounds when len=38 !
    #
    # FIX: Use modulo so any horizon length wraps correctly within the
    # last observed seasonal cycle.  For i=0..11 this repeats last year;
    # for i=12..23 it repeats the same cycle again (valid approximation).
    future_forecast = np.array([
        series[-seasonal_period + (i % seasonal_period)]
        for i in range(forecast_horizon)
    ])

    lower_ci = future_forecast - z * residual_std
    upper_ci = future_forecast + z * residual_std

    last_date    = df["Period"].iloc[-1]
    future_dates = _generate_future_dates(last_date, forecast_horizon, freq)

    test_df = df.iloc[-test_size:].reset_index(drop=True)

    backtest_table = pd.DataFrame({
        "Period":    test_df["Period"].values,
        "Actual":    test_df[column].values,
        "Predicted": test_forecast
    })
    summary_table = pd.DataFrame({
        "Model": ["SeasonalNaive"],
        "RMSE":  [float(rmse)],
        "MAPE":  [float(mape)]
    })
    forecast_table = pd.DataFrame({
        "Future Period Dates": future_dates,
        "Forecast":  future_forecast.tolist(),
        "Lower_CI":  lower_ci.tolist(),
        "Upper_CI":  upper_ci.tolist()
    })

    return {
        "summary":  summary_table,
        "forecast": forecast_table,
        "backtest": backtest_table
    }