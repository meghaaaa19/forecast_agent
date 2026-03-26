import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from prophet import Prophet
import threading
import warnings

warnings.filterwarnings("ignore")

_PROPHET_LOCK = threading.Lock()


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


# -------------------------------------------------
# Fast Hyperparameter Tuning (4-combo grid)
# -------------------------------------------------

def _tune_prophet_config(prophet_df: pd.DataFrame, freq: str) -> dict:
    """
    Lightweight grid search over 4 Prophet configurations using the last
    ~20 % of the series (max 12 obs) as a quick validation window.

    Grid
    ----
    changepoint_prior_scale  : [0.05, 0.20]
        Controls trend flexibility.  0.05 = conservative smooth trend;
        0.20 = more responsive to abrupt changes.
    seasonality_mode         : ['additive', 'multiplicative'*]
        *Multiplicative only when all y values are strictly positive —
        required by Prophet's internal log-transform for that mode.

    The best config (lowest validation MAPE) is returned and used for
    both the backtest fit and the final full-series fit.  Only called
    when len(prophet_df) >= 36 so the validation window is meaningful.
    """
    n     = len(prophet_df)
    val_n = max(3, min(12, n // 5))

    train_tune = prophet_df.iloc[:-val_n].copy()
    val_tune   = prophet_df.iloc[-val_n:].copy()

    all_positive   = bool((train_tune["y"] > 0).all() and (val_tune["y"] > 0).all())
    change_priors  = [0.05, 0.20]
    s_modes        = ["additive"] + (["multiplicative"] if all_positive else [])
    seas_priors    = [10.0, 20.0, 30.0]

    best_mape   = np.inf
    best_config = {
        "changepoint_prior_scale": 0.05,
        "seasonality_mode":        "additive",
        "seasonality_prior_scale": 10.0,
    }

    for cp in change_priors:
        for sm in s_modes:
            for sp in seas_priors:
                try:
                    m = Prophet(
                        changepoint_prior_scale  = cp,
                        seasonality_mode         = sm,
                        seasonality_prior_scale  = sp,
                        yearly_seasonality       = "auto",
                        weekly_seasonality       = False,
                        daily_seasonality        = False,
                    )
                    with _PROPHET_LOCK:
                        m.fit(train_tune)
                    future = m.make_future_dataframe(periods=val_n, freq=freq)
                    fc     = m.predict(future)
                    pred   = fc["yhat"].iloc[-val_n:].values
                    actual = val_tune["y"].values
                    with np.errstate(divide="ignore", invalid="ignore"):
                        mape = float(
                            np.mean(
                                np.abs((actual - pred) / np.where(actual == 0, 1, actual))
                            ) * 100
                        )
                    if np.isfinite(mape) and mape < best_mape:
                        best_mape   = mape
                        best_config = {
                            "changepoint_prior_scale":  cp,
                            "seasonality_mode":         sm,
                            "seasonality_prior_scale":  sp,
                        }
                except Exception:
                    continue

    return best_config


# -------------------------------------------------
# PROPHET (Dynamic Frequency)
# -------------------------------------------------

def run_prophet(series_df,
                column,
                forecast_horizon,
                freq):

    df = series_df.copy()
    df = df.sort_values("Period").reset_index(drop=True)

    # 1️⃣ Determine Valid Window Per Column
    # -------------------------------------------------

    valid_mask = df[column].notna()

    if valid_mask.sum() < 10:
        return _failed_result("Prophet")

    first_valid_idx = valid_mask.idxmax()
    last_valid_idx  = valid_mask[::-1].idxmax()

    df = df.loc[first_valid_idx:last_valid_idx].copy()
    df = df.dropna(subset=[column]).reset_index(drop=True)

    if len(df) < 10:
        return _failed_result("Prophet")

    prophet_df = pd.DataFrame({
        "ds": pd.to_datetime(df["Period"]),
        "y":  df[column].values
    })

    test_size = min(12, len(prophet_df) // 4)

    train_df = prophet_df.iloc[:-test_size]
    test_df  = prophet_df.iloc[-test_size:]

    # 2️⃣ Hyperparameter Tuning
    # -------------------------------------------------
    # Run a fast 4-combo grid on changepoint_prior_scale × seasonality_mode
    # when there is enough history.  Each combo is a single Prophet.fit()
    # on a sub-window, so the total overhead is ~3-6 s — acceptable because
    # Prophet is only invoked for seasonal / large-dataset regimes.
    if len(prophet_df) >= 36:
        prophet_config = _tune_prophet_config(prophet_df, freq)
    else:
        prophet_config = {
            "changepoint_prior_scale":  0.05,
            "seasonality_mode":         "additive",
            "seasonality_prior_scale":  10.0,
        }

    # 3️⃣ Backtest
    # -------------------------------------------------
    try:
        model = Prophet(
            yearly_seasonality  = "auto",
            weekly_seasonality  = False,
            daily_seasonality   = False,
            **prophet_config
        )
        with _PROPHET_LOCK:
            model.fit(train_df)

        future_test   = model.make_future_dataframe(periods=test_size, freq=freq)
        forecast_test = model.predict(future_test)
        test_forecast = forecast_test["yhat"].iloc[-test_size:].values

        rmse, mape = _evaluate_forecast(test_df["y"].values, test_forecast)

    except Exception:
        return _failed_result("Prophet")

    # 4️⃣ Refit on full data
    # -------------------------------------------------
    try:
        final_model = Prophet(
            yearly_seasonality  = "auto",
            weekly_seasonality  = False,
            daily_seasonality   = False,
            **prophet_config
        )
        with _PROPHET_LOCK:
            final_model.fit(prophet_df)

        future_full   = final_model.make_future_dataframe(periods=forecast_horizon, freq=freq)
        forecast_full = final_model.predict(future_full)

        future_only  = forecast_full.tail(forecast_horizon).copy()
        future_forecast = future_only["yhat"].values
        lower_ci        = future_only["yhat_lower"].values
        upper_ci        = future_only["yhat_upper"].values

    except Exception:
        return _failed_result("Prophet")

    # -------------------------------------------------
    # Tables
    # -------------------------------------------------

    summary_table = pd.DataFrame({
        "Model": ["Prophet"],
        "RMSE":  [float(rmse)],
        "MAPE":  [float(mape)]
    })

    forecast_table = pd.DataFrame({
        "Future Period Dates": future_only["ds"].values,
        "Forecast":  future_forecast,
        "Lower_CI":  lower_ci,
        "Upper_CI":  upper_ci
    })

    backtest_table = pd.DataFrame({
        "Period":    test_df["ds"].values,
        "Actual":    test_df["y"].values,
        "Predicted": test_forecast
    })

    return {
        "summary":  summary_table,
        "forecast": forecast_table,
        "backtest": backtest_table
    }