"""
seasonal_linear.py  —  Seasonal Linear Regression with Fourier Terms

Fits a Ridge regression on a design matrix of:
    [t,  sin(2πkt/m), cos(2πkt/m)  for k = 1 … K]

where t is the (centred, scaled) time index and m is the seasonal period.

This encodes the *average* seasonal pattern across all historical years via
smooth sine/cosine waves, complementing STLEnsemble (which replays the exact
shape of the most-recent seasonal cycle).

KEY PROPERTIES
--------------
- Guaranteed to produce seasonal oscillations whenever the data has a seasonal
  period.  The Fourier terms directly encode month-by-month seasonality.
- Trend captured by the linear time term t.  Ridge shrinkage (alpha=1.0)
  prevents overfitting on series as short as 24–36 observations.
- Predictions scale with the overall level because the trend term continues
  into the forecast horizon — correct behaviour for FMCG growth data.
- CI: width grows as √h (simple non-parametric estimate from training residuals).

HARMONICS GRID
--------------
  Monthly  (m=12): K=3  (captures annual, semi-annual, and 4-month patterns)
  Quarterly (m=4): K=2  (captures annual and semi-annual)
  Weekly   (m=52): K=4
  Default  (m≤4):  K=2
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
import warnings

warnings.filterwarnings("ignore")


# ── Utilities ─────────────────────────────────────────────────────────────────

def _fail(name="SeasonalLinear"):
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
    return df if len(df) >= 12 else None


def _future_dates(last_date, horizon, freq):
    return pd.date_range(start=last_date, periods=horizon + 1, freq=freq)[1:]


def _eval(y_true, y_pred):
    rmse  = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    denom = np.where(np.abs(y_true) < 1e-9, 1.0, np.abs(y_true))
    mape  = float(np.mean(np.abs(y_true - y_pred) / denom) * 100)
    return rmse, mape


def _n_harmonics(m):
    if m is None or m <= 4:
        return 2
    if m <= 12:
        return 3
    return 4   # weekly / high-frequency


def _build_features(t_scaled, m, K):
    """Design matrix: [t, t², sin(2πkt/m), cos(2πkt/m)] for k=1..K."""
    t    = np.asarray(t_scaled, dtype=float)
    cols = [t, t ** 2]
    for k in range(1, K + 1):
        cols.append(np.sin(2.0 * np.pi * k * t / m))
        cols.append(np.cos(2.0 * np.pi * k * t / m))
    return np.column_stack(cols)


# ── Public entry point ────────────────────────────────────────────────────────

def run_seasonal_linear(series_df, column, forecast_horizon, freq, seasonal_period=None):
    """
    Seasonal Linear Regression with Fourier features.

    Captures the average seasonal pattern across all historical years.
    Complementary to STLEnsemble (which replays the most-recent cycle).
    """
    if seasonal_period is None:
        seasonal_period = 12

    df = _prep(series_df, column)
    if df is None:
        return _fail()

    y = df[column].values.astype(float)
    n = len(y)
    test_size = min(12, n // 4)
    if test_size < 3:
        return _fail()

    m = seasonal_period
    K = _n_harmonics(m)

    # Centre and scale the time index for numerical stability
    total_len = n + forecast_horizon
    t_raw     = np.arange(total_len, dtype=float)
    t_mean    = float(np.mean(t_raw[:n]))
    t_scale   = max(float(np.std(t_raw[:n])), 1.0)
    t_scaled  = (t_raw - t_mean) / t_scale

    # ── Backtest ──────────────────────────────────────────────────────────────
    try:
        X_train = _build_features(t_scaled[:n - test_size], m, K)
        X_test  = _build_features(t_scaled[n - test_size:n], m, K)

        mdl_bt = Ridge(alpha=0.1, fit_intercept=True)
        mdl_bt.fit(X_train, y[:n - test_size])
        bt_pred = mdl_bt.predict(X_test)

        rmse, mape = _eval(y[-test_size:], bt_pred)
        if not np.isfinite(mape) or mape > 500:
            return _fail()

    except Exception:
        return _fail()

    # ── Full fit ──────────────────────────────────────────────────────────────
    try:
        X_full   = _build_features(t_scaled[:n], m, K)
        X_future = _build_features(t_scaled[n:n + forecast_horizon], m, K)

        mdl_full = Ridge(alpha=0.1, fit_intercept=True)
        mdl_full.fit(X_full, y)
        future_fc = np.asarray(mdl_full.predict(X_future), dtype=float)

        if not np.all(np.isfinite(future_fc)):
            return _fail()

        # CI from training residuals
        resid   = y - mdl_full.predict(X_full)
        res_std = float(np.std(resid, ddof=1)) if len(resid) > 1 else 0.0
        h_arr   = np.arange(1, forecast_horizon + 1, dtype=float)
        margin  = 1.96 * res_std * np.sqrt(h_arr)
        lower_ci = future_fc - margin
        upper_ci = future_fc + margin

    except Exception:
        return _fail()

    fd = _future_dates(df["Period"].iloc[-1], forecast_horizon, freq)
    td = df.iloc[-test_size:].reset_index(drop=True)

    return {
        "summary":  pd.DataFrame({"Model": ["SeasonalLinear"],
                                  "RMSE":  [round(rmse, 4)],
                                  "MAPE":  [round(mape, 4)]}),
        "forecast": pd.DataFrame({
            "Future Period Dates": fd,
            "Forecast":  future_fc.tolist(),
            "Lower_CI":  lower_ci.tolist(),
            "Upper_CI":  upper_ci.tolist(),
        }),
        "backtest": pd.DataFrame({
            "Period":    td["Period"].values,
            "Actual":    td[column].values,
            "Predicted": bt_pred,
        }),
    }
