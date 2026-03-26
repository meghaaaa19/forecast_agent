"""
lightgbm_model.py  â€”  LightGBM Gradient Boosting for Time Series

Feature engineering (FMCG-tuned):
  - Lag features: adaptive set based on series length (fewer for short series)
  - Rolling statistics: mean/std over adaptive windows
  - Calendar features: month-of-year, quarter
  - Trend feature: linear index
  - YoY growth feature: (y[t] - y[t-12]) / y[t-12]

Key improvements for short FMCG series (< 75 rows):
  - Log transform for positive series (handles multiplicative seasonality)
  - Adaptive feature set: fewer lags when n < 48 to avoid overfitting
  - Adaptive regularisation: stronger when n < 60 (min_child_samples, lambda)
  - TimeSeriesSplit(n_splits=3) for hyperparameter CV
  - Feature importance pruning: drop features with importance < 1% of max

Recursive multi-step forecasting: predict one step, append to feature
window, repeat for full horizon.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from statsmodels.tsa.seasonal import STL
import warnings

warnings.filterwarnings("ignore")



# â”€â”€ Utilities â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def _fail(name="LightGBM"):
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


def _adaptive_features(n, sp):
    """Return (lag_set, windows) appropriate for the series length."""
    if n < 48:
        lag_set = sorted({1, 2, 3, 6, sp})
        windows = [3, 6]
    elif n < 72:
        lag_set = sorted({1, 2, 3, 4, 6, sp})
        windows = [3, 6]
    else:
        lag_set = sorted(set(list(range(1, 13)) + [sp]))
        windows = [3, 6, 12]
    return lag_set, windows


def _adaptive_params(n):
    """Return LightGBM params tuned for the series length."""
    if n < 60:
        return {
            "objective": "regression",
            "metric": "mape",
            "boosting_type": "gbdt",
            "num_leaves": 7,
            "learning_rate": 0.05,
            "feature_fraction": 0.7,
            "bagging_fraction": 0.8,
            "bagging_freq": 5,
            "min_child_samples": 15,
            "lambda_l1": 0.5,
            "lambda_l2": 0.5,
            "verbose": -1,
            "n_jobs": 1,
        }
    else:
        return {
            "objective": "regression",
            "metric": "mape",
            "boosting_type": "gbdt",
            "num_leaves": 15,
            "learning_rate": 0.05,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 5,
            "min_child_samples": 10,
            "lambda_l1": 0.1,
            "lambda_l2": 0.1,
            "verbose": -1,
            "n_jobs": 1,
        }


# â”€â”€ Feature Engineering â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€



# -- STL helpers ---------------------------------------------------------------

def _stl_decompose(series, sp):
    # robust=False: preserves full seasonal spike amplitude (see stl_ensemble.py note)
    stl = STL(series, period=sp, robust=False)
    res = stl.fit()
    return res.trend, res.seasonal, res.resid


def _extrapolate_trend(trend_comp, horizon):
    """
    Simple linear extrapolation of the STL trend for use as the amplitude
    scaling reference in _project_seasonal.  Uses the last 18 months to
    capture the CURRENT slope rather than the full-history average.
    This avoids using the noisy LightGBM deseasonalized forecast for scaling,
    which produced erratic peak sizes.
    """
    n = len(trend_comp)
    win = min(18, n)
    recent = trend_comp[-win:]
    x = np.arange(len(recent), dtype=float)
    slope, intercept = np.polyfit(x, recent, 1)
    start = float(trend_comp[-1])
    return start + slope * np.arange(1, horizon + 1, dtype=float)


def _weighted_seasonal_cycle(seas_comp, sp):
    if len(seas_comp) >= 2 * sp:
        return 0.70 * seas_comp[-sp:] + 0.30 * seas_comp[-2 * sp:-sp]
    return seas_comp[-sp:].copy()


def _project_seasonal(series, trend_comp, seas_comp, trend_fc, horizon, sp):
    """Project STL seasonal forward with per-step trend-growth amplitude scaling."""
    all_positive = bool(np.all(series > 0))
    seas_amp   = float(np.max(seas_comp) - np.min(seas_comp))
    trend_mean = float(np.mean(np.abs(trend_comp)))
    is_mult    = all_positive and trend_mean > 1e-9 and (seas_amp / trend_mean) > 0.15
    hist_lvl   = float(np.mean(np.abs(trend_comp[-sp:])))
    if hist_lvl < 1e-9:
        hist_lvl = 1.0
    if is_mult:
        with np.errstate(divide='ignore', invalid='ignore'):
            tf_safe = np.where(np.abs(trend_comp) > 1e-9, trend_comp, 1.0)
            ratios  = series / tf_safe - 1.0
        last_ratios = _weighted_seasonal_cycle(ratios, sp)
        projected   = np.zeros(horizon, dtype=float)
        for i in range(horizon):
            fc_lvl    = abs(float(trend_fc[i]))
            amp_scale = max(0.7, min((fc_lvl / hist_lvl) ** 0.3, 1.5))
            projected[i] = last_ratios[i % sp] * amp_scale
        return projected, True
    else:
        last_cycle = _weighted_seasonal_cycle(seas_comp, sp)
        projected  = np.zeros(horizon, dtype=float)
        for i in range(horizon):
            fc_lvl = abs(float(trend_fc[i]))
            ratio  = max(0.5, min(fc_lvl / hist_lvl, 3.0))
            projected[i] = last_cycle[i % sp] * ratio
        return projected, False

def _build_features(values, lag_set, windows, seasonal_period, dates=None):
    """
    Build feature matrix from a 1-D array of values.
    Returns (X, feature_names) where rows with incomplete lags have NaN.
    """
    n  = len(values)
    sp = seasonal_period or 12
    features = {}

    for lag in lag_set:
        col = np.full(n, np.nan)
        if lag < n:
            col[lag:] = values[:-lag] if lag > 0 else values
        features[f"lag_{lag}"] = col

    for window in windows:
        roll_mean = np.full(n, np.nan)
        roll_std  = np.full(n, np.nan)
        for i in range(window, n):
            w = values[i - window:i]
            roll_mean[i] = np.mean(w)
            roll_std[i]  = np.std(w)
        features[f"roll_mean_{window}"] = roll_mean
        features[f"roll_std_{window}"]  = roll_std

    yoy = np.full(n, np.nan)
    for i in range(sp, n):
        prev = values[i - sp]
        if abs(prev) > 1e-9:
            yoy[i] = (values[i] - prev) / abs(prev)
    features["yoy_growth"] = yoy

    features["trend_idx"] = np.arange(n, dtype=float) / max(n - 1, 1)

    if dates is not None and len(dates) == n:
        try:
            dt = pd.to_datetime(dates)
            features["month"]   = dt.month.values.astype(float)
            features["quarter"] = dt.quarter.values.astype(float)
        except Exception:
            features["month"]   = np.array([(i % sp) + 1          for i in range(n)], dtype=float)
            features["quarter"] = np.array([((i % sp) // (sp // 4)) + 1 for i in range(n)], dtype=float)
    else:
        features["month"]   = np.array([(i % sp) + 1          for i in range(n)], dtype=float)
        features["quarter"] = np.array([((i % sp) // max(sp // 4, 1)) + 1 for i in range(n)], dtype=float)

    feat_names = list(features.keys())
    X = np.column_stack([features[k] for k in feat_names])
    return X, feat_names


# â”€â”€ Model Training â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def _train_lgb(X_train, y_train, X_val, y_val, params):
    """Train LightGBM with early stopping on validation set."""
    import lightgbm as lgb
    dtrain = lgb.Dataset(X_train, label=y_train)
    dval   = lgb.Dataset(X_val,   label=y_val, reference=dtrain)
    callbacks = [lgb.early_stopping(stopping_rounds=20, verbose=False)]
    model = lgb.train(
        params, dtrain,
        num_boost_round=500,
        valid_sets=[dval],
        callbacks=callbacks,
    )
    return model


def _prune_features(model, X, y, feat_names, min_importance_pct=1.0):
    """
    Remove features whose gain importance is < min_importance_pct% of the max.
    Returns (X_pruned, pruned_feat_names).
    """
    imp = model.feature_importance(importance_type="gain")
    max_imp = max(imp) if max(imp) > 0 else 1.0
    keep = [i for i, v in enumerate(imp) if (v / max_imp) * 100 >= min_importance_pct]
    if len(keep) < 3:
        keep = list(range(len(feat_names)))  # safety: keep all if too few survive
    return X[:, keep], [feat_names[i] for i in keep], keep


def _tune_lgb(X, y, n, seasonal_period):
    """
    Grid search over key hyperparameters using TimeSeriesSplit(n_splits=3).
    Returns best params dict.
    """
    import lightgbm as lgb
    n_samples = len(y)
    if n_samples < 20:
        return _adaptive_params(n)

    tscv = TimeSeriesSplit(n_splits=3)

    base_params = _adaptive_params(n)

    # Grid varies only the dimensions most sensitive to data size
    if n < 60:
        grid = [
            {"num_leaves": 7,  "lambda_l1": 0.3, "lambda_l2": 0.3, "min_child_samples": 15},
            {"num_leaves": 7,  "lambda_l1": 1.0, "lambda_l2": 1.0, "min_child_samples": 20},
            {"num_leaves": 15, "lambda_l1": 0.5, "lambda_l2": 0.5, "min_child_samples": 15},
        ]
    else:
        grid = [
            {"num_leaves": 15, "lambda_l1": 0.1, "lambda_l2": 0.1, "min_child_samples": 10},
            {"num_leaves": 31, "lambda_l1": 0.1, "lambda_l2": 0.1, "min_child_samples": 5},
            {"num_leaves": 15, "lambda_l1": 0.5, "lambda_l2": 0.5, "min_child_samples": 10},
        ]

    best_params = base_params.copy()
    best_score  = np.inf

    for overrides in grid:
        params = {**base_params, **overrides}
        fold_scores = []
        for tr_idx, vl_idx in tscv.split(X):
            if len(vl_idx) < 2 or len(tr_idx) < 5:
                continue
            try:
                dtrain = lgb.Dataset(X[tr_idx], label=y[tr_idx])
                dval   = lgb.Dataset(X[vl_idx], label=y[vl_idx], reference=dtrain)
                cb     = [lgb.early_stopping(20, verbose=False)]
                m = lgb.train(params, dtrain, num_boost_round=300,
                              valid_sets=[dval], callbacks=cb)
                pred = m.predict(X[vl_idx], num_iteration=m.best_iteration)
                denom = np.where(np.abs(y[vl_idx]) < 1e-9, 1.0, np.abs(y[vl_idx]))
                fold_scores.append(float(np.mean(np.abs(y[vl_idx] - pred) / denom) * 100))
            except Exception:
                continue
        if fold_scores:
            score = float(np.mean(fold_scores))
            if score < best_score:
                best_score  = score
                best_params = params.copy()

    return best_params


def _recursive_forecast(model, values_log, horizon, lag_set, windows,
                        seasonal_period, feat_names, keep_idx, total_n, dates=None):
    """
    Recursive multi-step forecast in the (possibly log) domain.
    keep_idx: the feature column indices that survived pruning.
    """
    extended = list(values_log)
    sp = seasonal_period or 12
    predictions = []

    future_dates = None
    if dates is not None:
        try:
            last_dt = pd.to_datetime(dates).max()
            freq = pd.infer_freq(pd.to_datetime(dates[-min(10, len(dates)):]))
            if freq:
                future_dates = pd.date_range(start=last_dt, periods=horizon + 1, freq=freq)[1:]
        except Exception:
            pass

    for step in range(horizon):
        n = len(extended)
        feat_dict = {}
        for lag in lag_set:
            feat_dict[f"lag_{lag}"] = extended[-lag] if lag <= n else 0.0
        for window in windows:
            if window <= n:
                w = extended[-window:]
                feat_dict[f"roll_mean_{window}"] = float(np.mean(w))
                feat_dict[f"roll_std_{window}"]  = float(np.std(w))
            else:
                feat_dict[f"roll_mean_{window}"] = float(np.mean(extended))
                feat_dict[f"roll_std_{window}"]  = float(np.std(extended))
        if n > sp and abs(extended[-sp]) > 1e-9:
            feat_dict["yoy_growth"] = (extended[-1] - extended[-sp]) / abs(extended[-sp])
        else:
            feat_dict["yoy_growth"] = 0.0
        feat_dict["trend_idx"] = (total_n + step) / max(total_n - 1, 1)
        dt = future_dates[step] if future_dates is not None and step < len(future_dates) else None
        if dt is not None:
            try:
                feat_dict["month"]   = float(dt.month)
                feat_dict["quarter"] = float(dt.quarter)
            except Exception:
                feat_dict["month"]   = float(((total_n + step) % sp) + 1)
                feat_dict["quarter"] = float((((total_n + step) % sp) // max(sp // 4, 1)) + 1)
        else:
            feat_dict["month"]   = float(((total_n + step) % sp) + 1)
            feat_dict["quarter"] = float((((total_n + step) % sp) // max(sp // 4, 1)) + 1)

        x_full = np.array([[feat_dict[k] for k in feat_names]])
        x = x_full[:, keep_idx]
        pred = float(model.predict(x, num_iteration=model.best_iteration)[0])
        predictions.append(pred)
        extended.append(pred)

    return np.array(predictions)


# â”€â”€ Public Entry Point â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

def run_lightgbm(series_df, column, forecast_horizon, freq, seasonal_period=None):
    """
    STL-Assisted LightGBM forecast.

    1. STL decompose training data -> extract seasonal component
    2. Deseasonalize: target = series - seasonal  (removes hard-to-learn seasonality)
    3. Log-transform deseasonalized signal if all positive
    4. Train LightGBM on deseasonalized signal with adaptive lag features
    5. Recursive multi-step forecast of deseasonalized values
    6. Inverse-transform + add back STL seasonal projection
    7. Backtest evaluation in original domain
    """
    try:
        import lightgbm as lgb
    except ImportError:
        print("   [LightGBM] lightgbm not installed")
        return _fail()

    if seasonal_period is None:
        seasonal_period = 12

    df = _prep(series_df, column)
    if df is None:
        return _fail()

    series = df[column].values.astype(float)
    dates  = df["Period"].values
    n      = len(series)
    sp     = seasonal_period

    test_size = min(12, n // 4)
    if test_size < 3:
        return _fail()

    train_raw = series[:-test_size]
    test_vals = series[-test_size:]

    # -- Phase 1: Backtest -------------------------------------------------------
    try:
        # STL on training portion
        trend_bt, seas_bt, resid_bt = _stl_decompose(train_raw, sp)
        deseas_bt = train_raw - seas_bt          # deseasonalized train signal

        # Seasonal projection for backtest window
        trend_fc_bt = np.zeros(test_size)        # placeholder; LightGBM replaces this
        seas_proj_bt, is_mult_bt = _project_seasonal(
            train_raw, trend_bt, seas_bt, trend_bt[-1] * np.ones(test_size),
            test_size, sp
        )

        # Log transform on deseasonalized signal
        all_pos_bt = bool(np.all(deseas_bt > 0))
        deseas_bt_t = np.log1p(deseas_bt) if all_pos_bt else deseas_bt.copy()

        # Adaptive features (deseasonalized is smoother -> need fewer lags)
        lag_set, windows = _adaptive_features(len(deseas_bt_t), sp)
        # For deseasonalized, lags of 1-6 are mostly sufficient (no 12-period seasonality)
        lag_set_ds = [l for l in lag_set if l <= 6] or [1, 2, 3]
        max_lag = max(lag_set_ds)

        X_bt, feat_names = _build_features(
            deseas_bt_t, lag_set_ds, windows[:2], sp, dates[:-test_size]
        )
        valid_start = max_lag
        if valid_start >= len(deseas_bt_t) - 3:
            return _fail()

        X_bt_v = X_bt[valid_start:]
        y_bt_v = deseas_bt_t[valid_start:]
        mask   = ~np.any(np.isnan(X_bt_v), axis=1)
        X_bt_v = X_bt_v[mask]
        y_bt_v = y_bt_v[mask]
        if len(y_bt_v) < 6:
            return _fail()

        best_params = _tune_lgb(X_bt_v, y_bt_v, n, sp)

        val_split  = max(3, len(y_bt_v) // 5)
        bt_model   = _train_lgb(X_bt_v[:-val_split], y_bt_v[:-val_split],
                                X_bt_v[-val_split:],  y_bt_v[-val_split:], best_params)
        _, _, keep_idx = _prune_features(bt_model, X_bt_v, y_bt_v, feat_names)
        bt_model   = _train_lgb(X_bt_v[:-val_split][:, keep_idx], y_bt_v[:-val_split],
                                X_bt_v[-val_split:][:, keep_idx],  y_bt_v[-val_split:], best_params)

        # Recursive forecast of deseasonalized signal
        ds_log_fc = _recursive_forecast(
            bt_model, deseas_bt_t, test_size, lag_set_ds, windows[:2],
            sp, feat_names, keep_idx, len(deseas_bt_t), dates[:-test_size]
        )
        ds_fc_bt = np.expm1(ds_log_fc) if all_pos_bt else ds_log_fc

        # Seasonal projection: use STL trend extrapolation for amplitude scaling
        # (more stable than the noisy LGB deseasonalized forecast)
        trend_ref_bt = _extrapolate_trend(trend_bt, test_size)
        seas_proj_bt, is_mult_bt = _project_seasonal(
            train_raw, trend_bt, seas_bt, trend_ref_bt, test_size, sp
        )

        if is_mult_bt:
            bt_forecast = ds_fc_bt * (1.0 + seas_proj_bt)
        else:
            bt_forecast = ds_fc_bt + seas_proj_bt

        bt_forecast = np.asarray(bt_forecast, dtype=float)
        rmse, mape  = _eval(test_vals, bt_forecast)
        if not np.isfinite(mape) or mape > 500:
            return _fail()

    except Exception as e:
        print(f"   [LightGBM] backtest failed: {e}")
        return _fail()

    # -- Phase 2: Full fit -------------------------------------------------------
    try:
        trend_full, seas_full, resid_full = _stl_decompose(series, sp)
        deseas_full = series - seas_full

        all_pos_full = bool(np.all(deseas_full > 0))
        deseas_full_t = np.log1p(deseas_full) if all_pos_full else deseas_full.copy()

        lag_set_ds_f = [l for l in lag_set if l <= 6] or [1, 2, 3]
        max_lag_f    = max(lag_set_ds_f)

        X_f, feat_names_f = _build_features(
            deseas_full_t, lag_set_ds_f, windows[:2], sp, dates
        )
        X_f_v = X_f[max_lag_f:]
        y_f_v = deseas_full_t[max_lag_f:]
        mask2 = ~np.any(np.isnan(X_f_v), axis=1)
        X_f_v = X_f_v[mask2]
        y_f_v = y_f_v[mask2]
        if len(y_f_v) < 6:
            return _fail()

        val_split2   = max(3, len(y_f_v) // 5)
        full_model   = _train_lgb(X_f_v[:-val_split2], y_f_v[:-val_split2],
                                  X_f_v[-val_split2:],  y_f_v[-val_split2:], best_params)
        _, _, keep_f = _prune_features(full_model, X_f_v, y_f_v, feat_names_f)
        full_model   = _train_lgb(X_f_v[:-val_split2][:, keep_f], y_f_v[:-val_split2],
                                  X_f_v[-val_split2:][:, keep_f],  y_f_v[-val_split2:], best_params)

        ds_log_full = _recursive_forecast(
            full_model, deseas_full_t, forecast_horizon, lag_set_ds_f, windows[:2],
            sp, feat_names_f, keep_f, n, dates
        )

        # Convert to level space first (needed for the level-space blend below).
        ds_fc_full = np.expm1(ds_log_full) if all_pos_full else ds_log_full.copy()

        # Trend consistency fix — year 2-3 blend.
        #
        # PROBLEM with previous log-space blend:
        #   The target was log1p(STL_trend), which is anchored at the last
        #   *historical* trend level.  If LGB year-1 ends at a different level
        #   (very common) the blend acts as a gravity well, pulling the forecast
        #   toward an external anchor and creating a spurious kink or fall-flat
        #   at month 13.
        #
        # FIX — blend in level space, anchored at LGB month-12:
        #   1. Compute the STL trend SLOPE (monthly increment) over the last 18 months.
        #   2. Build a straight-line continuation starting at LGB's own month-12
        #      endpoint and advancing with that slope.
        #   3. Blend: month ≤12 = pure LGB (unchanged); month 13-36 = smooth blend
        #      from LGB toward the slope-continuation; month >36 = pure continuation.
        #   This preserves year-1 accuracy AND enforces the correct slope direction
        #   while guaranteeing no level-jump at the blend boundary.
        _n_fc = len(ds_fc_full)
        if _n_fc > 12:
            _win_tr = min(18, len(trend_full))
            _stl_slope = float(np.polyfit(
                np.arange(_win_tr, dtype=float), trend_full[-_win_tr:], 1)[0])
            # Anchor: LGB deseasonalised level at end of year 1
            _anchor = float(ds_fc_full[min(11, _n_fc - 1)])
            # Straight-line continuation from anchor using STL slope
            _continuation = _anchor + _stl_slope * np.arange(_n_fc, dtype=float)
            # Blend weight: 0 for months ≤12, ramps to 1 over next 24 months
            _blend_w = np.clip(
                (np.arange(1, _n_fc + 1, dtype=float) - 12.0) / 24.0,
                0.0, 1.0)
            ds_fc_full = (1.0 - _blend_w) * ds_fc_full + _blend_w * _continuation

        # STL trend extrapolation still needed for seasonal amplitude scaling
        trend_ref_full = _extrapolate_trend(trend_full, forecast_horizon)

        # Seasonal projection: use STL trend extrapolation for amplitude scaling
        seas_proj_full, is_mult_full = _project_seasonal(
            series, trend_full, seas_full, trend_ref_full, forecast_horizon, sp
        )

        if is_mult_full:
            future_fc = np.asarray(ds_fc_full * (1.0 + seas_proj_full), dtype=float)
        else:
            future_fc = np.asarray(ds_fc_full + seas_proj_full, dtype=float)

        if not np.all(np.isfinite(future_fc)):
            return _fail()

        # CI from backtest residuals
        bt_residuals = test_vals - bt_forecast
        res_std  = float(np.std(bt_residuals)) if len(bt_residuals) > 1 else 0.0
        h_arr    = np.arange(1, forecast_horizon + 1, dtype=float)
        margin   = 1.96 * res_std * np.sqrt(h_arr)
        lower_ci = future_fc - margin
        upper_ci = future_fc + margin
        # Sales cannot be negative: floor CI at 0 for all-positive series
        if np.all(series > 0):
            lower_ci = np.maximum(lower_ci, 0.0)

    except Exception as e:
        print(f"   [LightGBM] full fit failed: {e}")
        return _fail()

    fd = _future_dates(df["Period"].iloc[-1], forecast_horizon, freq)
    td = df.iloc[-test_size:].reset_index(drop=True)

    return {
        "summary": pd.DataFrame({
            "Model": ["LightGBM"],
            "RMSE":  [round(rmse, 4)],
            "MAPE":  [round(mape, 4)],
        }),
        "forecast": pd.DataFrame({
            "Future Period Dates": fd,
            "Forecast":  future_fc.tolist(),
            "Lower_CI":  lower_ci.tolist(),
            "Upper_CI":  upper_ci.tolist(),
        }),
        "backtest": pd.DataFrame({
            "Period":    td["Period"].values,
            "Actual":    td[column].values,
            "Predicted": bt_forecast,
        }),
    }

