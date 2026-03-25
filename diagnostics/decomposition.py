import pandas as pd
import numpy as np
from statsmodels.tsa.seasonal import seasonal_decompose, STL


# -------------------------------------
# Utility: Determine seasonal period
# -------------------------------------

def _get_seasonal_period(freq: str) -> int:
    if freq.startswith("M"):
        return 12
    if freq.startswith("W"):
        return 52
    if freq.startswith("D"):
        return 365
    if freq.startswith("Q"):
        return 4
    return 12


# -------------------------------------
# Decomposition  (STL preferred, classical fallback)
# -------------------------------------

def decompose_series(series_df: pd.DataFrame, column: str, freq: str):
    """
    Decomposes the series into trend, seasonal, and residual components.
    Uses STL (robust to outliers) when possible; falls back to classical
    additive decomposition for very short series.
    """
    if "Period" not in series_df.columns:
        raise ValueError("DataFrame must contain a 'Period' column.")

    df = series_df.copy()
    df = df.dropna(subset=[column])
    df = df.sort_values("Period")

    seasonal_period = _get_seasonal_period(freq)

    if len(df) < 2 * seasonal_period:
        return None

    df = df.set_index("Period")
    ts = df[column].astype(float)

    # Try STL first (robust=True handles outliers; seasonal must be odd >= 7)
    try:
        stl_seasonal = max(7, seasonal_period + (1 if seasonal_period % 2 == 0 else 0))
        stl = STL(ts, period=seasonal_period, seasonal=stl_seasonal, robust=True)
        return stl.fit()
    except Exception:
        pass

    # Fallback: classical additive decomposition
    try:
        return seasonal_decompose(
            ts, model="additive", period=seasonal_period,
            extrapolate_trend="freq"
        )
    except Exception:
        return None


# -------------------------------------
# Trend Strength  (Hyndman & Athanasopoulos formula)
# -------------------------------------

def detect_trend_strength(decomposition) -> float:
    """
    Trend strength using the standard formula:
        F_T = max(0, 1 - Var(residual) / Var(trend + residual))

    Returns value in [0, 1].  Higher = stronger trend.
    Also returns the sign (positive slope / negative slope) by computing
    a linear regression slope of the trend component, but the primary
    return is |strength| for backward compatibility.
    """
    if decomposition is None:
        return 0.0

    trend = np.asarray(decomposition.trend).astype(float)
    resid = np.asarray(decomposition.resid).astype(float)

    # Drop NaN (classical decompose produces NaN at edges)
    mask = np.isfinite(trend) & np.isfinite(resid)
    trend = trend[mask]
    resid = resid[mask]

    if len(trend) < 4:
        return 0.0

    var_resid = np.var(resid, ddof=1)
    var_trend_resid = np.var(trend + resid, ddof=1)

    if var_trend_resid == 0:
        return 0.0

    strength = max(0.0, 1.0 - var_resid / var_trend_resid)

    # Encode direction as sign: positive slope → positive strength
    x = np.arange(len(trend), dtype=float)
    slope = np.polyfit(x, trend, 1)[0]
    return float(np.sign(slope) * strength) if slope != 0 else float(strength)


# -------------------------------------
# Seasonality Strength  (Hyndman & Athanasopoulos formula)
# -------------------------------------

def detect_seasonality_strength(decomposition) -> float:
    """
    Seasonality strength using the standard formula:
        F_S = max(0, 1 - Var(residual) / Var(seasonal + residual))

    Returns value in [0, 1].  Higher = stronger seasonality.
    """
    if decomposition is None:
        return 0.0

    seasonal = np.asarray(decomposition.seasonal).astype(float)
    resid = np.asarray(decomposition.resid).astype(float)

    mask = np.isfinite(seasonal) & np.isfinite(resid)
    seasonal = seasonal[mask]
    resid = resid[mask]

    if len(seasonal) < 4:
        return 0.0

    var_resid = np.var(resid, ddof=1)
    var_seas_resid = np.var(seasonal + resid, ddof=1)

    if var_seas_resid == 0:
        return 0.0

    return float(max(0.0, 1.0 - var_resid / var_seas_resid))