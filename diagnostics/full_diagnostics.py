from diagnostics.frequency import detect_frequency
from diagnostics.missing import check_missing_and_continuity
from diagnostics.decomposition import (
    decompose_series,
    detect_trend_strength,
    detect_seasonality_strength
)
from diagnostics.outliers import detect_outliers_residual
import numpy as np


def _adf_stationary(series) -> bool:
    """Return True if the series is stationary per ADF test (p < 0.05)."""
    try:
        from statsmodels.tsa.stattools import adfuller
        vals = np.asarray(series, dtype=float)
        vals = vals[np.isfinite(vals)]
        if len(vals) < 12:
            return False
        result = adfuller(vals, autolag="AIC")
        return result[1] < 0.05  # p-value
    except Exception:
        return False


def _coefficient_of_variation(series) -> float:
    """CV = std / |mean|.  Higher = more volatile."""
    vals = np.asarray(series, dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) < 4:
        return 0.0
    mu = np.mean(vals)
    if abs(mu) < 1e-9:
        return 0.0
    return float(np.std(vals, ddof=1) / abs(mu))


def _dominant_acf_lags(series, seasonal_period: int = 12, nlags: int = 36) -> dict:
    """Check whether ACF has significant seasonal lag."""
    try:
        from statsmodels.tsa.stattools import acf
        vals = np.asarray(series, dtype=float)
        vals = vals[np.isfinite(vals)]
        if len(vals) < nlags + 2:
            nlags = len(vals) - 2
        if nlags < seasonal_period:
            return {"has_seasonal_acf": False, "lag1_acf": 0.0}
        ac = acf(vals, nlags=nlags, fft=True)
        lag1 = float(ac[1]) if len(ac) > 1 else 0.0
        seasonal_ac = float(ac[seasonal_period]) if len(ac) > seasonal_period else 0.0
        return {
            "has_seasonal_acf": abs(seasonal_ac) > 0.2,
            "lag1_acf": lag1,
            "seasonal_acf": seasonal_ac,
        }
    except Exception:
        return {"has_seasonal_acf": False, "lag1_acf": 0.0, "seasonal_acf": 0.0}


def run_full_diagnostics(series_df, column: str) -> dict:
    """
    Runs complete diagnostics pipeline for a given metric column.

    Returns structured diagnostics dictionary with:
    - frequency, data_quality, trend/seasonality strength
    - stationarity (ADF test)
    - coefficient of variation (volatility)
    - ACF structure (seasonal lag significance)
    - outlier summary
    """

    # 1️⃣ Frequency
    frequency = detect_frequency(series_df)

    # 2️⃣ Missing & Continuity
    data_quality = check_missing_and_continuity(series_df, frequency)

    # 3️⃣ Decomposition
    decomposition = decompose_series(series_df, column, frequency)

    # 4️⃣ Trend Strength
    trend_strength = detect_trend_strength(decomposition)

    # 5️⃣ Seasonality Strength
    seasonality_strength = detect_seasonality_strength(decomposition)

    # 6️⃣ Outliers
    outlier_summary = detect_outliers_residual(series_df, column, frequency)

    # 7️⃣ Stationarity (ADF test)
    vals = series_df[column].dropna().values
    is_stationary = _adf_stationary(vals)

    # 8️⃣ Coefficient of Variation (volatility proxy)
    cv = _coefficient_of_variation(vals)

    # 9️⃣ ACF structure
    from diagnostics.decomposition import _get_seasonal_period
    sp = _get_seasonal_period(frequency) if frequency else 12
    acf_info = _dominant_acf_lags(vals, seasonal_period=sp)

    return {
        "frequency": frequency,
        "data_quality": data_quality,
        "trend_strength": trend_strength,
        "seasonality_strength": seasonality_strength,
        "outlier_summary": outlier_summary,
        "is_stationary": is_stationary,
        "coefficient_of_variation": round(cv, 4),
        "acf_info": acf_info,
        "decomposition": decomposition,
    }