import pandas as pd
import numpy as np
from diagnostics.decomposition import decompose_series
from diagnostics.decomposition import _get_seasonal_period


def detect_outliers_residual(
    series_df: pd.DataFrame,
    column: str,
    freq: str,
    threshold: float = 3.0
) -> dict:
    """
    Detects outliers using residual-based z-score method.

    Returns:
    {
        "outlier_count": int,
        "outlier_details": [
            {
                "date": Timestamp,
                "actual_value": float,
                "expected_value": float,
                "residual_value": float,
                "z_score": float
            }
        ]
    }
    """

    if "Period" not in series_df.columns:
        raise ValueError("DataFrame must contain a 'Period' column.")

    df = series_df.copy()
    df = df.dropna(subset=[column])
    df = df.sort_values("Period")

    if len(df) < 24:
        # Not enough data for reliable outlier detection
        return {
            "outlier_count": 0,
            "outlier_details": []
        }

    df = df.set_index("Period")

    seasonal_period = _get_seasonal_period(freq)

    # Decomposition
    try:
        from statsmodels.tsa.seasonal import seasonal_decompose

        decomposition = seasonal_decompose(
            df[column],
            model="additive",
            period=seasonal_period,
            extrapolate_trend="freq"
        )
    except Exception:
        return {
            "outlier_count": 0,
            "outlier_details": []
        }

    trend = decomposition.trend
    seasonal = decomposition.seasonal
    residual = decomposition.resid

    residual = residual.dropna()

    if residual.std() == 0 or len(residual) == 0:
        return {
            "outlier_count": 0,
            "outlier_details": []
        }

    residual_mean = residual.mean()
    residual_std = residual.std()

    z_scores = (residual - residual_mean) / residual_std
    outlier_mask = abs(z_scores) > threshold
    outliers = z_scores[outlier_mask]

    explanations = []

    for date in outliers.index:
        actual = df.loc[date, column]
        expected = trend.loc[date] + seasonal.loc[date]
        residual_value = residual.loc[date]
        z_val = z_scores.loc[date]

        explanations.append({
            "date": date,
            "actual_value": float(actual),
            "expected_value": float(expected),
            "residual_value": float(residual_value),
            "z_score": float(z_val)
        })

    return {
        "outlier_count": len(explanations),
        "outlier_details": explanations
    }