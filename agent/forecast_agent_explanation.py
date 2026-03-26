import numpy as np
import pandas as pd

def generate_model_explanation(
    comparison_df,
    diagnostics,
    best_model,
    confidence_score,
    decomposition,
    series_values,
    forecast_table=None,
    analyst_mode=False
):
    """
    Generates production-ready explanation using decomposition insights.

    analyst_mode:
        False -> executive-friendly summary
        True  -> includes metrics + technical details
    """

    explanation_parts = []

    # ------------------------------
    # 1. Pattern Detection (Enhanced)
    # ------------------------------
    seasonality = diagnostics.get("seasonality_strength", 0)
    
    if decomposition is not None and hasattr(decomposition, 'seasonal') and decomposition.seasonal is not None:
        v_min, v_max = decomposition.seasonal.min(), decomposition.seasonal.max()
        # Find peak
        peak_idx = decomposition.seasonal.idxmax()
        try:
            # Handle PeriodIndex or DatetimeIndex
            peak_month = pd.to_datetime(str(peak_idx)).month_name()
        except:
            peak_month = str(peak_idx)
            
        # Amplitude % (distance from mean)
        mean_val = np.mean(series_values) if len(series_values) > 0 else 1.0
        if mean_val == 0: mean_val = 1.0
        amplitude_pct = ((v_max - v_min) / 2.0 / mean_val) * 100.0
        
        if seasonality > 0.6:
            explanation_parts.append(
                f"Historical data exhibits a strong recurring seasonal pattern with a peak typically seen in {peak_month} "
                f"(seasonal swings ±{amplitude_pct:.1f}% relative to mean)."
            )
        elif seasonality > 0.3:
            explanation_parts.append(
                f"Moderate seasonal behavior is present in the historical data, with {peak_month} being a peak period."
            )
        else:
            explanation_parts.append(
                "No strong seasonal patterns were detected in the historical series."
            )
    else:
        # Fallback to generic if decomposition failed
        if seasonality > 0.6:
            explanation_parts.append("Historical data exhibits a strong recurring seasonal pattern.")
        elif seasonality > 0.3:
            explanation_parts.append("Moderate seasonal behavior is present in the historical data.")
        else:
            explanation_parts.append("No strong seasonal patterns were detected in the historical series.")

    # Trend Strength (Enhanced)
    trend_strength = abs(diagnostics.get("trend_strength", 0))
    if decomposition is not None and hasattr(decomposition, 'trend') and decomposition.trend is not None:
        t = decomposition.trend
        # Use first and last non-nan if possible
        t_valid = t.dropna()
        if len(t_valid) > 1:
            start_t = t_valid.iloc[0]
            end_t = t_valid.iloc[-1]
            growth_raw = (end_t - start_t) / max(abs(start_t), 1.0)
            
            # Annualized based on frequency
            freq = diagnostics.get("frequency", "M")
            sp = 12
            if isinstance(freq, str):
                if freq.startswith("W"): sp = 52
                elif freq.startswith("D"): sp = 365
                elif freq.startswith("Q"): sp = 4
            
            annual_growth = growth_raw * (sp / len(t_valid)) * 100.0
            
            if trend_strength > 0.5:
                direction = "upward" if annual_growth > 0 else "downward"
                explanation_parts.append(
                    f"A noticeable {direction} trend is present with an estimated annualized growth rate of {annual_growth:.1f}%."
                )
        elif trend_strength > 0.5:
            explanation_parts.append("A noticeable trend is also present across periods.")
    elif trend_strength > 0.5:
        explanation_parts.append("A noticeable trend is also present across periods.")

    # ------------------------------
    # 2. Model Selection Logic
    # ------------------------------
    best_row = comparison_df.iloc[0]
    best_mape = best_row["MAPE"]
    best_rmse = best_row["RMSE"]

    explanation_parts.append(
        "Among the evaluated models, "
        f"{best_model} demonstrated the most stable and accurate "
        "backtest performance."
    )

    # ------------------------------
    # 3. Confidence Layer
    # ------------------------------
    if confidence_score >= 85:
        reliability_statement = "Forecast reliability is high based on historical validation."
    elif confidence_score >= 65:
        reliability_statement = "Forecast reliability is moderate; results should be interpreted with reasonable caution."
    else:
        reliability_statement = "Forecast reliability is relatively low; results should be used with caution."

    explanation_parts.append(reliability_statement)

    # ------------------------------
    # 4. Forecast Behavior Insight
    # ------------------------------
    if forecast_table is not None and len(forecast_table) > 1:
        forecast_values = forecast_table["Forecast"].values
        growth = (forecast_values[-1] - forecast_values[0]) / max(abs(forecast_values[0]), 1e-9)

        if growth > 0.15:
            explanation_parts.append(
                "The projected values indicate a strong upward trajectory over the forecast horizon."
            )
        elif growth > 0.05:
            explanation_parts.append(
                "The forecast suggests a moderate upward trend over the upcoming periods."
            )
        elif growth < -0.10:
            explanation_parts.append(
                "The forecast indicates a downward trend across the projected horizon."
            )
        else:
            explanation_parts.append(
                "The forecast indicates relatively stable movement over the projected horizon."
            )

    # ------------------------------
    # 5. Analyst Metrics (Optional)
    # ------------------------------
    if analyst_mode:
        explanation_parts.append(
            f"(Analyst Details: MAPE={best_mape:.2f}%, RMSE={best_rmse:,.0f})"
        )

    return " ".join(explanation_parts)