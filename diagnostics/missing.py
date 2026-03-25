import pandas as pd


def check_missing_and_continuity(series_df: pd.DataFrame, freq: str) -> dict:
    """
    Checks:
    - Missing timestamps
    - Missing numeric values

    Assumes:
    - 'Period' column exists
    - DataFrame contains metric columns (Volume, Value, etc.)

    Returns:
    {
        "missing_timestamps": int,
        "missing_timestamp_values": list,
        "missing_numeric_values": {col: count}
    }
    """

    if "Period" not in series_df.columns:
        raise ValueError("DataFrame must contain a 'Period' column.")

    df = series_df.copy()
    df["Period"] = pd.to_datetime(df["Period"], errors="coerce")
    df = df.dropna(subset=["Period"])

    df = df.sort_values("Period")

    # Set Period as index temporarily
    df = df.set_index("Period")

    # -----------------------------
    # 1. Missing Timestamps
    # -----------------------------
    full_range = pd.date_range(
        start=df.index.min(),
        end=df.index.max(),
        freq=freq
    )

    missing_dates = full_range.difference(df.index)

    # -----------------------------
    # 2. Missing Numeric Values
    # -----------------------------
    missing_values = df.isnull().sum().to_dict()

    result = {
        "missing_timestamps": len(missing_dates),
        "missing_timestamp_values": list(missing_dates),
        "missing_numeric_values": missing_values
    }

    return result