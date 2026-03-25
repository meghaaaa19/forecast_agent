import pandas as pd


def detect_frequency(series_df: pd.DataFrame) -> str:
    """
    Detect frequency using Period column.
    Preserves exact pandas frequency string.
    """

    if "Period" not in series_df.columns:
        raise ValueError("DataFrame must contain a 'Period' column.")

    df = series_df.copy()
    df["Period"] = pd.to_datetime(df["Period"], errors="coerce")
    df = df.dropna(subset=["Period"])
    df = df.sort_values("Period")

    if len(df) < 3:
        raise ValueError("Not enough data points to infer frequency.")

    dates = df["Period"]

    inferred = pd.infer_freq(dates)

    if inferred:
        return inferred

    # Fallback: use most common difference
    diffs = dates.diff().dropna()
    most_common_diff = diffs.mode()[0]

    days = most_common_diff.days

    # Monthly detection
    if 28 <= days <= 31:
        # Decide between MS and M
        if dates.dt.day.iloc[0] == 1:
            return "MS"   # Month Start
        else:
            return "M"    # Month End

    if days == 7:
        return "W"

    if days == 1:
        return "D"

    raise ValueError("Unable to detect frequency reliably.")