import pandas as pd
import numpy as np
from typing import Dict, List


# =========================================================
# DATE DETECTION
# =========================================================

def detect_date_column(df: pd.DataFrame) -> str:
    """
    Detect the most likely date column.
    Strategy:
        - Check datetime dtype
        - Attempt conversion for object columns
        - Prefer column names containing 'date'
    """

    # 1️⃣ Prioritize existing datetime dtype
    datetime_cols = [
        col for col in df.columns
        if pd.api.types.is_datetime64_any_dtype(df[col])
    ]

    if datetime_cols:
        return datetime_cols[0]

    # 2️⃣ Try converting object columns
    for col in df.columns:
        if df[col].dtype == object:
            try:
                converted = pd.to_datetime(df[col], errors="coerce")
                non_null_ratio = converted.notna().mean()

                # If more than 80% successfully converted → accept
                if non_null_ratio > 0.8:
                    df[col] = converted
                    return col
            except:
                continue

    # 3️⃣ Fallback: check name-based heuristic
    for col in df.columns:
        if "date" in col.lower():
            return col

    return None


# =========================================================
# NUMERIC / CATEGORICAL DETECTION
# =========================================================

def detect_numeric_columns(df: pd.DataFrame, exclude_columns: List[str] = None) -> List[str]:
    """
    Detect numeric columns excluding specified ones (like date).
    """

    exclude_columns = exclude_columns or []

    numeric_cols = []
    for col in df.columns:
        if col in exclude_columns:
            continue

        if pd.api.types.is_numeric_dtype(df[col]):
            numeric_cols.append(col)

    return numeric_cols


def detect_categorical_columns(df: pd.DataFrame, exclude_columns: List[str] = None) -> List[str]:
    """
    Detect likely categorical columns.
    """

    exclude_columns = exclude_columns or []

    categorical_cols = []

    for col in df.columns:
        if col in exclude_columns:
            continue

        if df[col].dtype == object:
            categorical_cols.append(col)

    return categorical_cols


# =========================================================
# SCHEMA TYPE CLASSIFICATION
# =========================================================

def classify_schema(
    df: pd.DataFrame,
    date_col: str,
    numeric_cols: List[str],
    categorical_cols: List[str]
) -> str:
    """
    Classify dataset structure.

    Returns:
        'single_series'
        'wide_format'
        'long_format'
        'unknown'
    """

    if not date_col:
        return "unknown"

    # Single numeric column → single series
    if len(numeric_cols) == 1:
        return "single_series"

    # Multiple numeric columns, no categorical → wide
    if len(numeric_cols) > 1 and len(categorical_cols) == 0:
        return "wide_format"

    # If categorical + one numeric → likely long format
    if len(categorical_cols) >= 1 and len(numeric_cols) == 1:
        return "long_format"

    return "wide_format"


# =========================================================
# MASTER SCHEMA DETECTOR
# =========================================================

def detect_schema_info(df: pd.DataFrame) -> Dict:
    """
    Full schema detection pipeline.

    Returns structured dictionary for downstream agent.
    """

    # Copy to avoid accidental mutation
    df = df.copy()

    # ----------------------------
    # 1️⃣ Date Detection
    # ----------------------------
    date_column = detect_date_column(df)

    # ----------------------------
    # 2️⃣ Numeric Columns
    # ----------------------------
    numeric_columns = detect_numeric_columns(
        df,
        exclude_columns=[date_column] if date_column else []
    )

    # ----------------------------
    # 3️⃣ Categorical Columns
    # ----------------------------
    categorical_columns = detect_categorical_columns(
        df,
        exclude_columns=[date_column]
    )

    # ----------------------------
    # 4️⃣ Schema Classification
    # ----------------------------
    schema_type = classify_schema(
        df,
        date_column,
        numeric_columns,
        categorical_columns
    )

    return {
        "date_column": date_column,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "schema_type": schema_type,
        "row_count": len(df),
        "column_count": len(df.columns)
    }