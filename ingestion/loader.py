import pandas as pd
import re
from typing import List, Union, Optional, Dict

# Date-like column name hints
_DATE_NAME_HINTS = {"period", "date", "time", "month", "year", "week", "timestamp"}

# Supported missing-value fill strategies
MISSING_STRATEGIES = {
    "interpolate": "Linear interpolation (smooth gap-filling along trend)",
    "ffill":       "Forward fill (carry last known value forward)",
    "bfill":       "Backward fill (pull next known value backward)",
    "mean":        "Fill with column mean",
    "zero":        "Fill with zero",
    "drop":        "Drop rows that contain missing values",
    "ignore":      "Leave missing values as-is (NaN)",
}


def get_sheet_names(file_path: str) -> List[str]:
    """
    Returns the list of all worksheet names in an Excel file.
    Works for both .xlsx and .xls formats.
    """
    xl = pd.ExcelFile(file_path)
    return xl.sheet_names


def _detect_date_column(df: pd.DataFrame) -> str:
    """
    Find the most likely date column in df.
    Priority: already datetime dtype → parseable object col → name hint.
    Returns the column name, or None if nothing found.
    """
    # 1. Already datetime
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col

    # 2. Parseable object column (>80% success)
    for col in df.columns:
        if df[col].dtype == object:
            converted = pd.to_datetime(df[col], errors="coerce")
            if converted.notna().mean() > 0.8:
                return col

    # 3. Name hint
    for col in df.columns:
        if col.lower() in _DATE_NAME_HINTS:
            return col

    return None


def _clean_dataframe(df: pd.DataFrame, missing_strategy: str = "interpolate") -> pd.DataFrame:
    """
    Cleans and repairs a loaded time-series DataFrame.

    Steps (in order):
      1. Drop rows where Period could not be parsed (NaT) — cannot be placed in time.
      2. Drop rows where ALL value columns are NaN — completely empty data rows.
      3. Force Period to datetime64 then sort ascending — handles any jumbled /
         out-of-order or mixed-type date sequences.
      4. Reset the index so it runs 0, 1, 2, … after sorting.
      5. Apply the requested missing-value strategy (see MISSING_STRATEGIES).

    missing_strategy options:
      "interpolate" (default) — linear interpolation for interior NaN gaps.
      "ffill"   — carry last known value forward.
      "bfill"   — pull next known value backward.
      "mean"    — replace NaN with the column mean.
      "zero"    — replace NaN with 0.
      "drop"    — drop any row that contains a NaN in a value column.
      "ignore"  — leave NaNs untouched.
    """

    value_cols = [c for c in df.columns if c != "Period" and pd.api.types.is_numeric_dtype(df[c])]

    # ----------------------------------------
    # 1. Drop rows with no valid date
    # ----------------------------------------
    before = len(df)
    df = df.dropna(subset=["Period"]).copy()
    dropped_dates = before - len(df)
    if dropped_dates > 0:
        print(f"[loader] Dropped {dropped_dates} row(s) with missing/unparseable dates.")

    # ----------------------------------------
    # 2. Drop rows where every value column is NaN
    # ----------------------------------------
    if value_cols:
        before = len(df)
        df = df.dropna(subset=value_cols, how="all").copy()
        dropped_empty = before - len(df)
        if dropped_empty > 0:
            print(f"[loader] Dropped {dropped_empty} completely empty data row(s).")

    # ----------------------------------------
    # 3. Sort by Period — force datetime first so lexicographic
    #    string ordering can never produce wrong results even if the
    #    column arrived as object dtype (e.g. mixed Excel formats).
    # ----------------------------------------
    df["Period"] = pd.to_datetime(df["Period"], errors="coerce")
    df = df.sort_values("Period", ascending=True, na_position="last").reset_index(drop=True)

    # ----------------------------------------
    # 4. Apply missing-value strategy
    # ----------------------------------------
    if value_cols and missing_strategy != "ignore":
        if missing_strategy == "drop":
            before = len(df)
            df = df.dropna(subset=value_cols, how="any").copy().reset_index(drop=True)
            dropped = before - len(df)
            if dropped > 0:
                print(f"[loader] Dropped {dropped} row(s) with missing values (strategy=drop).")
        else:
            filled_total = 0
            for col in value_cols:
                missing_before = df[col].isna().sum()
                if missing_before == 0:
                    continue

                if missing_strategy == "interpolate":
                    df[col] = df[col].interpolate(
                        method="linear", limit_direction="forward", limit_area="inside"
                    )
                elif missing_strategy == "ffill":
                    df[col] = df[col].ffill()
                elif missing_strategy == "bfill":
                    df[col] = df[col].bfill()
                elif missing_strategy == "mean":
                    df[col] = df[col].fillna(df[col].mean())
                elif missing_strategy == "zero":
                    df[col] = df[col].fillna(0)

                filled_now = missing_before - df[col].isna().sum()
                filled_total += filled_now

            if filled_total > 0:
                print(f"[loader] Filled {filled_total} missing value(s) using strategy='{missing_strategy}'.")

    return df


def _detect_header_row_count(file_path: str, sheet_name, max_check: int = 10) -> int:
    """
    Scan the top max_check rows (without assuming any header) to find where
    real data starts.  Returns the number of header rows (typically 1 or 2).

    Strategy: the first row that contains >= 2 numeric cells is treated as the
    first real data row; all rows above it are header / label rows.

    Using numeric-cell count (not date parsing) is far more robust:
    - Header rows only contain text labels  → 0 numeric cells.
    - Data rows always carry multiple numeric values → triggers the threshold.
    - Works for any date format ('Sep-22', '2022-09-01', Excel serial, etc.)
      because date recognition is NOT needed for header detection.
    - Threshold >= 2 means a single stray year in a header (e.g. '2023')
      does NOT accidentally claim the row is a data row.
    - Single-value-column files (1 date + 1 numeric column) correctly return
      the default of 1 because no row ever hits >= 2 numeric cells in the
      header-scan window, so the function falls through to the safe default.
    """
    try:
        raw = pd.read_excel(file_path, sheet_name=sheet_name, header=None, nrows=max_check)
    except Exception:
        return 1  # safe default

    def _is_real_number(val) -> bool:
        """True for int/float that is not NaN — i.e. an actual data value."""
        return isinstance(val, (int, float)) and not (isinstance(val, float) and pd.isna(val))

    for row_idx in range(min(len(raw), max_check)):
        numeric_count = sum(1 for v in raw.iloc[row_idx] if _is_real_number(v))
        if numeric_count >= 2:
            return row_idx  # rows 0 .. row_idx-1 are headers
    return 1  # default: single header row (standard layout)


def _flatten_multiheader(df: pd.DataFrame) -> pd.DataFrame:
    """
    Flatten a MultiIndex-column DataFrame (from pd.read_excel with header=[0,1,...])
    into single-level column names in the canonical '<Category> - <Metric>' format.

    - Forward-fills the top level to handle merged/blank cells from Excel.
    - Skips auto-generated 'Unnamed:*' labels at any level.
    - Joins non-blank level parts with ' - '.
    """
    if not isinstance(df.columns, pd.MultiIndex):
        return df

    # Forward-fill top level (merged cells appear as blank after the first)
    top_labels = list(df.columns.get_level_values(0))
    last_valid = None
    filled_top: list = []
    for lbl in top_labels:
        s = str(lbl).strip()
        if s.startswith("Unnamed:") or s.lower() == "nan" or s == "":
            filled_top.append(last_valid or "")
        else:
            last_valid = s
            filled_top.append(s)

    new_cols: list = []
    for i in range(len(df.columns)):
        parts = []
        if filled_top[i]:
            parts.append(filled_top[i])
        for level_idx in range(1, df.columns.nlevels):
            sub = str(df.columns.get_level_values(level_idx)[i]).strip()
            if sub and not sub.startswith("Unnamed:") and sub.lower() != "nan":
                if not parts or sub != parts[-1]:   # avoid duplicates
                    parts.append(sub)
        new_cols.append(" - ".join(parts) if len(parts) > 1 else (parts[0] if parts else f"Col_{i}"))

    df = df.copy()
    df.columns = new_cols
    return df


def load_excel(file_path: str, sheet_name: Union[str, int] = 0, missing_strategy: str = "interpolate") -> pd.DataFrame:
    """
    Loads a time-series Excel file with full cleaning and repair.

    Args:
        file_path:         Path to the .xlsx / .xls file.
        sheet_name:        Worksheet to load (0 = first sheet, or sheet name string).
        missing_strategy:  How to handle missing numeric values.
                           Options: "interpolate" (default), "ffill", "bfill",
                                    "mean", "zero", "drop", "ignore".
                           Pass "ignore" to skip filling entirely if you plan to
                           ask the user interactively before deciding.

    Supports two layouts:
      Canonical  – 'Period' column + '<Entity> - <Metric>' value columns
      Flexible   – any date-like column + plain numeric columns (e.g. 'EU_Snacks_Units')
      Multi-row header – Excel files with merged category headers on row 0
                         and sub-headers on row 1 (e.g. Powder/Volume, Powder/Value)
                         are automatically detected and flattened into
                         '<Category> - <Sub>' column names.

    Cleaning rules applied automatically:
      - Multi-row headers detected and flattened automatically (top 10 rows scanned)
      - Rows with unparseable / missing dates → dropped
      - Rows where every value column is NaN  → dropped
      - Out-of-order / jumbled dates          → sorted ascending (datetime-safe)
      - Missing values in numeric columns     → handled per missing_strategy
    """

    # ----------------------------------------
    # 0. Detect header row count (handles merged / multi-row headers)
    # ----------------------------------------
    n_header_rows = _detect_header_row_count(file_path, sheet_name)

    if n_header_rows > 1:
        df = pd.read_excel(file_path, sheet_name=sheet_name, header=list(range(n_header_rows)))
        df = _flatten_multiheader(df)
        print(f"[loader] Detected {n_header_rows} header rows — columns flattened to '{' - '.join(str(c) for c in df.columns[:3])}…'")
    else:
        df = pd.read_excel(file_path, sheet_name=sheet_name)

    # Show which sheet was loaded when the workbook has multiple sheets
    try:
        all_sheets = get_sheet_names(file_path)
        if len(all_sheets) > 1:
            loaded_name = all_sheets[sheet_name] if isinstance(sheet_name, int) else sheet_name
            print(f"[loader] Workbook has {len(all_sheets)} sheet(s). Loading: '{loaded_name}'")
            print(f"[loader] Available sheets: {all_sheets}")
    except Exception:
        pass

    # ----------------------------------------
    # 1. Locate & normalise the date column
    # ----------------------------------------
    date_col = _detect_date_column(df)

    if date_col is None:
        raise ValueError(
            "Could not find a date/period column. "
            "Make sure your file has a column named 'Period', 'Date', etc."
        )

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

    if df[date_col].isna().all():
        raise ValueError(f"Column '{date_col}' could not be parsed as dates.")

    # Rename to the canonical 'Period' name expected by the rest of the pipeline
    if date_col != "Period":
        df = df.rename(columns={date_col: "Period"})

    # ----------------------------------------
    # 2. Clean, sort, and repair
    # ----------------------------------------
    df = _clean_dataframe(df, missing_strategy=missing_strategy)

    return df


def load_excel_preview(file_path: str, sheet_name: Union[str, int] = 0) -> dict:
    """
    Loads the raw data and returns a summary of missing values WITHOUT
    applying any fill strategy.  Useful for interactive prompting before
    the user decides how to handle missing values.

    Returns:
        {
            "df"          : raw (sorted, bad-rows dropped) DataFrame,
            "has_missing" : bool,
            "total_rows"  : int,
            "details"     : {col_name: {"count": int, "pct": float}, ...}
        }
    """
    # Load with "ignore" so sorting / dropping happens but no filling
    df = load_excel(file_path, sheet_name=sheet_name, missing_strategy="ignore")
    value_cols = [c for c in df.columns if c != "Period" and pd.api.types.is_numeric_dtype(df[c])]
    details: dict = {}
    for col in value_cols:
        n = int(df[col].isna().sum())
        if n > 0:
            details[col] = {"count": n, "pct": round(100 * n / max(len(df), 1), 1)}
    return {
        "df":          df,
        "has_missing": len(details) > 0,
        "total_rows":  len(df),
        "details":     details,
    }


def apply_missing_strategy(df: pd.DataFrame, missing_strategy: str = "interpolate") -> pd.DataFrame:
    """
    Applies a missing-value fill strategy to an already-loaded DataFrame.
    Wraps _clean_dataframe but skips the sort / drop-bad-rows steps (already done).
    """
    return _clean_dataframe(df.copy(), missing_strategy=missing_strategy)


def apply_per_column_strategies(
    df: pd.DataFrame,
    strategies: Dict[str, str],
    default: str = "interpolate"
) -> pd.DataFrame:
    """
    Apply a different missing-value strategy to each numeric column.

    Parameters
    ----------
    df         : DataFrame that has already been date-sorted (Period column present).
    strategies : {column_name: strategy_string} — keyed by exact column name.
                 Columns absent from this dict receive the `default` strategy.
    default    : fallback strategy for columns not listed in `strategies`.

    Returns
    -------
    DataFrame with missing values handled per column.  The original df is
    NOT modified (a copy is returned).
    """
    df = df.copy()
    value_cols = [
        c for c in df.columns
        if c != "Period" and pd.api.types.is_numeric_dtype(df[c])
    ]

    for col in value_cols:
        strategy = strategies.get(col, default)

        if strategy == "ignore" or df[col].isna().sum() == 0:
            continue

        if strategy == "drop":
            before = len(df)
            df = df.dropna(subset=[col]).reset_index(drop=True)
            dropped = before - len(df)
            if dropped:
                print(f"[loader] '{col}': dropped {dropped} row(s) (strategy=drop).")
        elif strategy == "interpolate":
            df[col] = df[col].interpolate(
                method="linear", limit_direction="forward", limit_area="inside"
            )
        elif strategy == "ffill":
            df[col] = df[col].ffill()
        elif strategy == "bfill":
            df[col] = df[col].bfill()
        elif strategy == "mean":
            df[col] = df[col].fillna(df[col].mean())
        elif strategy == "zero":
            df[col] = df[col].fillna(0)

    return df