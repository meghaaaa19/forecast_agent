import pandas as pd
import matplotlib.pyplot as plt
import os
import re


# -------------------------------------------------
# Utility: Clean text for filenames
# -------------------------------------------------

def clean_filename(text):
    text = re.sub(r"[^\w\s-]", "", text)
    text = re.sub(r"\s+", "_", text)
    return text


# -------------------------------------------------
# Utility: Safe sheet name (Excel limit = 31 chars)
# -------------------------------------------------

def safe_sheet_name(name: str, max_length: int = 31):
    name = re.sub(r"[\\/*?:\[\]]", "", name)
    return name[:max_length]

def generate_unique_sheet_names(base_name):
    """
    Ensures forecast and plot sheet names are unique
    and respect Excel 31-character limit.
    """

    base_clean = safe_sheet_name(base_name, max_length=25)

    forecast_sheet = f"{base_clean}_Fcst"
    plot_sheet = f"{base_clean}_Plot"

    # Final safety truncation
    forecast_sheet = forecast_sheet[:31]
    plot_sheet = plot_sheet[:31]

    return forecast_sheet, plot_sheet
# -------------------------------------------------
# Corporate Forecast Export (Historical + Forecast)
# -------------------------------------------------

def _safe_cell_value(val):
    """Return None for NaN/NaT, otherwise the raw value."""
    try:
        if pd.isna(val):
            return None
    except (TypeError, ValueError):
        pass
    return val


def _write_sheet_with_highlight(workbook, sheet_name, hist_rows, fc_rows, col_headers):
    """
    Write a sheet where historical rows have no fill and forecast rows
    are highlighted in amber (#FFE699).  Returns the worksheet object.
    """
    worksheet = workbook.add_worksheet(sheet_name)

    header_fmt = workbook.add_format({
        "bold": True, "bg_color": "#D9D9D9",
        "border": 1, "align": "center"
    })
    normal_fmt = workbook.add_format({"border": 1})
    forecast_fmt = workbook.add_format({"bg_color": "#FFE699", "border": 1})

    # Header row
    for ci, name in enumerate(col_headers):
        worksheet.write(0, ci, name, header_fmt)

    # Historical rows
    for ri, row in enumerate(hist_rows):
        for ci, val in enumerate(row):
            worksheet.write(ri + 1, ci, _safe_cell_value(val), normal_fmt)

    # Forecast rows (highlighted)
    offset = len(hist_rows) + 1
    for fi, row in enumerate(fc_rows):
        for ci, val in enumerate(row):
            worksheet.write(offset + fi, ci, _safe_cell_value(val), forecast_fmt)

    return worksheet


def export_forecast_report(
    clean_series_df,
    column,
    forecast_table,
    backtest_table=None,
    forecast_horizon=None,
    include_plot=False,
    include_ci=True,
    output_directory="./outputs",
    plot_directory="./plots"
):
    """
    Corporate-ready export.

    Excel will contain:
    1️⃣ <Column>_Fcst  — Historical + forecast in a single column.
                         Forecast rows are highlighted in amber.
                         If CI requested, Lower_CI / Upper_CI are added
                         as adjacent columns (populated for forecast rows).
    2️⃣ Backtest        — Model test-window rows: Period / Actual / Predicted
    3️⃣ <Column>_Plot   — Forecast chart image (optional)
    """

    forecast_df = forecast_table.copy()

    if "Future Period Dates" in forecast_df.columns:
        forecast_df = forecast_df.rename(columns={"Future Period Dates": "Period"})

    # ---------------------------------
    # Build column headers
    # ---------------------------------
    if include_ci:
        col_headers = ["Period", column, "Lower_CI", "Upper_CI"]
    else:
        col_headers = ["Period", column]

    # ---------------------------------
    # Historical rows  (CI columns blank)
    # ---------------------------------
    hist_source = clean_series_df[["Period", column]].copy()
    hist_source["Period"] = pd.to_datetime(hist_source["Period"]).dt.strftime("%b-%Y")
    if include_ci:
        hist_source["Lower_CI"] = None
        hist_source["Upper_CI"] = None
    hist_rows = hist_source[col_headers].values.tolist()

    # ---------------------------------
    # Forecast rows  (CI columns populated)
    # ---------------------------------
    fc_source = forecast_df[["Period", "Forecast"]].copy()
    fc_source = fc_source.rename(columns={"Forecast": column})
    fc_source["Period"] = pd.to_datetime(fc_source["Period"]).dt.strftime("%b-%Y")
    if include_ci:
        fc_source["Lower_CI"] = forecast_df["Lower_CI"].values if "Lower_CI" in forecast_df.columns else None
        fc_source["Upper_CI"] = forecast_df["Upper_CI"].values if "Upper_CI" in forecast_df.columns else None
    fc_rows = fc_source[col_headers].values.tolist()

    # ---------------------------------
    # Dynamic File Name
    # ---------------------------------
    last_forecast_date = pd.to_datetime(forecast_df["Period"].max()).strftime("%Y_%m")
    clean_column = clean_filename(column)

    filename = (
        f"{clean_column}_{forecast_horizon}_Forecast_{last_forecast_date}.xlsx"
        if forecast_horizon
        else f"{clean_column}_Forecast_{last_forecast_date}.xlsx"
    )

    os.makedirs(output_directory, exist_ok=True)
    output_path = os.path.join(output_directory, filename)
    forecast_sheet, plot_sheet = generate_unique_sheet_names(clean_column)

    # ---------------------------------
    # Create Plot (optional)
    # ---------------------------------
    plot_filename = f"{clean_column}_forecast_plot.png"
    plot_path = os.path.join(plot_directory, plot_filename)

    if include_plot:
        hist_periods = hist_source["Period"].tolist()
        hist_vals    = clean_series_df[column].tolist()

        plt.figure(figsize=(10, 6))
        plt.plot(hist_periods, hist_vals, label="Historical")
        plt.plot(fc_source["Period"].tolist(), fc_source[column].tolist(), label="Forecast")

        if include_ci and "Lower_CI" in forecast_df.columns:
            plt.fill_between(
                fc_source["Period"].tolist(),
                forecast_df["Lower_CI"].tolist(),
                forecast_df["Upper_CI"].tolist(),
                alpha=0.2,
                label="Confidence Interval"
            )

        plt.legend()
        plt.title(f"Forecast for {column}")
        plt.xticks(rotation=45)
        plt.tight_layout()
        os.makedirs(plot_directory, exist_ok=True)
        plt.savefig(plot_path)
        plt.close()

    # ---------------------------------
    # Write Excel
    # ---------------------------------
    with pd.ExcelWriter(output_path, engine="xlsxwriter") as writer:
        workbook = writer.book

        # Sheet 1: combined historical + forecast with amber highlight on forecast rows
        _write_sheet_with_highlight(
            workbook, forecast_sheet, hist_rows, fc_rows, col_headers
        )
        writer.sheets[forecast_sheet] = workbook.get_worksheet_by_name(forecast_sheet)

        # Common formats for the extra sheets
        _hfmt = workbook.add_format({"bold": True, "bg_color": "#D9D9D9", "border": 1, "align": "center"})
        _nfmt = workbook.add_format({"border": 1})
        _ffmt = workbook.add_format({"bg_color": "#FFE699", "border": 1})

        # Sheet 2: Pure future-only rows (frontend finds this via "^forecast$" pattern)
        fc_ws = workbook.add_worksheet("Forecast")
        for _ci, _name in enumerate(col_headers):
            fc_ws.write(0, _ci, _name, _hfmt)
        for _ri, _row in enumerate(fc_rows):
            for _ci, _val in enumerate(_row):
                fc_ws.write(_ri + 1, _ci, _safe_cell_value(_val), _ffmt)

        # Sheet 3: Backtest results (Period / Actual / Predicted)
        if backtest_table is not None and not backtest_table.empty:
            bt_df = backtest_table.copy()
            if "Period" in bt_df.columns:
                bt_df["Period"] = pd.to_datetime(bt_df["Period"]).dt.strftime("%b-%Y")
            bt_cols = [c for c in ["Period", "Actual", "Predicted"] if c in bt_df.columns]
            bt_ws = workbook.add_worksheet("Backtest")
            for _ci, _name in enumerate(bt_cols):
                bt_ws.write(0, _ci, _name, _hfmt)
            for _ri, _vals in enumerate(bt_df[bt_cols].values.tolist()):
                for _ci, _val in enumerate(_vals):
                    bt_ws.write(_ri + 1, _ci, _safe_cell_value(_val), _nfmt)

        # Sheet 4: Plot image
        if include_plot:
            ws_plot = workbook.add_worksheet(plot_sheet)
            ws_plot.insert_image("B2", plot_path)

    if include_plot and os.path.exists(plot_path):
        os.remove(plot_path)

    return output_path


# -------------------------------------------------
# Combined Multi-Column Export (ALL / multi mode)
# One sheet — all columns side by side
# -------------------------------------------------

def export_all_columns_report(
    results: list,
    output_path: str,
    include_ci: bool = True,
    dataset_last_date=None
):
    """
    Writes all column forecasts into a SINGLE Excel workbook with TWO sheets:

    1️⃣  Forecast Data  — Wide table: Period | Col1 | [Col1_Lower_CI |
                          Col1_Upper_CI] | Col2 | ... where each column
                          contains historical actuals followed by forecast
                          values.  Forecast rows are highlighted in amber
                          (#FFE699).  Lower_CI / Upper_CI only populated
                          for forecast rows.

    2️⃣  Backtest       — Combined test-window rows for all columns:
                          Column / Period / Actual / Predicted.

    Args:
        results:            List of dicts from _run_single_column_forecast.
        output_path:        Full path for the output .xlsx file.
        include_ci:         Whether to add Lower_CI / Upper_CI columns.
        dataset_last_date:  Boundary date; rows after this are treated as
                            forecast rows (determines amber highlight).
    """

    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)

    ds_last = None
    if dataset_last_date is not None:
        try:
            ds_last = pd.to_datetime(dataset_last_date)
        except Exception:
            pass

    # ── 1. Build per-column period → value mapping ─────────────────────
    ordered_columns = [e["column"] for e in results]
    col_data: dict = {}   # col -> {Timestamp: {'value': ..., 'lower': ..., 'upper': ..., 'is_fc': bool}}
    all_periods: set = set()

    for entry in results:
        column       = entry["column"]
        series_df    = entry["clean_series_df"]
        forecast_tbl = entry["forecast_table"].copy()

        if "Future Period Dates" in forecast_tbl.columns:
            forecast_tbl = forecast_tbl.rename(columns={"Future Period Dates": "Period"})

        mapping: dict = {}

        # Historical actuals
        for _, row in series_df.iterrows():
            p = pd.to_datetime(row["Period"])
            mapping[p] = {"value": row[column], "lower": None, "upper": None, "is_fc": False}
            all_periods.add(p)

        # Forecast values (override any overlap)
        for _, row in forecast_tbl.iterrows():
            p = pd.to_datetime(row["Period"])
            is_fc = (ds_last is None) or (p > ds_last)
            mapping[p] = {
                "value": row["Forecast"],
                "lower": row.get("Lower_CI") if include_ci else None,
                "upper": row.get("Upper_CI") if include_ci else None,
                "is_fc": is_fc,
            }
            all_periods.add(p)

        col_data[column] = mapping

    # ── 2. Build wide DataFrame ─────────────────────────────────────────
    sorted_periods = sorted(all_periods)
    forecast_row_set: set = set()

    # Column header order: Period | Col1 [| Col1_Lower_CI | Col1_Upper_CI] | Col2 …
    wide_headers = ["Period"]
    for col in ordered_columns:
        wide_headers.append(col)
        if include_ci:
            wide_headers.append(f"{col}_Lower_CI")
            wide_headers.append(f"{col}_Upper_CI")

    wide_rows = []
    for ri, p in enumerate(sorted_periods):
        try:
            row = [pd.Timestamp(p).strftime("%b-%Y")]
        except Exception:
            row = [str(p)]
        is_fc_row = False
        for col in ordered_columns:
            d = col_data.get(col, {}).get(p)
            if d:
                row.append(d["value"])
                if include_ci:
                    row.append(d["lower"])
                    row.append(d["upper"])
                if d["is_fc"]:
                    is_fc_row = True
            else:
                row.append(None)
                if include_ci:
                    row.append(None)
                    row.append(None)
        if is_fc_row:
            forecast_row_set.add(ri)
        wide_rows.append(row)

    # Separate into historical list and forecast list (preserving order)
    hist_rows_wide = [r for ri, r in enumerate(wide_rows) if ri not in forecast_row_set]
    fc_rows_wide   = [r for ri, r in enumerate(wide_rows) if ri in forecast_row_set]

    # ── 3. Write Excel ──────────────────────────────────────────────────
    with pd.ExcelWriter(output_path, engine="xlsxwriter") as writer:
        workbook = writer.book

        # Sheet 1: wide combined table (historical + forecast) with amber highlight
        _write_sheet_with_highlight(
            workbook, "Forecast Data",
            hist_rows_wide, fc_rows_wide, wide_headers
        )
        writer.sheets["Forecast Data"] = workbook.get_worksheet_by_name("Forecast Data")

        # Common formats for extra sheets
        _hfmt = workbook.add_format({"bold": True, "bg_color": "#D9D9D9", "border": 1, "align": "center"})
        _nfmt = workbook.add_format({"border": 1})
        _ffmt = workbook.add_format({"bg_color": "#FFE699", "border": 1})

        # Sheet 2: Pure future-only rows (frontend finds this via "^forecast$" pattern)
        if fc_rows_wide:
            fc_ws = workbook.add_worksheet("Forecast")
            for _ci, _name in enumerate(wide_headers):
                fc_ws.write(0, _ci, _name, _hfmt)
            for _ri, _row in enumerate(fc_rows_wide):
                for _ci, _val in enumerate(_row):
                    fc_ws.write(_ri + 1, _ci, _safe_cell_value(_val), _ffmt)

        # Sheet 3: Combined Backtest (Column | Period | Actual | Predicted)
        bt_all_rows = []
        for _entry in results:
            _bt = _entry.get("backtest_table")
            if _bt is None or (isinstance(_bt, pd.DataFrame) and _bt.empty):
                continue
            _col_name = _entry["column"]
            for _, _brow in _bt.iterrows():
                try:
                    _period_str = pd.to_datetime(_brow["Period"]).strftime("%b-%Y")
                except Exception:
                    _period_str = str(_brow["Period"])
                bt_all_rows.append([
                    _col_name, _period_str,
                    _brow.get("Actual"), _brow.get("Predicted")
                ])

        if bt_all_rows:
            bt_ws = workbook.add_worksheet("Backtest")
            _bt_hdrs = ["Column", "Period", "Actual", "Predicted"]
            for _ci, _name in enumerate(_bt_hdrs):
                bt_ws.write(0, _ci, _name, _hfmt)
            for _ri, _vals in enumerate(bt_all_rows):
                for _ci, _val in enumerate(_vals):
                    bt_ws.write(_ri + 1, _ci, _safe_cell_value(_val), _nfmt)

    return output_path