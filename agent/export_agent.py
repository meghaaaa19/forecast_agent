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


def _make_growth_rates_sheet(workbook, col_data, ordered_columns, sorted_periods,
                             sheet_name="Growth Rates",
                             data_sheet_name="Forecast Data",
                             hist_row_count=0,
                             col_offset=1):
    """
    Write a 'Growth Rates' worksheet with:
      • Quarterly YoY%  — same-named quarter compared year-over-year
                          e.g. Q1-2025 sum / Q1-2024 sum − 1
      • Annual YoY%     — full calendar-year sum compared year-over-year
                          e.g. 2025 sum / 2024 sum − 1

    Values are written with Excel's 0.0% format; green fill = positive growth,
    red fill = negative growth.

    col_data        : {col_name: {Timestamp: {'value': float, ...}}}
    ordered_columns : column names (defines display order)
    sorted_periods  : sorted list of Timestamps (historical + forecast)
    """
    if not ordered_columns:
        return

    # ── 1. Aggregate monthly values into quarterly and annual buckets ────
    q_totals: dict = {}      # (year, quarter) -> {"sum": float, "count": int}
    y_totals: dict = {}      # year            -> {"sum": float, "count": int}

    for col in ordered_columns:
        for p in sorted_periods:
            d = col_data.get(col, {}).get(p)
            if not d or d.get("value") is None:
                continue
            try:
                ts  = pd.Timestamp(p)
                yr  = ts.year
                qtr = (ts.month - 1) // 3 + 1   # 1–4

                # Quarterly buckets
                qk = (yr, qtr)
                q_totals.setdefault(qk, {})
                d_q = q_totals[qk].setdefault(col, {"sum": 0.0, "count": 0})
                d_q["sum"] += float(d["value"])
                d_q["count"] += 1

                # Annual buckets
                y_totals.setdefault(yr, {})
                d_y = y_totals[yr].setdefault(col, {"sum": 0.0, "count": 0})
                d_y["sum"] += float(d["value"])
                d_y["count"] += 1
            except Exception:
                pass

    # ── 2. Quarterly YoY% rows (same quarter, year-over-year) ───────────
    q_years_present = sorted({k[0] for k in q_totals})
    qoq_rows = []
    for yr in q_years_present:
        prev_yr = yr - 1
        if prev_yr not in q_years_present:
            continue
        for q in range(1, 5):
            curr_k, prev_k = (yr, q), (prev_yr, q)
            if curr_k not in q_totals or prev_k not in q_totals:
                continue
            row = [f"Q{q}-{yr} vs Q{q}-{prev_yr}"]
            for col in ordered_columns:
                curr_d = q_totals[curr_k].get(col)
                prev_d = q_totals[prev_k].get(col)
                # Only compute if BOTH quarters are complete (3 months)
                if (curr_d and prev_d and 
                    curr_d["count"] == 3 and prev_d["count"] == 3 and
                    abs(prev_d["sum"]) > 1e-9):
                    row.append((curr_d["sum"] / prev_d["sum"]) - 1.0)
                else:
                    row.append(None)
            if any(v is not None for v in row[1:]):
                qoq_rows.append(row)

    # ── 3. Annual YoY% rows (full calendar year) ────────────────────────
    all_years = sorted(y_totals)
    yoy_rows  = []
    for i in range(1, len(all_years)):
        yr, prev_yr = all_years[i], all_years[i - 1]
        row = [f"{yr} vs {prev_yr}"]
        for col in ordered_columns:
            curr_d = y_totals[yr].get(col)
            prev_d = y_totals[prev_yr].get(col)
            # Only compute if BOTH years are complete (12 months)
            if (curr_d and prev_d and 
                curr_d["count"] == 12 and prev_d["count"] == 12 and
                abs(prev_d["sum"]) > 1e-9):
                row.append((curr_d["sum"] / prev_d["sum"]) - 1.0)
            else:
                row.append(None)
        if any(v is not None for v in row[1:]):
            yoy_rows.append(row)

    if not qoq_rows and not yoy_rows:
        return

    # ── 4. Formats ───────────────────────────────────────────────────────
    n_cols      = len(ordered_columns) + 1   # label col + data cols
    hdr_fmt     = workbook.add_format({
        "bold": True, "bg_color": "#D9D9D9", "border": 1, "align": "center"
    })
    section_fmt = workbook.add_format({
        "bold": True, "bg_color": "#4472C4", "font_color": "white", "border": 1
    })
    label_fmt   = workbook.add_format({"bold": True, "border": 1})
    empty_fmt   = workbook.add_format({"border": 1})
    pct_pos_fmt = workbook.add_format({"num_format": "0.0%", "bg_color": "#E2EFDA", "border": 1})
    pct_neg_fmt = workbook.add_format({"num_format": "0.0%", "bg_color": "#FCE4D6", "border": 1})

    # ── 5. Write worksheet ───────────────────────────────────────────────
    ws = workbook.add_worksheet(sheet_name)
    ws.write(0, 0, "Period", hdr_fmt)
    for ci, col in enumerate(ordered_columns):
        ws.write(0, ci + 1, col, hdr_fmt)

    cur_row = [1]   # mutable so nested fn can update it

    def _write_section(title, rows):
        if n_cols > 1:
            ws.merge_range(cur_row[0], 0, cur_row[0], n_cols - 1, title, section_fmt)
        else:
            ws.write(cur_row[0], 0, title, section_fmt)
        cur_row[0] += 1
        for row in rows:
            ws.write(cur_row[0], 0, row[0], label_fmt)
            for ci, val in enumerate(row[1:]):
                if val is None:
                    ws.write(cur_row[0], ci + 1, None, empty_fmt)
                else:
                    fmt = pct_pos_fmt if val >= 0 else pct_neg_fmt
                    ws.write(cur_row[0], ci + 1, val, fmt)
            cur_row[0] += 1
        cur_row[0] += 1   # blank separator row

    if qoq_rows:
        _write_section("Quarterly YoY%  (same quarter, year-over-year)", qoq_rows)
    if yoy_rows:
        _write_section("Annual YoY%  (year-over-year)", yoy_rows)

    ws.set_column(0, 0, 25)
    ws.set_column(1, max(n_cols - 1, 1), 18)


def export_forecast_report(
    clean_series_df,
    column,
    forecast_table,
    backtest_table=None,
    forecast_horizon=None,
    include_plot=False,
    include_ci=True,
    output_directory="./outputs",
    plot_directory="./plots",
    best_model_name=None,
    original_filename=None,
    forecast_mode="single",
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

    base_name = f"{clean_column}"
    if original_filename:
        # Extract name without ext
        orig_clean = os.path.splitext(os.path.basename(original_filename))[0]
        base_name = f"{orig_clean}_{clean_column}"

    filename = (
        f"{base_name}_{forecast_horizon}_{forecast_mode.capitalize()}_{last_forecast_date}.xlsx"
        if forecast_horizon
        else f"{base_name}_{forecast_mode.capitalize()}_{last_forecast_date}.xlsx"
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

        # ── Sheet 0: Metadata ─────────────────────────────────────
        meta_ws = workbook.add_worksheet("Summary Metadata")
        _h = workbook.add_format({"bold": True, "bg_color": "#D9D9D9", "border": 1})
        _n = workbook.add_format({"border": 1})
        meta_ws.write(0, 0, "Field", _h)
        meta_ws.write(0, 1, "Value", _h)
        meta_ws.write(1, 0, "Original Source", _n)
        meta_ws.write(1, 1, original_filename or "Interactive Session", _n)
        meta_ws.write(2, 0, "Forecast Mode", _n)
        meta_ws.write(2, 1, forecast_mode.capitalize(), _n)
        meta_ws.write(3, 0, "Target Column", _n)
        meta_ws.write(3, 1, column, _n)
        meta_ws.write(4, 0, "Best Model Chosen", _n)
        meta_ws.write(4, 1, best_model_name or "N/A", _n)
        meta_ws.set_column(0, 1, 35)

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

        # Sheet 4: Growth Rates (quarterly YoY% + annual YoY%)
        _gr_col_data = {column: {}}
        for _, _row in clean_series_df.dropna(subset=[column]).iterrows():
            try:
                _p = pd.to_datetime(_row["Period"])
                _gr_col_data[column][_p] = {"value": float(_row[column])}
            except Exception:
                pass
        for _, _row in forecast_df.iterrows():
            try:
                _p = pd.to_datetime(_row["Period"])
                _gr_col_data[column][_p] = {"value": float(_row["Forecast"])}
            except Exception:
                pass
        _gr_hist_count = len(clean_series_df.dropna(subset=[column]))
        _gr_periods = sorted(_gr_col_data[column].keys())
        # In single-col export: Period=col A (idx 0), values=col B (idx 1)
        _make_growth_rates_sheet(
            workbook, _gr_col_data, [column], _gr_periods,
            data_sheet_name=forecast_sheet,
            hist_row_count=_gr_hist_count,
            col_offset=1,
        )

        # Sheet 5: Model info
        _info_ws = workbook.add_worksheet("Model Info")
        _info_ws.write(0, 0, "Column",      _hfmt)
        _info_ws.write(0, 1, "Best Model",  _hfmt)
        _info_ws.write(1, 0, column,         _nfmt)
        _info_ws.write(1, 1, best_model_name or "N/A", _nfmt)
        _info_ws.set_column(0, 1, 30)

        # Sheet 6: Plot image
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
    dataset_last_date=None,
    best_model_map: dict = None,
    original_filename: str = None,
    forecast_mode: str = "all",
    include_plots: bool = True,
    plot_directory: str = "./plots",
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

        # ── Sheet 0: Metadata ─────────────────────────────────────
        meta_ws = workbook.add_worksheet("Summary Metadata")
        _mh = workbook.add_format({"bold": True, "bg_color": "#D9D9D9", "border": 1})
        _mn = workbook.add_format({"border": 1})
        meta_ws.write(0, 0, "Field", _mh)
        meta_ws.write(0, 1, "Value", _mh)
        meta_ws.write(1, 0, "Original Source", _mn)
        meta_ws.write(1, 1, original_filename or "Interactive Session", _mn)
        meta_ws.write(2, 0, "Forecast Mode", _mn)
        meta_ws.write(2, 1, forecast_mode.capitalize(), _mn)
        meta_ws.write(3, 0, "Metrics Forecasted", _mn)
        meta_ws.write(3, 1, f"{len(ordered_columns)} columns", _mn)
        meta_ws.set_column(0, 1, 35)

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

        # Sheet 4: Model Info — one row per column
        _mi_ws = workbook.add_worksheet("Model Info")
        _mi_ws.write(0, 0, "Column",     _hfmt)
        _mi_ws.write(0, 1, "Best Model", _hfmt)
        _bm_map = best_model_map or {}
        for _ri, _col in enumerate(ordered_columns):
            _mi_ws.write(_ri + 1, 0, _col,                    _nfmt)
            _mi_ws.write(_ri + 1, 1, _bm_map.get(_col, "N/A"), _nfmt)
        _mi_ws.set_column(0, 1, 35)

        # Sheet 5: Growth Rates (quarterly YoY% + annual YoY%)
        # In multi-col export: Period=col A (idx 0), Col1=col B (idx 1) if no CI,
        # or col B (idx 1) even with CI (CI cols come after, but first data col is still B).
        # col_offset=1 correctly references the first value column (B) for Period Used notes.
        _hist_row_count = len(hist_rows_wide)
        _make_growth_rates_sheet(
            workbook, col_data, ordered_columns, sorted_periods,
            data_sheet_name="Forecast Data",
            hist_row_count=_hist_row_count,
            col_offset=1,
        )

        # Sheet 6: Plots (Side by Side)
        if include_plots:
            import re as _re
            ws_plot = workbook.add_worksheet("Forecast Plots")
            cur_r = 1
            for res in results:
                col = res["column"]
                plots = res.get("plot_paths", {})
                # Use future forecast plot primarily
                p_path = plots.get("forecast")
                if not p_path:
                    # fallback to generating a quick one if missing
                    # but if system_controller passed include_plots=True, they should exist
                    continue
                
                ws_plot.write(cur_r, 1, f"Forecast: {col}", _mh)
                ws_plot.insert_image(cur_r + 1, 1, p_path, {'x_scale': 0.7, 'y_scale': 0.7})
                cur_r += 25  # spacing between plots
            ws_plot.set_column(0, 10, 20)

    return output_path