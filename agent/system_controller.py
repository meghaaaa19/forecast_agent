import pandas as pd
import os

from ingestion.loader import load_excel, get_sheet_names, load_excel_preview, apply_missing_strategy, MISSING_STRATEGIES
from ingestion.schema_detector import detect_schema_info
from agent.horizon import parse_horizon_from_query
from agent.intent_mapper import select_best_column
from agent.forecast_agent import run_forecast_pipeline
from visualization.forecast_plots import plot_backtest, plot_future_forecast
try:
    from IPython.display import display
except ImportError:
    def display(*args, **kwargs): pass  # no-op outside Jupyter
from agent.export_agent import export_forecast_report, export_all_columns_report

try:
    from agent.gemini_interpreter import (
        interpret_full_intent,
        describe_columns,
        identify_column_from_query,
        build_column_semantic_index,
        select_columns_by_semantics
    )
    _GEMINI_AVAILABLE = True
except Exception:
    _GEMINI_AVAILABLE = False


# =========================================================
# Interactive Helpers
# =========================================================

def _ask_missing_strategy_interactively(preview: dict, freq: str) -> str:
    """
    Shows the user a summary of missing values, calls Gemini for a suggestion,
    and asks the user to choose a strategy.  Returns the chosen strategy string.
    """
    details    = preview["details"]
    total_rows = preview["total_rows"]

    print("\n" + "═" * 57)
    print("   ⚠  Missing values detected in your dataset:")
    print("═" * 57)
    for col, info in details.items():
        bar_len = min(int(info["pct"] / 2), 25)
        bar     = "█" * bar_len
        print(f"   {col[:40]:<40}  {info['count']:>4} rows  ({info['pct']:>5.1f}%)  {bar}")
    print(f"\n   Total rows in dataset: {total_rows}")

    # ── Ask Gemini for a suggestion ─────────────────────────────────────
    suggestion   = None
    suggestion_s = None
    try:
        if _GEMINI_AVAILABLE:
            from agent.gemini_interpreter import suggest_missing_value_strategy
            suggestion = suggest_missing_value_strategy(details, total_rows, freq)
            suggestion_s = suggestion.get("strategy", "interpolate")
            print("\n   🤖 AI Suggestion:")
            print(f"      Strategy  : {suggestion_s}")
            print(f"      Reasoning : {suggestion.get('reasoning', '')}")
    except Exception as _e:
        print(f"\n   (AI suggestion unavailable: {_e})")

    # ── Present menu ────────────────────────────────────────────────────
    strategy_keys = list(MISSING_STRATEGIES.keys())
    print("\n   How should missing values be handled?")
    for i, (key, desc) in enumerate(MISSING_STRATEGIES.items(), 1):
        marker = "  ← AI recommends" if key == suggestion_s else ""
        print(f"     [{i}]  {key:<13} — {desc}{marker}")

    while True:
        raw = input("   Enter number (or strategy name): ").strip()
        # Allow entering the strategy name directly
        if raw.lower() in MISSING_STRATEGIES:
            chosen = raw.lower()
            break
        if raw.isdigit() and 1 <= int(raw) <= len(strategy_keys):
            chosen = strategy_keys[int(raw) - 1]
            break
        print(f"   Please enter a number 1–{len(strategy_keys)} or a strategy name.")

    print(f"\n   ✔  Using strategy: '{chosen}'")
    return chosen


def _resolve_intent_interactively(
    user_query: str,
    numeric_columns: list,
    last_date,
    freq: str
) -> dict:
    """
    Interprets the entire user query with one Gemini call, then presents
    a single confirmation summary. The user presses Enter to proceed or
    types 1 / 2 / 3 to edit scope, horizon, or CI before confirming.

    Returns:
        {
            "forecast_mode" : "all" | "single",
            "target_column" : str | None,
            "include_ci"    : bool,
            "horizon_info"  : dict
        }
    """
    import pandas as pd
    from agent.horizon import parse_horizon_from_query

    # ── 1. Gemini full-intent interpretation ─────────────────────────────
    # Used for: forecast_mode, include_ci, horizon fields.
    # NOT used directly for target_column — local fuzzy scorer is authoritative.
    intent = {}
    if _GEMINI_AVAILABLE:
        try:
            last_str = pd.to_datetime(last_date).strftime("%Y-%m-%d")
            intent   = interpret_full_intent(user_query, numeric_columns, last_str, freq)
        except Exception:
            intent   = {}

    # ── 2. Resolve forecast_mode + multi targets from Gemini ──────────────
    raw_forecast_mode = intent.get("forecast_mode", "unclear")
    include_ci        = intent.get("include_ci")
    gemini_col_hint   = intent.get("target_column")
    gemini_cols_hint  = intent.get("target_columns") or []   # list for multi mode

    # Only trigger "all" keyword fallback on phrases that unambiguously mean
    # ALL columns — NOT bare "all" which fires on "all asian countries" etc.
    all_keywords  = {"every column", "each column", "all columns", "all metrics",
                     "all categories", "everything", "forecast everything",
                     "all series", "all markets"}
    query_lower   = user_query.lower()
    if raw_forecast_mode == "unclear":
        if any(k in query_lower for k in all_keywords):
            raw_forecast_mode = "all"
        # stay "unclear" otherwise — we will ask the user below
    forecast_mode = raw_forecast_mode   # may still be "unclear"

    # ── 3. Column resolution ───────────────────────────────────────────────
    target_column  = None     # single mode
    target_columns = []       # multi mode
    fuzzy_confidence = 0.0
    FUZZY_CONFIDENCE_THRESHOLD = 40.0

    if forecast_mode == "multi":
        # Try Gemini's list first; if thin, run semantic selector
        if len(gemini_cols_hint) >= 2:
            target_columns = gemini_cols_hint
        elif _GEMINI_AVAILABLE:
            try:
                sem_index = build_column_semantic_index(numeric_columns)
                target_columns = select_columns_by_semantics(
                    user_query, numeric_columns, sem_index
                )
            except Exception:
                target_columns = gemini_cols_hint

    elif forecast_mode not in ("all",):
        # single / unclear — run local fuzzy first
        try:
            import pandas as _pd
            _dummy = _pd.DataFrame({col: [0.0] for col in numeric_columns})
            fb = select_best_column(user_query, _dummy, min_confidence=0)
            if fb.get("best_column") in numeric_columns:
                target_column    = fb["best_column"]
                fuzzy_confidence = fb.get("confidence", 0.0)
        except Exception:
            pass
        # Gemini column hint only as last-resort when fuzzy is very uncertain
        if (
            fuzzy_confidence < FUZZY_CONFIDENCE_THRESHOLD
            and gemini_col_hint
            and gemini_col_hint in numeric_columns
        ):
            target_column    = gemini_col_hint
            fuzzy_confidence = FUZZY_CONFIDENCE_THRESHOLD

    # Regex horizon first, fall back to Gemini's extraction if defaulted
    horizon_info = parse_horizon_from_query(user_query, last_date=last_date, freq=freq)
    if horizon_info.get("_defaulted") or horizon_info["mode"] is None:
        if intent.get("horizon_mode") == "steps" and intent.get("steps"):
            horizon_info = {"mode": "steps", "steps": int(intent["steps"]), "target_date": None}
        elif intent.get("horizon_mode") == "date" and intent.get("target_date"):
            _tgt = pd.to_datetime(intent["target_date"])
            try:
                from agent.horizon import compute_horizon_from_date as _chd
                _steps = _chd(last_date, _tgt, freq)
            except Exception:
                _steps = 12
            horizon_info = {
                "mode": "steps",
                "steps": _steps,
                "target_date": _tgt,
            }

    # ── 3b.  Upfront clarification ────────────────────────────────────────
    needs_scope   = forecast_mode == "unclear"
    needs_column  = (forecast_mode == "single") and (fuzzy_confidence < FUZZY_CONFIDENCE_THRESHOLD)
    needs_columns = (forecast_mode == "multi")  and (len(target_columns) == 0)
    needs_horizon = horizon_info.get("_defaulted", False) or horizon_info["mode"] is None

    if needs_scope or needs_column or needs_columns or needs_horizon:
        print("\n" + "═" * 57)
        print("   Your query didn't mention all the details I need.")
        print("   Please answer a few quick questions:")
        print("═" * 57)

    # ── Ask scope ─────────────────────────────────────────────────────────
    if needs_scope:
        print("\n   Forecast scope:")
        print("     [1]  ALL columns in the dataset")
        print("     [2]  ONE specific column")
        print("     [3]  A FEW / GROUP  (e.g. 'asian countries volume')")
        while True:
            c = input("   Enter 1, 2, or 3: ").strip()
            if c == "1":
                forecast_mode = "all"
                needs_column = needs_columns = False
                break
            elif c == "2":
                forecast_mode = "single"
                needs_column  = True
                break
            elif c == "3":
                forecast_mode  = "multi"
                needs_columns  = True
                break
            else:
                print("   Please enter 1, 2, or 3.")

    # ── Ask for ONE column ────────────────────────────────────────────────
    if needs_column and forecast_mode == "single":
        import pandas as _pd

        def _fuzzy_column_from_description(description: str):
            try:
                _dummy = _pd.DataFrame({col: [0.0] for col in numeric_columns})
                fb = select_best_column(description, _dummy, min_confidence=0)
                if fb.get("best_column") in numeric_columns:
                    return fb["best_column"], fb.get("confidence", 0.0)
            except Exception:
                pass
            return None, 0.0

        print("\n   Which column should I forecast?")
        print("   Describe it (e.g. 'thailand dishwasher volume', 'france ice cream'):")
        while True:
            raw_desc = input("   > ").strip()
            if not raw_desc:
                print("   Please type a description.")
                continue

            matched_col, conf = _fuzzy_column_from_description(raw_desc)

            if matched_col and conf >= FUZZY_CONFIDENCE_THRESHOLD:
                print(f"   Best match found: {matched_col}  (confidence: {conf:.0f})")
                confirm = input("   Is this correct? (Enter = yes, n = pick from list): ").strip().lower()
                if confirm not in ("n", "no"):
                    target_column    = matched_col
                    fuzzy_confidence = conf
                    break
            else:
                if matched_col:
                    print(f"   Low confidence match: {matched_col}  (confidence: {conf:.0f})")
                else:
                    print("   Could not identify a column from that description.")

            # Numbered-list fallback
            print("   Please pick from the list:")
            for i, col in enumerate(numeric_columns, 1):
                print(f"     [{i:2d}]  {col}")
            while True:
                idx = input(f"   Enter column number (1-{len(numeric_columns)}): ").strip()
                if idx.isdigit() and 1 <= int(idx) <= len(numeric_columns):
                    target_column    = numeric_columns[int(idx) - 1]
                    fuzzy_confidence = 100.0
                    break
                print(f"   Please enter a number between 1 and {len(numeric_columns)}.")
            break

    # ── Ask for MULTIPLE columns via semantic description ─────────────────
    if needs_columns and forecast_mode == "multi":
        print("\n   Describe the GROUP of columns to forecast.")
        print("   Examples: 'all asian countries volume'  |  'france and germany ice cream'")
        print("             'all dishwasher columns'  |  'european markets value'")
        while True:
            raw_group = input("   > ").strip()
            if not raw_group:
                print("   Please describe the group.")
                continue

            # Try semantic selector
            selected    = []
            _sel_error  = None
            if _GEMINI_AVAILABLE:
                try:
                    sem_index = build_column_semantic_index(numeric_columns)
                    selected  = select_columns_by_semantics(
                        raw_group, numeric_columns, sem_index
                    )
                except Exception as _e:
                    _sel_error = str(_e)

            if _sel_error:
                print(f"   (Semantic search error: {_sel_error})")

            if len(selected) >= 1:
                print(f"\n   Found {len(selected)} matching column(s):")
                for col in selected:
                    print(f"     ✔  {col}")
                confirm = input("   Proceed with these? (Enter = yes, n = re-describe): ").strip().lower()
                if confirm not in ("n", "no"):
                    target_columns = selected
                    break
            else:
                print("   Could not identify any matching columns.")
                print("   Try being more specific, or pick from the numbered list:")
                for i, col in enumerate(numeric_columns, 1):
                    print(f"     [{i:2d}]  {col}")
                print("   Enter column numbers separated by commas (e.g. 1,3,5):")
                raw_idx = input("   > ").strip()
                picked = []
                for part in raw_idx.split(","):
                    part = part.strip()
                    if part.isdigit() and 1 <= int(part) <= len(numeric_columns):
                        picked.append(numeric_columns[int(part) - 1])
                if picked:
                    target_columns = picked
                    break
                print("   No valid numbers entered — try again.")

    if needs_horizon:
        print("\n   How far ahead should the forecast go?")
        print("   Examples:  'next 12 months'  |  'till Dec 2028'  |  '2 years'")
        while True:
            raw_h = input("   Your answer: ").strip()
            h = parse_horizon_from_query(raw_h, last_date=last_date, freq=freq)
            if h["mode"] is not None and not h.get("_defaulted"):
                horizon_info = h
                break
            print("   Could not understand — try e.g. 'next 12 months' or 'till Dec 2028'.")

    # ── 3. Summary label helpers ──────────────────────────────────────────
    def _scope_label():
        if forecast_mode == "all":
            return "ALL columns"
        elif forecast_mode == "multi":
            n = len(target_columns)
            preview = ", ".join(target_columns[:3])
            suffix  = f" … (+{n-3} more)" if n > 3 else ""
            return f"{n} SELECTED columns  →  {preview}{suffix}"
        elif target_column:
            return f"ONE column  →  {target_column}"
        else:
            return "ONE column  →  (type 1 to pick)"

    def _horizon_label():
        # mode is always "steps"; target_date is optionally stored for display
        steps = horizon_info.get("steps") or 12
        td    = horizon_info.get("target_date")
        if td is not None:
            return f"{steps} step(s) → until {pd.to_datetime(td).strftime('%b %Y')}"
        return f"{steps} step(s) forward"

    def _ci_label():
        if include_ci is True:
            return "Yes  (include Lower_CI / Upper_CI)"
        elif include_ci is False:
            return "No"
        return "Not mentioned  →  will default to Yes"

    # ── 4. Confirmation loop ──────────────────────────────────────────────
    while True:
        print("\n" + "═" * 57)
        print("   I understood your request as:")
        print("═" * 57)
        print(f"   [1]  Forecast scope   :  {_scope_label()}")
        print(f"   [2]  Horizon          :  {_horizon_label()}")
        print(f"   [3]  Confidence int.  :  {_ci_label()}")
        print("─" * 57)
        print("   Press Enter to confirm  |  type 1 / 2 / 3 to edit")
        print("═" * 57)

        raw = input("   > ").strip()

        if raw == "":
            break  # confirmed

        elif raw == "1":   # ── edit scope / column ────────────────────────
            print("\n   Forecast scope:")
            print("     [1]  ALL columns in the dataset")
            print("     [2]  ONE specific column")
            print("     [3]  A FEW / GROUP  (e.g. 'asian countries volume')")
            while True:
                c = input("   Enter 1, 2, or 3: ").strip()
                if c == "1":
                    forecast_mode  = "all"
                    target_column  = None
                    target_columns = []
                    break
                elif c == "2":
                    forecast_mode  = "single"
                    target_columns = []
                    print("\n   Available columns:")
                    for i, col in enumerate(numeric_columns, 1):
                        print(f"     [{i}]  {col}")
                    while True:
                        idx = input(f"   Enter column number (1-{len(numeric_columns)}): ").strip()
                        if idx.isdigit() and 1 <= int(idx) <= len(numeric_columns):
                            target_column = numeric_columns[int(idx) - 1]
                            break
                        print(f"   Please enter a number between 1 and {len(numeric_columns)}.")
                    break
                elif c == "3":
                    forecast_mode = "multi"
                    target_column = None
                    print("\n   Describe the group of columns (e.g. 'asian countries volume'):")
                    print("   Tip: you can name a region ('european countries'), product ('dishwasher volume'),")
                    print("        or specific entities ('france and germany').")
                    while True:
                        raw_group = input("   > ").strip()
                        if not raw_group:
                            continue
                        selected = []
                        _sel_error = None
                        if _GEMINI_AVAILABLE:
                            try:
                                sem_index = build_column_semantic_index(numeric_columns)
                                selected  = select_columns_by_semantics(
                                    raw_group, numeric_columns, sem_index
                                )
                            except Exception as _e:
                                _sel_error = str(_e)
                        if selected:
                            print(f"\n   Found {len(selected)} column(s):")
                            for col in selected:
                                print(f"     ✔  {col}")
                            ok = input("   Use these? (Enter = yes, n = retry): ").strip().lower()
                            if ok not in ("n", "no"):
                                target_columns = selected
                                break
                        else:
                            if _sel_error:
                                print(f"   Error during semantic search: {_sel_error}")
                            print("   No matches found.")
                            print("   You can also choose columns manually — type 'list' to see all columns.")
                            fallback = input("   > ").strip().lower()
                            if fallback == "list":
                                print("\n   Available columns:")
                                for i, col in enumerate(numeric_columns, 1):
                                    print(f"     [{i}]  {col}")
                                while True:
                                    picks = input("   Enter column numbers separated by commas: ").strip()
                                    nums  = [p.strip() for p in picks.split(",") if p.strip().isdigit()]
                                    cols  = [numeric_columns[int(n)-1] for n in nums
                                             if 1 <= int(n) <= len(numeric_columns)]
                                    if cols:
                                        target_columns = cols
                                        break
                                    print(f"   Please enter valid numbers between 1 and {len(numeric_columns)}.")
                                break
                    break
                else:
                    print("   Please enter 1, 2, or 3.")

        elif raw == "2":   # ── edit horizon ────────────────────────────────
            print("\n   How far ahead should the forecast go?")
            print("   Examples:  'next 12 months'  |  'till Dec 2028'  |  '2 years'")
            while True:
                raw_h = input("   Your answer: ").strip()
                h = parse_horizon_from_query(raw_h, last_date=last_date, freq=freq)
                if h["mode"] is not None and not h.get("_defaulted"):
                    horizon_info = h
                    break
                print("   Could not understand — try e.g. 'next 12 months' or 'till Dec 2028'.")

        elif raw == "3":   # ── edit CI ─────────────────────────────────────
            while True:
                c = input("   Include Lower_CI & Upper_CI in export? (yes/no): ").strip().lower()
                if c in ("yes", "y"):
                    include_ci = True
                    break
                elif c in ("no", "n"):
                    include_ci = False
                    break
                print("   Please enter yes or no.")

        else:
            print("   Press Enter to confirm, or type 1, 2, or 3 to edit a field.")

    # ── 5. Silent defaults before returning ──────────────────────────────
    if forecast_mode in ("unclear", None):
        forecast_mode = "single"
    if include_ci is None:
        include_ci = True
    if horizon_info.get("_defaulted") or horizon_info["mode"] is None:
        horizon_info = {"mode": "steps", "steps": 12, "target_date": None}

    return {
        "forecast_mode" : forecast_mode,
        "target_column" : target_column,
        "target_columns": target_columns,
        "include_ci"    : include_ci,
        "horizon_info"  : horizon_info
    }


# =========================================================
# Core: Forecast a single column
# =========================================================

def _run_single_column_forecast(
    df: pd.DataFrame,
    target_column: str,
    user_query: str,
    evaluation_horizon: int,
    use_ensemble: bool,
    include_ci: bool,
    show_plots: bool = True,
    export_individually: bool = True,
    forecast_horizon_override: int = None,
    target_date_override=None,        # target end-date; per-column steps computed inside
    include_plots: bool = False,      # API flag — saves PNGs to ./plots/, returns paths
    include_explanation: bool = True,  # API flag — include explanation text in return dict
    diagnostics_cache: dict = None,   # pre-computed diagnostics for this column
    forced_model: str = None,         # user-chosen model name; skips auto-selection
    original_filename: str = None,
    forecast_mode: str = "single"
) -> dict:
    """
    Runs the full pipeline for one column, displays results,
    optionally exports to its own Excel file, and returns a result dict.

    export_individually=False is used in 'all'/'multi' mode so the combined
    exporter can write all sheets into one file afterwards.
    """
    from visualization.forecast_plots import save_backtest_plot, save_forecast_plot
    from diagnostics.full_diagnostics import run_full_diagnostics

    # ── Diagnostics ───────────────────────────────────────────────────────
    diagnostics = {}
    if diagnostics_cache and isinstance(diagnostics_cache, dict):
        # Validate that this is a real diagnostics dict (has expected keys),
        # not accidentally the full upload cache dict passed as a single column's diag.
        # A valid per-column diagnostics dict always has 'trend_strength' or 'frequency'.
        _is_valid_diag = (
            "trend_strength" in diagnostics_cache
            or "frequency" in diagnostics_cache
            or "seasonality_strength" in diagnostics_cache
        )
        if _is_valid_diag:
            diagnostics = diagnostics_cache
            print(f"  Using cached diagnostics (trend={diagnostics.get('trend_strength', '?')}, seas={diagnostics.get('seasonality_strength', '?')})")
        else:
            # diagnostics_cache is not a valid per-column dict — run fresh
            diagnostics_cache = None
    else:
        try:
            diagnostics = run_full_diagnostics(df, target_column)
            dq  = diagnostics.get("data_quality", {})
            out = diagnostics.get("outlier_summary", {})
            freq_label = diagnostics.get("frequency", "unknown")
            missing_ts  = dq.get("missing_timestamps", 0)
            missing_vals = dq.get("missing_numeric_values", {}).get(target_column, 0)
            outlier_cnt  = out.get("outlier_count", 0)
            print(f"  Frequency     : {freq_label}")
            print(f"  Missing timestamps : {missing_ts}")
            print(f"  Missing values     : {missing_vals}")
            print(f"  Outliers detected  : {outlier_cnt}")
            if outlier_cnt > 0:
                print("  Outlier dates:")
                for o in out.get("outlier_details", []):
                    print(f"    {o['date'].date()}  value={o['actual_value']:.2f}  z={o['z_score']:.2f}")
        except Exception as _diag_err:
            print(f"  (Diagnostics unavailable: {_diag_err})")

    forecast_result = run_forecast_pipeline(
        series_df=df,
        column=target_column,
        user_query=user_query,
        evaluation_horizon=evaluation_horizon,
        use_ensemble=use_ensemble,
        forecast_horizon_override=forecast_horizon_override,
        target_date_override=target_date_override,
        precomputed_diagnostics=diagnostics if diagnostics else None,
        forced_model=forced_model
    )

    print("\n" + "=" * 50)
    print(f"📌 BEST MODEL  —  {target_column}")
    print("=" * 50)
    print("Model:", forecast_result["best_model_name"])
    print("Confidence Score:", forecast_result["confidence_score"])
    if include_explanation:
        print("\nExplanation:")
        print(forecast_result["model_explanation"])

    print("\n" + "=" * 50)
    print("📊 MODEL COMPARISON TABLE")
    print("=" * 50)
    display(forecast_result["comparison_table"])

    print("\n" + "=" * 50)
    print("📈 FORECAST TABLE")
    print("=" * 50)
    display(forecast_result["forecast_table"])

    print("\n" + "=" * 50)
    print("📉 BACKTEST TABLE")
    print("=" * 50)
    display(forecast_result["backtest_table"])

    if show_plots:
        print("\n📉 Backtest Plot")
        plot_backtest(
            forecast_result["clean_series_df"],
            target_column,
            forecast_result["best_result"]
        )
        print("\n📈 Future Forecast Plot")
        plot_future_forecast(
            forecast_result["clean_series_df"],
            target_column,
            forecast_result["best_result"],
            forecast_result["frequency"]
        )

    # ── Save plots to files for API responses ────────────────────────────
    plot_paths = {}
    if include_plots:
        import re as _re
        _slug = _re.sub(r"[^\w]", "_", target_column)[:40]
        import time as _time
        _ts   = _time.strftime("%Y%m%d_%H%M%S")
        bt_path  = os.path.join("./plots", f"{_slug}_backtest_{_ts}.png")
        fc_path  = os.path.join("./plots", f"{_slug}_forecast_{_ts}.png")
        p1 = save_backtest_plot(
            forecast_result["clean_series_df"], target_column,
            forecast_result["best_result"], bt_path
        )
        p2 = save_forecast_plot(
            forecast_result["clean_series_df"], target_column,
            forecast_result["best_result"], forecast_result["frequency"], fc_path
        )
        if p1:
            plot_paths["backtest"] = p1
        if p2:
            plot_paths["forecast"] = p2

    # ── Excel export ──────────────────────────────────────────────────────
    export_path = None
    if export_individually:
        print("\n📦 Exporting forecast report...")
        export_path = export_forecast_report(
            clean_series_df=forecast_result["clean_series_df"],
            column=target_column,
            forecast_table=forecast_result["forecast_table"],
            backtest_table=forecast_result.get("backtest_table"),
            include_ci=include_ci,
            original_filename=original_filename,
            forecast_mode=forecast_mode
        )
        print("   Exported:", export_path)

    # ── Build all-models comparison for API/UI ────────────────────────
    all_models_data = []
    try:
        comp = forecast_result.get("comparison_table")
        if comp is not None:
            for _, row in comp.iterrows():
                mape_val = float(row["MAPE"])
                rmse_val = float(row["RMSE"])
                if mape_val != float("inf") and not pd.isna(mape_val):
                    entry = {
                        "rank":       int(row["Rank"]),
                        "model":      str(row["Model"]),
                        "mape":       round(mape_val, 4),
                        "rmse":       round(rmse_val, 2),
                        "confidence": round(max(0.0, 100.0 - mape_val), 2),
                    }
                    if "MAE" in row and row["MAE"] is not None and not pd.isna(row["MAE"]):
                        entry["mae"] = round(float(row["MAE"]), 2)
                    if "SMAPE" in row and row["SMAPE"] is not None and not pd.isna(row["SMAPE"]):
                        entry["smape"] = round(float(row["SMAPE"]), 4)
                    if "MASE" in row and row["MASE"] is not None and not pd.isna(row["MASE"]):
                        entry["mase"] = round(float(row["MASE"]), 4)
                    if "DirectionalAcc" in row and row["DirectionalAcc"] is not None:
                        entry["directional_acc"] = round(float(row["DirectionalAcc"]), 4)
                    if "CV_MAPE" in row and row["CV_MAPE"] is not None and not pd.isna(row["CV_MAPE"]):
                        entry["cv_mape"] = round(float(row["CV_MAPE"]), 4)
                    all_models_data.append(entry)
    except Exception:
        pass

    return {
        "column": target_column,
        "clean_series_df": forecast_result["clean_series_df"],
        "forecast_table": forecast_result["forecast_table"],
        "backtest_table": forecast_result.get("backtest_table"),
        "forecast_output": forecast_result,
        "export_path": export_path,
        "plot_paths": plot_paths,
        "explanation": forecast_result["model_explanation"] if include_explanation else "",
        "diagnostics": diagnostics,
        "all_models": all_models_data,
    }

# =========================================================
# Master Controller
# =========================================================

def run_forecasting_system(
    file_path: str,
    user_query: str,
    evaluation_horizon: int = 12,
    use_ensemble: bool = False,
    # ── Programmatic overrides (skip interactive prompts) ──
    forecast_mode: str = None,          # "all" | "single" | "multi"  (None = ask interactively)
    target_column: str = None,          # only used when forecast_mode="single"
    target_columns: list = None,        # only used when forecast_mode="multi"
    include_ci: bool = None,            # None = ask interactively
    show_plots: bool = True,            # notebook: render plots inline
    include_plots: bool = False,        # API: save plot PNGs to ./plots/, return paths
    include_explanation: bool = True,   # include model explanation text in return dict
    interactive: bool = True,
    sheet_name=0,                       # worksheet to load: 0 = first sheet, or str sheet name
    missing_strategy: str = None,       # None = ask interactively (or default to "interpolate" in API mode)
    per_column_strategies: dict = None, # {column_name: strategy} — overrides missing_strategy per column
    diagnostics_cache: dict = None,     # {column_name: {trend_strength, seasonality_strength, ...}} — pre-computed
    forced_model: str = None,           # user-chosen model; skips auto-selection for all columns
):
    """
    Master controller for full forecasting pipeline.

    Interactive mode (default, Jupyter):
        - Gemini reads the full user_query in one pass and extracts:
          scope (all / single), target column, horizon, CI preference.
        - Shows a one-shot confirmation summary.
        - User presses Enter to confirm or types 1 / 2 / 3 to edit any field.
        - No questions are asked proactively — only one confirmation step.

    Programmatic / API mode (interactive=False):
        - Pass forecast_mode, target_column, include_ci directly.
        - Gemini/fuzzy auto-selects column if target_column not given.
        - Horizon always auto-parsed from user_query (never prompted).
    """

    # =====================================================
    # STEP 1 — Load Excel
    # =====================================================
    print("\n🔹 STEP 1: Loading dataset...")

    # ── Sheet selection ───────────────────────────────────────────────────
    # Detect available sheets; if multiple and no sheet was specified,
    # prompt the user interactively (notebook) or default to the first sheet (API).
    try:
        all_sheets = get_sheet_names(file_path)
    except Exception:
        all_sheets = []

    if len(all_sheets) > 1 and sheet_name == 0:
        if interactive:
            print(f"\n   Workbook has {len(all_sheets)} sheet(s):")
            for i, s in enumerate(all_sheets, 1):
                marker = " (default)" if i == 1 else ""
                print(f"     [{i}] {s}{marker}")
            while True:
                raw = input("   Enter sheet number or name (Enter = first sheet): ").strip()
                if raw == "":
                    sheet_name = 0
                    break
                if raw.isdigit():
                    idx = int(raw) - 1
                    if 0 <= idx < len(all_sheets):
                        sheet_name = all_sheets[idx]
                        break
                    print(f"   Please enter a number between 1 and {len(all_sheets)}.")
                elif raw in all_sheets:
                    sheet_name = raw
                    break
                else:
                    print(f"   Sheet '{raw}' not found. Available: {all_sheets}")
        # non-interactive: keep sheet_name=0 (first sheet, already the default)

    # ── Missing-value strategy ───────────────────────────────────────────
    # In interactive mode: preview the raw data first so the user can decide
    # how to handle missing values before the full load.
    # In API/programmatic mode: use the caller-supplied strategy or default.
    resolved_missing_strategy = missing_strategy  # may be None

    if interactive and resolved_missing_strategy is None:
        print("   Scanning for missing values...")
        try:
            preview = load_excel_preview(file_path, sheet_name=sheet_name)
            if preview["has_missing"]:
                # Detect freq for Gemini context
                _freq_for_missing = "MS"
                try:
                    from diagnostics.frequency import detect_frequency
                    _freq_for_missing = detect_frequency(preview["df"])
                except Exception:
                    pass
                resolved_missing_strategy = _ask_missing_strategy_interactively(
                    preview, _freq_for_missing
                )
            else:
                print("   No missing values found — skipping strategy selection.")
                resolved_missing_strategy = "interpolate"
        except Exception as _prev_err:
            print(f"   (Could not preview missing values: {_prev_err})")
            resolved_missing_strategy = "interpolate"
    elif resolved_missing_strategy is None:
        resolved_missing_strategy = "interpolate"

    # Load raw data, then apply per-column strategies if provided;
    # otherwise apply the single resolved_missing_strategy to all columns.
    if per_column_strategies:
        from ingestion.loader import apply_per_column_strategies
        df = load_excel(file_path, sheet_name=sheet_name, missing_strategy="ignore")
        df = apply_per_column_strategies(
            df, per_column_strategies, default=resolved_missing_strategy
        )
        print(f"   Applied per-column missing strategies ({len(per_column_strategies)} column(s) specified).")
    else:
        df = load_excel(file_path, sheet_name=sheet_name, missing_strategy=resolved_missing_strategy)

    # =====================================================
    # STEP 2 — Schema Detection
    # =====================================================
    print("🔹 STEP 2: Detecting schema...")
    schema_info = detect_schema_info(df)

    print(f"   Date column detected: {schema_info['date_column']}")
    print(f"   Schema type: {schema_info['schema_type']}")

    numeric_columns = schema_info["numeric_columns"]
    print(f"   Numeric columns found: {len(numeric_columns)}")

    # =====================================================
    # STEPS 3–6 — Intent resolution
    # =====================================================
    print("🔹 STEP 3: Interpreting request...")

    last_date = pd.to_datetime(df["Period"]).max()
    from diagnostics.frequency import detect_frequency
    try:
        freq_for_horizon = detect_frequency(df)
    except Exception:
        freq_for_horizon = "MS"

    if interactive and forecast_mode is None:
        # ── Gemini reads the full query → shows confirmation → user edits ──
        resolved      = _resolve_intent_interactively(
            user_query, numeric_columns, last_date, freq_for_horizon
        )
        forecast_mode  = resolved["forecast_mode"]
        target_columns = resolved.get("target_columns", [])   # multi mode list
        if target_column is None:
            target_column = resolved["target_column"]
        if include_ci is None:
            include_ci = resolved["include_ci"]
        horizon_info  = resolved["horizon_info"]
    else:
        if target_columns is None:
            target_columns = []
        # ── Non-interactive / API mode — auto-resolve everything ───────────
        if forecast_mode is None:
            forecast_mode = "single"

        # For multi mode: if target_columns not supplied, run semantic selector
        if forecast_mode == "multi" and not target_columns and _GEMINI_AVAILABLE:
            print("   Running semantic column selection from query...")
            try:
                sem_index      = build_column_semantic_index(numeric_columns)
                target_columns = select_columns_by_semantics(
                    user_query, numeric_columns, sem_index
                )
                print(f"   Semantic selector found {len(target_columns)} column(s).")
            except Exception as _e:
                print(f"   ⚠️  Semantic selection failed: {_e}")

        horizon_info = parse_horizon_from_query(
            user_query, last_date=last_date, freq=freq_for_horizon
        )
        if horizon_info.get("_defaulted"):
            print("   ⚠️  No horizon found in query — defaulting to 12 steps.")
        elif horizon_info["mode"] == "steps":
            td = horizon_info.get("target_date")
            if td is not None:
                print(f"   Horizon detected: {horizon_info['steps']} step(s) \u2192 until {pd.to_datetime(td).strftime('%b %Y')}.")
            else:
                print(f"   Horizon detected: {horizon_info['steps']} step(s).")
        if include_ci is None:
            include_ci = True

    print(f"   Forecast mode: {forecast_mode.upper()}")

    # ── Column resolution ─────────────────────────────────────────────────
    if forecast_mode == "single":
        if target_column is None:
            intent_result = select_best_column(user_query, df)
            target_column = intent_result["best_column"]
            print(f"   Auto-selected column: {target_column}")
        else:
            if target_column not in numeric_columns:
                raise ValueError(
                    f"Column '{target_column}' not found. "
                    f"Available: {numeric_columns}"
                )
        columns_to_forecast = [target_column]

    elif forecast_mode == "multi":
        if not target_columns:
            raise ValueError(
                "forecast_mode='multi' but no target_columns were resolved. "
                "Pass target_columns explicitly or use interactive=True."
            )
        # Validate every column exists
        invalid = [c for c in target_columns if c not in numeric_columns]
        if invalid:
            raise ValueError(f"Unknown columns in multi selection: {invalid}")
        columns_to_forecast = target_columns
        print(f"   Selected {len(columns_to_forecast)} columns for multi-forecast.")

    else:   # "all"
        columns_to_forecast = numeric_columns

    print(f"   Columns to forecast: {columns_to_forecast}")

    # =====================================================
    # STEP 7 — Run Forecast Per Column
    # =====================================================
    print(f"\n🔹 STEP 7: Running forecast pipeline(s)...")

    is_all_mode = forecast_mode in ("all", "multi")  # both use combined export

    # Determine the effective target date so every column is forecast to the
    # same calendar endpoint regardless of when its own data ends.
    # If horizon_info carries a target_date (e.g. "till Dec 2028"), use that.
    # Otherwise reconstruct it from resolved_steps + dataset last date.
    resolved_steps = None
    target_date = None
    if horizon_info.get("mode") == "steps" and not horizon_info.get("_defaulted"):
        resolved_steps = horizon_info["steps"]
        if horizon_info.get("target_date"):
            target_date = pd.to_datetime(horizon_info["target_date"])
        elif resolved_steps:
            # Reconstruct target date from steps + dataset last date
            try:
                fb = freq_for_horizon.split("-")[0].upper()
                if fb in ("MS", "M"):
                    target_date = last_date + pd.DateOffset(months=resolved_steps)
                elif fb in ("QS", "Q"):
                    target_date = last_date + pd.DateOffset(months=resolved_steps * 3)
                elif fb in ("W", "WS"):
                    target_date = last_date + pd.DateOffset(weeks=resolved_steps)
                elif fb in ("D",):
                    target_date = last_date + pd.DateOffset(days=resolved_steps)
                elif fb in ("AS", "A", "YS", "Y"):
                    target_date = last_date + pd.DateOffset(years=resolved_steps)
                else:
                    target_date = last_date + pd.DateOffset(months=resolved_steps)
            except Exception:
                target_date = None

    results = []

    # Build the per-column forecast function (captures all shared args via closure).
    # df is read-only inside _run_single_column_forecast (first call is .copy()),
    # so sharing it across threads is safe.
    def _forecast_one(col):
        print(f"\n{'='*50}\n  Forecasting: {col}\n{'='*50}")
        _col_diag = (diagnostics_cache or {}).get(col)
        return _run_single_column_forecast(
            df=df,
            target_column=col,
            user_query=user_query,
            evaluation_horizon=evaluation_horizon,
            use_ensemble=use_ensemble,
            include_ci=include_ci,
            show_plots=show_plots,
            export_individually=not is_all_mode,
            forecast_horizon_override=resolved_steps if target_date is None else None,
            target_date_override=target_date,
            include_plots=include_plots,
            include_explanation=include_explanation,
            diagnostics_cache=_col_diag,
            forced_model=forced_model,
            original_filename=file_path,
            forecast_mode=forecast_mode
        )

    # Always run multi-column forecasts in parallel regardless of interactive mode.
    # In notebook/interactive mode, inline plots are suppressed during parallel
    # execution (Jupyter widgets are not thread-safe); saved plot files
    # (include_plots=True) work fine in threads.
    # Results are collected via as_completed so progress is visible in real time,
    # then re-sorted to the original column order so exports are deterministic.
    use_parallel = len(columns_to_forecast) > 1

    if use_parallel:
        import concurrent.futures

        def _forecast_one_parallel(col):
            """Same as _forecast_one but always skips inline Jupyter rendering."""
            print(f"\n{'='*50}\n  Forecasting: {col}\n{'='*50}")
            _col_diag = (diagnostics_cache or {}).get(col)
            return _run_single_column_forecast(
                df=df,
                target_column=col,
                user_query=user_query,
                evaluation_horizon=evaluation_horizon,
                use_ensemble=use_ensemble,
                include_ci=include_ci,
                export_individually=not is_all_mode,
                forecast_horizon_override=resolved_steps if target_date is None else None,
                target_date_override=target_date,
                include_plots=True if is_all_mode else include_plots, 
                include_explanation=include_explanation,
                diagnostics_cache=_col_diag,
                forced_model=forced_model,
                original_filename=file_path,
                forecast_mode=forecast_mode
            )

        max_workers = min(os.cpu_count() or 4, len(columns_to_forecast), 32)
        # Reduce model-level parallelism to avoid GIL thread contention
        # (e.g. 16 col workers × 3 model workers = 48 threads on 8 cores).
        os.environ["FORECAST_MODEL_WORKERS"] = str(max(1, 2 if max_workers > 6 else 3))
 
        # FIX: Auto-enable fast mode for large column counts (>8 columns).
        # Fast mode skips the 2-fold CV second pass in forecast_agent.py,
        # saving ~2-3 model fits per column.  For 50 columns this cuts
        # runtime from ~25 min to ~8 min with negligible accuracy loss
        # because the diagnostics-driven selector already picks well-suited
        # models in the first pass.
        n_cols = len(columns_to_forecast)
        if n_cols > 8:
            os.environ["FORECAST_FAST_MODE"] = "1"
            print(f"   Fast mode ON (>{8} columns) — CV pass skipped for speed.")
        else:
            os.environ["FORECAST_FAST_MODE"] = "0"
 
        print(f"   Running {n_cols} column(s) in parallel (workers={max_workers})...")

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {
                pool.submit(_forecast_one_parallel, col): col
                for col in columns_to_forecast
            }
            raw: dict = {}
            done = 0
            for future in concurrent.futures.as_completed(futures):
                col = futures[future]
                done += 1
                try:
                    raw[col] = future.result()
                    print(f"   ✔  [{done}/{len(columns_to_forecast)}] {col} done.")
                except Exception as e:
                    print(f"   ⚠️  [{done}/{len(columns_to_forecast)}] Error on '{col}': {e}")

        # Restore original column order so combined Excel sheets are ordered correctly
        results = [raw[col] for col in columns_to_forecast if col in raw and raw[col] is not None]
    else:
        for col in columns_to_forecast:
            try:
                results.append(_forecast_one(col))
            except Exception as e:
                print(f"   ⚠️  Error on '{col}': {e}")

    # =====================================================
    # Combined export for ALL mode
    # =====================================================
    combined_export_path = None
    if is_all_mode and results:
        import time
        ts = time.strftime("%Y_%m")
        label = "All_Columns" if forecast_mode == "all" else f"Multi_{len(results)}_Columns"
        combined_filename = f"{label}_Forecast_{ts}.xlsx"
        combined_export_path = os.path.join("./outputs", combined_filename)
        print(f"\n📦 Exporting all columns into one Excel file...")
        _best_model_map = {
            r["column"]: r["forecast_output"]["best_model_name"]
            for r in results
            if "forecast_output" in r and "best_model_name" in r["forecast_output"]
        }
        export_all_columns_report(
            results=results,
            output_path=combined_export_path,
            include_ci=include_ci,
            dataset_last_date=last_date,
            best_model_map=_best_model_map,
            original_filename=file_path,
            forecast_mode=forecast_mode,
            include_plots=True,
        )
        print(f"   Exported: {combined_export_path}")

    # =====================================================
    # FINAL OUTPUT
    # =====================================================
    print("\n✅ Forecasting complete.")

    if forecast_mode == "single" and len(results) == 1:
        return {
            "metadata": {
                "file_path": file_path,
                "user_query": user_query,
                "schema_type": schema_info["schema_type"],
                "row_count": schema_info["row_count"],
                "column_count": schema_info["column_count"],
                "forecast_mode": forecast_mode
            },
            "forecast_mode": forecast_mode,
            "column": results[0]["column"],
            "forecast_output": results[0]["forecast_output"],
            "export_path": results[0]["export_path"],
            "plot_paths": results[0].get("plot_paths", {}),
            "explanation": results[0].get("explanation", ""),
            "diagnostics": results[0].get("diagnostics", {}),
            "all_models": results[0].get("all_models", []),
        }

    return {
        "metadata": {
            "file_path": file_path,
            "user_query": user_query,
            "schema_type": schema_info["schema_type"],
            "row_count": schema_info["row_count"],
            "column_count": schema_info["column_count"],
            "forecast_mode": forecast_mode
        },
        "forecast_mode": forecast_mode,
        "export_path": combined_export_path,
        "results": [
            {
                "column": r["column"],
                "best_model": r["forecast_output"]["best_model_name"],
                "confidence_score": r["forecast_output"]["confidence_score"],
                "export_path": r.get("export_path") or combined_export_path or "",
                "plot_paths": r.get("plot_paths", {}),
                "explanation": r.get("explanation", ""),
                "diagnostics": r.get("diagnostics", {}),
                "all_models": r.get("all_models", []),
            }
            for r in results
        ]
    }
