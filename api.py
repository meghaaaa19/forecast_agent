"""
api.py — Univariate Forecast Agent  •  FastAPI Server

Endpoints:
    GET  /                    Health check
    GET  /columns             List all forecastable columns in the dataset
    POST /upload              Upload your own Excel dataset — returns an upload_id
    POST /forecast/single     Forecast one specific column
    POST /forecast/multi      Forecast a semantic group of columns (AI-selected or explicit)
    POST /forecast/all        Forecast every numeric column

Run locally:
    uvicorn api:app --reload --host 0.0.0.0 --port 8000

Interactive docs:
    http://localhost:8000/docs

Environment variables (set in .env):
    GEMINI_API_KEY   — Google Gemini API key
    DATASET_PATH     — Default server-side dataset path
                       (overridden per-request by upload_id)
"""

import os
import uuid
import shutil
from typing import Optional, List, Dict

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from agent.system_controller import run_forecasting_system
from ingestion.loader import get_sheet_names

load_dotenv()

UPLOADS_DIR = "./uploads"
os.makedirs(UPLOADS_DIR, exist_ok=True)
os.makedirs("./plots", exist_ok=True)

# Per-upload column-level missing-value strategy store.
# Keyed by upload_id → {column_name: strategy_string}.
# Populated by POST /missing/apply; consumed by POST /forecast/*.
_upload_column_strategies: dict = {}

# Per-upload diagnostics cache: avoids recomputing trend/seasonality/outliers
# during forecasting when the user already ran /diagnostics/full.
# Keyed by upload_id → {column_name: {trend_strength, seasonality_strength, ...}}.
_upload_diagnostics_cache: dict = {}


# ============================================================
# Dataset path resolver
# ============================================================

def _dataset_path(upload_id: Optional[str] = None) -> str:
    """
    Resolve the dataset file path.
    Requires either an upload_id (from POST /upload) or a DATASET_PATH env variable.
    The hardcoded sample-data fallback has been removed to prevent silently running
    forecasts against the wrong file.
    """
    if upload_id:
        path = os.path.join(UPLOADS_DIR, f"{upload_id}.xlsx")
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"No uploaded file found for upload_id='{upload_id}'. "
                "Please upload your dataset first via POST /upload."
            )
        return path
    env_path = os.getenv("DATASET_PATH")
    if not env_path:
        raise FileNotFoundError(
            "No dataset provided. Please upload a file using POST /upload and pass "
            "the returned upload_id in your request, or set the DATASET_PATH "
            "environment variable in your .env file."
        )
    if not os.path.exists(env_path):
        raise FileNotFoundError(
            f"Dataset not found at '{env_path}'. Check your DATASET_PATH environment variable."
        )
    return env_path

# ============================================================
# App Setup
# ============================================================

app = FastAPI(
    title="Univariate Forecast Agent",
    description=(
        "AI-powered univariate time series forecasting. "
        "Gemini AI interprets natural language to select columns, detect horizon, "
        "and choose the best statistical model. "
        "Designed to be consumed by Microsoft Copilot Studio as a Custom Connector."
    ),
    version="3.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)


# ============================================================
# Request / Response Models
# ============================================================

class SingleForecastRequest(BaseModel):
    upload_id: Optional[str] = Field(
        None,
        description="ID returned by POST /upload. If provided, uses your uploaded dataset instead of the server default."
    )
    sheet_name: Optional[str] = Field(
        None,
        description="Worksheet name to load from the workbook. Defaults to the first sheet. Use the 'sheets' list from POST /upload to discover available sheets."
    )
    user_query: str = Field(
        ...,
        description="Natural language forecast request. "
                    "Examples: 'Forecast France ice cream volume till Dec 2028', "
                    "'Predict Mexico sales next 6 months'",
        example="Forecast France ice cream volume till Dec 2028"
    )
    target_column: Optional[str] = Field(
        None,
        description="Exact column name to forecast. If omitted, AI selects from user_query."
    )
    forced_model: Optional[str] = Field(
        None,
        description="Force a specific model instead of auto-selection. "
                    "Options: Naive, SeasonalNaive, ARIMA, AutoARIMA, SeasonalAutoARIMA, "
                    "SARIMA, AutoSARIMA, ETS, Prophet. If omitted, the best model is chosen automatically."
    )
    use_ensemble: bool = Field(False, description="Combine top-3 models for higher accuracy (slower)")
    include_ci: bool = Field(True, description="Include 95% confidence interval bands in the export")
    include_plots: bool = Field(False, description="Generate backtest + forecast charts and return their file paths")
    include_explanation: bool = Field(False, description="Include plain-English explanation of why this model was chosen")
    evaluation_horizon: int = Field(12, description="Number of recent periods used for backtesting")
    missing_strategy: Optional[str] = Field(
        "interpolate",
        description="How to handle missing values. Options: interpolate (default), ffill, bfill, mean, zero, drop, ignore."
    )


class MultiForecastRequest(BaseModel):
    upload_id: Optional[str] = Field(
        None,
        description="ID returned by POST /upload. If provided, uses your uploaded dataset."
    )
    sheet_name: Optional[str] = Field(
        None,
        description="Worksheet name to load from the workbook. Defaults to the first sheet."
    )
    user_query: str = Field(
        ...,
        description="Natural language query describing a group to forecast. "
                    "AI uses geographic/semantic knowledge to identify matching columns. "
                    "Examples: 'Forecast all asian countries dishwasher volume till Dec 2028', "
                    "'European ice cream markets next 12 months'",
        example="Forecast all asian countries dishwasher volume till Dec 2028"
    )
    target_columns: Optional[List[str]] = Field(
        None,
        description="Explicit list of exact column names. If omitted, AI identifies from user_query."
    )
    forced_model: Optional[str] = Field(
        None,
        description="Force a specific model for ALL columns instead of auto-selection. "
                    "Options: Naive, SeasonalNaive, ARIMA, AutoARIMA, SeasonalAutoARIMA, "
                    "SARIMA, AutoSARIMA, ETS, Prophet."
    )
    use_ensemble: bool = Field(False, description="Combine top-3 models for higher accuracy (slower)")
    include_ci: bool = Field(True, description="Include 95% confidence interval bands in the export")
    include_plots: bool = Field(False, description="Generate charts for each column and return their file paths")
    include_explanation: bool = Field(False, description="Include per-column model explanation in results")
    evaluation_horizon: int = Field(12, description="Number of recent periods used for backtesting")
    missing_strategy: Optional[str] = Field(
        "interpolate",
        description="How to handle missing values. Options: interpolate (default), ffill, bfill, mean, zero, drop, ignore."
    )


class AllForecastRequest(BaseModel):
    upload_id: Optional[str] = Field(
        None,
        description="ID returned by POST /upload. If provided, uses your uploaded dataset."
    )
    sheet_name: Optional[str] = Field(
        None,
        description="Worksheet name to load from the workbook. Defaults to the first sheet."
    )
    user_query: str = Field(
        ...,
        description="Used to extract forecast horizon. "
                    "Examples: 'Forecast everything till Dec 2028', 'All columns next 24 months'",
        example="Forecast all columns till December 2028"
    )
    forced_model: Optional[str] = Field(
        None,
        description="Force a specific model for ALL columns instead of auto-selection. "
                    "Options: Naive, SeasonalNaive, ARIMA, AutoARIMA, SeasonalAutoARIMA, "
                    "SARIMA, AutoSARIMA, ETS, Prophet."
    )
    use_ensemble: bool = Field(False, description="Combine top-3 models for higher accuracy (slower)")
    include_ci: bool = Field(True, description="Include 95% confidence interval bands in the export")
    include_plots: bool = Field(False, description="Generate charts for each column and return their file paths")
    include_explanation: bool = Field(False, description="Include per-column model explanation in results")
    evaluation_horizon: int = Field(12, description="Number of recent periods used for backtesting")
    missing_strategy: Optional[str] = Field(
        "interpolate",
        description="How to handle missing values. Options: interpolate (default), ffill, bfill, mean, zero, drop, ignore."
    )


class ColumnResult(BaseModel):
    column: str = Field(..., description="Column that was forecasted")
    best_model: str
    confidence_score: float
    export_path: str = Field(..., description="Server-side path to the generated Excel report")
    plot_paths: Dict[str, str] = Field(default_factory=dict, description="backtest and forecast plot paths (present when include_plots=true)")
    explanation: str = Field("", description="Plain-English model explanation (present when include_explanation=true)")
    all_models: List[Dict] = Field(default_factory=list, description="All candidate models tested, ordered by rank, with MAPE, RMSE, and confidence score (0-100)")


class UploadResponse(BaseModel):
    upload_id: str = Field(..., description="Pass this in subsequent forecast requests as upload_id")
    filename: str
    sheets: List[str] = Field(..., description="All worksheet names in the workbook. Pass the desired sheet name as sheet_name in forecast requests.")
    columns_detected: int
    columns: List[str]


class SingleForecastResponse(BaseModel):
    status: str
    column: str
    best_model: str
    confidence_score: float
    export_path: str
    plot_paths: Dict[str, str] = Field(default_factory=dict, description="backtest/forecast chart paths (present when include_plots=true)")
    explanation: str = Field("", description="Model explanation (present when include_explanation=true)")
    all_models: List[Dict] = Field(default_factory=list, description="All candidate models tested, ordered by rank, with MAPE, RMSE, and confidence score (0-100)")


class MultiForecastResponse(BaseModel):
    status: str
    matched_columns: List[str]
    total_columns: int
    export_path: str = Field(..., description="Combined Excel file — one sheet per column")
    results: List[ColumnResult]


class AllForecastResponse(BaseModel):
    status: str
    total_columns: int
    export_path: str = Field(..., description="Combined Excel file — one sheet per column")
    results: List[ColumnResult]


class ColumnsResponse(BaseModel):
    total: int
    columns: List[str] = Field(..., description="All forecastable column names in the dataset")


# ============================================================
# Endpoints
# ============================================================

@app.get("/", tags=["Health"])
def health_check():
    """Confirms the API is running. Use this to verify connectivity from Copilot Studio."""
    return {
        "status": "ok",
        "service": "Univariate Forecast Agent",
        "version": "3.0.0"
    }


@app.get("/app", tags=["Frontend"], include_in_schema=False)
def redirect_to_app():
    """Redirect bare /app to the frontend index page."""
    return RedirectResponse(url="/app/index.html")


@app.get("/download/{file_path:path}", tags=["Files"])
def download_file(file_path: str):
    """
    Download a generated output file (Excel report or plot image) by its server-side path.

    Pass the `export_path` or one of the `plot_paths` values returned by a forecast endpoint.
    """
    # Normalise path separators
    clean_path = file_path.replace("\\", "/")
    if not os.path.exists(clean_path):
        raise HTTPException(status_code=404, detail=f"File not found: {clean_path}")
    return FileResponse(
        clean_path,
        filename=os.path.basename(clean_path),
        media_type="application/octet-stream"
    )


@app.post("/missing/suggest", tags=["Dataset"])
async def suggest_missing_strategy(
    upload_id: Optional[str] = None,
    sheet_name: Optional[str] = None
):
    """
    Preview missing values in an uploaded dataset and get an AI recommendation
    for how to handle them.

    Returns the missing-value summary and an AI-suggested strategy with reasoning.
    """
    try:
        from ingestion.loader import load_excel_preview
        path = _dataset_path(upload_id)
        preview = load_excel_preview(path, sheet_name=sheet_name or 0)
        suggestion = {"strategy": "interpolate", "reasoning": "No missing values found."}
        if preview["has_missing"]:
            # Local heuristic — saves a Gemini API call on the free tier
            details = preview["details"]
            max_pct = max((d["pct"] for d in details.values()), default=0)
            if max_pct > 30:
                suggestion = {"strategy": "drop",
                              "reasoning": f"High missing rate ({max_pct:.0f}%) — dropping is safest."}
            elif max_pct > 10:
                suggestion = {"strategy": "interpolate",
                              "reasoning": f"Moderate missing rate ({max_pct:.0f}%) — interpolation preserves trends."}
            else:
                suggestion = {"strategy": "interpolate",
                              "reasoning": "Low missing rate — interpolation is the safest default."}
        return {
            "has_missing":    preview["has_missing"],
            "total_rows":     preview["total_rows"],
            "missing_details": preview["details"],
            "suggestion":     suggestion
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


class ApplyMissingRequest(BaseModel):
    upload_id:   Optional[str]       = None
    sheet_name:  Optional[str]       = None
    columns:     Optional[List[str]] = None   # None = all numeric columns
    strategy:    str                 = "interpolate"


@app.post("/missing/apply", tags=["Dataset"])
def apply_missing_strategy_endpoint(request: ApplyMissingRequest):
    """
    Apply a missing-value strategy to one or all columns and return a preview
    of the cleaned data so the user can verify the result before forecasting.
    """
    try:
        import json
        import pandas as pd
        from ingestion.loader import load_excel

        path    = _dataset_path(request.upload_id)
        df_raw  = load_excel(path, sheet_name=request.sheet_name or 0,
                             missing_strategy="ignore")
        df_clean = load_excel(path, sheet_name=request.sheet_name or 0,
                              missing_strategy=request.strategy)

        numeric_cols = [c for c in df_raw.columns
                        if c != "Period" and pd.api.types.is_numeric_dtype(df_raw[c])]
        target_cols = request.columns if request.columns else numeric_cols

        filled_counts: Dict[str, int] = {}
        for col in target_cols:
            if col in df_raw.columns and col in df_clean.columns:
                before_nulls = int(df_raw[col].isna().sum())
                after_nulls  = int(df_clean[col].isna().sum())
                filled_counts[col] = before_nulls - after_nulls

        # Persist per-column strategy so forecast endpoints can apply it automatically
        if request.upload_id:
            uid_strats = _upload_column_strategies.setdefault(request.upload_id, {})
            for col in target_cols:
                uid_strats[col] = request.strategy

        preview_df = df_clean.head(30).copy()
        if "Period" in preview_df.columns:
            preview_df["Period"] = preview_df["Period"].dt.strftime("%Y-%m-%d")

        preview_cols = ["Period"] + [c for c in target_cols if c in preview_df.columns]
        preview_df   = preview_df[[c for c in preview_cols if c in preview_df.columns]]

        preview = json.loads(
            preview_df.to_json(orient="records", date_format="iso", default_handler=str)
        )

        return {
            "strategy":         request.strategy,
            "columns_affected": target_cols,
            "filled_counts":    filled_counts,
            "preview":          preview,
            "preview_columns":  list(preview_df.columns),
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/upload", response_model=UploadResponse, tags=["Dataset"])
async def upload_dataset(file: UploadFile = File(..., description="Your Excel dataset (.xlsx). Must have a 'Period' column and numeric columns in '<Entity> - <Metric>' format.")):
    """
    Upload your own Excel dataset so you don't have to rely on the server's default file.

    - Returns an `upload_id` — pass this in all subsequent forecast requests.
    - The file is stored server-side keyed by the upload_id.
    - Required format: one `Period` column + numeric columns named `Entity - Metric`.
    """
    if not file.filename.endswith((".xlsx", ".xls")):
        raise HTTPException(status_code=400, detail="Only .xlsx / .xls files are supported.")
    try:
        uid       = str(uuid.uuid4())
        save_path = os.path.join(UPLOADS_DIR, f"{uid}.xlsx")
        with open(save_path, "wb") as f:
            shutil.copyfileobj(file.file, f)

        import pandas as pd
        from ingestion.loader import load_excel
        sheets = get_sheet_names(save_path)
        df     = load_excel(save_path, sheet_name=0)  # preview first sheet for columns
        cols   = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        return UploadResponse(
            upload_id=uid,
            filename=file.filename,
            sheets=sheets,
            columns_detected=len(cols),
            columns=cols
        )
    except Exception as e:
        raise HTTPException(status_code=422, detail=str(e))


@app.get("/columns", response_model=ColumnsResponse, tags=["Dataset"])
def list_columns(upload_id: Optional[str] = None, sheet_name: Optional[str] = None):
    """
    Returns all forecastable column names in the dataset.

    Pass `upload_id` (from POST /upload) to list columns from your own uploaded file.
    Pass `sheet_name` to list from a specific worksheet (defaults to the first sheet).
    Otherwise lists columns from the server's default dataset.
    """
    try:
        import pandas as pd
        from ingestion.loader import load_excel
        df   = load_excel(_dataset_path(upload_id), sheet_name=sheet_name or 0)
        cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        return ColumnsResponse(total=len(cols), columns=cols)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/models", tags=["Dataset"])
def list_available_models():
    """
    Returns the list of all available forecast models that can be passed
    as `forced_model` in forecast requests.
    """
    from models.selector import MODEL_REGISTRY
    models = []
    descriptions = {
        "Naive":             "Last-value baseline — repeats the most recent observation.",
        "SeasonalNaive":     "Repeats the value from the same period in the prior cycle.",
        "ARIMA":             "Auto-regressive Integrated Moving Average (fixed order).",
        "AutoARIMA":         "ARIMA with automatic (p,d,q) order selection via AIC.",
        "SeasonalAutoARIMA": "AutoARIMA with automatic seasonal period detection.",
        "SARIMA":            "Seasonal ARIMA with fixed (1,1,1)(1,1,1,m) orders.",
        "AutoSARIMA":        "SARIMA with automatic seasonal order selection.",
        "ETS":               "Exponential Smoothing (Holt-Winters) — fast, handles level+trend+seasonality.",
        "Prophet":           "Facebook Prophet — flexible non-linear trend + multiple seasonalities. Slowest.",
        "STLEnsemble":       "STL decomposition + multi-model trend forecasting with seasonal projection.",
        "SeasonalLinear":    "Ridge regression with Fourier seasonal features and trend index.",
        "LightGBM":          "Gradient boosted trees with lag/rolling/calendar features — excellent for non-linear FMCG patterns.",
        "SmartEnsemble":     "Inverse-MAPE weighted blend of top models — combines trend (ARIMA/LightGBM) + seasonal (ETS/SARIMA) for best accuracy.",
    }
    for name in MODEL_REGISTRY:
        models.append({
            "name": name,
            "description": descriptions.get(name, ""),
        })
    return {"total": len(models), "models": models}


@app.post("/forecast/single", response_model=SingleForecastResponse, tags=["Forecast"])
def forecast_single(request: SingleForecastRequest):
    """
    Forecast a **single column** from the dataset.

    - AI auto-selects the best matching column from `user_query` (fuzzy + Gemini).
    - Or pass `target_column` to bypass AI selection entirely.
    - Horizon is parsed automatically from `user_query`.
    - Excel report is always generated. Set `include_plots=true` for charts,
      `include_explanation=true` for a plain-English model rationale.
    """
    try:
        result = run_forecasting_system(
            file_path=_dataset_path(request.upload_id),
            user_query=request.user_query,
            evaluation_horizon=request.evaluation_horizon,
            use_ensemble=request.use_ensemble,
            forecast_mode="single",
            target_column=request.target_column,
            include_ci=request.include_ci,
            show_plots=False,
            include_plots=request.include_plots,
            include_explanation=request.include_explanation,
            interactive=False,
            sheet_name=request.sheet_name or 0,
            missing_strategy=request.missing_strategy or "interpolate",
            per_column_strategies=_upload_column_strategies.get(request.upload_id or "", {}),
            diagnostics_cache=_upload_diagnostics_cache.get(request.upload_id or "", {}),
            forced_model=request.forced_model
        )
        fo = result["forecast_output"]
        return SingleForecastResponse(
            status="success",
            column=result["column"],
            best_model=fo["best_model_name"],
            confidence_score=fo["confidence_score"],
            export_path=result["export_path"],
            plot_paths=result.get("plot_paths", {}),
            explanation=result.get("explanation", ""),
            all_models=result.get("all_models", []),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/forecast/multi", response_model=MultiForecastResponse, tags=["Forecast"])
def forecast_multi(request: MultiForecastRequest):
    """
    Forecast a **semantic group of columns** — more than one, but not all.

    AI uses geographic and product knowledge to identify matching columns:
    - "all asian countries dishwasher volume" → Thailand, Vietnam, etc.
    - "european ice cream markets" → France, Germany, Spain, etc.

    Or pass `target_columns` as an explicit list to skip AI selection.
    Returns a **single combined Excel file** with one sheet per column.
    Set `include_plots=true` for charts, `include_explanation=true` per column.
    """
    try:
        result = run_forecasting_system(
            file_path=_dataset_path(request.upload_id),
            user_query=request.user_query,
            evaluation_horizon=request.evaluation_horizon,
            use_ensemble=request.use_ensemble,
            forecast_mode="multi",
            target_columns=request.target_columns or [],
            include_ci=request.include_ci,
            show_plots=False,
            include_plots=request.include_plots,
            include_explanation=request.include_explanation,
            interactive=False,
            sheet_name=request.sheet_name or 0,
            missing_strategy=request.missing_strategy or "interpolate",
            per_column_strategies=_upload_column_strategies.get(request.upload_id or "", {}),
            diagnostics_cache=_upload_diagnostics_cache.get(request.upload_id or "", {}),
            forced_model=request.forced_model
        )
        rows = [
            ColumnResult(
                column=r["column"],
                best_model=r["best_model"],
                confidence_score=r["confidence_score"],
                export_path=result.get("export_path") or "",
                plot_paths=r.get("plot_paths", {}),
                explanation=r.get("explanation", ""),
                all_models=r.get("all_models", []),
            )
            for r in result.get("results", [])
        ]
        return MultiForecastResponse(
            status="success",
            matched_columns=[r.column for r in rows],
            total_columns=len(rows),
            export_path=result.get("export_path") or "",
            results=rows
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/forecast/all", response_model=AllForecastResponse, tags=["Forecast"])
def forecast_all(request: AllForecastRequest):
    """
    Forecast **every numeric column** in the dataset.

    - Horizon is parsed from `user_query` automatically.
    - Columns that fail are skipped with a warning (logged server-side).
    - Returns a **single combined Excel file** with one sheet per column.
    - Set `include_plots=true` for charts per column, `include_explanation=true` for explanations.
    """
    try:
        result = run_forecasting_system(
            file_path=_dataset_path(request.upload_id),
            user_query=request.user_query,
            evaluation_horizon=request.evaluation_horizon,
            use_ensemble=request.use_ensemble,
            forecast_mode="all",
            include_ci=request.include_ci,
            show_plots=False,
            include_plots=request.include_plots,
            include_explanation=request.include_explanation,
            interactive=False,
            sheet_name=request.sheet_name or 0,
            missing_strategy=request.missing_strategy or "interpolate",
            per_column_strategies=_upload_column_strategies.get(request.upload_id or "", {}),
            diagnostics_cache=_upload_diagnostics_cache.get(request.upload_id or "", {}),
            forced_model=request.forced_model
        )
        if "forecast_output" in result:
            fo = result["forecast_output"]
            rows = [ColumnResult(
                column=result["column"],
                best_model=fo["best_model_name"],
                confidence_score=fo["confidence_score"],
                export_path=result.get("export_path") or "",
                plot_paths=result.get("plot_paths", {}),
                explanation=result.get("explanation", ""),
                all_models=result.get("all_models", []),
            )]
        else:
            rows = [
                ColumnResult(
                    column=r["column"],
                    best_model=r["best_model"],
                    confidence_score=r["confidence_score"],
                    export_path=result.get("export_path") or "",
                    plot_paths=r.get("plot_paths", {}),
                    explanation=r.get("explanation", ""),
                    all_models=r.get("all_models", []),
                )
                for r in result.get("results", [])
            ]
        return AllForecastResponse(
            status="success",
            total_columns=len(rows),
            export_path=result.get("export_path") or "",
            results=rows
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================
# Dataset Preview
# ============================================================

@app.get("/preview", tags=["Dataset"])
def dataset_preview(upload_id: Optional[str] = None, sheet_name: Optional[str] = None):
    """Returns first 20 rows of the dataset as JSON for UI preview."""
    try:
        import json
        import pandas as pd
        from ingestion.loader import load_excel
        path = _dataset_path(upload_id)
        df = load_excel(path, sheet_name=sheet_name or 0, missing_strategy="ignore")

        preview_df = df.head(20).copy()
        # Convert Period to string so it doesn't appear as a Timestamp object
        if "Period" in preview_df.columns:
            preview_df["Period"] = preview_df["Period"].dt.strftime("%Y-%m-%d")

        numeric_cols = [c for c in df.columns if c != "Period" and pd.api.types.is_numeric_dtype(df[c])]
        date_min = df["Period"].min() if "Period" in df.columns else None
        date_max = df["Period"].max() if "Period" in df.columns else None

        # Use pandas JSON serialiser → handles numpy types, NaT, NaN, Inf safely
        preview_rows = json.loads(
            preview_df.to_json(orient="records", date_format="iso", default_handler=str)
        )

        return {
            "columns": list(df.columns),
            "numeric_columns": numeric_cols,
            "total_rows": len(df),
            "date_range": {
                "start": str(date_min)[:10] if date_min is not None else None,
                "end":   str(date_max)[:10] if date_max is not None else None,
            },
            "preview": preview_rows,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================
# Basic Diagnostics  (frequency + missing, no plots)
# ============================================================

@app.get("/diagnostics/basic", tags=["Diagnostics"])
def basic_diagnostics(upload_id: Optional[str] = None, sheet_name: Optional[str] = None):
    """
    Returns frequency detection, date-range, and missing-value analysis.
    Also calls Gemini to suggest a missing-value strategy if needed.
    """
    try:
        from ingestion.loader import load_excel_preview
        from diagnostics.frequency import detect_frequency

        path    = _dataset_path(upload_id)
        preview = load_excel_preview(path, sheet_name=sheet_name or 0)
        df      = preview["df"]

        try:
            freq = detect_frequency(df)
        except Exception:
            freq = "MS"

        freq_labels = {
            "MS": "Monthly (Month-Start)", "M": "Monthly (Month-End)",
            "W": "Weekly", "D": "Daily", "Q": "Quarterly",
            "A": "Annual", "Y": "Annual",
        }
        freq_label = freq_labels.get(freq, freq)

        date_start = str(df["Period"].min())[:10] if "Period" in df.columns else None
        date_end   = str(df["Period"].max())[:10] if "Period" in df.columns else None
        date_range_label = f"{date_start} → {date_end}" if date_start else "Unknown"

        ai_suggestion = {"strategy": "interpolate",
                         "reasoning": "No missing values detected — no strategy needed."}
        if preview["has_missing"]:
            # Use local heuristic instead of Gemini to avoid burning API quota
            # on a simple strategy decision.
            details = preview["details"]
            max_pct = max((d["pct"] for d in details.values()), default=0)
            if max_pct > 30:
                ai_suggestion = {"strategy": "drop",
                                 "reasoning": f"High missing rate ({max_pct:.0f}%) — dropping rows with missing values is safest to avoid imputation artefacts."}
            elif max_pct > 10:
                ai_suggestion = {"strategy": "interpolate",
                                 "reasoning": f"Moderate missing rate ({max_pct:.0f}%) — linear interpolation preserves trends while filling gaps."}
            elif freq in ("D", "W"):
                ai_suggestion = {"strategy": "ffill",
                                 "reasoning": "Low missing rate with high-frequency data — forward fill carries the last observation."}
            else:
                ai_suggestion = {"strategy": "interpolate",
                                 "reasoning": "Low missing rate — linear interpolation is the safest default for continuous time series."}

        return {
            "frequency":      freq,
            "frequency_label": freq_label,
            "total_rows":     preview["total_rows"],
            "date_range":     {"start": date_start, "end": date_end, "label": date_range_label},
            "has_missing":    preview["has_missing"],
            "missing":        preview["details"],
            "ai_suggestion":  ai_suggestion,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================
# Full Diagnostics — outliers + decomposition plots
# ============================================================

class FullDiagnosticsRequest(BaseModel):
    upload_id:        Optional[str] = None
    sheet_name:       Optional[str] = None
    column:           str
    missing_strategy: str = "interpolate"


@app.post("/diagnostics/full", tags=["Diagnostics"])
def full_diagnostics(request: FullDiagnosticsRequest):
    """
    Cleans the dataset with the chosen missing-value strategy, then runs
    outlier detection and seasonal decomposition for the specified column.
    Saves two PNG plots and returns their server-relative paths.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import pandas as pd
        import re as _re, time as _t

        from ingestion.loader import load_excel
        from diagnostics.frequency import detect_frequency
        from diagnostics.outliers import detect_outliers_residual
        from diagnostics.decomposition import (
            decompose_series, detect_trend_strength, detect_seasonality_strength
        )

        path = _dataset_path(request.upload_id)
        df   = load_excel(path, sheet_name=request.sheet_name or 0,
                          missing_strategy=request.missing_strategy)

        col = request.column
        if col not in df.columns:
            raise HTTPException(status_code=400, detail=f"Column '{col}' not found.")

        try:
            freq = detect_frequency(df)
        except Exception:
            freq = "MS"

        slug = _re.sub(r"[^\w]", "_", col)[:30]
        ts   = _t.strftime("%Y%m%d_%H%M%S")
        os.makedirs("./plots", exist_ok=True)

        # ── Outlier detection ─────────────────────────────────
        out_result = detect_outliers_residual(df, col, freq)
        outlier_details = []
        for o in out_result.get("outlier_details", []):
            outlier_details.append({
                "date":           str(o["date"])[:10],
                "actual_value":   round(float(o["actual_value"]), 2),
                "expected_value": round(float(o.get("expected_value", o["actual_value"])), 2),
                "z_score":        round(float(o["z_score"]), 2),
            })

        # Save outlier plot
        outlier_plot = None
        try:
            fig, ax = plt.subplots(figsize=(12, 4))
            # Use the full sorted series (including NaN) so gaps are visible when
            # missing_strategy="ignore" was selected by the user.
            pf = df.sort_values("Period")
            ax.plot(pf["Period"], pf[col], color="#3B82F6", linewidth=1.5, label="Series")
            if outlier_details:
                od_dates = pd.to_datetime([o["date"] for o in outlier_details])
                od_vals  = [o["actual_value"] for o in outlier_details]
                ax.scatter(od_dates, od_vals, color="#EF4444", s=90, zorder=5,
                           label=f"Outliers ({len(outlier_details)})")
            ax.set_title(f"{col} — Outlier Detection", fontsize=12, fontweight="bold")
            ax.legend(); ax.grid(True, alpha=0.3)
            fig.tight_layout()
            p = f"./plots/{slug}_outlier_{ts}.png"
            fig.savefig(p, dpi=120, bbox_inches="tight")
            plt.close(fig)
            outlier_plot = p.lstrip("./")
        except Exception:
            pass

        # ── Decomposition ─────────────────────────────────────
        trend_strength = 0.0
        seasonality_strength = 0.0
        decomp_plot = None
        try:
            decomp = decompose_series(df, col, freq)
            if decomp is not None:
                trend_strength       = detect_trend_strength(decomp)
                seasonality_strength = detect_seasonality_strength(decomp)

                comps = [
                    (decomp.observed, "Observed",  "#3B82F6"),
                    (decomp.trend,    "Trend",      "#10B981"),
                    (decomp.seasonal, "Seasonal",   "#8B5CF6"),
                    (decomp.resid,    "Residual",   "#F59E0B"),
                ]
                fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
                for ax, (series, label, color) in zip(axes, comps):
                    ax.plot(series.index, series.values, color=color, linewidth=1.2)
                    ax.set_ylabel(label, fontsize=9)
                    ax.grid(True, alpha=0.3)
                axes[0].set_title(
                    f"{col} — Trend & Seasonality Decomposition",
                    fontsize=12, fontweight="bold"
                )
                fig.tight_layout()
                p = f"./plots/{slug}_decomp_{ts}.png"
                fig.savefig(p, dpi=120, bbox_inches="tight")
                plt.close(fig)
                decomp_plot = p.lstrip("./")
        except Exception:
            pass

        trend_dir = ("upward" if trend_strength > 0.3
                     else "downward" if trend_strength < -0.3 else "flat")

        # Cache diagnostics so the forecast pipeline can skip recomputation
        uid = request.upload_id or ""
        _upload_diagnostics_cache.setdefault(uid, {})[col] = {
            "trend_strength":       round(trend_strength, 3),
            "trend_direction":      trend_dir,
            "seasonality_strength": round(seasonality_strength, 3),
            "outlier_count":        out_result.get("outlier_count", 0),
        }

        return {
            "column":               col,
            "frequency":            freq,
            "trend_strength":       round(trend_strength, 3),
            "trend_direction":      trend_dir,
            "seasonality_strength": round(seasonality_strength, 3),
            "outlier_count":        out_result.get("outlier_count", 0),
            "outlier_details":      outlier_details,
            "plot_paths": {
                "outlier":       outlier_plot,
                "decomposition": decomp_plot,
            },
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================
# Query Interpretation  (no forecast — just parse intent)
# ============================================================

class InterpretRequest(BaseModel):
    user_query: str
    upload_id:  Optional[str] = None
    sheet_name: Optional[str] = None


@app.post("/query/interpret", tags=["Forecast"])
def interpret_query_endpoint(request: InterpretRequest):
    """
    Parses a natural-language forecast query using Gemini.
    Returns mode, column(s), horizon, and a human-readable summary —
    WITHOUT running the forecast (call /forecast/* to execute).
    """
    try:
        import pandas as pd
        from ingestion.loader import load_excel
        from agent.gemini_interpreter import interpret_full_intent
        from agent.horizon import parse_horizon_from_query
        from diagnostics.frequency import detect_frequency

        path = _dataset_path(request.upload_id)
        df   = load_excel(path, sheet_name=request.sheet_name or 0,
                          missing_strategy="ignore")
        numeric_cols = [c for c in df.columns
                        if c != "Period" and pd.api.types.is_numeric_dtype(df[c])]
        last_date     = pd.to_datetime(df["Period"]).max()
        last_date_str = last_date.strftime("%Y-%m-%d")

        try:
            freq = detect_frequency(df)
        except Exception:
            freq = "MS"

        intent = {}
        try:
            intent = interpret_full_intent(
                request.user_query, numeric_cols, last_date_str, freq
            )
        except Exception:
            pass

        mode           = intent.get("forecast_mode", "single") or "single"
        target_column  = intent.get("target_column")
        target_columns = intent.get("target_columns") or []

        # Parse horizon
        horizon_info = parse_horizon_from_query(
            request.user_query, last_date=last_date, freq=freq
        )
        if horizon_info.get("_defaulted") or horizon_info["mode"] is None:
            if intent.get("horizon_mode") == "steps" and intent.get("steps"):
                horizon_info = {"mode": "steps", "steps": int(intent["steps"]),
                                "target_date": None}
            elif intent.get("horizon_mode") == "date" and intent.get("target_date"):
                _tgt = pd.to_datetime(intent["target_date"])
                try:
                    from agent.horizon import compute_horizon_from_date
                    _steps = compute_horizon_from_date(last_date, _tgt, freq)
                except Exception:
                    _steps = 12
                horizon_info = {"mode": "steps", "steps": _steps,
                                "target_date": str(_tgt)[:10]}

        horizon_steps  = horizon_info.get("steps") or 12
        horizon_target = horizon_info.get("target_date")

        freq_unit = {"MS": "months", "M": "months", "W": "weeks", "D": "days",
                     "Q": "quarters", "A": "years", "Y": "years"}.get(freq, "periods")
        horizon_label = (f"{horizon_steps} {freq_unit} (until {str(horizon_target)[:7]})"
                         if horizon_target else f"{horizon_steps} {freq_unit}")

        if mode == "all":
            scope_text = f"all {len(numeric_cols)} columns"
        elif mode == "multi":
            n = len(target_columns)
            preview_cols = ", ".join(target_columns[:2])
            scope_text = f"{n} columns ({preview_cols}{'…' if n > 2 else ''})"
        else:
            scope_text = (f"'{target_column}'"
                          if target_column else "1 column (not yet identified)")

        summary = f"Forecast {scope_text} — {horizon_label} forward"

        # Per-column last date: meaningful only in single mode.
        # In multi / all mode each column has its own last date, so we send
        # null and the frontend hides the Last Date card instead of showing
        # the misleading dataset-wide max.
        column_last_date = None
        if mode == "single" and target_column and target_column in df.columns:
            col_data = df[["Period", target_column]].dropna(subset=[target_column])
            if not col_data.empty:
                column_last_date = pd.to_datetime(col_data["Period"]).max().strftime("%Y-%m-%d")

        return {
            "raw_query":             request.user_query,
            "mode":                  mode,
            "target_column":         target_column,
            "target_columns":        target_columns,
            "horizon_steps":         horizon_steps,
            "horizon_label":         horizon_label,
            "horizon_target_date":   horizon_target,
            "include_ci":            intent.get("include_ci"),
            "confidence":            intent.get("confidence", "medium"),
            "interpretation_summary": summary,
            "available_columns":     numeric_cols,
            "last_date":             last_date_str,   # kept for horizon computation
            "column_last_date":      column_last_date, # display only; null for multi/all
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================
# Static File Mounts  (must come AFTER all route definitions)
# ============================================================

# Serve generated plots at /plots/<filename>
os.makedirs("./plots", exist_ok=True)

# Serve generated Excel outputs at /outputs/<filename>
os.makedirs("./outputs", exist_ok=True)

# Serve the frontend SPA at /app  — visit http://localhost:8000/app
os.makedirs("./frontend", exist_ok=True)

# Guard: StaticFiles requires the 'aiofiles' package.
# If it is not installed the API still starts — plots/outputs can be
# downloaded via the /download/{path} endpoint instead.
try:
    from fastapi.staticfiles import StaticFiles as _SF
    app.mount("/plots",   _SF(directory="./plots"),                  name="plots")
    app.mount("/outputs", _SF(directory="./outputs"),                name="outputs")
    app.mount("/static",  _SF(directory="./frontend"),               name="static_assets")
    app.mount("/app",     _SF(directory="./frontend", html=True),    name="frontend")
except Exception as _static_err:
    print(f"[api] ⚠  Static file serving unavailable ({_static_err}). "
          "Install 'aiofiles' to enable it: pip install aiofiles")
