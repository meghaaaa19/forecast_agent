"""
gemini_interpreter.py

Central Gemini AI layer for the Univariate Forecast Agent.

Responsibilities:
    - Interpret user queries to identify target column(s)
    - Extract forecast horizon from natural language
    - Detect forecast mode (single vs all columns)
    - Generate clarifying questions when intent is ambiguous
    - Answer clarifying questions and resolve them into actionable params
"""

import os
import json
import re
import time
import threading
import collections
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()

# ============================================================
# Free-tier Gemini rate limits
#   gemini-2.5-flash free tier (as of 2025):
#     15 requests per minute (RPM)
#     1 500 requests per day (RPD)
# ============================================================
_FREE_TIER_RPM = 15          # max requests per minute per key
_FREE_TIER_RPD = 1_500       # max requests per day per key
_RETRY_AFTER_RPM_SECS = 62   # how long to wait after hitting per-minute limit
_RETRY_AFTER_RPD_SECS = None # signals "key exhausted for the day" — rotate key


def _load_api_keys() -> list:
    """
    Load all configured Gemini API keys.

    Reads GEMINI_API_KEY (primary) and GEMINI_API_KEY_2 … GEMINI_API_KEY_5
    from the environment / .env file.  Returns a de-duplicated list of
    non-empty keys in order.
    """
    keys = []
    for var in [
        "GEMINI_API_KEY",
        "GEMINI_API_KEY_2",
        "GEMINI_API_KEY_3",
        "GEMINI_API_KEY_4",
        "GEMINI_API_KEY_5",
    ]:
        k = os.getenv(var, "").strip()
        if k and k != "your_gemini_api_key_here" and k not in keys:
            keys.append(k)
    return keys


# ============================================================
# Per-key usage tracker  (thread-safe)
# ============================================================

class _KeyState:
    """Tracks minute-window and daily counters for one API key."""

    def __init__(self, key: str):
        self.key = key
        self._lock = threading.Lock()
        # Sliding window for RPM: deque of call timestamps (seconds since epoch)
        self._minute_window: collections.deque = collections.deque()
        # Daily counter resets at midnight UTC
        self._day_key: str = ""          # "YYYY-MM-DD"
        self._day_count: int = 0

    def _today(self) -> str:
        return time.strftime("%Y-%m-%d", time.gmtime())

    def _prune_minute_window(self):
        """Remove timestamps older than 60 seconds."""
        cutoff = time.time() - 60.0
        while self._minute_window and self._minute_window[0] < cutoff:
            self._minute_window.popleft()

    @property
    def rpm_used(self) -> int:
        with self._lock:
            self._prune_minute_window()
            return len(self._minute_window)

    @property
    def rpd_used(self) -> int:
        with self._lock:
            today = self._today()
            if self._day_key != today:
                self._day_key = today
                self._day_count = 0
            return self._day_count

    def is_minute_exhausted(self) -> bool:
        return self.rpm_used >= _FREE_TIER_RPM

    def is_daily_exhausted(self) -> bool:
        return self.rpd_used >= _FREE_TIER_RPD

    def seconds_until_minute_resets(self) -> float:
        """Seconds until a slot opens in the 60-second window."""
        with self._lock:
            self._prune_minute_window()
            if len(self._minute_window) < _FREE_TIER_RPM:
                return 0.0
            oldest = self._minute_window[0]
            return max(0.0, oldest + 60.0 - time.time())

    def record_call(self):
        """Register one call against this key."""
        with self._lock:
            now = time.time()
            self._minute_window.append(now)
            today = self._today()
            if self._day_key != today:
                self._day_key = today
                self._day_count = 0
            self._day_count += 1

    def status_str(self) -> str:
        return (
            f"key=…{self.key[-6:]}  "
            f"RPM {self.rpm_used}/{_FREE_TIER_RPM}  "
            f"RPD {self.rpd_used}/{_FREE_TIER_RPD}"
        )


# ── Module-level key pool ────────────────────────────────────────────────────

_KEY_STATES: list[_KeyState] = []
_KEY_INDEX: int = 0          # index into _KEY_STATES of the currently active key
_POOL_LOCK = threading.Lock()


def _ensure_pool():
    """Initialise the key pool once (idempotent)."""
    global _KEY_STATES
    if _KEY_STATES:
        return
    keys = _load_api_keys()
    if not keys:
        raise EnvironmentError(
            "No Gemini API key found.  Set GEMINI_API_KEY (and optionally "
            "GEMINI_API_KEY_2 … GEMINI_API_KEY_5) in your .env file.\n"
            "Get keys at https://aistudio.google.com/app/apikey"
        )
    _KEY_STATES = [_KeyState(k) for k in keys]


def _next_available_key() -> "_KeyState":
    """
    Return a key that has minute capacity.  If the current key needs to
    wait for its minute window, try the next keys first.  If *all* keys
    are minute-exhausted, wait for the fastest one to recover and
    print a user-facing countdown.  Raises RuntimeError if all keys are
    daily-exhausted.
    """
    global _KEY_INDEX
    _ensure_pool()

    with _POOL_LOCK:
        n = len(_KEY_STATES)

        # 1st pass: find a key that isn't minute- or daily-exhausted
        for offset in range(n):
            idx = (_KEY_INDEX + offset) % n
            ks = _KEY_STATES[idx]
            if ks.is_daily_exhausted():
                continue
            if not ks.is_minute_exhausted():
                _KEY_INDEX = idx
                return ks

        # 2nd pass: all non-daily-exhausted keys are minute-exhausted
        # → find the one whose window resets soonest
        best_idx = None
        best_wait = float("inf")
        for offset in range(n):
            idx = (_KEY_INDEX + offset) % n
            ks = _KEY_STATES[idx]
            if ks.is_daily_exhausted():
                continue
            wait = ks.seconds_until_minute_resets()
            if wait < best_wait:
                best_wait = wait
                best_idx = idx

        if best_idx is None:
            raise RuntimeError(
                "All Gemini API keys have reached their daily limit "
                f"({_FREE_TIER_RPD} requests/day).  "
                "Please wait until midnight UTC or add more API keys."
            )

        _KEY_INDEX = best_idx
        wait = max(0.0, _KEY_STATES[best_idx].seconds_until_minute_resets())

    # Outside lock: print countdown and sleep
    if wait > 0:
        print(
            f"\n⏳  Rate limit reached on all keys.  "
            f"Resuming in {wait:.0f} seconds  "
            f"(free-tier limit: {_FREE_TIER_RPM} requests/minute)…"
        )
        for remaining in range(int(wait), 0, -1):
            print(f"\r   Waiting: {remaining:>3}s ", end="", flush=True)
            time.sleep(1)
        print("\r   Resuming now.               ")

    return _KEY_STATES[best_idx]


# ============================================================
# Model Initialisation
# ============================================================

def _get_model(key: str) -> "genai.GenerativeModel":
    genai.configure(api_key=key)
    return genai.GenerativeModel("gemini-2.5-flash")


def _call_gemini(prompt: str) -> str:
    """
    Low-level wrapper — call Gemini with automatic key rotation and
    rate-limit handling.

    Strategy:
    1. Pick a key that has minute capacity (waits if needed).
    2. Make the call; record it against the key.
    3. On HTTP 429 (quota) from the API, mark the key as minute-exhausted
       by burning its counter to the limit, then retry on another key.
    """
    _ensure_pool()
    last_exc = None

    for _attempt in range(len(_KEY_STATES) * 2 + 1):
        ks = _next_available_key()
        try:
            model = _get_model(ks.key)
            ks.record_call()
            response = model.generate_content(prompt)
            return response.text.strip()

        except Exception as exc:
            last_exc = exc
            err_str = str(exc).lower()

            # 429 from Gemini: per-minute quota hit on this key
            if "429" in err_str or "quota" in err_str or "rate" in err_str:
                # Artificially fill the minute window so _next_available_key
                # skips this key until its window resets.
                with ks._lock:
                    now = time.time()
                    while len(ks._minute_window) < _FREE_TIER_RPM:
                        ks._minute_window.appendleft(now - 1)  # just inside window
                # Try a different key next iteration
                continue

            # Any other error: re-raise immediately
            raise

    raise RuntimeError(
        f"Gemini call failed after trying all keys.  Last error: {last_exc}"
    )


def get_rate_limit_status() -> str:
    """
    Returns a human-readable summary of current usage for all configured keys.
    Useful for displaying in a UI or notebook.
    """
    _ensure_pool()
    lines = ["Gemini API key usage:"]
    for i, ks in enumerate(_KEY_STATES, 1):
        exhausted = ""
        if ks.is_daily_exhausted():
            exhausted = "  ⛔ DAILY LIMIT REACHED"
        elif ks.is_minute_exhausted():
            wait = ks.seconds_until_minute_resets()
            exhausted = f"  ⏳ minute limit — resets in {wait:.0f}s"
        lines.append(f"  Key {i}: {ks.status_str()}{exhausted}")
    return "\n".join(lines)


# ============================================================
# 1. Forecast Mode Detection  (all columns vs single column)
# ============================================================

def detect_forecast_mode(user_query: str, column_names: list) -> dict:
    """
    Determines whether the user wants to forecast all columns
    or a specific single column.

    Returns:
        {
            "mode": "all" | "single" | "unclear",
            "suggested_column": str | None,
            "confidence": "high" | "medium" | "low"
        }
    """

    columns_str = ", ".join(column_names)

    prompt = f"""
You are a time series forecasting assistant. A user has provided a query and a dataset
with the following numeric columns (excluding the date column):

Columns: {columns_str}

User Query: "{user_query}"

Your task is to decide:
1. Does the user want to forecast ALL columns, or ONE specific column?
2. If one column, which column from the list best matches their intent?

Rules:
- If the query mentions "all", "every", "each column", or doesn't mention any specific column → mode = "all"
- If the query clearly mentions a column name or concept → mode = "single", suggest the best matching column
- If it is truly ambiguous → mode = "unclear"

Respond ONLY with a JSON object like:
{{
  "mode": "single",
  "suggested_column": "Thailand Dishwasher Volume",
  "confidence": "high"
}}
or
{{
  "mode": "all",
  "suggested_column": null,
  "confidence": "high"
}}
"""

    try:
        raw = _call_gemini(prompt)
        # Strip markdown code fences if present
        raw = re.sub(r"```(?:json)?", "", raw).strip().strip("`").strip()
        result = json.loads(raw)
        return result
    except Exception:
        return {
            "mode": "unclear",
            "suggested_column": None,
            "confidence": "low"
        }


# ============================================================
# 2. Column Identification from Query
# ============================================================

def identify_column_from_query(user_query: str, column_names: list) -> dict:
    """
    Uses Gemini to identify the single best column from a list
    based on the user's natural language query.

    Returns:
        {
            "best_column": str,
            "confidence": "high" | "medium" | "low",
            "reasoning": str
        }
    """

    columns_str = "\n".join(f"  - {c}" for c in column_names)

    prompt = f"""
You are a data analyst assistant helping to map a user's forecast request
to the correct column in a dataset.

Available columns:
{columns_str}

User Query: "{user_query}"

Which single column does the user most likely want to forecast?
Consider synonyms, abbreviations, and partial matches.

Respond ONLY with a JSON object:
{{
  "best_column": "<exact column name from the list>",
  "confidence": "high",
  "reasoning": "Brief explanation"
}}
"""

    try:
        raw = _call_gemini(prompt)
        raw = re.sub(r"```(?:json)?", "", raw).strip().strip("`").strip()
        result = json.loads(raw)
        # Validate that the returned column actually exists
        if result.get("best_column") not in column_names:
            # Find closest match
            query_lower = user_query.lower()
            for col in column_names:
                if any(w in col.lower() for w in query_lower.split()):
                    result["best_column"] = col
                    result["confidence"] = "medium"
                    break
        return result
    except Exception:
        return {
            "best_column": column_names[0] if column_names else None,
            "confidence": "low",
            "reasoning": "Gemini parsing failed — defaulting to first column."
        }


# ============================================================
# 3. Horizon Extraction from Query
# ============================================================

def extract_horizon_from_query(user_query: str, last_date: str, freq: str) -> dict:
    """
    Uses Gemini to extract forecast horizon from natural language.

    Args:
        user_query: Raw user query string
        last_date:  Last available date in dataset (ISO string)
        freq:       Pandas frequency string (e.g. "MS", "M", "W")

    Returns:
        {
            "mode": "steps" | "date" | "unclear",
            "steps": int | None,
            "target_date": str | None,   # ISO format YYYY-MM-DD
            "confidence": "high" | "medium" | "low"
        }
    """

    # Human-readable frequency label
    freq_label = {
        "MS": "monthly (month-start)",
        "M":  "monthly (month-end)",
        "W":  "weekly",
        "D":  "daily",
        "QS": "quarterly (quarter-start)",
        "Q":  "quarterly",
        "A":  "annual",
        "AS": "annual (year-start)",
        "Y":  "annual",
        "YS": "annual (year-start)",
    }.get(freq.split("-")[0].upper(), freq)

    import datetime as _dt
    today_str = _dt.date.today().isoformat()

    prompt = f"""
You are a forecasting assistant. Extract the forecast end date from the user's query.

Context:
  - Dataset last date : {last_date}
  - Today's date      : {today_str}
  - Data frequency    : {freq_label} (code: {freq})

User Query: "{user_query}"

INSTRUCTIONS:

For ALL horizon expressions — both relative and explicit — return mode="date" with
a specific target_date in YYYY-MM-DD format (first day of the target period).
NEVER return mode="steps"; always compute and return an actual calendar date.

Case A — Relative duration ("next 4 months", "2 years", "90 days", "3 quarters", "next quarter"):
  - Compute the actual calendar end date by ADDING the duration to the last dataset date ({last_date}).
  - Day conversions: 7 days = 1 week, 30 days ≈ 1 month, 90 days ≈ 3 months, 365 days = 1 year.
  - Quarter = 3 months.  Year = 12 months.
  - Examples from last_date={last_date}:
      "next 4 months"  → target_date = add 4 months to {last_date}
      "2 years"        → target_date = add 24 months to {last_date}
      "90 days"        → target_date = add 3 months to {last_date}
      "3 quarters"     → target_date = add 9 months to {last_date}
      "next quarter"   → target_date = add 3 months to {last_date}
      "next 6 weeks"   → target_date = add 6 weeks to {last_date}
  - Return mode="date" with the computed target_date.

Case B — Explicit end date ("till Dec 2026", "until July 2030", "by 2028", "end of 2027"):
  - Return mode="date" with that exact target_date.
  - "by 2028" or "end of 2028" → target_date = "2028-12-01".

Case C — No horizon mentioned at all → mode="unclear".

Respond ONLY with a JSON object (no extra text):
{{
  "mode": "date",
  "steps": null,
  "target_date": "2025-04-01",
  "confidence": "high"
}}
or
{{
  "mode": "unclear",
  "steps": null,
  "target_date": null,
  "confidence": "low"
}}
"""

    try:
        raw = _call_gemini(prompt)
        raw = re.sub(r"```(?:json)?", "", raw).strip().strip("`").strip()
        result = json.loads(raw)
        return result
    except Exception:
        return {
            "mode": "unclear",
            "steps": None,
            "target_date": None,
            "confidence": "low"
        }


# ============================================================
# 4. Clarifying Question Generator
# ============================================================

def generate_clarifying_question(
    field: str,
    user_query: str,
    context: dict = None
) -> str:
    """
    Generates a short, friendly clarifying question for a specific field.

    Args:
        field:      "column" | "horizon" | "mode"
        user_query: Original user query
        context:    Optional extra context (e.g. available column names)

    Returns:
        A clarifying question string to show the user.
    """

    context_str = json.dumps(context or {}, indent=2)

    prompt = f"""
You are a friendly forecasting assistant. A user submitted this query:
"{user_query}"

You need to ask a short clarifying question to resolve: "{field}"

Context: {context_str}

Rules:
- Be concise (1-2 sentences max)
- Be friendly and conversational
- If field == "column": ask which column/metric they want to forecast
- If field == "horizon": ask how far ahead they want to forecast
- If field == "mode": ask if they want to forecast all columns or a specific one

Return ONLY the question text, no extra formatting.
"""

    try:
        return _call_gemini(prompt)
    except Exception:
        fallback = {
            "column":  "Which column or metric would you like to forecast?",
            "horizon": "How far ahead would you like to forecast (e.g. 12 months, till Dec 2026)?",
            "mode":    "Would you like to forecast all columns in the dataset, or a specific one?"
        }
        return fallback.get(field, "Could you please clarify your request?")


# ============================================================
# 5. Describe Columns with Gemini (for better UX)
# ============================================================

def describe_columns(column_names: list) -> dict:
    """
    Uses Gemini to produce a short human-readable description
    of each column — helpful for showing the user what's available.

    Returns:
        { "Column Name": "Short description", ... }
    """

    columns_str = "\n".join(f"  - {c}" for c in column_names)

    prompt = f"""
You are a data analyst. Given the following dataset column names, 
provide a brief 1-line description of what each column likely represents.

Columns:
{columns_str}

Respond ONLY with a JSON object:
{{
  "Column Name": "Short description",
  ...
}}
"""

    try:
        raw = _call_gemini(prompt)
        raw = re.sub(r"```(?:json)?", "", raw).strip().strip("`").strip()
        return json.loads(raw)
    except Exception:
        return {col: col for col in column_names}


# ============================================================
# 6. Semantic Column Index  (build once per dataset)
# ============================================================

# Module-level cache keyed on frozenset of column names
_SEMANTIC_INDEX_CACHE: dict = {}


def build_column_semantic_index(column_names: list) -> dict:
    """
    Asks Gemini to analyse ALL column names in one call and build a rich
    semantic index.  Result is cached so the LLM is only called once per
    unique set of columns.

    Returns a dict shaped like:
    {
      "<exact column name>": {
          "entity"   : "thailand",          # country / brand / region
          "category" : "dishwasher",        # product / department
          "metric"   : "volume",            # measurement type
          "tags"     : ["asia", "southeast asia", "fmcg", ...]
      },
      ...
      "_meta": {
          "abbrev_map"     : {"DW": "dishwasher", "IC": "ice cream", ...},
          "entity_context" : {"thailand": ["asia", "southeast asia"], ...}
      }
    }
    """
    cache_key = frozenset(column_names)
    if cache_key in _SEMANTIC_INDEX_CACHE:
        return _SEMANTIC_INDEX_CACHE[cache_key]

    cols_str = "\n".join(f"  {i+1}. {c}" for i, c in enumerate(column_names))

    prompt = f"""You are a data analyst helping to build a semantic index for a time-series dataset.

Here are ALL the numeric column names in the dataset:
{cols_str}

Your tasks:
1. Detect the naming pattern (e.g. "Country - Category - Metric", "Entity_Abbrev_Metric", etc.)
2. For EVERY column, extract:
   - entity   : the country / city / brand / region name (full name, lower-case)
   - category : the product / department / topic (full expanded name, lower-case)
   - metric   : the measurement type (e.g. "volume", "value", "revenue", "units")
   - tags     : list of semantic tags useful for grouping.
     ALWAYS include geographic tags where applicable:
       continent (africa, asia, europe, north america, south america, oceania),
       sub-region (southeast asia, western europe, etc.),
       economic group (emerging market, developed market, etc.)
     Also include product/category tags if useful.
3. Also return a "_meta" key with:
   - abbrev_map     : dict of abbreviation → full name found in the column names
                      (e.g. {{"DW":"dishwasher","IC":"ice cream","VN":"vietnam"}})
                      Infer these from CONTEXT — if all entities are countries and
                      one is "VN", it is almost certainly "Vietnam".
   - entity_context : dict of entity → list of geographic/semantic tags

IMPORTANT rules:
- Return ONLY a JSON object, NO markdown, NO explanation.
- Column names are the EXACT keys from the input list.
- If a field cannot be determined, use null.
- Infer abbreviations intelligently from the full set of column names.

Example output shape (do NOT copy values, infer from your data):
{{
  "France-IC_Ice_cream - Volume": {{"entity":"france","category":"ice cream","metric":"volume","tags":["europe","western europe","fmcg","dairy"]}},
  "Thailand  FE & DW_Dishwash - Volume": {{"entity":"thailand","category":"dishwasher","metric":"volume","tags":["asia","southeast asia","home appliance"]}},
  "_meta": {{
    "abbrev_map": {{"IC":"ice cream","DW":"dishwasher","FE":"fabric enhancement"}},
    "entity_context": {{"france":["europe","western europe"],"thailand":["asia","southeast asia"]}}
  }}
}}
"""

    try:
        raw    = _call_gemini(prompt)
        raw    = re.sub(r"```(?:json)?", "", raw).strip().strip("`").strip()
        result = json.loads(raw)
        _SEMANTIC_INDEX_CACHE[cache_key] = result
        return result
    except Exception:
        # Graceful degradation: return trivial index
        index = {col: {"entity": None, "category": None, "metric": None, "tags": []}
                 for col in column_names}
        index["_meta"] = {"abbrev_map": {}, "entity_context": {}}
        _SEMANTIC_INDEX_CACHE[cache_key] = index
        return index


def select_columns_by_semantics(
    user_query: str,
    column_names: list,
    semantic_index: dict
) -> list:
    """
    Uses Gemini + the pre-built semantic index to select MULTIPLE columns
    matching the user's intent (e.g. "asian countries dishwasher volume",
    "france and germany ice cream", "all european value columns").

    Returns a list of exact column name strings (subset of column_names).
    Falls back to an empty list on failure.
    """

    meta        = semantic_index.get("_meta", {})
    abbrev_map  = meta.get("abbrev_map", {})
    ent_context = meta.get("entity_context", {})

    # Build a normalised lookup so Gemini's slightly-different whitespace
    # (e.g. single-space vs double-space in column names) still matches.
    _norm = lambda s: re.sub(r'\s+', ' ', str(s).strip().lower())
    norm_to_exact = {_norm(c): c for c in column_names}

    # Check if the index has useful tags (i.e. not the trivial fallback)
    has_tags = any(
        bool(semantic_index.get(c, {}).get("tags"))
        for c in column_names
    )

    if has_tags:
        # Rich index available — include tags in prompt
        index_lines = []
        for col in column_names:
            info = semantic_index.get(col, {})
            tags = ", ".join(info.get("tags") or []) or "—"
            index_lines.append(
                f'  "{col}"'
                f' | entity={info.get("entity","?")} '
                f'| category={info.get("category","?")} '
                f'| metric={info.get("metric","?")} '
                f'| tags=[{tags}]'
            )
        index_str   = "\n".join(index_lines)
        abbrev_str  = ", ".join(f"{k}={v}" for k, v in abbrev_map.items()) or "none detected"
        context_str = "; ".join(f"{e}: {', '.join(t)}" for e, t in ent_context.items()) or "none"

        prompt = f"""You are a data analyst. A user wants to forecast MULTIPLE columns from a dataset.

Semantic index of available columns:
{index_str}

Known abbreviations in this dataset: {abbrev_str}
Entity geographic/semantic context: {context_str}

User request: "{user_query}"

Your task:
Select ALL columns that match the user's intent.
- The user may specify a GEOGRAPHIC GROUP (e.g. "asian" → all entities whose tags include "asia")
- The user may specify a METRIC (e.g. "volume" → only columns with metric=volume)
- The user may specify MULTIPLE entities by name (e.g. "france and germany")
- The user may mix these (e.g. "all european countries volume" → europe tag + metric=volume)
- Use the semantic tags, entity names, and context to decide.
- Return an EMPTY LIST only if truly nothing matches.

Respond ONLY with a JSON array of EXACT column name strings from the list above.
Example: ["France-IC_Ice_cream - Volume", "Germany-IC_Ice_cream - Volume"]
"""
    else:
        # Trivial / empty index — use a direct prompt working from column names alone.
        # Gemini can still infer geography / product from the names themselves.
        cols_str = "\n".join(f'  "{c}"' for c in column_names)
        prompt = f"""You are a data analyst. A user wants to forecast MULTIPLE columns from a dataset.

Available columns (exact names):
{cols_str}

User request: "{user_query}"

Your task:
Select ALL columns that match the user's intent.
- Use your knowledge of geography, product names, and abbreviations to interpret both
  the column names AND the user's request.
- For example: "european countries" → match columns whose entity is a European country
  (France, Germany, Spain, Italy, UK, Netherlands, etc.)
- "asian countries" → match columns whose entity is an Asian country
  (Thailand, Vietnam, China, Japan, South Korea, India, etc.)
- "volume" → only columns whose name suggests a volume metric
- Return an EMPTY LIST only if truly nothing matches.

Respond ONLY with a JSON array of EXACT column name strings from the list above.
Example: ["France-IC_Ice_cream - Volume", "Germany-IC_Ice_cream - Volume"]
"""

    try:
        raw    = _call_gemini(prompt)
        raw    = re.sub(r"```(?:json)?", "", raw).strip().strip("`").strip()
        result = json.loads(raw)
        if isinstance(result, list):
            matched = []
            for r in result:
                if r in column_names:                  # exact match first
                    matched.append(r)
                elif _norm(r) in norm_to_exact:        # normalised fallback
                    matched.append(norm_to_exact[_norm(r)])
            return matched
        return []
    except Exception as e:
        # Surface the error so callers can show it to the user
        raise RuntimeError(f"select_columns_by_semantics failed: {e}") from e


# ============================================================
# 7. Full Intent Interpretation (single-shot)
# ============================================================

def interpret_full_intent(
    user_query: str,
    column_names: list,
    last_date: str,
    freq: str
) -> dict:
    """
    Single Gemini call that reads the entire user query and extracts
    all forecast parameters at once:
        - forecast_mode   (single / multi / all)
        - target_column   (exact column name, or null)  — for single mode
        - target_columns  (list of exact column names)  — for multi mode
        - include_ci      (true / false / null)
        - horizon_mode    (steps / date / unclear)
        - steps           (integer, or null)
        - target_date     (ISO string, or null)

    Returns a dict with the above keys plus 'confidence'.
    """

    freq_map = {
        "MS": "monthly (month-start)", "M": "monthly (month-end)",
        "W":  "weekly", "D": "daily", "Q": "quarterly",
        "A":  "annual", "Y": "annual"
    }
    freq_label   = freq_map.get(freq, freq)
    columns_str  = "\n".join(f"  - {c}" for c in column_names)

    prompt = f"""You are a time series forecasting assistant. A user submitted the query below
to a forecasting system. Extract ALL of their intent in one pass.

Dataset info:
  - Last available date : {last_date}
  - Data frequency      : {freq_label}
  - Available numeric columns:
{columns_str}

User Query: "{user_query}"

Rules you MUST follow:
1. forecast_mode — choose ONE of: "single", "multi", "all"
   - "all"    : user explicitly says "all", "every column", "each column", "everything"
                with no specific entity/metric restriction.
   - "multi"  : user mentions MULTIPLE specific entities or a GROUP (e.g. "asian countries",
                "france and germany", "european markets", "all dishwasher columns").
                Also use "multi" when the user says "all X" where X is a category/region,
                not literally all columns.
   - "single" : user names ONE specific country, product, brand, or metric.
   - NEVER return "unclear". Default to "single" when truly uncertain.
2. target_column  (for single mode only):
   - Best matching EXACT column name from the list, or null.
   - Abbreviations: DW=Dishwasher, IC=Ice Cream, FE=Fabric Enhancement, FC=Fabric Cleaning.
3. target_columns (for multi mode only):
   - List of EXACT column name strings from the list that match the user's group/filter.
   - E.g. for "asian dishwasher volume" include every column whose entity is an Asian country
     AND whose category is dishwasher AND metric is volume.
   - Return [] if you cannot identify the group.
4. include_ci: true / false / null (null if not mentioned).
5. horizon_mode: "steps", "date", or "unclear".
6. steps: integer (years→×12, quarters→×3). Null if not applicable.
7. target_date: ISO "YYYY-MM-DD" or null.

Respond ONLY with a JSON object — no markdown, no explanation:
{{
  "forecast_mode"  : "single",
  "target_column"  : "France - Ice Cream Volume",
  "target_columns" : [],
  "include_ci"     : null,
  "horizon_mode"   : "date",
  "steps"          : null,
  "target_date"    : "2028-12-01",
  "confidence"     : "high"
}}
"""

    try:
        raw    = _call_gemini(prompt)
        raw    = re.sub(r"```(?:json)?", "", raw).strip().strip("`").strip()
        result = json.loads(raw)

        # Ensure required keys exist
        result.setdefault("target_columns", [])

        # Validate single target_column exists in the dataset
        if result.get("target_column") and result["target_column"] not in column_names:
            q_lower = user_query.lower()
            for col in column_names:
                if any(w in col.lower() for w in q_lower.split() if len(w) > 3):
                    result["target_column"] = col
                    result["confidence"]    = "medium"
                    break
            else:
                result["target_column"] = None
                result["confidence"]    = "low"

        # Filter multi target_columns to valid names only
        if result.get("target_columns"):
            result["target_columns"] = [c for c in result["target_columns"]
                                         if c in column_names]

        return result

    except Exception:
        return {
            "forecast_mode"  : "unclear",
            "target_column"  : None,
            "target_columns" : [],
            "include_ci"     : None,
            "horizon_mode"   : "unclear",
            "steps"          : None,
            "target_date"    : None,
            "confidence"     : "low"
        }


# ============================================================
# 8. Missing Value Strategy Suggestion
# ============================================================

def suggest_missing_value_strategy(
    missing_details: dict,
    total_rows: int,
    freq: str
) -> dict:
    """
    Asks Gemini to recommend the best strategy for handling missing values
    given the dataset characteristics.

    Args:
        missing_details:  {col_name: {"count": int, "pct": float}} for columns
                          that have missing values.
        total_rows:       Total number of rows in the dataset.
        freq:             Detected data frequency string (e.g. "MS", "W", "D").

    Returns:
        {
            "strategy"  : one of "interpolate" | "ffill" | "bfill" | "mean" | "zero" | "drop" | "ignore",
            "reasoning" : plain-English explanation suitable for showing to the user
        }
    """
    freq_map = {
        "MS": "monthly (month-start)", "M": "monthly (month-end)",
        "W":  "weekly", "D": "daily", "Q": "quarterly",
        "A":  "annual", "Y": "annual"
    }
    freq_label = freq_map.get(freq, freq or "unknown")

    # Build a readable summary
    col_lines = []
    for col, info in missing_details.items():
        col_lines.append(f"  - {col}: {info['count']} missing ({info['pct']}%)")
    cols_summary = "\n".join(col_lines)

    prompt = f"""You are a senior data scientist advising on how to handle missing values
in a time series dataset before running a forecast model.

Dataset characteristics:
  - Total rows      : {total_rows}
  - Data frequency  : {freq_label}

Columns with missing values:
{cols_summary}

Available strategies (choose EXACTLY ONE):
  - interpolate : Linear interpolation — fills interior gaps by estimating values
                  along the straight line between neighbouring known values.
                  Best for continuous, trend-driven or seasonal series.
  - ffill       : Forward fill — repeats the last known value until the next.
                  Best for series where values change in steps (not smoothly).
  - bfill       : Backward fill — fills from the next known value backwards.
                  Rarely preferred; use when gaps are at the start of the series.
  - mean        : Replace missing values with the column mean.
                  Reasonable when gaps are small and the series has no strong trend.
  - zero        : Replace missing values with zero.
                  Only appropriate when missing genuinely means "no activity".
  - drop        : Drop rows that contain any missing values.
                  Only safe when very few rows are affected and data is abundant.
  - ignore      : Leave missing values as NaN.
                  Only if the forecasting model can handle NaNs natively.

Guidelines:
1. If > 20% of any column is missing, do NOT recommend "drop".
2. For monthly / quarterly data with a clear trend, prefer "interpolate".
3. For sparse / transactional data where missing = no event, consider "zero".
4. Keep reasoning concise (2-3 sentences) and non-technical.

Respond ONLY with a JSON object — no markdown:
{{
  "strategy"  : "interpolate",
  "reasoning" : "Your 2-3 sentence explanation here."
}}
"""

    try:
        raw = _call_gemini(prompt)
        raw = re.sub(r"```(?:json)?", "", raw).strip().strip("`").strip()
        result = json.loads(raw)
        # Validate strategy value
        valid = {"interpolate", "ffill", "bfill", "mean", "zero", "drop", "ignore"}
        if result.get("strategy") not in valid:
            result["strategy"] = "interpolate"
        return result
    except Exception:
        return {
            "strategy"  : "interpolate",
            "reasoning" : "Could not reach AI for a recommendation. "
                          "Defaulting to linear interpolation, which works well for most "
                          "continuous time series with interior gaps."
        }
