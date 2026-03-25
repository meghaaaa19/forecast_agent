import re
import pandas as pd
from rapidfuzz import fuzz, distance as fuzz_distance
from typing import Dict, List

try:
    from agent.gemini_interpreter import identify_column_from_query
    _GEMINI_AVAILABLE = True
except Exception:
    _GEMINI_AVAILABLE = False


# =====================================================
# CONFIGURATION
# =====================================================

STOPWORDS = {
    "forecast", "predict", "projection", "show", "give",
    "next", "for", "the", "of", "in", "to", "till",
    "until", "from", "a", "an", "me", "i", "want", "need",
    "please", "get", "run", "generate", "create", "see"
}

# Month names and ordinal suffixes — never part of a column name
_MONTHS = {
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "oct", "nov", "dec"
}

# Horizon keywords that appear before dates/steps
_HORIZON_KEYWORDS = {
    "till", "until", "through", "by", "up", "next",
    "ahead", "forward", "steps", "months", "weeks", "years",
    "quarters", "days"
}

# Abbreviation expansion map — applied to column tokens before scoring.
# Keys are the short forms that appear in column names; values are the
# expanded terms that a user might type in natural language.
ABBREV_MAP: Dict[str, str] = {
    # product / category abbreviations
    "dw":   "dishwasher",
    "ic":   "ice cream",
    "fe":   "fabric enhancement",
    "fc":   "fabric cleaning",
    "hc":   "hair care",
    "sc":   "skin care",
    "bc":   "body care",
    "oc":   "oral care",
    "bb":   "baby",
    "hw":   "homeware",
    "fs":   "food service",
    "fmcg": "consumer goods",
    # common metric suffixes
    "vol":  "volume",
    "val":  "value",
    "rev":  "revenue",
    "qty":  "quantity",
}


# =====================================================
# TEXT NORMALIZATION & ABBREVIATION EXPANSION
# =====================================================

def normalize_text(text: str) -> str:
    """Lowercase, replace separators with spaces, collapse whitespace."""
    text = str(text).lower().strip()
    text = re.sub(r"[_\-/\\|]", " ", text)   # treat separators as spaces
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def expand_abbreviations(text: str) -> str:
    """
    Expand known short-form tokens (from ABBREV_MAP) found in `text`.
    Applied to column names so that e.g. 'dw' becomes 'dishwasher'
    before scoring against user queries.
    """
    tokens = text.split()
    expanded = []
    for tok in tokens:
        expanded.append(ABBREV_MAP.get(tok, tok))
    return " ".join(expanded)


def normalize_and_expand(text: str) -> str:
    """Full pipeline: normalize → expand abbreviations."""
    return expand_abbreviations(normalize_text(text))


def strip_horizon(query: str) -> str:
    """
    Remove horizon/date fragments from a query before column scoring
    so that 'july', '2030', 'next', '12' etc. don't pollute token sets.

    Removes:
      - 'till/until/through/by ... <end>'  (date tail)
      - 'next N months/weeks/years'
      - standalone 4-digit years (20xx)
      - month names and their abbreviations
      - bare step counts that follow horizon keywords
    """
    q = query.lower()

    # Remove everything after a horizon anchor word
    q = re.sub(r'\b(till|until|through|by|up\s+to)\b.*$', '', q)

    # Remove "next N unit" or "N unit ahead/forward"
    q = re.sub(r'\bnext\s+\d+\s+\w+', '', q)
    q = re.sub(r'\d+\s+(months?|weeks?|years?|quarters?|days?)\s*(ahead|forward)?', '', q)

    # Remove bare 4-digit years (2020-2099)
    q = re.sub(r'\b20[2-9]\d\b', '', q)

    # Remove month names
    month_pattern = r'\b(' + '|'.join(_MONTHS) + r')\b'
    q = re.sub(month_pattern, '', q)

    # Collapse whitespace
    q = re.sub(r'\s+', ' ', q).strip()
    return q


def tokenize(text: str) -> List[str]:
    """Normalize + tokenize + remove stopwords."""
    normalized = normalize_text(text)
    tokens = normalized.split()
    return [t for t in tokens if t not in STOPWORDS]


# =====================================================
# SCORING LOGIC
# =====================================================

def score_column(query: str, column: str) -> Dict:
    """
    Multi-signal scorer between a user query and a column name.

    Priority order (mirrors the select_best_column pipeline):
      1. Exact match after full normalization + abbrev expansion
      2. Containment (all query tokens found inside expanded column)
      3. Token sort ratio  (handles word-order differences)
      4. Token set ratio   (handles subset/superset queries)
      5. WRatio            (general catch-all)
      6. Query-token coverage (proportion of query tokens matched)
    """

    norm_query     = normalize_and_expand(strip_horizon(query))
    norm_col       = normalize_and_expand(column)
    # Native = normalized only (no abbreviation expansion) — used as Lev tiebreaker
    native_col     = normalize_text(column)

    query_tokens  = [t for t in norm_query.split()  if t not in STOPWORDS]
    column_tokens = [t for t in norm_col.split()    if t not in STOPWORDS]
    native_col_tokens = [t for t in native_col.split() if t not in STOPWORDS]

    if not column_tokens:
        return {"final_score": 0, "details": {}}

    query_set  = set(query_tokens)
    column_set = set(column_tokens)

    # --------------------------------------------------
    # 1. Exact match
    # --------------------------------------------------
    exact = int(" ".join(sorted(query_tokens)) == " ".join(sorted(column_tokens)))

    # --------------------------------------------------
    # 2. Containment — all query tokens present in column
    # --------------------------------------------------
    containment = int(query_set.issubset(column_set)) if query_set else 0

    # --------------------------------------------------
    # 3. Token sort ratio  (order-invariant similarity)
    # --------------------------------------------------
    token_sort = fuzz.token_sort_ratio(norm_query, norm_col) / 100

    # --------------------------------------------------
    # 4. Token set ratio   (subset-tolerant similarity)
    # --------------------------------------------------
    token_set_r = fuzz.token_set_ratio(norm_query, norm_col) / 100

    # --------------------------------------------------
    # 5. WRatio            (general best-effort)
    # --------------------------------------------------
    wratio = fuzz.WRatio(norm_query, norm_col) / 100

    # --------------------------------------------------
    # 6. Per-token Levenshtein — expanded column tokens
    #    Best match for each query token against expanded column.
    #    Catches near-matches after abbreviation expansion.
    # --------------------------------------------------
    lev_expanded = 0.0
    if query_tokens and column_tokens:
        scores = []
        for qt in query_tokens:
            best = max(
                fuzz_distance.Levenshtein.normalized_similarity(qt, ct)
                for ct in column_tokens
            )
            scores.append(best)
        lev_expanded = sum(scores) / len(scores)

    # --------------------------------------------------
    # 7. Per-token Levenshtein — NATIVE column tokens (no expansion)
    #    Key tiebreaker: "dishwash" scores 0.9 vs "dishwasher",
    #    but "fabric"/"enhanc" score ~0.1 — separates combined-category
    #    columns (FE & DW) from the dedicated product column (Dishwash).
    # --------------------------------------------------
    lev_native = 0.0
    if query_tokens and native_col_tokens:
        scores = []
        for qt in query_tokens:
            best = max(
                fuzz_distance.Levenshtein.normalized_similarity(qt, ct)
                for ct in native_col_tokens
            )
            scores.append(best)
        lev_native = sum(scores) / len(scores)

    fuzzy_best = max(token_sort, token_set_r, wratio)

    # --------------------------------------------------
    # 8. Query-token coverage  (against expanded tokens)
    # --------------------------------------------------
    overlap        = len(query_set & column_set)
    query_coverage = overlap / len(query_set) if query_set else 0

    # --------------------------------------------------
    # Weighted final score (0-100)
    # Weights:  exact(30) + containment(15) + fuzzy(15)
    #           + lev_expanded(15) + lev_native(20) + coverage(5)
    # lev_native gets the highest weight after exact so the dedicated
    # product column beats combined-category columns on native token match.
    # --------------------------------------------------
    final_score = (
        30 * exact          +
        15 * containment    +
        15 * fuzzy_best     +
        15 * lev_expanded   +
        20 * lev_native     +
         5 * query_coverage
    )

    return {
        "final_score": round(final_score, 4),
        "details": {
            "exact":         exact,
            "containment":   containment,
            "token_sort":    round(token_sort,    4),
            "token_set":     round(token_set_r,   4),
            "wratio":        round(wratio,         4),
            "lev_expanded":  round(lev_expanded,   4),
            "lev_native":    round(lev_native,     4),
            "query_coverage":round(query_coverage, 4),
        }
    }


# =====================================================
# MAIN INTENT MAPPER
# =====================================================

def select_best_column(
    query: str,
    df: pd.DataFrame,
    min_confidence: float = 40,
    gemini_fallback_threshold: float = 55   # use Gemini when fuzzy score < this
) -> Dict:
    """
    Select best numeric column for forecasting.

    Pipeline (in order):
      1. Normalize query + column names, expand abbreviations
      2. Exact match check
      3. Containment match check
      4. Token sort ratio
      5. Token set ratio
      6. WRatio
      → Pick best fuzzy winner; if score >= gemini_fallback_threshold → done
      7. Gemini AI fallback (only when fuzzy is uncertain)

    Returns:
        { best_column, confidence, breakdown_table, all_scores, method }
    """

    # ── 1. Numeric columns only ──────────────────────────────────────────
    numeric_columns = [
        col for col in df.columns
        if pd.api.types.is_numeric_dtype(df[col])
    ]
    if not numeric_columns:
        raise ValueError("No numeric columns found for forecasting.")

    # ── 2-6. Syntactic / fuzzy scoring ───────────────────────────────────
    scoring_results = []
    for col in numeric_columns:
        result = score_column(query, col)
        scoring_results.append({
            "column":         col,
            "score":          result["final_score"],
            **result["details"]
        })

    score_df = (
        pd.DataFrame(scoring_results)
        .sort_values(by="score", ascending=False)
        .reset_index(drop=True)
    )

    best_row    = score_df.iloc[0]
    best_column = best_row["column"]
    best_score  = best_row["score"]

    # ── 7. Gemini fallback — only when fuzzy is uncertain ────────────────
    if best_score < gemini_fallback_threshold and _GEMINI_AVAILABLE:
        try:
            gemini_result  = identify_column_from_query(query, numeric_columns)
            gem_col        = gemini_result.get("best_column")
            gem_conf_label = gemini_result.get("confidence", "low")

            if gem_col and gem_col in numeric_columns:
                conf_map = {"high": 90.0, "medium": 70.0, "low": 50.0}
                return {
                    "best_column":       gem_col,
                    "confidence":        conf_map.get(gem_conf_label, 50.0),
                    "breakdown_table":   score_df,
                    "all_scores":        dict(zip(score_df["column"], score_df["score"])),
                    "method":            "gemini",
                    "gemini_reasoning":  gemini_result.get("reasoning", "")
                }
        except Exception:
            pass  # Gemini unavailable — stick with best fuzzy result

    # ── Confidence safety gate ───────────────────────────────────────────
    if best_score < min_confidence:
        raise ValueError(
            f"No confident column match found.\n"
            f"Best candidate '{best_column}' scored {best_score:.2f}.\n"
            f"Try being more specific (e.g. include the country or metric name)."
        )

    return {
        "best_column":     best_column,
        "confidence":      round(best_score, 2),
        "breakdown_table": score_df,
        "all_scores":      dict(zip(score_df["column"], score_df["score"])),
        "method":          "fuzzy"
    }