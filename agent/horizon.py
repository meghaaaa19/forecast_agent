import re
import pandas as pd

try:
    from agent.gemini_interpreter import extract_horizon_from_query as _gemini_horizon
    _GEMINI_AVAILABLE = True
except Exception:
    _GEMINI_AVAILABLE = False


def parse_horizon_from_query(query: str, last_date=None, freq: str = "MS") -> dict:
    """
    Extracts forecast horizon from user query and returns frequency-correct steps.

    Primary:  Gemini AI (if available and last_date provided) — returns a computed
              target_date for both relative durations ("4 months", "90 days") and
              explicit dates ("till Dec 2028").  Python then converts to steps
              using compute_horizon_from_date so the count is always correct for
              the actual data frequency (e.g. "4 months" at QS = 1 step, not 4).
    Fallback: Regex patterns with the same date→steps conversion.

    Always returns mode="steps" so downstream code never needs to branch on "date".
    The optional "target_date" key is preserved for display purposes only.
    """

    ref = pd.to_datetime(last_date) if last_date is not None else None

    def _date_to_steps(target_date_raw) -> int:
        """Convert a target date to freq-correct step count (min 1)."""
        td = pd.to_datetime(target_date_raw)
        if ref is None:
            return 12  # can't compute without reference
        try:
            steps = compute_horizon_from_date(ref, td, freq)
            return max(1, steps)   # always at least 1 forward step
        except Exception:
            return 12

    # -------------------------
    # Try Gemini first
    # -------------------------
    if _GEMINI_AVAILABLE and ref is not None:
        try:
            last_str = ref.strftime("%Y-%m-%d")
            result = _gemini_horizon(query, last_str, freq)
            mode = result.get("mode")
            # Only accept mode="date" from Gemini; mode="steps" means Gemini tried
            # to pre-multiply steps itself which ignores actual data frequency.
            if mode == "date" and result.get("target_date"):
                target_dt = pd.to_datetime(result["target_date"])
                steps = _date_to_steps(target_dt)
                return {
                    "mode": "steps",
                    "steps": steps,
                    "target_date": target_dt,   # kept for display
                }
        except Exception:
            pass

    # -------------------------
    # Regex fallback
    # -------------------------
    regex_result = _regex_parse_horizon(query, last_date=last_date, freq=freq)
    if regex_result["mode"] is not None:
        return regex_result

    # -------------------------
    # Hard default: 12 steps
    # -------------------------
    return {
        "mode": "steps",
        "steps": 12,
        "target_date": None,
        "_defaulted": True   # flag so callers can log this
    }


def _regex_parse_horizon(query: str, last_date=None, freq: str = "MS") -> dict:
    """
    Extracts forecast horizon from user query using regex.

    - Relative durations ("2 years", "6 months", "90 days"):
        Computed from last_date using compute_horizon_from_date so the step
        count is correct for any data frequency.  Returns mode="steps".
    - Explicit target dates ("till Dec 2028", "until July 2030"):
        Returns mode="date" so the confirmation label reads "until Dec 2028".
    """

    query = query.lower()

    # -------------------------
    # Pattern 1a: "next quarter" / "next month" / "next year" / "next week"
    # (singular unit with no leading digit — treat as N=1)
    # -------------------------
    match_singular = re.search(
        r"(?:^|\s)next\s+(month|week|year|quarter)(?:\s|$)",
        query
    )
    if match_singular:
        unit = match_singular.group(1)
        n    = 1
        if last_date is not None:
            ref = pd.Timestamp(last_date)
            if unit == "year":
                target = ref + pd.DateOffset(years=1)
            elif unit == "quarter":
                target = ref + pd.DateOffset(months=3)
            elif unit == "month":
                target = ref + pd.DateOffset(months=1)
            else:  # week
                target = ref + pd.DateOffset(weeks=1)
            try:
                steps = compute_horizon_from_date(ref, target, freq)
            except Exception:
                steps = {"year": 12, "quarter": 3, "month": 1, "week": 1}[unit]
            return {"mode": "steps", "steps": max(1, steps), "target_date": None}
        # No last_date fallback
        steps = {"year": 12, "quarter": 3, "month": 1, "week": 1}[unit]
        return {"mode": "steps", "steps": steps, "target_date": None}

    # -------------------------
    # Pattern 1b: relative duration  (next N unit | N unit ahead/forward/from now)
    # -------------------------
    match_steps = re.search(
        r"(?:next\s+|for\s+)?(\d+)\s+"
        r"(month|months|week|weeks|day|days|year|years|quarter|quarters)"
        r"(?:\s+(?:ahead|forward|from\s+now))?",
        query
    )

    if match_steps:
        n    = int(match_steps.group(1))
        unit = match_steps.group(2)

        if last_date is not None:
            # Compute exact target date from dataset's last date
            ref = pd.Timestamp(last_date)
            if unit in ("year", "years"):
                target = ref + pd.DateOffset(years=n)
            elif unit in ("quarter", "quarters"):
                target = ref + pd.DateOffset(months=n * 3)
            elif unit in ("month", "months"):
                target = ref + pd.DateOffset(months=n)
            elif unit in ("week", "weeks"):
                target = ref + pd.DateOffset(weeks=n)
            else:  # day / days
                target = ref + pd.DateOffset(days=n)

            # Convert to freq-correct step count
            try:
                steps = compute_horizon_from_date(ref, target, freq)
            except Exception:
                steps = n  # bare fallback
            return {
                "mode": "steps",
                "steps": max(1, steps),
                "target_date": None
            }

        # No last_date — convert everything to months, then scale by frequency
        # Natural unit → decimal months conversion
        unit_to_months = {
            "year": 12, "years": 12,
            "quarter": 3, "quarters": 3,
            "month": 1, "months": 1,
            "week": 0.25, "weeks": 0.25,   # 1 week ≈ 0.25 months
            "day": 1/30, "days": 1/30,      # 1 day ≈ 1/30 month  (90 days → 3 months)
        }
        # Freq → steps per month
        freq_base = freq.split("-")[0].upper()
        steps_per_month = {
            "MS": 1, "M": 1,
            "QS": 1/3, "Q": 1/3,
            "W": 4, "WS": 4,
            "D": 30,
            "AS": 1/12, "A": 1/12, "YS": 1/12, "Y": 1/12,
        }.get(freq_base, 1)

        total_months = n * unit_to_months.get(unit, 1)
        raw_steps    = total_months * steps_per_month
        steps        = max(1, round(raw_steps))   # at least 1 step
        return {
            "mode": "steps",
            "steps": steps,
            "target_date": None
        }

    # -------------------------
    # Pattern 2: target-date keywords
    # -------------------------
    match_till = re.search(
        r"(?:till|until|through|by|up\s+to|to)\s+([A-Za-z0-9 ,]+?)(?:\s*$|[.!?])",
        query
    )

    if match_till:
        date_part = match_till.group(1).strip()
        try:
            parsed_date = pd.to_datetime(date_part, errors="raise")
            return {
                "mode": "date",
                "steps": None,
                "target_date": parsed_date
            }
        except Exception:
            pass

    # -------------------------
    # Pattern 3: bare year (e.g. "2028", "end of 2030")
    # -------------------------
    match_year = re.search(r"\b(20[2-9]\d)\b", query)
    if match_year:
        try:
            parsed_date = pd.to_datetime(f"Dec {match_year.group(1)}", errors="raise")
            return {
                "mode": "date",
                "steps": None,
                "target_date": parsed_date
            }
        except Exception:
            pass

    return {
        "mode": None,
        "steps": None,
        "target_date": None
    }

def compute_horizon_from_date(last_date: pd.Timestamp,
                               target_date: pd.Timestamp,
                               freq: str) -> int:
    """
    Converts target date into forecast steps.
    Automatically aligns target_date to frequency.
    """

    # Align target date to frequency
    if freq.startswith("M"):
        target_date = target_date.to_period("M").to_timestamp(how="start")

    if freq.startswith("W"):
        target_date = target_date.to_period("W").to_timestamp()

    if target_date <= last_date:
        raise ValueError("Target date must be after last available date.")

    future_range = pd.date_range(
        start=last_date,
        end=target_date,
        freq=freq
    )

    steps = len(future_range) - 1
    return steps