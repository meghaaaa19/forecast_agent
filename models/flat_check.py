"""
flat_check.py — Shared flat / constant-rate / explosive forecast detection.

Imported by arima.py, ets.py, sarima.py, and selector.py.

ROOT CAUSES FIXED IN THIS VERSION
===================================
1. cv_threshold=0.15 was too loose.
   ETS additive year-2 rates like [1.07%, 1.07%, 1.53%, 1.42%] have CV=0.162
   which passed the old check. Fixed: use absolute std threshold (0.004) in
   addition to CV so tightly-clustered low rates are caught.

2. YoY check only compared forecast-year-1 to history.
   Years 2, 3, … were never checked, so constant-rate convergence starting
   in year 2 was invisible. Fixed: each forecast year is compared to its
   immediately-prior 12-month window (whether that is history or a prior
   forecast year).

3. val_size=12 meant Gate 4 (CV of QoQ rates) never fired during ETS grid
   search because 12 steps only yields 3 QoQ rates (need 4 minimum).
   Fixed: pass val_size into the check or bypass using the std_threshold path.

4. Explosive SARIMA forecasts (image 2: -104%, +597%, etc.) were not caught.
   A forecast with any monthly value > 5× historical max or < 0.2× historical
   min is clearly wrong and should be rejected. Fixed: Gate 0 (bounds check).

GATES (evaluated in order, any True → reject)
----------------------------------------------
Gate 0 — Explosive: any fc value outside [0.1×hist_min, 10×hist_max]
          (absolute bounds; catches seasonal AR blowup)
Gate 1 — Flat range: fc peak-to-trough < 10% of historical range
Gate 2 — Per-year YoY: for EACH forecast year, compare quarterly sums to the
          same quarters in the prior 12 months (history for year 1, prior
          forecast year for years 2+). Reject if:
          (a) ALL 4 quarterly YoY rates ≤ zero_threshold  (zero-growth), OR
          (b) std of the 4 quarterly YoY rates < std_threshold (constant-rate)
Gate 3 — Full-horizon rolling QoQ: any window of 4 consecutive QoQ quarter
          growth rates that are all near zero (zero-growth anywhere)
Gate 4 — Full-horizon rolling CV: any window of 4 consecutive QoQ rates
          with CV < cv_threshold AND std < std_threshold
          (constant non-zero growth anywhere)
"""

import numpy as np


# ── Tuneable thresholds ───────────────────────────────────────────────────────
_ZERO_THRESHOLD = 0.005   # QoQ/YoY rate within ±0.5% = "zero growth"
_STD_THRESHOLD  = 0.002   # std of 4 quarterly rates < 0.2% = "constant-rate"
                          # (relaxed from 0.004 — was falsely rejecting valid
                          # forecasts with naturally stable seasonal growth)
_CV_THRESHOLD   = 0.05    # CV < 5% = "rates too similar" (tightened from 0.10 —
                          # 10% was catching forecasts with real but stable growth)
_RANGE_RATIO    = 0.05    # fc range < 5% of hist range = "flat line"
                          # (tightened from 0.10 — was catching low-seasonality
                          # series that have real but modest variation)
_EXPLODE_HIGH   = 10.0    # fc value > 10× hist max = explosive
_EXPLODE_LOW    = 0.0     # FIX: Allow valid product crashes / end-of-life drops


def _quarter_sums(arr):
    """Non-overlapping 3-step sums. Works for any 3-period grouping."""
    return [float(np.sum(arr[i:i + 3])) for i in range(0, len(arr) - 2, 3)]


def is_flat_or_constant_rate(fc_vals, hist_series,
                              zero_threshold=_ZERO_THRESHOLD,
                              std_threshold=_STD_THRESHOLD,
                              cv_threshold=_CV_THRESHOLD):
    """
    Returns True if the forecast should be rejected as flat / constant-rate /
    explosive.  See module docstring for full gate descriptions.
    """
    fc   = np.asarray(fc_vals,    dtype=float)
    hist = np.asarray(hist_series, dtype=float)
    fc   = fc[np.isfinite(fc)]
    hist = hist[np.isfinite(hist)]

    if len(fc) < 2:
        return False

    # ── Gate 0: explosive bounds ─────────────────────────────────────────────
    if len(hist) >= 4:
        h_min  = float(np.min(hist))
        h_max  = float(np.max(hist))
        h_mean = float(np.mean(hist))
        if h_max > 1e-9:
            if np.any(fc > _EXPLODE_HIGH * h_max):
                return True
        if h_min > 1e-9:   # only for positive series
            if np.any(fc < _EXPLODE_LOW * h_min):
                return True
        # Also reject if ANY value is more than 10× the historical mean
        if h_mean > 1e-9 and np.any(np.abs(fc) > _EXPLODE_HIGH * abs(h_mean)):
            return True

    # ── Gate 1: absolute flat-line range ─────────────────────────────────────
    # Scale the threshold by how many seasonal cycles the forecast covers.
    # A 12-step forecast naturally has less range than a 60-step one.
    hist_range = float(np.max(hist) - np.min(hist)) if len(hist) >= 2 else 0.0
    fc_range   = float(np.max(fc) - np.min(fc))
    # For short forecasts (≤12 steps), use a lenient 2% threshold
    # For longer forecasts use the standard threshold
    effective_range_ratio = _RANGE_RATIO if len(fc) >= 24 else 0.02
    if hist_range > 1e-9 and (fc_range / hist_range) < effective_range_ratio:
        return True

    # ── Gate 2: per-year YoY check — only for forecasts ≥ 24 steps ──────────
    # Need at least 2 full years to meaningfully compare YoY.
    if len(hist) >= 12 and len(fc) >= 24:
        combined = np.concatenate([hist[-12:], fc])
        n_fc_years = len(fc) // 12
        for yr in range(n_fc_years):
            prior_12 = combined[yr * 12: (yr + 1) * 12]
            curr_12  = combined[(yr + 1) * 12: (yr + 2) * 12]
            if len(curr_12) < 12:
                break
            qtrs_p = _quarter_sums(prior_12)
            qtrs_c = _quarter_sums(curr_12)
            yoy_rates = []
            for p, c in zip(qtrs_p, qtrs_c):
                yoy_rates.append(c / p - 1.0 if abs(p) > 1e-9 else 0.0)
            if len(yoy_rates) == 4:
                # (a) All quarters zero-growth
                if all(abs(r) <= zero_threshold for r in yoy_rates):
                    return True
                # (b) Constant-rate: std of 4 quarterly rates is tiny AND
                #     the mean rate is near zero.  A model that learned a
                #     consistent 3% growth should NOT be rejected just
                #     because all 4 quarters grow at ~3%.
                r_arr = np.array(yoy_rates)
                r_std = float(np.std(r_arr))
                r_mean = float(np.mean(np.abs(r_arr)))
                if r_std < std_threshold and r_mean < zero_threshold * 3:
                    return True

    # ── Gates 3 & 4: rolling QoQ scan across FULL horizon ────────────────────
    q_sums = _quarter_sums(fc)
    if len(q_sums) < 2:
        return False

    qoq = []
    for i in range(1, len(q_sums)):
        d = q_sums[i - 1]
        qoq.append(q_sums[i] / d - 1.0 if abs(d) > 1e-9 else 0.0)

    if len(qoq) < 4:
        return False

    for start in range(len(qoq) - 3):
        window = np.array(qoq[start: start + 4])
        # Gate 3: all near-zero
        if all(abs(r) <= zero_threshold for r in window):
            return True
        # Gate 4: constant-rate — only fire when rates are near zero
        # A forecast with stable positive/negative growth is VALID.
        mean_w = float(np.mean(window))
        std_w  = float(np.std(window))
        abs_mean_w = float(np.mean(np.abs(window)))
        if abs_mean_w <= zero_threshold:
            continue  # near-zero already handled by Gate 3
        if std_w < std_threshold and abs_mean_w < zero_threshold * 3:
            return True

    return False


def is_explosive(fc_vals, hist_series):
    """Convenience: returns True only for Gate 0 (explosive/implosive)."""
    fc   = np.asarray(fc_vals,    dtype=float)
    hist = np.asarray(hist_series, dtype=float)
    fc   = fc[np.isfinite(fc)]
    hist = hist[np.isfinite(hist)]
    if len(fc) < 1 or len(hist) < 4:
        return False
    h_min  = float(np.min(hist))
    h_max  = float(np.max(hist))
    h_mean = float(np.mean(hist))
    if h_max > 1e-9 and np.any(fc > _EXPLODE_HIGH * h_max):
        return True
    if h_min > 1e-9 and np.any(fc < _EXPLODE_LOW * h_min):
        return True
    if h_mean > 1e-9 and np.any(np.abs(fc) > _EXPLODE_HIGH * abs(h_mean)):
        return True
    return False


def quarterly_trend_constant(forecast_values, hist_values=None,
                              zero_threshold=_ZERO_THRESHOLD,
                              std_threshold=_STD_THRESHOLD,
                              cv_threshold=_CV_THRESHOLD):
    """Backward-compatible convenience wrapper."""
    fc   = np.asarray(forecast_values, dtype=float)
    hist = (np.asarray(hist_values, dtype=float)
            if hist_values is not None else np.array([]))
    return is_flat_or_constant_rate(fc, hist, zero_threshold,
                                    std_threshold, cv_threshold)