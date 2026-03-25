import matplotlib
matplotlib.use("Agg")  # non-interactive backend — required for thread-safe parallel saving
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
import numpy as np
import os
from typing import Optional


# ─────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────

def _format_date_axis(ax, n_dates=None):
    maxticks = 8 if (n_dates and n_dates <= 24) else 12
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=maxticks))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")


def _get_residuals(result_dict):
    bt = result_dict.get("backtest", pd.DataFrame())
    if bt is not None and not bt.empty and "Actual" in bt.columns and "Predicted" in bt.columns:
        return (bt["Actual"].values - bt["Predicted"].values).astype(float)
    return np.array([])


def _compute_proper_ci(forecast_values, residuals, model_name):
    """
    Model-aware confidence intervals.

    ARIMA/AutoARIMA  : MA-infinity representation — fans out aggressively
                       at short horizons (AR memory still active), slows later.
    SARIMA/AutoSARIMA: sqrt(h) with seasonal correction.
    Everything else  : standard sqrt(h) * sigma.
    """
    fc    = np.asarray(forecast_values, dtype=float)
    resid = np.asarray([r for r in residuals if np.isfinite(r)], dtype=float)
    h     = len(fc)
    z     = 1.96
    sigma = float(np.std(resid, ddof=1)) if len(resid) >= 2 \
            else max(float(np.std(fc)) * 0.05, 1.0)

    is_arima  = model_name in ("ARIMA", "AutoARIMA", "SeasonalAutoARIMA")
    is_sarima = model_name in ("SARIMA", "AutoSARIMA")
    ci_half   = np.zeros(h)

    if is_arima:
        phi = float(np.clip(np.corrcoef(resid[1:], resid[:-1])[0, 1], -0.98, 0.98)) \
              if len(resid) >= 4 else 0.0
        cumvar = 0.0
        for j in range(h):
            psi_j   = phi ** j if abs(phi) < 0.99 else float(j == 0)
            cumvar += psi_j ** 2
            ci_half[j] = z * sigma * np.sqrt(max(cumvar, 1.0))
    elif is_sarima:
        for j in range(h):
            ci_half[j] = z * sigma * np.sqrt(j + 1) * (1.0 + 0.15 * (j % 12) / 12.0)
    else:
        for j in range(h):
            ci_half[j] = z * sigma * np.sqrt(j + 1)

    return fc - ci_half, fc + ci_half


def _simulate_paths(forecast_values, residuals, model_name, n_paths=40, seed=42):
    """
    Generate n_paths simulated future trajectories around the point forecast.

    Each path adds correlated random innovations (AR(1) structure for ARIMA
    family, iid for others) so every path zigzags differently. Together they
    form the oscillation envelope — the range of plausible futures the model
    considers, not just the single most-likely path.
    """
    rng   = np.random.default_rng(seed)
    fc    = np.asarray(forecast_values, dtype=float)
    resid = np.asarray([r for r in residuals if np.isfinite(r)], dtype=float)
    h     = len(fc)
    sigma = float(np.std(resid, ddof=1)) if len(resid) >= 4 \
            else max(float(np.std(fc)) * 0.05, 1.0)
    phi   = float(np.clip(np.corrcoef(resid[1:], resid[:-1])[0, 1], -0.95, 0.95)) \
            if len(resid) >= 4 else 0.0
    is_arima = model_name in ("ARIMA", "AutoARIMA", "SARIMA", "AutoSARIMA", "SeasonalAutoARIMA")

    paths = np.zeros((n_paths, h))
    for p in range(n_paths):
        noise = rng.normal(0, sigma, h)
        if is_arima and abs(phi) > 0.05:
            ar_noise    = np.zeros(h)
            ar_noise[0] = noise[0]
            for j in range(1, h):
                ar_noise[j] = phi * ar_noise[j-1] + noise[j] * np.sqrt(max(1 - phi**2, 0.01))
            path = fc.copy()
            cumulative = 0.0
            for j in range(h):
                cumulative  += ar_noise[j]
                path[j]      = fc[j] + cumulative * (1.0 - j / (2.0 * h))
            paths[p] = path
        else:
            paths[p] = fc + np.cumsum(noise) * 0.3
    return paths


def _build_ci(forecast_df, fc_values, residuals, model_name):
    """Return (lower_ci, upper_ci) using the wider of model CI and proper CI."""
    if "Lower_CI" in forecast_df.columns and "Upper_CI" in forecast_df.columns:
        orig_half   = (forecast_df["Upper_CI"].values - forecast_df["Lower_CI"].values) / 2
        p_lo, p_hi  = _compute_proper_ci(fc_values, residuals, model_name)
        ci_half     = np.maximum(orig_half, (p_hi - p_lo) / 2)
    else:
        p_lo, p_hi  = _compute_proper_ci(fc_values, residuals, model_name)
        ci_half     = (p_hi - p_lo) / 2
    return fc_values - ci_half, fc_values + ci_half


# ─────────────────────────────────────────────────────────────
# FILE-SAVING VARIANTS  (used by API — no plt.show())
# ─────────────────────────────────────────────────────────────

def save_backtest_plot(series_df, column, result_dict, save_path: str) -> Optional[str]:
    """Saves backtest comparison chart. Returns path or None on error."""
    try:
        df          = series_df.copy().sort_values("Period")
        backtest_df = result_dict.get("backtest")
        if backtest_df is None or backtest_df.empty:
            return None
        test_size    = len(backtest_df)
        train        = df.iloc[:-test_size]
        test_periods = df.iloc[-test_size:]["Period"]
        model_name   = result_dict["summary"]["Model"].iloc[0]

        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(train["Period"], train[column],
                label="Train", color="#4C8BF5", linewidth=1.5)
        ax.plot(test_periods, backtest_df["Actual"],
                label="Actual", color="#2ECC71", linewidth=2)
        ax.plot(test_periods, backtest_df["Predicted"],
                linestyle="--", color="#F39C12", linewidth=2, label="Predicted")
        ax.set_title(f"{model_name} — Backtest", fontsize=13, fontweight="bold")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        _format_date_axis(ax)
        fig.tight_layout()
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        fig.savefig(save_path, dpi=130, bbox_inches="tight")
        plt.close(fig)
        return save_path
    except Exception:
        return None


def save_forecast_plot(
    series_df,
    column,
    result_dict,
    freq: str,
    save_path: str,
    show_simulation_paths: bool = True,
    n_sim_paths: int = 40,
) -> Optional[str]:
    """
    Saves the future forecast chart — single panel.

    Shows: full history + mean forecast (dashed red) + 95% CI band
    + 40 faint simulated paths showing the oscillation envelope.

    Parameters
    ----------
    show_simulation_paths : bool   Toggle simulation paths on/off.
    n_sim_paths           : int    Number of paths to draw (default 40).
    """
    try:
        df          = series_df.copy().sort_values("Period").reset_index(drop=True)
        forecast_df = result_dict.get("forecast")
        if forecast_df is None or forecast_df.empty:
            return None

        model_name = result_dict["summary"]["Model"].iloc[0]
        horizon    = len(forecast_df)
        last_date  = pd.to_datetime(df[["Period", column]].dropna()["Period"]).max()
        fc_dates   = pd.date_range(start=last_date, periods=horizon + 1, freq=freq)[1:]
        fc_values  = forecast_df["Forecast"].values
        residuals  = _get_residuals(result_dict)
        lower_ci, upper_ci = _build_ci(forecast_df, fc_values, residuals, model_name)

        sim_paths = _simulate_paths(fc_values, residuals, model_name, n_paths=n_sim_paths) \
                    if show_simulation_paths else None

        fig, ax = plt.subplots(figsize=(14, 6))

        # Layer order: sim paths → CI band → mean forecast → history (on top)
        if sim_paths is not None:
            for i, path in enumerate(sim_paths):
                ax.plot(fc_dates, path, color="#F39C12", alpha=0.10, linewidth=0.9,
                        zorder=1, label="Simulated paths" if i == 0 else None)

        ax.fill_between(fc_dates, lower_ci, upper_ci,
                        alpha=0.22, color="#F39C12", zorder=2,
                        label="95% Confidence Interval")

        ax.plot(fc_dates, fc_values,
                linestyle="--", color="#E74C3C", linewidth=2.2, zorder=4,
                label="Forecast (mean)")

        ax.plot(df["Period"], df[column],
                label="Historical", color="#4C8BF5", linewidth=1.8, zorder=3)

        ax.axvline(last_date, color="white", alpha=0.3, linewidth=1, linestyle=":")
        ax.set_title(f"{model_name} — Future Forecast", fontsize=13, fontweight="bold")
        ax.set_xlabel("Period", fontsize=9)
        ax.set_ylabel(column, fontsize=9)
        ax.legend(fontsize=9, loc="upper left")
        ax.grid(True, alpha=0.25)
        _format_date_axis(ax)
        fig.tight_layout()
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        fig.savefig(save_path, dpi=130, bbox_inches="tight")
        plt.close(fig)
        return save_path
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────
# INTERACTIVE VARIANTS  (used by notebook — calls plt.show())
# ─────────────────────────────────────────────────────────────

def plot_backtest(series_df, column, result_dict):
    """Notebook backtest plot."""
    df          = series_df.copy().sort_values("Period")
    backtest_df = result_dict["backtest"]
    if backtest_df is None or backtest_df.empty:
        print("⚠️ No backtest available.")
        return
    test_size    = len(backtest_df)
    train        = df.iloc[:-test_size]
    test_periods = df.iloc[-test_size:]["Period"]

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(train["Period"], train[column], label="Train", color="#4C8BF5", linewidth=1.5)
    ax.plot(test_periods, backtest_df["Actual"], label="Actual", color="#2ECC71", linewidth=2)
    ax.plot(test_periods, backtest_df["Predicted"],
            linestyle="--", color="#F39C12", linewidth=2, label="Predicted")
    ax.set_title(f"{result_dict['summary']['Model'].iloc[0]} — Backtest",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    _format_date_axis(ax)
    fig.tight_layout()
    plt.show()


def plot_future_forecast(
    series_df,
    column,
    result_dict,
    freq,
    show_simulation_paths: bool = True,
    n_sim_paths: int = 40,
):
    """Notebook forecast plot — single panel with simulation paths."""
    df          = series_df.copy().sort_values("Period").reset_index(drop=True)
    forecast_df = result_dict["forecast"]
    if forecast_df is None or forecast_df.empty:
        print("No forecast available.")
        return

    model_name = result_dict["summary"]["Model"].iloc[0]
    horizon    = len(forecast_df)
    last_date  = pd.to_datetime(series_df[["Period", column]].dropna()["Period"]).max()
    fc_dates   = pd.date_range(start=last_date, periods=horizon + 1, freq=freq)[1:]
    fc_values  = forecast_df["Forecast"].values
    residuals  = _get_residuals(result_dict)
    lower_ci, upper_ci = _build_ci(forecast_df, fc_values, residuals, model_name)

    sim_paths = _simulate_paths(fc_values, residuals, model_name, n_paths=n_sim_paths) \
                if show_simulation_paths else None

    fig, ax = plt.subplots(figsize=(14, 6))

    if sim_paths is not None:
        for i, path in enumerate(sim_paths):
            ax.plot(fc_dates, path, color="#F39C12", alpha=0.10, linewidth=0.9,
                    zorder=1, label="Simulated paths" if i == 0 else None)

    ax.fill_between(fc_dates, lower_ci, upper_ci,
                    alpha=0.22, color="#F39C12", zorder=2,
                    label="95% Confidence Interval")

    ax.plot(fc_dates, fc_values,
            linestyle="--", color="#E74C3C", linewidth=2.2, zorder=4,
            label="Forecast (mean)")

    ax.plot(df["Period"], df[column],
            label="Historical", color="#4C8BF5", linewidth=1.8, zorder=3)

    ax.axvline(last_date, color="white", alpha=0.3, linewidth=1, linestyle=":")
    ax.set_title(f"{model_name} — Future Forecast", fontsize=13, fontweight="bold")
    ax.set_xlabel("Period", fontsize=9)
    ax.set_ylabel(column, fontsize=9)
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(True, alpha=0.25)
    _format_date_axis(ax)
    fig.tight_layout()
    plt.show()