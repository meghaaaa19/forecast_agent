"""Quick smoke test: run LightGBM, SmartEnsemble, and the full pipeline on one column."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

df = pd.read_csv("data/sample/speed_test.csv")
df["Period"] = pd.to_datetime(df["Period"])
df = df.sort_values("Period").reset_index(drop=True)

col = [c for c in df.columns if c != "Period"][0]
print(f"Testing column: {col}  (n={len(df)})")

# --- 1. LightGBM standalone ---
print("\n=== LightGBM ===")
from models.lightgbm_model import run_lightgbm
res_lgb = run_lightgbm(df, col, 60, "MS", 12)
if res_lgb and not res_lgb["forecast"].empty:
    fc = res_lgb["forecast"]["Forecast"].values
    mape = float(res_lgb["summary"]["MAPE"].iloc[0])
    # quarterly growth
    qg = []
    for i in range(3, len(fc), 3):
        q1, q0 = np.mean(fc[max(0,i-3):i]), np.mean(fc[max(0,i-6):i-3])
        if q0 != 0: qg.append(round((q1-q0)/abs(q0)*100, 1))
    print(f"  MAPE: {mape:.2f}%  fc_len={len(fc)}")
    print(f"  Quarterly growth (unique): {len(set(qg))}  first 8: {qg[:8]}")
else:
    print("  FAILED")

# --- 2. SmartEnsemble standalone ---
print("\n=== SmartEnsemble ===")
from models.smart_ensemble import run_smart_ensemble
res_se = run_smart_ensemble(df, col, 60, "MS", 12)
if res_se and not res_se["forecast"].empty:
    fc = res_se["forecast"]["Forecast"].values
    mape = float(res_se["summary"]["MAPE"].iloc[0])
    qg = []
    for i in range(3, len(fc), 3):
        q1, q0 = np.mean(fc[max(0,i-3):i]), np.mean(fc[max(0,i-6):i-3])
        if q0 != 0: qg.append(round((q1-q0)/abs(q0)*100, 1))
    print(f"  MAPE: {mape:.2f}%  fc_len={len(fc)}")
    print(f"  Quarterly growth (unique): {len(set(qg))}  first 8: {qg[:8]}")
    if "blend_info" in res_se:
        print(f"  Blend: {res_se['blend_info']}")
else:
    print("  FAILED")

# --- 3. Full selector pipeline ---
print("\n=== Full selector (select_and_run_models) ===")
from diagnostics.full_diagnostics import run_full_diagnostics
from diagnostics.frequency import detect_frequency
from models.selector import select_and_run_models, get_seasonal_period

freq = detect_frequency(df)
diag = run_full_diagnostics(df, col)
sp = get_seasonal_period(freq)
print(f"  freq={freq}  seas_str={diag.get('seasonality_strength',0):.2f}  trend={diag.get('trend_strength',0):.2f}")

sel = select_and_run_models(df, col, 12, freq, diag, allow_seasonal=True)
if sel:
    print(f"  Best model: {sel['best_model_name']}")
    summaries = sel["all_model_summaries"]
    for _, r in summaries.iterrows():
        cv_str = f"  CV={r.get('CV_MAPE','N/A')}" if 'CV_MAPE' in r else ""
        print(f"    {r['Model']:20s}  MAPE={r['MAPE']:.2f}%{cv_str}")
else:
    print("  FAILED — no models selected")

print("\nDONE")
