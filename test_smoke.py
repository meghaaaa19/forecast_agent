"""Quick smoke test for new models."""
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings("ignore")

# Load data
df = pd.read_csv("data/sample/test_data.csv")
df = df.rename(columns={df.columns[0]: "Period"})
df["Period"] = pd.to_datetime(df["Period"], format="%b-%y")
col = "Chocolate"
print(f"Testing: {col}, obs: {len(df[col].dropna())}")

# Test LightGBM
print("\n=== LightGBM ===")
from models.lightgbm_model import run_lightgbm
res = run_lightgbm(df, col, 60, "MS", 12)
mape = res["summary"]["MAPE"].iloc[0]
print(f"MAPE: {mape:.2f}%")
fc = res["forecast"]["Forecast"].values
print(f"FC length: {len(fc)}")
if len(fc) >= 24:
    for yr in range(1, min(5, len(fc)//12)):
        p = fc[(yr-1)*12:yr*12]
        c = fc[yr*12:(yr+1)*12]
        if len(c) == 12:
            yoy = (np.sum(c) - np.sum(p)) / np.sum(p) * 100
            print(f"  Y{yr}->Y{yr+1} YoY: {yoy:.1f}%")
qg = set()
for i in range(3, len(fc), 3):
    q1 = np.mean(fc[max(0,i-3):i])
    q0 = np.mean(fc[max(0,i-6):i-3])
    if abs(q0) > 1:
        qg.add(round((q1-q0)/abs(q0)*100, 1))
print(f"Unique quarterly growth rates: {len(qg)}")

# Test SmartEnsemble
print("\n=== SmartEnsemble ===")
from models.smart_ensemble import run_smart_ensemble
res2 = run_smart_ensemble(df, col, 60, "MS", 12)
mape2 = res2["summary"]["MAPE"].iloc[0]
print(f"MAPE: {mape2:.2f}%")
fc2 = res2["forecast"]["Forecast"].values
print(f"FC length: {len(fc2)}")
if len(fc2) >= 24:
    for yr in range(1, min(5, len(fc2)//12)):
        p = fc2[(yr-1)*12:yr*12]
        c = fc2[yr*12:(yr+1)*12]
        if len(c) == 12:
            yoy = (np.sum(c) - np.sum(p)) / np.sum(p) * 100
            print(f"  Y{yr}->Y{yr+1} YoY: {yoy:.1f}%")
qg2 = set()
for i in range(3, len(fc2), 3):
    q1 = np.mean(fc2[max(0,i-3):i])
    q0 = np.mean(fc2[max(0,i-6):i-3])
    if abs(q0) > 1:
        qg2.add(round((q1-q0)/abs(q0)*100, 1))
print(f"Unique quarterly growth rates: {len(qg2)}")

# Test flat_check on new forecasts
print("\n=== Flat Check ===")
from models.flat_check import is_flat_or_constant_rate, is_explosive
hist = df[col].dropna().values
print(f"LightGBM flat: {is_flat_or_constant_rate(fc, hist)}")
print(f"SmartEnsemble flat: {is_flat_or_constant_rate(fc2, hist)}")
print(f"LightGBM explosive: {is_explosive(fc, hist)}")
print(f"SmartEnsemble explosive: {is_explosive(fc2, hist)}")

print("\nSMOKE TEST PASSED")
