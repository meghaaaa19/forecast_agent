"""Quick smoke test on real test data (75 rows, Mar-19 format)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd, numpy as np, warnings
warnings.filterwarnings('ignore')

# Load the real test data
df = pd.read_csv('data/sample/test_data.csv')
df = df.rename(columns={'Unnamed: 0': 'Period'})
df['Period'] = pd.to_datetime(df['Period'], format='%b-%y')
df = df.sort_values('Period').reset_index(drop=True)
cols = [c for c in df.columns if c != 'Period']
col = cols[0]  # Chocolate
print(f"Data: {len(df)} rows, column='{col}', dates={df['Period'].iloc[0]} to {df['Period'].iloc[-1]}")

from diagnostics.full_diagnostics import run_full_diagnostics
from diagnostics.frequency import detect_frequency
from models.selector import select_and_run_models, get_seasonal_period

freq = detect_frequency(df)
diag = run_full_diagnostics(df, col)
sp = get_seasonal_period(freq)
print(f"freq={freq}, seas_str={diag.get('seasonality_strength',0):.2f}, trend={diag.get('trend_strength',0):.2f}")

# Run selector
print("\n=== Full selector ===")
sel = select_and_run_models(df, col, 12, freq, diag, allow_seasonal=True)
if sel:
    print(f"\nBest model: {sel['best_model_name']}")
    sm = sel['all_model_summaries']
    for _, r in sm.iterrows():
        cv = f"  CV={r['CV_MAPE']:.2f}" if pd.notna(r.get('CV_MAPE')) else ""
        print(f"  {str(r['Model']):20s}  MAPE={r['MAPE']:.2f}%{cv}")
    
    # Check the winning model's long-horizon forecast
    print("\n=== Best model 60-step forecast ===")
    from models.selector import MODEL_REGISTRY
    best_name = sel['best_model_name']
    fn = MODEL_REGISTRY.get(best_name)
    if fn:
        if best_name in ('ETS','STLEnsemble','SeasonalLinear','LightGBM','SmartEnsemble','SARIMA','AutoSARIMA'):
            res = fn(df, col, 60, freq, sp)
        elif best_name == 'Prophet':
            res = fn(df, col, 60, freq)
        else:
            res = fn(df, col, 60, freq)
        
        if res and not res['forecast'].empty:
            fc = res['forecast']['Forecast'].values
            qg = []
            for i in range(3, len(fc), 3):
                q1, q0 = np.mean(fc[max(0,i-3):i]), np.mean(fc[max(0,i-6):i-3])
                if q0 != 0: qg.append(round((q1-q0)/abs(q0)*100, 1))
            print(f"  fc_len={len(fc)}, unique_qg={len(set(qg))}")
            print(f"  QG first 8: {qg[:8]}")
            
            # YoY
            for yr in range(1, min(5, len(fc)//12)):
                y1 = np.mean(fc[(yr-1)*12:yr*12])
                y2 = np.mean(fc[yr*12:(yr+1)*12])
                if y1 != 0:
                    print(f"  Year {yr}->Year {yr+1} YoY: {(y2-y1)/abs(y1)*100:.1f}%")
else:
    print("FAILED — no models selected")

print("\nDONE")
