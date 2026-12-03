"""
diagnose_error.py - where does the SOH error come from?  (diagnostic only; uses dSOC / dQ, never as model inputs)

  python diagnose_error.py --pred runs\\m1_full\\test_predictions.csv --data <parquet>

1. empirical label-noise floor from the labels themselves (window-to-window jitter inside a vehicle)
2. error decomposition: per-vehicle bias (wrong LEVEL) vs within-vehicle scatter vs trend error
3. error by dSOC (the hidden denominator) and by SOH range
4. how well the current integral alone (dQ_Ah) explains capacity, overall and within a vehicle
"""
import argparse

import numpy as np
import pandas as pd

import select_features as sf

ap = argparse.ArgumentParser()
ap.add_argument("--pred", required=True)
ap.add_argument("--data", default=sf.PARQUET_PATH)
a = ap.parse_args()

P = pd.read_csv(a.pred)
D = sf.load(a.data)[["vin", "start_time_s", "dSOC", "dQ_Ah", "capacity_Ah", "SOH_pct"]]
P = P.merge(D, on=["vin", "start_time_s"], how="left").sort_values(["vin", "start_time_s"]).reset_index(drop=True)
P["err"] = P.soh_pred - P.soh_true_label
print(f"test windows {len(P)}, vehicles {P.vin.nunique()}, overall MAE {P.err.abs().mean():.3f} pts\n")

# 1. empirical noise floor
sig = []
for v, g in D.sort_values(["vin", "start_time_s"]).groupby("vin"):
    d = np.diff(g.SOH_pct.values)
    if len(d) > 20:
        sig.append(1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2))
sig = float(np.median(sig))
print(f"[1] empirical window-to-window label jitter  sigma ~ {sig:.2f} pts (all vehicles, median)")
print(f"    => best possible per-window MAE vs the raw label ~ {0.8*sig:.2f} pts")
print(f"    => noise of a 20-window rolling median of the label ~ {1.2533*sig/np.sqrt(20):.2f} pts (floor of the vehicle-level metric)\n")

# 2. decomposition
b = P.groupby("vin").err.transform("mean")
tot = (P.err ** 2).mean()
print(f"[2] MSE {tot:.2f} = vehicle-level bias^2 {(b**2).mean():.2f} ({100*(b**2).mean()/tot:.0f}%) + within-vehicle {((P.err-b)**2).mean():.2f}")
print(f"    mean |per-vehicle bias| {b.groupby(P.vin).first().abs().mean():.2f} pts, worst vehicles:")
print(P.groupby("vin").err.mean().sort_values(key=np.abs, ascending=False).head(5).round(2).to_string())
rm = lambda s: s.rolling(20, min_periods=5).median()
for v, g in P.groupby("vin"):
    pass
tr = P.groupby("vin").apply(lambda g: (rm(g.soh_pred) - rm(g.soh_true_label)).abs().mean(), include_groups=False)
print(f"    vehicle-level MAE {tr.mean():.2f} (floor ~ {1.2533*sig/np.sqrt(20):.2f}); share of it that is constant per-vehicle offset: "
      f"{(P.groupby('vin').err.mean().abs().mean()/tr.mean()):.0%}\n")

# 3. error by dSOC and SOH
print("[3] MAE by dSOC (hidden denominator):")
print(P.groupby(pd.cut(P.dSOC, [0, 8, 10, 12, 13, 14, 16, 20, 100]), observed=False).err.agg(lambda e: e.abs().mean()).round(2).to_frame("MAE").join(
    P.groupby(pd.cut(P.dSOC, [0, 8, 10, 12, 13, 14, 16, 20, 100]), observed=False).size().rename("n")).to_string())
print("    dSOC distribution:", P.dSOC.round().value_counts(normalize=True).sort_index().round(3).head(12).to_dict())
print("[3b] MAE by true-label SOH range:")
print(P.groupby(pd.cut(P.soh_true_label, [0, 70, 80, 85, 90, 95, 100, 200]), observed=False).err.agg(lambda e: e.abs().mean()).round(2).to_string())

# 4. current integral vs capacity
D2 = D.dropna()
c_all = np.corrcoef(np.log(D2.dQ_Ah.clip(lower=1e-3)), np.log(D2.capacity_Ah))[0, 1]
dev_q = D2.groupby("vin").dQ_Ah.transform(lambda s: np.log(s.clip(lower=1e-3)) - np.log(s.clip(lower=1e-3)).mean())
dev_c = D2.groupby("vin").capacity_Ah.transform(lambda s: np.log(s) - np.log(s).mean())
print(f"\n[4] corr(log dQ, log capacity): overall {c_all:.3f} | within-vehicle {np.corrcoef(dev_q, dev_c)[0,1]:.3f}")
print(f"    dQ_Ah per window: median {D2.dQ_Ah.median():.1f} Ah, IQR {D2.dQ_Ah.quantile(.25):.1f}-{D2.dQ_Ah.quantile(.75):.1f};"
      f"  dSOC median {D2.dSOC.median():.0f}, IQR {D2.dSOC.quantile(.25):.0f}-{D2.dSOC.quantile(.75):.0f}")
print("    (if dQ varies a lot while dSOC is ~constant, the voltage window is NOT a fixed capacity slice -> current integral is a weak proxy)")

# 5. slow component: which part of the label carries the long-term SOH trend?
print("\n[5] slow component (rolling median of 50 windows per vehicle, all dev+test vehicles in --data)")
D3 = D.sort_values(["vin", "start_time_s"]).copy()
for c in ["dQ_Ah", "dSOC", "capacity_Ah"]:
    D3["m_" + c] = D3.groupby("vin")[c].transform(lambda s: s.rolling(50, min_periods=20).median())
D3["age"] = (D3.start_time_s - D3.groupby("vin").start_time_s.transform("min")) / 86400.0
ok = D3.dropna(subset=["m_dQ_Ah", "m_dSOC", "m_capacity_Ah"])
dm = lambda c: ok[c] - ok.groupby("vin")[c].transform("mean")
print(f"    within-vehicle corr(smoothed capacity, smoothed dQ)   = {np.corrcoef(dm('m_capacity_Ah'), dm('m_dQ_Ah'))[0,1]:+.3f}")
print(f"    within-vehicle corr(smoothed capacity, smoothed dSOC) = {np.corrcoef(dm('m_capacity_Ah'), dm('m_dSOC'))[0,1]:+.3f}   (strongly negative => trend lives in dSOC)")
sl = lambda c: np.median([np.polyfit(g.age, g[c], 1)[0] * 365 for _, g in ok.groupby("vin") if len(g) > 100 and g.age.std() > 30])
print(f"    median change per year: capacity {sl('m_capacity_Ah'):+.2f} Ah | dQ {sl('m_dQ_Ah'):+.2f} Ah | dSOC {sl('m_dSOC'):+.2f} points")
bv = ok.groupby("vin")[["m_capacity_Ah", "m_dQ_Ah", "m_dSOC"]].last()
print(f"    between vehicles (last smoothed value): corr(capacity,dQ) {bv.corr().iloc[0,1]:+.3f} | corr(capacity,dSOC) {bv.corr().iloc[0,2]:+.3f}")
print(f"    spread between vehicles (std): capacity {bv.m_capacity_Ah.std():.1f} Ah | dQ {bv.m_dQ_Ah.std():.2f} Ah | dSOC {bv.m_dSOC.std():.2f} pts")