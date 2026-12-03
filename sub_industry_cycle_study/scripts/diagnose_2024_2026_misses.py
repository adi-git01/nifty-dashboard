import os
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parent) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parent))
from _paths import STORE
import pandas as pd
p = pd.read_csv(os.path.join(STORE, "pit_replay_2024_2026_v2_locked.csv"))
p4 = p[p["n_liq"] >= 4].copy()
s4_share = p4.groupby("date")["stage"].apply(lambda s: (s == "STAGE_4_DOWNCYCLE").mean() * 100.0).rename("mkt_s4_pct")
p4 = p4.merge(s4_share, on="date")

def show(lbl, sub):
    s = sub.dropna(subset=["ex63"])
    s126 = sub.dropna(subset=["ex126"])
    if len(s) == 0:
        print(f"  {lbl:62s}: n=0")
        return
    print(f"  {lbl:62s}: n={len(s):3d} | raw63={s['fwd63'].median():+6.2f}% | ex63={s['ex63'].median():+6.2f}% | hit63={(s['ex63']>0).mean()*100:5.1f}% | ex126={s126['ex126'].median() if len(s126) else float('nan'):+6.2f}%")

print("--- A. STAGE4_AVOID BY MARKET-WIDE CAPITULATION REGIME ---")
s4 = p4[p4["Verdict"] == "STAGE4_AVOID"]
show("Normal Dispersion (mkt S4 < 35%)", s4[s4["mkt_s4_pct"] < 35])
show("Elevated Stress (mkt S4 35-55%)", s4[(s4["mkt_s4_pct"] >= 35) & (s4["mkt_s4_pct"] < 55)])
show("Systemic Market Capitulation (mkt S4 >= 55%)", s4[s4["mkt_s4_pct"] >= 55])

print("\n--- B. LATE_CYCLE_TRIM_ALERT: VALUATION-ONLY vs TECH-CRACKED ---")
tr = p4[p4["Verdict"] == "LATE_CYCLE_TRIM_ALERT"]
val_only = tr["stage"].isin(["STAGE_2A_FRESH", "STAGE_2B_RUNWAY"]) & (tr["b_spread"] >= 0) & (tr["rs_above50"] == 1)
show("Valuation-Only TRIM while Stage-2 Intact (b_spread>=0 & rs50=1)", tr[val_only])
show("Tech-Cracked TRIM (Stage-3 / b_spread<0 / rs50=0)", tr[~val_only])
show("Tech-Cracked TRIM in Normal Market (mkt S4 < 35%)", tr[(~val_only) & (tr["mkt_s4_pct"] < 35)])

print("\n--- C. BUY CALLS: PRIME_START vs STRICT S2B vs S2_CONSOLIDATING ---")
show("PRIME_CYCLE_START (STAGE_2A_FRESH)", p4[p4["Verdict"] == "PRIME_CYCLE_START"])
show("RIDE_MID_UPCYCLE (strict STAGE_2B_RUNWAY only)", p4[(p4["Verdict"] == "RIDE_MID_UPCYCLE") & (p4["stage"] == "STAGE_2B_RUNWAY")])
show("RIDE_MID_UPCYCLE (leaked STAGE_2_CONSOLIDATING)", p4[(p4["Verdict"] == "RIDE_MID_UPCYCLE") & (p4["stage"] == "STAGE_2_CONSOLIDATING")])
show("ALL STAGE_2A_FRESH (regardless of P1/Start cutoff)", p4[p4["stage"] == "STAGE_2A_FRESH"])

print("\n--- D. LIST ALL 25 PRIME_CYCLE_START CALLS (2024-2026) ---")
pr = p4[p4["Verdict"] == "PRIME_CYCLE_START"].dropna(subset=["ex63"]).sort_values("date")
print(pr[["date", "sub_industry", "P1", "P2", "P3", "Start_Score", "Fall_Risk", "fwd63", "ex63", "fwd126", "ex126"]].to_string(index=False))
