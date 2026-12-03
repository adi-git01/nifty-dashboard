import os
import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parent) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parent))
from _paths import STORE
import pandas as pd, numpy as np
p = pd.read_csv(os.path.join(STORE, "pit_replay_2024_2026_v2_locked.csv"))
p4 = p[p["n_liq"] >= 4].copy()
s4_share = p4.groupby("date")["stage"].apply(lambda s: (s == "STAGE_4_DOWNCYCLE").mean() * 100.0).rename("mkt_s4_pct")
p4 = p4.merge(s4_share, on="date")

# Apply the 3 exact surgical V2.1 fixes:
# Fix 1: mkt_s4_pct >= 55% -> SYSTEMIC_CAPITULATION_WATCH instead of STAGE4_AVOID
# Fix 2: LATE_CYCLE_TRIM_ALERT requires technical crack (STAGE_3 OR b_spread < 0 OR rs_above50 == 0);
#        valuation-only bubble in intact Stage-2 gets HOLD_FROTHY_TRAIL (sizing cap / tight trail, NOT premature exit)
# Fix 3: PRIME_CYCLE_START = fresh entry (STAGE_2A_FRESH); HOLD_TRAIL_ONLY = strict STAGE_2B_RUNWAY (no S2_CONSOLIDATING leak!)
v21 = []
for _, r in p4.iterrows():
    st = r["stage"]
    cs = r["Start_Score"]
    fr = r["Fall_Risk"]
    p1 = r["P1"]
    p2 = r["P2"]
    veto = bool(r["p1_veto"])
    vb = bool(r["val_bubble"])
    cp = bool(r["cyc_peak"])
    mkt_cap = r["mkt_s4_pct"] >= 55.0
    tech_intact = st in ("STAGE_2A_FRESH", "STAGE_2B_RUNWAY") and (r["b_spread"] >= 0) and (r["rs_above50"] == 1)
    tech_cracked = (st == "STAGE_3_STEALTH_DISTRIBUTION") or (r["b_spread"] < 0) or (r["rs_above50"] == 0)

    if st == "STAGE_4_DOWNCYCLE" and mkt_cap:
        vd = "SYSTEMIC_CAPITULATION_WATCH"
    elif (vb or cp) and tech_intact:
        vd = "HOLD_FROTHY_TRAIL"
    elif ((vb or cp) and tech_cracked) or (st in ("STAGE_2A_FRESH", "STAGE_2B_RUNWAY") and fr >= 52.0 and tech_cracked) or (st == "STAGE_3_STEALTH_DISTRIBUTION" and fr >= 44.0):
        vd = "LATE_CYCLE_TRIM_ALERT"
    elif st == "STAGE_2A_FRESH" and cs >= 58.0 and p1 >= 50.0 and (not veto) and fr < 45.0:
        vd = "PRIME_CYCLE_START"
    elif st == "STAGE_2B_RUNWAY" and cs >= 55.0 and p1 >= 45.0 and (not veto) and fr < 52.0:
        vd = "HOLD_MID_UPCYCLE"
    elif st in ("STAGE_1B_BASE_TIGHTENING", "STAGE_1A_WASHOUT", "STAGE_4_DOWNCYCLE") and (not veto) and ((p1 >= 48.0 and p2 >= 60.0) or (st == "STAGE_1B_BASE_TIGHTENING" and p2 >= 55.0)):
        vd = "DEEP_TROUGH_WATCH"
    elif st == "STAGE_4_DOWNCYCLE":
        vd = "STAGE4_AVOID"
    else:
        vd = "NEUTRAL_MIXED"
    v21.append(vd)

p4["Verdict_v21"] = v21

print("=== V2.1 POST-FIX PIT SCORECARD (2024-01 .. 2026-09, n_liq >= 4) ===")
order = ["PRIME_CYCLE_START", "SYSTEMIC_CAPITULATION_WATCH", "HOLD_FROTHY_TRAIL", "HOLD_MID_UPCYCLE", "DEEP_TROUGH_WATCH", "NEUTRAL_MIXED", "LATE_CYCLE_TRIM_ALERT", "STAGE4_AVOID"]
rows = []
for vd in order:
    sub = p4[p4["Verdict_v21"] == vd]
    s63, s126 = sub.dropna(subset=["ex63"]), sub.dropna(subset=["ex126"])
    rows.append({
        "Verdict_v21": vd, "n63": len(s63),
        "raw63": round(s63["fwd63"].median(), 2) if len(s63) else np.nan,
        "ex63": round(s63["ex63"].median(), 2) if len(s63) else np.nan,
        "hit63%": round((s63["ex63"] > 0).mean() * 100, 1) if len(s63) else np.nan,
        "n126": len(s126),
        "raw126": round(s126["fwd126"].median(), 2) if len(s126) else np.nan,
        "ex126": round(s126["ex126"].median(), 2) if len(s126) else np.nan,
        "hit126%": round((s126["ex126"] > 0).mean() * 100, 1) if len(s126) else np.nan,
    })
print(pd.DataFrame(rows).to_string(index=False))

print("\n=== TARGET-8 DEFENSE & NON-FERROUS CHECK UNDER V2.1 ===")
for b in ["Banks_Core", "Defense_Expanded", "Non_Ferrous_Expanded", "MFI_Microfinance", "Pharmaceuticals & Biotechnology"]:
    sub = p4[p4["sub_industry"] == b]
    vc = sub["Verdict_v21"].value_counts().to_dict()
    print(f"  {b:32s}: {vc}")
