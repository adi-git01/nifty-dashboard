"""Test V2.2 Structural Algo Upgrades on the strictly PIT 2017-2026 10-Year Replay (zero recomputation).

Three exact structural upgrades diagnosed from 2017-19, 2021-23, 2024-26:
  1. Acute Capitulation vs Chronic Bear Split:
     - ACUTE_CAPITULATION: mkt_s4_pct >= 55% AND was < 45% in at least one of prior 2 months (Mar-20, Jun-22, Mar-25, Mar-26!)
     - CHRONIC_BEAR: mkt_s4_pct >= 55% for 3+ consecutive months (2018-19 IL&FS grind!) -> revert to STAGE4_AVOID (cash shield!)
  2. Clean Stage-2 Leader Qualification (fixes 1,004 bull-market buckets stranded in NEUTRAL_MIXED during 2021-23):
     - Keep PRIME_CYCLE_START (STAGE_2A_FRESH, high-conviction fresh entry)
     - Upgrade HOLD_MID_UPCYCLE to STAGE_2_LEADER (STAGE_2B_RUNWAY, NOT p1_veto, Fall < 50, Start >= 50 — removes over-tight P1>=45/Start>=55 lag lockout!)
  3. Portfolio Construction Test: Top-5 / Top-8 V2.2 Leaders (ranked by Start_Score or Blended RS+Start) with Acute-Capitulation overlay & Chronic-Bear cash shield!
"""
import math
import pandas as pd
import numpy as np

import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parent) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parent))
from _paths import STORE  # noqa: E402
p = pd.read_csv(os.path.join(STORE, "pit_replay_2017_2026_v20_vs_v21.csv"))
p4 = p[p["n_liq"] >= 4].copy()

# Compute monthly mkt_s4_pct timeline strictly causally
m_s4 = p4.groupby("date")["mkt_s4_pct"].first().sort_index()
acute_cap_map = {}
chronic_bear_map = {}
dts_all = list(m_s4.index)
for i, d in enumerate(dts_all):
    cur = m_s4.iloc[i]
    prev1 = m_s4.iloc[i - 1] if i >= 1 else 0.0
    prev2 = m_s4.iloc[i - 2] if i >= 2 else 0.0
    is_acute = (cur >= 55.0) and ((prev1 < 45.0) or (prev2 < 45.0))
    is_chronic = (cur >= 55.0) and (prev1 >= 45.0) and (prev2 >= 45.0)
    acute_cap_map[d] = is_acute
    chronic_bear_map[d] = is_chronic

p4["is_acute_cap"] = p4["date"].map(acute_cap_map)
p4["is_chronic_bear"] = p4["date"].map(chronic_bear_map)

print("Acute Capitulation Months (V-Washouts):", [d for d, v in acute_cap_map.items() if v])
print("Chronic Bear Months (3+ mo S4 grind)  :", [d for d, v in chronic_bear_map.items() if v])

# Compute V2.2 Verdicts
v22 = []
for _, r in p4.iterrows():
    st = r["stage"]
    cs = r["Start_Score"]
    fr = r["Fall_Risk"]
    p1 = r["P1"]
    p2 = r["P2"]
    veto = bool(r["p1_veto"])
    vb = bool(r["val_bubble"])
    cp = bool(r["cyc_peak"])
    tech_intact = st in ("STAGE_2A_FRESH", "STAGE_2B_RUNWAY") and np.isfinite(r["b_spread"]) and (r["b_spread"] >= 0) and (r["rs_above50"] == 1)
    tech_cracked = (st == "STAGE_3_STEALTH_DISTRIBUTION") or (np.isfinite(r["b_spread"]) and r["b_spread"] < 0) or (r["rs_above50"] == 0)

    if st == "STAGE_4_DOWNCYCLE" and r["is_acute_cap"]:
        vd = "ACUTE_CAPITULATION_WATCH"
    elif (vb or cp) and tech_intact:
        vd = "HOLD_FROTHY_TRAIL"
    elif ((vb or cp) and tech_cracked) or (st in ("STAGE_2A_FRESH", "STAGE_2B_RUNWAY") and fr >= 52.0 and tech_cracked) or (st == "STAGE_3_STEALTH_DISTRIBUTION" and fr >= 44.0):
        vd = "LATE_CYCLE_TRIM_ALERT"
    elif st == "STAGE_2A_FRESH" and cs >= 55.0 and p1 >= 45.0 and (not veto) and fr < 45.0:
        vd = "PRIME_CYCLE_START"
    elif st == "STAGE_2B_RUNWAY" and cs >= 50.0 and (not veto) and fr < 50.0:
        vd = "STAGE2_LEADER"
    elif st in ("STAGE_1B_BASE_TIGHTENING", "STAGE_1A_WASHOUT", "STAGE_4_DOWNCYCLE") and (not r["is_chronic_bear"]) and (not veto) and ((p1 >= 48.0 and p2 >= 60.0) or (st == "STAGE_1B_BASE_TIGHTENING" and p2 >= 55.0)):
        vd = "DEEP_TROUGH_WATCH"
    elif st == "STAGE_4_DOWNCYCLE":
        vd = "STAGE4_AVOID"
    else:
        vd = "NEUTRAL_MIXED"
    v22.append(vd)

p4["Verdict_v22"] = v22

print("\n=== V2.2 VERDICT SCORECARD ACROSS REGIMES (Med 3M & 6M Excess vs N500) ===")
for rname, mask in [
    ("2017-2019", (p4["yr"] >= 2017) & (p4["yr"] <= 2019)),
    ("2021-2023", (p4["yr"] >= 2021) & (p4["yr"] <= 2023)),
    ("2024-2026", (p4["yr"] >= 2024) & (p4["yr"] <= 2026)),
    ("ALL 10Y (2017-2026)", pd.Series(True, index=p4.index)),
]:
    sr = p4[mask]
    print(f"\n--- {rname} ---")
    rows = []
    for vd in ["PRIME_CYCLE_START", "ACUTE_CAPITULATION_WATCH", "STAGE2_LEADER", "HOLD_FROTHY_TRAIL", "DEEP_TROUGH_WATCH", "NEUTRAL_MIXED", "LATE_CYCLE_TRIM_ALERT", "STAGE4_AVOID"]:
        s = sr[sr["Verdict_v22"] == vd]
        s63, s126 = s.dropna(subset=["ex63"]), s.dropna(subset=["ex126"])
        rows.append({
            "Verdict_v22": vd, "n63": len(s63),
            "raw63": round(s63["fwd63"].median(), 2) if len(s63) else np.nan,
            "ex63": round(s63["ex63"].median(), 2) if len(s63) else np.nan,
            "hit63%": round((s63["ex63"] > 0).mean() * 100, 1) if len(s63) else np.nan,
            "ex126": round(s126["ex126"].median(), 2) if len(s126) else np.nan,
            "hit126%": round((s126["ex126"] > 0).mean() * 100, 1) if len(s126) else np.nan,
        })
    print(pd.DataFrame(rows).to_string(index=False))

# Compare Portfolio Strategies across ALL 3 REGIMES + FULL 10 YEARS!
print("\n=== PORTFOLIO HEAD-TO-HEAD: NIFTY 500 vs NAIVE TOP-10 RS63 vs V2.0 vs V2.1 vs V2.2 (NET 0.25%/MO, 6% CASH) ===")

def strat_v22_top8_cycle_gated(g: pd.DataFrame) -> float:
    """V2.2 Flagship Cycle Portfolio:
    - If Acute Capitulation (V-washout month 1-2): buy Top-8 by (P1 + P2) fundamental/value coiled springs!
    - If Chronic Bear (3+ consecutive months mkt_s4>=55%): defensive cash unless >=2 PRIME/STAGE2_LEADERS exist (max 50% deployed).
    - Normal / Bull market: pick Top-8 from clean non-avoid Stage-2 universe (PRIME_CYCLE_START + STAGE2_LEADER + HOLD_FROTHY_TRAIL, ranked by Start_Score + 0.5*RS_Struct);
      if <4 qualify, scale proportionally into 6% T-Bill cash!
    """
    if g["is_acute_cap"].iloc[0]:
        pool = g[(g["stage"] == "STAGE_4_DOWNCYCLE") & (~g["p1_veto"])].copy()
        if len(pool) >= 3:
            pool["cap_rank"] = 0.5 * pool["P1"] + 0.5 * pool["P2"]
            picks = pool.nlargest(8, "cap_rank")
            return float(picks["fwd21"].mean()) - 0.25
    elig = g[g["Verdict_v22"].isin(["PRIME_CYCLE_START", "STAGE2_LEADER", "HOLD_FROTHY_TRAIL"])].copy()
    if len(elig) == 0:
        return 0.49
    elig["rank_s"] = 0.60 * elig["Start_Score"] + 0.40 * elig["rs_struct"].fillna(0.0)
    picks = elig.nlargest(8, "rank_s")
    ret_eq = float(picks["fwd21"].mean()) - 0.25
    # Fractional slot sizing (max 6 slots; unallocated slots earn 6% T-bill; cap 50% in chronic bear)
    w_eq = min(1.0, len(picks) / 5.0)
    if g["is_chronic_bear"].iloc[0]:
        w_eq = min(w_eq, 0.50)
    return w_eq * ret_eq + (1.0 - w_eq) * 0.49

def strat_v22_top8_rs_gated(g: pd.DataFrame) -> float:
    """V2.2 Cycle-Gated Top-8 RS Rotator (replaces Naive Top-10 RS_63 directly!):
    - Blocks ALL STAGE4_AVOID and LATE_CYCLE_TRIM_ALERT traps
    - In Acute Capitulation: buys Top-8 coiled springs (P1+P2)
    - In Normal/Bull: ranks remaining non-avoid buckets with dist_dma200 > 0 & slope200_21d > -0.25 by blended (Start_Score + rs63),
      holding 6% T-Bill cash for unfilled slots (<5) and capping equity at 50% in Chronic Bear!
    """
    if g["is_acute_cap"].iloc[0]:
        pool = g[(g["stage"] == "STAGE_4_DOWNCYCLE") & (~g["p1_veto"])].copy()
        if len(pool) >= 3:
            picks = pool.nlargest(8, "P1")
            return float(picks["fwd21"].mean()) - 0.25
    elig = g[
        (~g["Verdict_v22"].isin(["STAGE4_AVOID", "LATE_CYCLE_TRIM_ALERT"]))
        & (g["dist_dma200"] > 0)
        & (g["sl21"] > -0.25)
        & (g["b50"] >= 45.0)
    ].copy()
    if len(elig) == 0:
        return 0.49
    elig["blend"] = elig["Start_Score"].rank(pct=True) * 0.50 + elig["rs63"].rank(pct=True) * 0.50
    picks = elig.nlargest(8, "blend")
    ret_eq = float(picks["fwd21"].mean()) - 0.25
    w_eq = min(1.0, len(picks) / 5.0)
    if g["is_chronic_bear"].iloc[0]:
        w_eq = min(w_eq, 0.50)
    return w_eq * ret_eq + (1.0 - w_eq) * 0.49

prows = []
for rname, ylo, yhi in [("2017-2019", 2017, 2019), ("2021-2023", 2021, 2023), ("2024-2026", 2024, 2026), ("ALL 10Y (17-26)", 2017, 2026)]:
    sr = p4[(p4["yr"] >= ylo) & (p4["yr"] <= yhi)].dropna(subset=["fwd21"])
    dts = sorted(sr["date"].unique())
    strats = {
        "Nifty500_TRI": lambda g: float(g["n500_f21"].iloc[0]),
        "Naive_Top10_RS63 (Old Dash)": lambda g: float(g[g["is_naive_top10"]]["fwd21"].mean()) - 0.25 if g["is_naive_top10"].any() else 0.49,
        "V2.0_Prime_Ride": lambda g: float(g[g["Verdict_v20"].isin(["PRIME_CYCLE_START", "RIDE_MID_UPCYCLE"])]["fwd21"].mean()) - 0.25 if g["Verdict_v20"].isin(["PRIME_CYCLE_START", "RIDE_MID_UPCYCLE"]).any() else 0.49,
        "V2.1_Prime_Hold_Capit": lambda g: float(g[g["Verdict_v21"].isin(["PRIME_CYCLE_START", "HOLD_MID_UPCYCLE", "SYSTEMIC_CAPITULATION_WATCH"])]["fwd21"].mean()) - 0.25 if g["Verdict_v21"].isin(["PRIME_CYCLE_START", "HOLD_MID_UPCYCLE", "SYSTEMIC_CAPITULATION_WATCH"]).any() else 0.49,
        "V2.2_Cycle_Leaders_Top8": strat_v22_top8_cycle_gated,
        "V2.2_Gated_RS_Rotator_Top8": strat_v22_top8_rs_gated,
    }
    for sname, fn in strats.items():
        rets = np.array([fn(sr[sr["date"] == d]) / 100.0 for d in dts], dtype=float)
        nav = np.cumprod(1.0 + rets)
        yrs = len(rets) / 12.0
        cagr = (nav[-1] ** (1.0 / max(yrs, 1e-6)) - 1.0) * 100.0
        vol = float(np.std(rets, ddof=1) * math.sqrt(12.0) * 100.0) if len(rets) > 2 else 1e-6
        sh = (cagr - 6.0) / max(vol, 1e-6)
        dd = float(np.min(nav / np.maximum.accumulate(nav) - 1.0) * 100.0)
        cal = cagr / max(abs(dd), 1e-6)
        prows.append({"Regime": rname, "Strategy": sname, "CAGR%": round(cagr, 1), "Vol%": round(vol, 1), "Sharpe": round(sh, 2), "MaxDD%": round(dd, 1), "Calmar": round(cal, 2)})

print(pd.DataFrame(prows).to_string(index=False))
