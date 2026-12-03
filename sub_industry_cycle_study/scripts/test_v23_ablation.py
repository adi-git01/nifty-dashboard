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

# Check Equal-Weight ALL-63 Sub-Industry Benchmark vs Cap-Weighted Nifty 500 in each regime!
m_s4 = p4.groupby("date")["mkt_s4_pct"].first().sort_index()
dts_all = list(m_s4.index)
# Consecutive months at mkt_s4_pct >= 55%
consec_s4 = {}
c = 0
for d in dts_all:
    if m_s4.loc[d] >= 55.0:
        c += 1
    else:
        c = 0
    consec_s4[d] = c
p4["consec_s4"] = p4["date"].map(consec_s4)

def run_v23_gated_top8(g: pd.DataFrame, max_cap_mo: int = 4, use_rs_blend: bool = True) -> float:
    """V2.3 Cycle-Gated Top-8 Engine:
    - Acute Systemic Capitulation (mkt_s4>=55% & consec_s4 <= max_cap_mo): buy Top-8 fundamental/value coiled springs (P1+P2)!
    - Chronic Bear (consec_s4 > max_cap_mo, i.e., 2018-19 IL&FS): stay in 6% cash unless clean Stage-2 leaders exist (max 50% equity)!
    - Normal / Bull Market: block ALL STAGE4_AVOID and tech-cracked LATE_CYCLE_TRIM_ALERT traps;
      require dist_dma200 > 0 & sl21 > -0.25 & b50 >= 45%;
      rank by 50% Start_Score + 50% RS_63 (or pure Start_Score), pick Top-8;
      proportional slot sizing (max 5 slots full, unallocated -> 6% T-bill cash!).
    """
    s4p = g["mkt_s4_pct"].iloc[0]
    cs4 = g["consec_s4"].iloc[0]
    if s4p >= 55.0 and cs4 <= max_cap_mo:
        pool = g[(g["stage"] == "STAGE_4_DOWNCYCLE") & (~g["p1_veto"])].copy()
        if len(pool) >= 3:
            pool["cap_rk"] = 0.5 * pool["P1"] + 0.5 * pool["P2"]
            picks = pool.nlargest(8, "cap_rk")
            return float(picks["fwd21"].mean()) - 0.25

    elig = g[
        (~g["Verdict_v21"].isin(["STAGE4_AVOID", "LATE_CYCLE_TRIM_ALERT"]))
        & (g["dist_dma200"] > 0)
        & (g["sl21"] > -0.25)
        & (g["b50"] >= 45.0)
        & (~g["p1_veto"])
    ].copy()
    if len(elig) == 0:
        return 0.49
    if use_rs_blend:
        elig["rk"] = 0.50 * elig["Start_Score"].rank(pct=True) + 0.50 * elig["rs63"].rank(pct=True)
    else:
        elig["rk"] = elig["Start_Score"]
    picks = elig.nlargest(8, "rk")
    ret_eq = float(picks["fwd21"].mean()) - 0.25
    w_eq = min(1.0, len(picks) / 5.0)
    if cs4 > max_cap_mo:
        w_eq = min(w_eq, 0.50)
    return w_eq * ret_eq + (1.0 - w_eq) * 0.49

rows = []
for rname, ylo, yhi in [("2017-2019", 2017, 2019), ("2021-2023", 2021, 2023), ("2024-2026", 2024, 2026), ("ALL 10Y (17-26)", 2017, 2026)]:
    sr = p4[(p4["yr"] >= ylo) & (p4["yr"] <= yhi)].dropna(subset=["fwd21"])
    dts = sorted(sr["date"].unique())
    strats = {
        "Nifty500_TRI (Cap-Wtd)": lambda g: float(g["n500_f21"].iloc[0]),
        "EW_All_63_SubInd (Median Univ)": lambda g: float(g["fwd21"].mean()),
        "Naive_Top10_RS63 (Old Dash)": lambda g: float(g[g["is_naive_top10"]]["fwd21"].mean()) - 0.25 if g["is_naive_top10"].any() else 0.49,
        "V2.0_Prime_Ride (Before Fixes)": lambda g: float(g[g["Verdict_v20"].isin(["PRIME_CYCLE_START", "RIDE_MID_UPCYCLE"])]["fwd21"].mean()) - 0.25 if g["Verdict_v20"].isin(["PRIME_CYCLE_START", "RIDE_MID_UPCYCLE"]).any() else 0.49,
        "V2.1_Prime_Hold_Capit": lambda g: float(g[g["Verdict_v21"].isin(["PRIME_CYCLE_START", "HOLD_MID_UPCYCLE", "SYSTEMIC_CAPITULATION_WATCH"])]["fwd21"].mean()) - 0.25 if g["Verdict_v21"].isin(["PRIME_CYCLE_START", "HOLD_MID_UPCYCLE", "SYSTEMIC_CAPITULATION_WATCH"]).any() else 0.49,
        "V2.3_Gated_Start+RS_Top8 (cap<=4m)": lambda g: run_v23_gated_top8(g, 4, True),
        "V2.3_Gated_StartOnly_Top8 (cap<=4m)": lambda g: run_v23_gated_top8(g, 4, False),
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
        rows.append({"Regime": rname, "Strategy": sname, "CAGR%": round(cagr, 1), "Vol%": round(vol, 1), "Sharpe": round(sh, 2), "MaxDD%": round(dd, 1), "Calmar": round(cal, 2)})

print(pd.DataFrame(rows).to_string(index=False))
