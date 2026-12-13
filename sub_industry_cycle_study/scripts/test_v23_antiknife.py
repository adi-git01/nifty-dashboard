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

# Strictly causal monthly delta of mkt_s4_pct and bucket b50
m_s4 = p4.groupby("date")["mkt_s4_pct"].first().sort_index()
m_b50 = p4.groupby("date")["b50"].median().sort_index()
dts_all = list(m_s4.index)
consec_s4, prev_b50_m = {}, {}
c = 0
for i, d in enumerate(dts_all):
    c = (c + 1) if m_s4.loc[d] >= 55.0 else 0
    consec_s4[d] = c
    prev_b50_m[d] = m_b50.iloc[i - 1] if i >= 1 else m_b50.iloc[i]
p4["consec_s4"] = p4["date"].map(consec_s4)
p4["mkt_b50_med"] = p4["date"].map(m_b50)
p4["mkt_b50_prev"] = p4["date"].map(prev_b50_m)

def run_v23_clean(g: pd.DataFrame, capit_mode: str = "no_knife") -> float:
    """Compare clean no-knife handling during systemic capitulation:
      - 'cash_in_s4': NEVER buy Stage-4 directly; only buy clean non-avoid Stage-2 leaders (hold cash when market crashes)
      - 'turn_confirmed': During mkt_s4>=55% (consec<=4), ONLY step into coiled springs if mkt median b50 turned UP vs last month (b50 > prev_b50) or >= 25%
      - 'direct_s4': Buy Stage-4 coiled springs immediately when mkt_s4>=55% (consec<=4)
    """
    s4p = g["mkt_s4_pct"].iloc[0]
    cs4 = g["consec_s4"].iloc[0]
    b50_turn = g["mkt_b50_med"].iloc[0] > g["mkt_b50_prev"].iloc[0]

    if capit_mode == "direct_s4" and s4p >= 55.0 and cs4 <= 4:
        pool = g[(g["stage"] == "STAGE_4_DOWNCYCLE") & (~g["p1_veto"])].copy()
        if len(pool) >= 3:
            pool["rk"] = 0.5 * pool["P1"] + 0.5 * pool["P2"]
            return float(pool.nlargest(8, "rk")["fwd21"].mean()) - 0.25

    if capit_mode == "turn_confirmed" and s4p >= 55.0 and cs4 <= 4 and b50_turn:
        pool = g[(g["stage"] == "STAGE_4_DOWNCYCLE") & (~g["p1_veto"])].copy()
        if len(pool) >= 3:
            pool["rk"] = 0.5 * pool["P1"] + 0.5 * pool["P2"]
            return float(pool.nlargest(8, "rk")["fwd21"].mean()) - 0.25

    elig = g[
        (~g["Verdict_v21"].isin(["STAGE4_AVOID", "LATE_CYCLE_TRIM_ALERT"]))
        & (g["dist_dma200"] > 0)
        & (g["sl21"] > -0.25)
        & (g["b50"] >= 45.0)
        & (~g["p1_veto"])
    ].copy()
    if len(elig) == 0:
        return 0.49
    elig["rk"] = 0.50 * elig["Start_Score"].rank(pct=True) + 0.50 * elig["rs63"].rank(pct=True)
    picks = elig.nlargest(8, "rk")
    ret_eq = float(picks["fwd21"].mean()) - 0.25
    w_eq = min(1.0, len(picks) / 5.0)
    if s4p >= 55.0 and not b50_turn:
        w_eq = min(w_eq, 0.50)
    return w_eq * ret_eq + (1.0 - w_eq) * 0.49

rows = []
for rname, ylo, yhi in [("2017-2019", 2017, 2019), ("2021-2023", 2021, 2023), ("2024-2026", 2024, 2026), ("ALL 10Y (17-26)", 2017, 2026)]:
    sr = p4[(p4["yr"] >= ylo) & (p4["yr"] <= yhi)].dropna(subset=["fwd21"])
    dts = sorted(sr["date"].unique())
    for sname, fn in [
        ("Nifty500_TRI", lambda g: float(g["n500_f21"].iloc[0])),
        ("Naive_Top10_RS63", lambda g: float(g[g["is_naive_top10"]]["fwd21"].mean()) - 0.25 if g["is_naive_top10"].any() else 0.49),
        ("V2.3_CashInS4_NoKnife", lambda g: run_v23_clean(g, "cash_in_s4")),
        ("V2.3_TurnConfirmed_Capit", lambda g: run_v23_clean(g, "turn_confirmed")),
        ("V2.3_DirectS4_Capit", lambda g: run_v23_clean(g, "direct_s4")),
    ]:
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
