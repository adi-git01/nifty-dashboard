"""Q1: which dashboard tools work? Event study on the weekly PIT panel (liquid names, next-open entry).

For every tool state: forward 3/6/12-month return in excess of the average liquid stock, hit rate, overlap-adjusted t,
share of calendar years positive, and lift on eventual doublers (f12m >= +100%) / crashes (f12m <= -40%).
"""
import sys
import numpy as np
import pandas as pd

D = "/tmp/valstudy/funnel/data"
O = "/tmp/valstudy/funnel/out"
W = pd.read_parquet(f"{D}/weekly_enriched.parquet")
U = W[W.liquid & W.f6m.notna()].copy()
U["yr"] = U.date.dt.year
base_dbl = (U.f12m >= 100).mean()
base_crash = (U.f12m <= -40).mean()

S = {
    # trend / stage
    "Stage 1 (SIMBA)": U.simba_stage == 1, "Stage 2 (SIMBA)": U.simba_stage == 2,
    "Stage 3 (SIMBA)": U.simba_stage == 3, "Stage 4 (SIMBA)": U.simba_stage == 4,
    "Above 50 & 200 DMA": U.above50 & U.above200, "Below 200 DMA": ~U.above200,
    "Within 5% of 52w high": U.dist52 >= -5, "40%+ below 52w high": U.dist52 <= -40,
    # relative strength / V3-Lean
    "RS 6M top 20%": U.rs6_pct >= 80, "RS 6M bottom 20%": U.rs6_pct <= 20, "RS 3M top 20%": U.rs3_pct >= 80,
    "V3-Lean (V3B) top 5%": U.v3b_pct >= 95, "V3-Lean (V3B) top 20%": U.v3b_pct >= 80,
    "12M momentum (V3A) top 5%": U.v3a_pct >= 95, "V3B bottom 20%": U.v3b_pct <= 20,
    # SIMBA
    "SIMBA Ghoomega (all 7)": U.simba_g == True, "Ghoomega >= 5 of 7": U.g_n >= 5,
    "SIMBA Machayega (all 5)": U.simba_m == True, "Machayega >= 4 of 5": U.m_n >= 4,
    "SIMBA VCP": U.vcp == True, "SIMBA volume dry-up": U.dryup == True, "SIMBA 3 timeframes aligned": U.mtf == 3,
    # technicals forensics
    "Forensics Gate-1 pass": U.gate1 == True, "Action BUY NOW": U.fx_action == "BUY NOW",
    "Action BUY ON TRIGGER": U.fx_action == "BUY ON TRIGGER", "Action AVOID": U.fx_action == "AVOID",
    "Pullback ABSORPTION": U.signature == "ABSORPTION", "Pullback DISTRIBUTION": U.signature == "DISTRIBUTION",
    "BUY NOW + ABSORPTION": (U.fx_action == "BUY NOW") & (U.signature == "ABSORPTION"),
    "Supply CLEAN AIR": U.supply == "CLEAN AIR", "Supply NEAR OVERHANG": U.supply == "NEAR OVERHANG",
    "Shakeout": U.shakeout == True, "Event GO": U.fx_state == "GO", "Event VETO": U.fx_state == "VETO",
    # volume / breakout
    "Breakout: new high on 2x volume": (U.dist52 >= -2) & (U.vol_x >= 2),
    # industry (V3-Cycle)
    "Industry START (V3)": U.ind_state == "START", "Industry CLEAN Stage 2": U.ind_state == "CLEAN_S2",
    "Industry SOFT_TRIM": U.ind_state == "SOFT_TRIM", "Industry HARD_EXIT": U.ind_state == "HARD_EXIT",
    "Industry EW4 rank top 20%": U.ind_rank_pct >= 80, "Industry EW4 rank bottom 20%": U.ind_rank_pct <= 20,
    # business / market
    "Business: PIT earnings pass (G4c)": U.ei_pass == True, "Business: fails / no data": U.ei_pass != True,
    "Market throttle >= 80%": U.mkt_exp >= 0.8, "Market throttle <= 40%": U.mkt_exp <= 0.4,
}


def stats(m, name):
    x = U[m.fillna(False)]
    if len(x) < 200:
        return None
    out = dict(tool=name, n=len(x), stocks=x.ticker.nunique(), share=len(x) / len(U) * 100)
    for k, wk in (("f3m", 13), ("f6m", 26), ("f12m", 52)):
        col = k + "_xu"
        per = x.groupby("date")[col].mean().dropna()
        out[k + "_x"] = x[col].mean()
        out[k + "_med"] = x[col].median()
        out[k + "_t"] = per.mean() / (per.std(ddof=1) / np.sqrt(len(per))) / np.sqrt(wk) if len(per) > 5 else np.nan
    out["hit6"] = (x.f6m_xu > 0).mean() * 100
    yr = x.groupby("yr").f6m_xu.mean()
    out["years_pos"] = f"{(yr > 0).sum()}/{len(yr)}"
    out["dbl_lift"] = (x.f12m >= 100).mean() / base_dbl if base_dbl else np.nan
    out["crash_lift"] = (x.f12m <= -40).mean() / base_crash if base_crash else np.nan
    out["mae6"] = x.f6m_mae.median()
    return out


R = pd.DataFrame([r for r in (stats(m, k) for k, m in S.items()) if r])
R = R.sort_values("f6m_x", ascending=False)
R.to_csv(f"{O}/q1_tool_scorecard.csv", index=False)
pd.set_option("display.width", 260)
print(f"Universe: {len(U):,} liquid stock-weeks, {U.ticker.nunique()} stocks, {U.date.min():%Y-%m} .. {U.date.max():%Y-%m}; "
      f"base doubler rate {base_dbl*100:.1f}%, crash rate {base_crash*100:.1f}%")
print(R.round(2).to_string(index=False))

# year-by-year for the main tools
keys = ["Stage 2 (SIMBA)", "V3-Lean (V3B) top 5%", "RS 6M top 20%", "SIMBA Ghoomega (all 7)", "Action BUY NOW",
        "Pullback ABSORPTION", "Industry CLEAN Stage 2", "Industry HARD_EXIT", "Business: PIT earnings pass (G4c)"]
Y = pd.DataFrame({k: U[S[k].fillna(False)].groupby("yr").f6m_xu.mean() for k in keys}).round(1)
Y.to_csv(f"{O}/q1_by_year.csv")
print(Y.to_string())
