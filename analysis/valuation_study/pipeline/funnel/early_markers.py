import numpy as np, pandas as pd
W = pd.read_parquet("data/weekly_enriched.parquet")
W["sym"] = W.ticker.str.replace(".NS", "")
W = W.sort_values(["sym", "date"])
g = W.groupby("sym")
W["r1m"] = g.close.pct_change(4) * 100
W["r3m"] = g.close.pct_change(13) * 100
W["vol_x4"] = g.vol_x.transform(lambda s: s.rolling(4, min_periods=1).mean())
W["dd52"] = W.dist52
W["rs3_chg"] = W.rs3m - g.rs3m.shift(8)          # RS acceleration over 2 months
W["ind_rs_chg"] = W.ind_rs63 - g.ind_rs63.shift(8)
W["ind_b200_chg"] = W.ind_b200 - g.ind_b200.shift(8)
W["ma50_slope"] = g.close.transform(lambda s: s.rolling(10).mean().pct_change(4)) * 100
W["is_go"] = (W.fx_state == "GO").astype(float)
W["clean"] = (W.supply == "CLEAN AIR").astype(float)
W["above_both"] = (W.above50.astype(bool) & W.above200.astype(bool)).astype(float)
FEAT = {"RS 3M": "rs3m", "RS 6M": "rs6m", "RS 3M change (8w)": "rs3_chg", "12M momentum": "r12_10", "3M return": "r3m",
        "1M return": "r1m", "Dist from 52w high": "dd52", "Dist from 200 DMA": "dist200", "50-DMA slope": "ma50_slope",
        "Volume vs avg (4w)": "vol_x4", "Up-days share (FIP)": "updays", "Top-3-day share": "top3",
        "Ghoomega count": "g_n", "Machayega count": "m_n", "Timeframes aligned": "mtf",
        "Industry rank": "ind_rank_pct", "Industry RS63": "ind_rs63", "Industry RS change": "ind_rs_chg",
        "Industry % >200DMA": "ind_b200", "Industry breadth change": "ind_b200_chg", "Market median >200DMA": "med_b200",
        "PAT growth (PIT)": "pat_yoy", "Sales growth (PIT)": "sales_yoy", "ROCE (PIT)": "roce", "Turnover Cr": "turn_cr",
        "Event GO": "is_go", "CLEAN AIR": "clean", "Above 50&200": "above_both"}

# ---------- A: the 56 hindsight winners — where did they rank vs all liquid stocks, 4 and 8 weeks after their low?
S = pd.read_csv("out/oracle_swings.csv", parse_dates=["low", "peak"])
L = W[W.liquid]
rows = []
for _, s in S.iterrows():
    d = W[(W.sym == s.sym) & (W.date >= s.low)].date
    for k in (0, 4, 8, 13):
        if len(d) <= k: continue
        dt = d.iloc[k]
        X = L[L.date == dt]
        me = W[(W.sym == s.sym) & (W.date == dt)]
        if me.empty or len(X) < 100: continue
        r = dict(cycle=s.cycle, sym=s.sym, wk=k)
        for n, c in FEAT.items():
            v = me[c].iloc[0]
            r[n] = (X[c] < v).mean() * 100 if pd.notna(v) else np.nan
        rows.append(r)
A = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print("A) Hindsight winners: median percentile vs all liquid stocks, k weeks after the ideal low (50 = average)")
print(A.groupby("wk")[list(FEAT)].median().T.round(0).to_string())

# ---------- B: systematic, before V3B picks them (v3b_pct < 80): which feature deciles predict a doubler next 12M?
U = W[W.liquid & W.f12m.notna() & (W.v3b_pct < 80)].copy()
base = (U.f12m >= 100).mean(); basec = (U.f12m <= -40).mean()
U["yr"] = U.date.dt.year
out = []
for n, c in FEAT.items():
    x = U[[c, "date", "f12m", "f6m_xu", "yr"]].dropna()
    if x[c].nunique() < 3: continue
    if x[c].nunique() <= 8:
        top = x[x[c] == x[c].max()]; bot = x[x[c] == x[c].min()]
    else:
        q = x.groupby("date")[c].rank(pct=True)
        top, bot = x[q >= 0.9], x[q <= 0.1]
    yr = top.groupby("yr").f6m_xu.mean() - x.groupby("yr").f6m_xu.mean()
    out.append(dict(feature=n, dbl_lift_top=(top.f12m >= 100).mean() / base, dbl_lift_bot=(bot.f12m >= 100).mean() / base,
                    crash_lift_top=(top.f12m <= -40).mean() / basec, f6x_top=top.f6m_xu.mean(), f6x_bot=bot.f6m_xu.mean(),
                    yrs_top_pos=f"{(yr > 0).sum()}/{len(yr)}"))
B = pd.DataFrame(out).sort_values("dbl_lift_top", ascending=False)
print(f"\nB) Not-yet-V3B stock-weeks n={len(U):,}; base doubler rate {base*100:.1f}%. Top decile (or top value) of each feature:")
print(B.round(2).to_string(index=False))
A.to_csv("out/early_case_pct.csv", index=False); B.to_csv("out/early_markers.csv", index=False)
