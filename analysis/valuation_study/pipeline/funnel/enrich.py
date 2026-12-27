"""Add cross-sectional ranks, industry (V3-Cycle) states, market throttle and the PIT business gate to the weekly panel."""
import sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/user/nifty-dashboard")
import numpy as np
import pandas as pd

D = "/tmp/valstudy/funnel/data"
W = pd.read_parquet(f"{D}/weekly_signals.parquet")
W["date"] = pd.to_datetime(W["date"]).astype("datetime64[ns]")
W["sym"] = W.ticker.str.replace(".NS", "", regex=False)
W["liquid"] = (W.turn_cr >= 2.0) & (W.close >= 20)

# ---- cross-sectional ranks inside the liquid universe each week (V3-Lean style)
def z(s):
    return (s - s.mean()) / (s.std() + 1e-9)
L = W[W.liquid].copy()
g = L.groupby("date")
L["v3a_pct"] = g.r12_10.rank(pct=True) * 100
L["fip"] = g.updays.transform(z) - g.top3.transform(z)
L["v3b_score"] = 0.5 * g.r12_10.transform(z) + 0.5 * L.groupby("date").fip.transform(z)
L["v3b_pct"] = L.groupby("date").v3b_score.rank(pct=True) * 100
L["rs6_pct"] = g.rs6m.rank(pct=True) * 100
L["rs3_pct"] = g.rs3m.rank(pct=True) * 100
W = W.merge(L[["ticker", "date", "v3a_pct", "v3b_pct", "rs6_pct", "rs3_pct"]], on=["ticker", "date"], how="left")

# ---- universe-EW forward returns (liquid names) -> excess vs the average stock, not just the index
for k in ("f1m", "f3m", "f6m", "f12m"):
    ew = W[W.liquid].groupby("date")[k].mean().rename(k + "_ew")
    W = W.merge(ew, on="date", how="left")
    W[k + "_xu"] = W[k] - W[k + "_ew"]

# ---- industry state (monthly V3-Cycle, causal) mapped to each stock
from utils.nifty1000_list import SUB_INDUSTRY_MAP
alias = {"Banks": "Banks_Core", "Aerospace & Defense": "Defense_Expanded", "Non - Ferrous Metals": "Non_Ferrous_Expanded",
         "Auto Components & Equipments": "Auto Components"}
W["sub_ind"] = W.ticker.map(SUB_INDUSTRY_MAP).map(lambda s: alias.get(s, s) if isinstance(s, str) else s)
I = pd.read_parquet(f"{D}/industry_v3_monthly.parquet")
I["ind_state"] = np.select([I.hard_exit_v3, I.soft_trim_v3, I.start_v3, I.stage.str.startswith("STAGE_2")],
                           ["HARD_EXIT", "SOFT_TRIM", "START", "CLEAN_S2"], "OTHER")
I["ind_rank_pct"] = I.groupby("date").rank_ew4.rank(pct=True, ascending=True) * 100 if "rank_ew4" in I else np.nan
I = I.rename(columns={"sub_industry": "sub_ind", "stage": "ind_stage", "date": "idate"})[
    ["sub_ind", "idate", "ind_state", "ind_stage", "ind_rank_pct", "rs63", "b200", "b50"]].rename(columns={"rs63": "ind_rs63", "b200": "ind_b200", "b50": "ind_b50"})
I["idate"] = pd.to_datetime(I["idate"]).astype("datetime64[ns]")
I = I.sort_values("idate")
W = W.sort_values("date")
parts = []
for si, grp in W.groupby("sub_ind", dropna=False):
    ii = I[I.sub_ind == si]
    if len(ii) and isinstance(si, str):
        grp = pd.merge_asof(grp.sort_values("date"), ii.drop(columns="sub_ind"), left_on="date", right_on="idate", direction="backward")
    parts.append(grp)
W = pd.concat(parts, ignore_index=True)

M = pd.read_parquet(f"{D}/market_throttle_monthly.parquet").reset_index()
M = M.rename(columns={M.columns[0]: "mdate"})[["mdate", "mkt_exp", "mkt_regime", "med_b200"]].sort_values("mdate")
M["mdate"] = pd.to_datetime(M["mdate"]).astype("datetime64[ns]")
W = pd.merge_asof(W.sort_values("date"), M, left_on="date", right_on="mdate", direction="backward")

# ---- PIT business gate (G4c-style earnings inflection on +92d lagged annual data), refreshed monthly
from utils import tf_max_alpha as tf
months = pd.date_range(W.date.min(), W.date.max(), freq="ME")
rows = []
for m in months:
    f = tf.load_pit_annual_fundamentals("/home/user/nifty-dashboard", as_of=m)
    if f is None or f.empty:
        continue
    ok = ((f.sales_yoy >= 10) & (f.pat_yoy >= 16) & (f.pat_yoy >= f.sales_yoy) & (f.roce_eff >= 12) & (f.d_opm >= -0.5)
          & (f.bad_cash_3y == 0) & (f.inv_trap == 0))
    rows.append(pd.DataFrame(dict(sym=f.index, bdate=m, ei_pass=ok.values, roce=f.roce_eff.values, pat_yoy=f.pat_yoy.values,
                                  sales_yoy=f.sales_yoy.values, bad_cash=f.bad_cash_3y.values)))
B = pd.concat(rows, ignore_index=True)
B["bdate"] = pd.to_datetime(B["bdate"]).astype("datetime64[ns]")
B = B.sort_values("bdate")
W = pd.merge_asof(W.sort_values("date"), B, left_on="date", right_on="bdate", by="sym", direction="backward")
W.to_parquet(f"{D}/weekly_enriched.parquet", index=False)
print(W.shape, W.ind_state.value_counts(dropna=False).to_dict(), W.ei_pass.value_counts(dropna=False).to_dict())
