import numpy as np, pandas as pd
W = pd.read_parquet("data/weekly_enriched.parquet")
U = W[W.liquid & W.f6m.notna()].copy()
U["yr"] = U.date.dt.year
U["pool"] = (U.v3b_pct >= 80) & (U.simba_stage == 2) & U.above200.astype(bool)
U["stopb"] = pd.cut(U.fx_stop_pct.abs(), [0, 5, 8, 12, 20, 100], labels=["<5%", "5-8%", "8-12%", "12-20%", ">20%"])
U["stop_hit6"] = U.f6m_mae <= -U.fx_stop_pct.abs()
base_dbl, base_crash = (U.f12m >= 100).mean(), (U.f12m <= -40).mean()

def st(x, ref):
    if len(x) < 150: return None
    per = x.groupby("date").f6m_xu.mean().dropna()
    yr = x.groupby("yr").f6m_xu.mean()
    rp = ref.groupby("yr").f6m_xu.mean()
    return dict(n=len(x), share=len(x)/len(ref)*100,
                f3=x.f3m_xu.mean(), f6=x.f6m_xu.mean(), f12=x.f12m_xu.mean(),
                vs_ref6=x.f6m_xu.mean()-ref.f6m_xu.mean(),
                t6=per.mean()/(per.std()/np.sqrt(len(per)))/np.sqrt(26) if len(per)>5 else np.nan,
                hit6=(x.f6m_xu>0).mean()*100,
                yrs_beat_ref=f"{(yr.sub(rp).dropna()>0).sum()}/{yr.sub(rp).dropna().size}",
                mae6=x.f6m_mae.median(), mfe6=x.f6m_mfe.median(),
                dbl=(x.f12m>=100).mean()/base_dbl, crash=(x.f12m<=-40).mean()/base_crash)

groups = {"fx_action": "Action", "fx_state": "Event state", "supply": "Supply", "signature": "Pullback signature",
          "gate1": "Gate-1", "shakeout": "Shakeout", "stopb": "Stop distance"}
pd.set_option("display.width", 250)
out = []
for scope, ref in (("ALL liquid", U), ("POOL: V3B top20 + Stage2", U[U.pool])):
    for col, lab in groups.items():
        for v, x in ref.groupby(col, dropna=False, observed=True):
            r = st(x, ref)
            if r: out.append(dict(scope=scope, metric=lab, value=str(v), **r))
    # combos
    for name, m in {"BUY NOW + CLEAN AIR": (ref.fx_action=="BUY NOW")&(ref.supply=="CLEAN AIR"),
                    "BUY NOW + INSIDE shelf": (ref.fx_action=="BUY NOW")&(ref.supply=="INSIDE shelf"),
                    "BUY NOW + NEAR OVERHANG": (ref.fx_action=="BUY NOW")&(ref.supply=="NEAR OVERHANG"),
                    "GO + CLEAN AIR": (ref.fx_state=="GO")&(ref.supply=="CLEAN AIR"),
                    "VETO + any": ref.fx_state=="VETO",
                    "ABSORPTION + Gate1": (ref.signature=="ABSORPTION")&(ref.gate1==True),
                    "DISTRIBUTION + Gate1": (ref.signature=="DISTRIBUTION")&(ref.gate1==True)}.items():
        r = st(ref[m.fillna(False)], ref)
        if r: out.append(dict(scope=scope, metric="Combo", value=name, **r))
R = pd.DataFrame(out); R.to_csv("out/tech_study.csv", index=False)
print(f"all liquid n={len(U):,}  pool n={U.pool.sum():,}  pool f6 excess={U[U.pool].f6m_xu.mean():.2f}")
for s in R.scope.unique():
    print("\n=====", s)
    print(R[R.scope==s].drop(columns="scope").round(2).to_string(index=False))
# stop reliability
print("\nStop distance: share where 6M low breached the forensics stop")
print(U.groupby("stopb", observed=True).agg(n=("stop_hit6","size"), stop_hit=("stop_hit6","mean"), f6=("f6m_xu","mean")).round(3))
# year-by-year of key states inside pool
P = U[U.pool]
Y = pd.DataFrame({k: P[m].groupby("yr").f6m_xu.mean() - P.groupby("yr").f6m_xu.mean() for k, m in
   {"BUY NOW": P.fx_action=="BUY NOW", "WATCH": P.fx_action=="WATCH", "WAIT": P.fx_action=="WAIT", "VETO": P.fx_state=="VETO",
    "CLEAN AIR": P.supply=="CLEAN AIR", "INSIDE shelf": P.supply=="INSIDE shelf", "NEAR OVERHANG": P.supply=="NEAR OVERHANG",
    "FAR OVERHANG": P.supply=="FAR OVERHANG", "ABSORPTION": P.signature=="ABSORPTION", "DISTRIBUTION": P.signature=="DISTRIBUTION"}.items()}).round(1)
print("\nInside pool, year by year: excess 6M vs the pool average"); print(Y.to_string())
