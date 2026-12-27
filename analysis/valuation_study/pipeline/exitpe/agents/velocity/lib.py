from __future__ import annotations
import numpy as np,pandas as pd
B="/tmp/valstudy/exitpe/train/"
MET=("eps","core","ebitda","sales"); DEF=("yoy","accel","accel2","slope","sue","npos","qoq","ttm_step","ttm_g")
COV=[pd.Timestamp("2020-09-01"),pd.Timestamp("2021-09-01")]
def rk(x): return pd.Series(x).rank().values
def load():
    v=pd.read_parquet(B+"velocity_train.parquet"); e=pd.read_parquet(B+"engine_train.parquet")
    # 2020-03-31 engine date has no velocity (panel is 1st of month): borrow 1 Mar 2020, which was public earlier
    vel=[c[2:] for c in e if c.startswith("v_")]; q=v[v.date=="2020-03-01"].drop_duplicates("ticker").set_index("ticker")[vel]
    i=(e.date=="2020-03-31").values
    for c in vel: e.loc[i,"v_"+c]=e.ticker[i].map(q[c]).values
    e=e.rename(columns={"v_"+c:c for c in vel})
    for d in (v,e):
        for m in MET: d[m+"_slope"]*=-1                       # builder's slope has the sign flipped (minus = accelerating)
        d["runrate"]=np.log(d.runrate.where(d.runrate>0)).clip(-1.5,1.5)
    v["lpe0"]=np.log(v.pe0); v["lpeh"]=np.log(v.pe_h.where(v.pe_h>0))
    g=v.eps_ttm_g.clip(-1.99,1.99); v["lpen"]=np.log(v.price/(v.ttm_eps_q*(1+(1-g/2)/(1+g/2))/2).where(v.ttm_eps_q>0))   # price / two-year average EPS
    v["lps"]=np.log(v.pe0/ v.pe0)                             # placeholder
    e["lm0"]=np.log(e.m0); e["t0"]=np.log((e.mstar/e.m0).where(e.mstar>0)); e["tb"]=np.log((e.mstar/e.m_base).where(e.mstar>0)); e["egf"]=np.log(e.E_base/e.E0.where(e.E0>0)); e["gap"]=np.log(e.m0/e.m_base)
    for d,c in((v,("r","rerate","eg","lpe0","lpeh","lpen")),(e,("r","t0","tb","lm0","egf","gap"))):
        for k in c:
            z=d.groupby(["h","date"])[k]; d[k]=d[k].clip(z.transform(lambda s:s.quantile(.02)),z.transform(lambda s:s.quantile(.98)))
    return v,e
def pic(x,y,c=None,g=None,n=30):
    """rank correlation, optionally controlling for c (rank) and for groups g"""
    k=np.isfinite(x)&np.isfinite(y); 
    if c is not None: k&=np.isfinite(c)
    if g is not None: k&=pd.notna(g)
    if k.sum()<n: return np.nan
    X=[rk(x[k]),rk(y[k])]+([rk(c[k])] if c is not None else [])
    if g is not None: gg=pd.Series(g[k]); X=[a-pd.Series(a).groupby(gg.values).transform("mean").values for a in X]
    X=[a-a.mean() for a in X]
    if c is not None: X=[a-X[2]*(a@X[2])/(X[2]@X[2]) for a in X[:2]]
    s=np.sqrt((X[0]@X[0])*(X[1]@X[1])); return X[0]@X[1]/s if s>0 else np.nan
def bydate(d,x,y,c=None,g=None): return pd.Series({t:pic(z[x].values.astype(float),z[y].values.astype(float),z[c].values.astype(float) if c else None,z[g].values if g else None) for t,z in d.groupby("date")}).dropna()
def fmt(s): return f"{s.median():+.2f} {int((np.sign(s)==np.sign(s.median())).sum())}/{len(s)}" if len(s) else "-"
