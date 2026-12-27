"""Join each frozen prediction with what happened later. Only this file reads the future."""
import sys, os, glob, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.special import ndtr
D="/tmp/valstudy/valbt2/data"; sys.path.insert(0,os.path.dirname(D)); import run as R
A,Q,F=R.load(); A=A[~A.field.isin(["mcap_cr","price_scr"])]
C=pd.read_parquet(f"{D}/close.parquet"); Ad=pd.read_parquet(f"{D}/adj.parquet"); END=C.index.max(); Cf=C.ffill(limit=10); Af=Ad.ffill(limit=10)
J=pd.read_csv(f"{D}/jumps.csv",parse_dates=["date"]).sort_values(["ticker","date"])
# one-off bad ticks that reverse within a week are not splits; two genuine crashes stay in
g_=J.groupby("ticker"); rev=((J.ln+g_.ln.shift(-1)).abs()<.15)&((g_.date.shift(-1)-J.date).dt.days<=7); J=J[~(rev|rev.groupby(J.ticker).shift(1,fill_value=False))]; J=J[~J.ticker.isin(["CCAVENUE.NS","YESBANK.NS"])]
DEMERGER={t+".NS" for t in "ABFRL RAYMOND QUESS SHANKARA SKFINDIA ALLCARGO DCMSRIND VEDL INDIAGLYCO NIITLTD MIRZAINT STAR".split()}
BADBASIS={t+".NS" for t in "SUVEN PASHUPATI VGL SILVERTUC".split()}
_a=pd.read_parquet(R.R+"/data/nse/peer_archive_2018_2024.parquet",columns=["symbol","date","close"]); _a["date"]=pd.to_datetime(_a.date); _a["symbol"]=_a.symbol.astype(str)+".NS"; NSE=_a.pivot_table(index="date",columns="symbol",values="close",aggfunc="last").ffill(limit=10)
def conflict(t,d,p):
    if t in DEMERGER or t not in NSE or not NSE.index[0]<=d<=NSE.index[-1]: return False
    v=NSE.loc[:d,t].iloc[-1]; return bool(np.isfinite(v) and not 0.8<=p/v<=1.25)
X=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{D}/pred_*.parquet"))],ignore_index=True); X["t"]=X.ticker+".NS"
def P(f): return A[A.field==f].pivot_table(index="period",columns="ticker",values="value",aggfunc="last").sort_index()
fy=lambda z: z[z.index.month==3]
eps,npf,eqc,rsv=map(lambda f: fy(P(f)),["eps","np","eq_cap","reserves"]); sh=(npf/eps).where((npf.abs()>0)&(eps.abs()>0)); sh=sh.where(sh>0)
bv=(eqc.fillna(0)+rsv)/sh
q=Q[(Q.field=="np")&Q.period.dt.month.isin([3,6,9,12])].pivot_table(index="period",columns="ticker",values="value",aggfunc="last").sort_index(); q=q[q.index>="2023-06-30"]; ttm=q.rolling(4,min_periods=4).sum(); shf=sh.ffill(limit=2)
def eps_at(t,d,mode,base_fy,h):
    """EPS / BVPS publicly known on day d."""
    if mode=="A":
        if h<1: return np.nan
        y=pd.Timestamp(base_fy.year+int(h),3,31); 
        return eps.at[y,t] if y in eps.index and t in eps else np.nan
    lag=lambda p: 60 if p.month==3 else 45
    k=[p for p in ttm.index if p+pd.Timedelta(days=lag(p))<=d]
    if not k or t not in ttm: return np.nan
    v=ttm.at[k[-1],t]; s=[p for p in sh.index if p+pd.Timedelta(days=60)<=d]; s=shf.at[s[-1],t] if s and t in shf else np.nan
    return v/s
opa=fy(P("op")); opt=Q[(Q.field=="op")&Q.period.dt.month.isin([3,6,9,12])].pivot_table(index="period",columns="ticker",values="value",aggfunc="last").sort_index(); opt=opt[opt.index>="2023-06-30"].rolling(4,min_periods=4).sum()
def eb_at(t,d,mode,base_fy,h):
    if mode=="A":
        if h<1: return np.nan
        y=pd.Timestamp(base_fy.year+int(h),3,31); return opa.at[y,t]/shf.at[y,t] if y in opa.index and t in opa and y in shf.index and t in shf else np.nan
    k=[p for p in opt.index if p+pd.Timedelta(days=60 if p.month==3 else 45)<=d]
    if not k or t not in opt: return np.nan
    s_=[p for p in sh.index if p+pd.Timedelta(days=60)<=d]; return opt.at[k[-1],t]/shf.at[s_[-1],t] if t in shf else np.nan
def bv_at(t,d,mode,base_fy,h):
    if mode=="A":
        if h<1: return np.nan
        y=pd.Timestamp(base_fy.year+int(h),3,31)
    else: y=[p for p in bv.index if p+pd.Timedelta(days=60)<=d][-1]
    return bv.at[y,t] if y in bv.index and t in bv else np.nan
rows=[]; Hs=(0.5,1,2,3)
JG=J.groupby("ticker").date.apply(list).to_dict()
X=X.reset_index(names="pid")
X["conf_px"]=[conflict(t,d,p) for t,d,p in zip(X.t,X.date,X.price)]; print("price conflicts with NSE archive:",X.conf_px.sum(),"stock-dates",X[X.conf_px].t.nunique(),"stocks")
rec=X.to_dict("records"); idx=C.index
for r in rec:
    d0=r["date"]; base_fy=pd.Timestamp(d0.year if d0>=pd.Timestamp(d0.year,5,30) else d0.year-1,3,31)
    for h in Hs:
        d=d0+pd.DateOffset(months=int(h*12))
        if d>END: continue
        p=idx[idx<=d][-1]; pr=Cf.at[p,r["t"]]; a0=Af.at[idx[idx<=d0][-1],r["t"]]; a1=Af.at[p,r["t"]]
        jump=any(d0<x<=d or (x>d and r["t"] not in DEMERGER) for x in JG.get(r["t"],[])) or r["t"] in BADBASIS or r["conf_px"]
        k=str(h) if h==0.5 else str(int(h))
        o=dict(pid=r["pid"],h=h,dt_h=p,p_h=pr,tr=a1/a0-1 if a0>0 else np.nan,jump=jump,delist=not np.isfinite(pr))
        bf=r["ident"]=="BFSI"; o["e0"]=r["bvps0"] if bf else r["ttm_eps"]; o["e_h"]=(bv_at if bf else eps_at)(r["t"],p,r["mode"],base_fy,h); o["eps_h"]=eps_at(r["t"],p,r["mode"],base_fy,h)
        if bf and h==0.5: o["e_h"]=np.nan                       # book value is only published once a year
        # price-vs-business growth: for the Mar-2020 cohort the year already under way (FY20) is the base
        o["g_h"],o["g_0"]=o["e_h"],o["e0"]
        if d0==pd.Timestamp("2020-03-31"):
            fn=bv_at if bf else eps_at; o["g_0"]=fn(r["t"],p,"A",base_fy,1); o["g_h"]=fn(r["t"],p,"A",base_fy,h+1) if h>=1 else np.nan
        # like-for-like business test: lenders on book, asset-heavy on EBITDA/share, others on EPS with the engine's growth path rebased to reported EPS
        k0=1.0
        if r["ev"]: o["e0"],o["e_h"]=r["eb0"],eb_at(r["t"],p,r["mode"],base_fy,h)
        elif not bf: k0=r["ttm_eps"]/r["lev0"] if r["lev0"]>0 else np.nan
        for s in("bear","base","bull"):
            o["fv_"+s]=r[f"fv{k}_{s}"]; o["lv_"+s]=(r[f"fv{k}_{s}"]+r["nd"])/r["m_"+s] if r["ev"] and r[f"fv{k}_{s}"]>1.0 else np.nan if r["ev"] else r[f"l{k}_{s}"]*k0
        rows.append(o)
Y=pd.DataFrame(rows).merge(X[["pid","ticker","name","date","mode","sector","sub","ident","track","price","mcap","turn","rating","raw","cmp_pct","gates","conf","u","hurdle","pb","pm","pu","spot","own","peer","ev","m_bear","m_base","m_bull","pv_bear","pv_base","pv_bull","lev0","g_base","v3","regime","traps","np_worst","np_neg","roce_med","opm_rng","s_cagr","yrs"]],on="pid")
# where the later price sits in the horizon distribution (engine's own log-normal mixture, closed form)
b0,b1,b2=Y.fv_bear.clip(lower=1e-6),None,None; b1=np.maximum(Y.fv_base,b0*1.02); b2=np.maximum(Y.fv_bull,b1*1.02)
s0=np.clip(np.log(b1/b0)*.38*Y.u,.06,.28); s1=np.clip(.5*np.log(b2/b0)*.35*Y.u,.06,.24); s2=np.clip(np.log(b2/b1)*.38*Y.u,.06,.28)
cdf=lambda p: Y.pb*ndtr((np.log(p)-np.log(b0))/s0)+Y.pm*ndtr((np.log(p)-np.log(b1))/s1)+Y.pu*ndtr((np.log(p)-np.log(b2))/s2)
Y["pit"]=cdf(Y.p_h)
def zone(v,a,b,c):
    m1,m2=np.sqrt(a*b),np.sqrt(b*c)
    return np.select([~np.isfinite(v),v<a,v<m1,v<m2,v<=c],["NA","below bear","bear","base","bull"],"above bull")
Y["zone"]=zone(Y.p_h,Y.fv_bear,Y.fv_base,Y.fv_bull); Y["bzone"]=zone(Y.e_h,Y.lv_bear,Y.lv_base,Y.lv_bull)

def typ(r):
    if r.ident=="BFSI": return "Lender"
    if r.ident=="COMMODITY": return "Commodity"
    if r.np_neg or r.np_worst<=-0.40: return "Cyclical / erratic"
    if r.yrs>=4 and r.roce_med>=18 and r.s_cagr>=0.10 and r.np_worst>-0.20: return "Steady compounder"
    if r.ev: return "Asset-heavy"
    return "Ordinary"
a0=R.pd.read_csv(R.R+"/data/fundamentals_annual.csv"); hd=a0[a0.field.isin(["mcap_cr","price_scr"])].pivot_table(index="ticker",columns="field",values="value",aggfunc="last"); now=hd.mcap_cr/hd.price_scr
last=sh.ffill().iloc[-1]; rt=(X.mcap/X.price)/X.t.map(last); lv=X.t.map(last)/X.t.map(now); X["ok_data"]=(rt.between(0.02,1.25)|rt.isna())&(lv.between(0.5,3.5)|lv.isna()); Y["ok_data"]=Y.pid.map(X.set_index("pid").ok_data); print("share-count check fails:",(~X.ok_data).sum(),"of",len(X))
rk=X.where(X.ok_data).groupby(["date","mode"]).mcap.rank(ascending=False); Y["rk"]=Y.pid.map(rk.set_axis(X.pid)); Y["cap"]=pd.cut(Y.rk,[0,100,250,500,9999],labels=["Large","Mid","Small","Micro"]).astype(str)
XT=X.apply(typ,axis=1); Y["type"]=Y.pid.map(XT.set_axis(X.pid))
Y.to_parquet(f"{D}/scored.parquet"); X.assign(type=XT).to_parquet(f"{D}/preds.parquet"); print(Y.shape, Y.groupby(["mode","date","h"]).size().unstack())
