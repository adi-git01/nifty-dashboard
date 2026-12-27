from pre import *
v=pd.concat([pd.read_parquet(O+f+".parquet") for f in("train/velocity_train","LOCKED/velocity_test")]); v["age"]=(v.date-v.last_q).dt.days
print("slope sign: corr(eps_slope,eps_accel2)",v[["eps_slope","eps_accel2"]].corr(method="spearman").iloc[0,1])
u=v[(v.date=="2022-09-01")&(v.h==1)]; print("stale vs fresh at 2022-09-01: n, median 1y r, mcap, pe0"); print(u.groupby(u.age>100).agg(n=("r","size"),r=("r","median"),m=("mcap","median"),pe=("pe0","median")))
for D in("2022-12-01","2023-06-01"):
    u=v[(v.date==D)&(v.h==1)]; print(D,u.groupby(u.ttm_eps_q.isna()).agg(n=("r","size"),r=("r","median"),m=("mcap","median")).to_string())
t=v[~v.test_co&~v.new_date&~v.straddle]; e=t[t.end=="2022-09-01"]; print("train rows ending 2022-09-01",len(e),"of",len(t))
print("pe>500 or eps tiny: pe0",(v.pe0>500).sum(),"pe_h",(v.pe_h>500).sum(),"min ttm eps/price",(v.ttm_eps_q/v.price)[v.ttm_eps_q>0].min())
g=ns(); sh=g["shares"]; w=g["w"]; w["s0"]=[sh(t+".NS",q) for t,q in zip(w.tk,w.q)]; w["s1"]=[sh(t+".NS",q-pd.DateOffset(years=1)) for t,q in zip(w.tk,w.q)]; r=np.log(w.s0/w.s1); print("repo: FY-in-progress vs last public share count |ln|>5%",(r.abs()>.05).mean().round(3),">20%",(r.abs()>.2).mean().round(3))
C=g["C"]; print("BOSCH",C["BOSCHLTD.NS"].dropna().iloc[[0,-1]],C["BOSCHLTD.NS"].loc["2021-06"].iloc[-1]); b=v[v.ticker=="BOSCHLTD"].drop_duplicates("date")[["date","src","price","ttm_eps_q","pe0"]]; print(b.iloc[::5])
