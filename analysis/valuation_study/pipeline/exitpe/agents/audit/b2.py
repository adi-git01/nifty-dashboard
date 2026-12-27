from pre import *
pd.set_option('display.width',250,'display.max_columns',60,'display.max_rows',300)
g=ns(); d=g["d"]; N=g["prep"](g["N"]); W=g["prep"](g["W"]); n=pd.concat(N.values()); w=pd.concat(W.values())
print("NSE rows",len(n),"no share count",n.s.isna().mean().round(3),"companies all-missing",n.groupby("tk").s.apply(lambda s:s.isna().all()).sum(),sorted(n.groupby("tk").s.apply(lambda s:s.isna().all())[lambda s:s].index)[:60])
print("repo: e missing",w.e.isna().mean().round(3),"s missing",w.s.isna().mean().round(3),"companies",w.groupby("tk").s.apply(lambda s:s.isna().all()).sum())
A0=g["R"].load()[0]; am=A0[A0.field=="np"].copy(); am["m"]=am.period.dt.month; z=set(n.groupby("tk").s.apply(lambda s:s.isna().all())[lambda s:s].index); print("annual year-end months of the missing", am[am.ticker.str[:-3].isin(z)].groupby("m").ticker.nunique().to_dict(),"no annual at all",len(z-set(am.ticker.str[:-3])))
# company year-end not March (any)
nm=am.groupby("ticker").m.agg(lambda s:(s!=3).any()); print("companies with any non-March FY",nm.sum())
# EPS level: panel NSE vs repo EPS same quarter ; vs proposal = filed EPS x split factor
k=n.merge(w[["tk","q","e","np"]],on=["tk","q"],suffixes=("","_r")); k["shf"]=k.shares_f; k["sf"]=k.s/k.shares_f
S=np.array([1,1.5,2,3,4,5,6,10,15,20,25,50,1.2,1.25,1.3333,1.6667,2.5,7.5,1.1,.1,.2,.5,.05]); 
def snap(v):
    if not np.isfinite(v) or v<=0: return np.nan
    j=S[np.argmin(np.abs(np.log(S/v)))]; return 1.0 if abs(np.log(v))<.22 else j if abs(np.log(j/v))<.2 else v
n["k"]=n.s/n.shares_f; n["ks"]=n.k.map(snap); n["impl"]=n.eps_f*n.shares_f; n["ok"]=((n.impl/n.np-1).abs()<.6)&(n.eps_f!=0); n["e2"]=(n.eps_f/n.ks).where(n.ok).fillna(n.e)
k=n.merge(w[["tk","q","e"]],on=["tk","q"],suffixes=("","_r")); k=k[k.e_r.abs()>.5]
for c in("e","e2"): r=k[c]/k.e_r; print(c,"vs repo EPS n",len(r),"off>5%",((r-1).abs()>.05).mean().round(3),"off>10%",((r-1).abs()>.1).mean().round(3),">25%",((r-1).abs()>.25).mean().round(3),r.quantile([.02,.05,.25,.5,.75,.95,.98]).round(2).tolist())
b=k[((k.e/k.e_r-1).abs()>.25)]; print("panel worst:",b.groupby("tk").size().sort_values(ascending=False).head(25).to_dict())
b=k[((k.e2/k.e_r-1).abs()>.25)]; print("proposal worst:",b.groupby("tk").size().sort_values(ascending=False).head(25).to_dict())
n=n.sort_values(["tk","q"]); n["ps"]=n.groupby("tk").e.transform(lambda s:s.rolling(4).sum()); n["f"]=n.groupby("tk").e2.transform(lambda s:s.rolling(4).sum()); u=n[(n.ps>1)&(n.f>1)].copy(); u["lr"]=np.log(u.ps/u.f); print("TTM panel vs owner-EPS TTM: |ln|>.1",(u.lr.abs()>.1).mean().round(3),">.25",(u.lr.abs()>.25).mean().round(3)); u["chg"]=u.groupby("tk").lr.diff(4); print("1y rerate error |>.1|",(u.chg.abs()>.1).mean().round(3),">.25",(u.chg.abs()>.25).mean().round(3))
print(n[n.tk=="CGPOWER"][["q","np","eps_f","shares_f","s","e","e2"]].head(16)); print(n[n.tk=="BHARTIARTL"][["q","np","eps_f","shares_f","s","e","e2"]].iloc[::2])
n.to_parquet("n_e2.parquet")
# demergers
J=g["J"]; D=g["DEM"]
for f in("train/velocity_train","LOCKED/velocity_test"):
    Y=pd.read_parquet(O+f+".parquet"); y=Y[Y.dem]; jd=J.groupby("ticker").date.apply(list).to_dict(); hit=[any(a<x<=b for x in jd.get(t+".NS",[])) for t,a,b in zip(y.ticker,y.date,y.end)]; print(f,"dem rows",len(y),"with the demerger price jump inside the horizon",sum(hit),"median r",y[hit].r.median() if sum(hit) else None, y[hit].ticker.unique() if sum(hit) else "")
    print("  absurd: |rerate|>2",(Y.rerate.abs()>2).mean().round(4),"|r|>2",(Y.r.abs()>2).sum(),"pe0>300",(Y.pe0>300).mean().round(3),"straddle in train", Y.straddle.sum() if "train" in f else "")
