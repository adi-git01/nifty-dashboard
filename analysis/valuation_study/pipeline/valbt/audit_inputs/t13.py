from h import *
import glob
pd.set_option("display.width",220); pd.set_option("display.max_columns",40); np.seterr(all="ignore")
R=make(); A,Q,F=R.load(); X=pd.concat([pd.read_parquet(f) for f in glob.glob(B+"/data/pred_*.parquet")],ignore_index=True); X["t"]=X.ticker+".NS"
q=Q[(Q.field=="np")&Q.period.dt.month.isin([3,6,9,12])]; print("np quarters by period:",q[q.period>="2022-06-30"].groupby("period").ticker.nunique().to_dict())
for d in ["2024-09-01","2025-03-01","2025-09-01","2026-03-01"]:
    D=pd.Timestamp(d); lag=pd.to_timedelta(np.where(q.period.dt.month==3,60,45),unit="D"); z=q[q.period+lag<=D].groupby("ticker").size().reindex(X[(X.date==D)&(X["mode"]=="Q")].t); print(d,"quarters known: median",z.median(),"share >=8:",round((z>=8).mean(),2),">=5",round((z>=5).mean(),2)); x=X[(X.date==D)&(X["mode"]=="Q")]; print("  u",x.u.mean().round(2),"LOW",(x.conf=="LOW").mean().round(2),"g_base",round(x.g_base.median(),3), "max period",q[q.period+lag<=D].period.max())
s=Q[Q.field.isin(["promoters","fii"])]; print("shareholding first",s.period.min(), s[s.period<="2024-06-30"].period.value_counts().head(8).to_dict())
a=A[A.field=="np"]; print("annual np rows by FY:",a[a.period.dt.month==3].groupby("period").ticker.nunique().tail(16).to_dict())
# business error with like-for-like measures, mode A
Af=A[A.period.dt.month==3]; pv=lambda f: Af[Af.field==f].pivot_table(index="period",columns="ticker",values="value",aggfunc="last"); eps,np_,op=pv("eps"),pv("np"),pv("op"); sh=(np_/eps).where((np_>0)&(eps>0))
Z=X[(X["mode"]=="A")&(X.ident!="BFSI")&X.gates&(X.date.dt.month==9)].copy()
def look(T,t,y): 
    p=pd.Timestamp(y,3,31); return T.at[p,t] if p in T.index and t in T else np.nan
for h in (1,3):
    Z["e"]=[look(eps,t,d.year+h) for t,d in zip(Z.t,Z.date)]; Z["o"]=[look(op,t,d.year+h)/look(sh,t,d.year+h) for t,d in zip(Z.t,Z.date)]; Z["o0"]=[look(op,t,d.year)/look(sh,t,d.year) for t,d in zip(Z.t,Z.date)]
    k=Z[(Z.e>0)].copy(); k["raw"]=np.log(k.e/k[f"l{h}_base"]); k["scaled"]=np.log((k.e/k.ttm_eps)/(k[f"l{h}_base"]/k.lev0)); k["ebm"]=(k[f"fv{h}_base"]+k.nd)/k.m_base; k["eb"]=np.where(k.ev,np.log(k.o/k.ebm),np.nan)
    f=lambda s:round((np.exp(s.median())-1)*100,1); inz=lambda g:round(100*((g.e<g[f"l{h}_bear"])).mean())
    print("h",h); print(k.groupby("track").apply(lambda g:pd.Series(dict(n=len(g),raw_med=f(g.raw),growth_scaled_med=f(g.scaled),ebitda_med=f(g.eb),raw_absmed=f(g.raw.abs()),scaled_absmed=f(g.scaled.abs()),ebitda_absmed=f(g.eb.abs()),pct_below_bear=inz(g)))))
