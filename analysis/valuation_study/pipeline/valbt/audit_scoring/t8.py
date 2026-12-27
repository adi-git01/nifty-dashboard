from base import *
Y,X,K=get(); A=pd.read_parquet("A.parquet")
def P(fl): x=A[(A.field==fl)&(A.period.dt.month==3)]; return x.pivot_table(index="period",columns="ticker",values="value",aggfunc="last")
n,e,op=P("np"),P("eps"),P("op"); sh=(n/e).where((n!=0)&(e!=0)); sh=sh.where(sh>0); ops=op/sh
bf=[pd.Timestamp((d.year if d>=pd.Timestamp(d.year,5,30) else d.year-1),3,31) for d in K.date]; K["bf"]=bf
# like for like
K["be2"]=K.bg-ln(K.lv_base/K.lev0.where(K.lev0>0))
K["eb"]=(K.fv_base+K.x_nd)/K.m_base
g=K[(K.x_ev)&(K.h>=1)&(K["mode"]=="A")].copy(); g["ops_h"]=[ops.at[pd.Timestamp(b.year+int(h),3,31),t+".NS"] if pd.Timestamp(b.year+int(h),3,31) in ops.index and t+".NS" in ops else np.nan for b,h,t in zip(g.bf,g.h,g.ticker)]
g["bee"]=ln(g.ops_h.where(g.ops_h>0)/g.eb.where(g.eb>0)); print("EV names EBITDA/sh actual vs path med:",g.groupby("h").bee.agg(["median","count"]).assign(pct=lambda d:f(d["median"])).round(2).to_string()); print("EV eb0*spot-nd vs price", ((g.x_eb0*g.spot-g.x_nd)/g.price).describe().round(3).to_dict())
print("EBITDA/sh zone vs EPS zone corr be/bee", g[["be","bee"]].corr(method="spearman").iloc[0,1])
print("\nbusiness error, as printed (be) vs like-for-like base (be2)"); 
print(K[K.h>=1].groupby(["trk","h"]).apply(lambda g: pd.Series(dict(n=g.be.notna().sum(),be=f(g.be.median()),be2=f(g.be2.median()),miss=f(g.be.abs().median()),miss2=f(g.be2.abs().median())))).round(1).to_string())
print(K[K.h>=1].groupby("h").apply(lambda g: pd.Series(dict(be=f(g.be.median()),be2=f(g.be2.median()),miss=f(g.be.abs().median()),miss2=f(g.be2.abs().median()),me=f(g.me.median()),me2=f((g.err-g.be2).median())))).round(1).to_string())
print(K[K.h>=1].groupby(["date","h"]).apply(lambda g: pd.Series(dict(be=f(g.be.median()),be2=f(g.be2.median())))).round(0).unstack().to_string())
# zones like-for-like: scale path by e0/lev0
Z=["below bear","bear","base","bull","above bull"]
def zone(v,a,b,c): m1,m2=np.sqrt(a*b),np.sqrt(b*c); return np.select([~np.isfinite(v),v<a,v<m1,v<m2,v<=c],["NA","below bear","bear","base","bull"],"above bull")
k=(K.e0/K.lev0.where(K.lev0>0)); K["bz2"]=zone(K.e_h,K.lv_bear*k,K.lv_base*k,K.lv_bull*k); q=K[(K.h>=1)&(K.bzone!="NA")&k.notna()]
for nm,s in (("all",q),("exEV",q[~q.x_ev])):
    print(nm); print(pd.concat([pd.crosstab(s.h,s.bzone,normalize="index")[Z],pd.crosstab(s.h,s.bz2,normalize="index")[Z]],keys=["printed","like4like"],axis=1).mul(100).round(0).to_string())
# correlations: business vs business forecast
for h in (1,2,3):
    x=q[q.h==h]; tab=[]
    for d,z in x.groupby("date"): tab.append((len(z),z.be.corr(z.err,method="spearman"),z.be2.corr(z.err,method="spearman")))
    t=np.array(tab); print(h,"rho_err printed",np.average(t[:,1],weights=t[:,0]).round(3),"like4like",np.average(t[:,2],weights=t[:,0]).round(3))
