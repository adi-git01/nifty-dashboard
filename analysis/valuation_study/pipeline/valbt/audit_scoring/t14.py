from base import *
Y,X,K=get()
g=K[(K["mode"]=="Q")&(K.ident=="BFSI")]; print("Lender Q bg by date/h", g.groupby(["date","h"]).bg.apply(lambda s:f(s.median())).unstack().round(1).to_string()); print("engine book growth", g.assign(z=ln(g.lv_base/g.e0)).groupby(["date","h"]).z.apply(lambda s:f(s.median())).unstack().round(1).to_string())
print("Q nonBFSI off", K[(K["mode"]=="Q")&(K.ident!="BFSI")].assign(o=lambda d:ln(d.e0/d.lev0.where(d.lev0>0))).groupby("h").o.apply(lambda s:f(s.median())).round(1).to_dict())
K["be2"]=K.bg-ln(K.lv_base/K.lev0.where(K.lev0>0))
print(K[K.trk!="EV"].groupby("h").apply(lambda g: pd.Series(dict(be=f(g.be.median()),be2=f(g.be2.median()),me=f(g.me.median()),me2=f((g.err-g.be2).median())))).round(1).to_string())
print("EV 1-3y", K[K.trk=="EV"].groupby("h").apply(lambda g: pd.Series(dict(be=f(g.be.median()),be2=f(g.be2.median()),lvg=f(ln(g.lv_base/g.lev0.where(g.lev0>0)).median())))).round(1).to_string())
# engine bias source: FV vs price at t0 when lever0*m_base
print("FV0 decomposition med: reported/clean",f(ln(K[K.h==1].e0/K[K.h==1].lev0).median()),"spot/m_base",(K[K.h==1].spot/K[K.h==1].m_base).median())
# cohorts: bias sign and CI
for h in (1,2,3):
    c=K[K.h==h].groupby("date").agg(bias=("err","median"),n=("err","size")); c.index=c.index.date; b=c.bias; print(h,"cohort bias",{str(k):round(f(v)) for k,v in b.items()},"equal-wt",round(f(b.mean())),"se(cohort)",round(b.std()/np.sqrt(len(b)),2),"ex 2020",round(f(b[[str(k)[:4]!="2020" for k in b.index]].mean())))
# same-cohort idio: miss after removing cohort median = market move
K["errd"]=K.err-K.groupby(["date","h"]).err.transform("median"); K["rd"]=K.r-K.groupby(["date","h"]).r.transform("median")
print("miss demeaned engine vs flat",K.groupby("h").apply(lambda g: pd.Series(dict(eng=f(g.errd.abs().median()),flat=f(g.rd.abs().median())))).round(0).to_string())
print("beats flat ex-market", K.groupby("h").apply(lambda g:(g.errd.abs()<g.rd.abs()).mean()).round(3).to_dict())
# upside bucket cohort-by-cohort: >25% minus <-50%
u=K[K.h==1].set_index("pid").up; K["u1"]=K.pid.map(u); 
for h in (1,3):
    z=K[K.h==h]; print(h,"top25up minus FV<50% median ret pp",{str(d.date()):round(f(x.r[x.u1>ln(1.25)].median())-f(x.r[x.u1<ln(.5)].median())) for d,x in z.groupby("date")})
for h in (1,2,3):
    z=K[K.h==h]; v=np.array([x.up.corr(x.r,method="spearman") for _,x in z.groupby("date")]); w=np.array([x.bg.corr(x.r,method="spearman") for _,x in z.groupby("date")]); print(h,"rho up mean/sd/t(naive)",v.mean().round(3),v.std(ddof=1).round(3),(v.mean()/v.std(ddof=1)*np.sqrt(len(v))).round(1),"biz",w.mean().round(2),w.std(ddof=1).round(2),"pos",(w>0).sum(),len(w))
# cap by all-priced rank
A=pd.read_parquet("A.parquet"); C=pd.read_parquet(D+"/close.parquet").ffill(limit=10); T=pd.read_parquet(D+"/turn.parquet")
P=lambda fl: A[(A.field==fl)&(A.period.dt.month==3)].pivot_table(index="period",columns="ticker",values="value",aggfunc="last")
n,e=P("np"),P("eps"); sh=(n/e).where((n!=0)&(e!=0)); sh=sh.where(sh>0).ffill(limit=2); K["rk2"]=np.nan; 
for d,ix in K.groupby("date").groups.items():
    s=sh[sh.index+pd.Timedelta(days=60)<=d].iloc[-1]; m=(s*C[C.index<=d].iloc[-1]).dropna().rank(ascending=False); K.loc[ix,"rk2"]=(K.loc[ix,"ticker"]+".NS").map(m)
K["cap2"]=pd.cut(K.rk2,[0,100,250,500,9999],labels=["Large","Mid","Small","Micro"]).astype(str)
print(pd.crosstab(K[K.h==1].cap,K[K.h==1].cap2)); print("cap by cohort",pd.crosstab(K[K.h==1].date.dt.date,K[K.h==1].cap).to_string())
for c in ("cap","cap2"): print(c,K[K.h==3].groupby(c).apply(lambda g:pd.Series(dict(n=len(g),bias=f(g.err.median()),miss=f(g.err.abs().median()),px=f(g.r.median())))).round(0).to_dict("index"))
s=X[X.ident=="BFSI"]; print("BFSI sample",s.drop_duplicates("ticker")["sub"].value_counts().to_dict(), [t for t in ["CDSL","MOTILALOFS","360ONE","HDFCAMC","BSE","MCX","CRISIL","CAMS"] if t in set(s.ticker)])
