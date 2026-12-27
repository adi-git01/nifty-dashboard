from base import *
a=pd.read_parquet(D+"/scored.parquet"); b=pd.read_parquet("sb/scored.parquet"); print("parent scored == mine:",a.shape,b.shape, a.equals(b))
if not a.equals(b): print([c for c in a.columns if c in b and not a[c].equals(b[c])])
Y,X,K=get()
# A vs Q same names
g=Y[(Y.date=="2024-09-01")&Y.ok_data&Y.gates&~Y.jump&~Y.delist].copy(); g["e"]=ln(g.p_h/g.fv_base.clip(lower=1)); s=g.pivot_table(index=["ticker","h"],columns="mode",values="e").dropna(); print("A vs Q same names",s.groupby("h").apply(lambda z:pd.Series(dict(n=len(z),missA=f(z.A.abs().median()),missQ=f(z.Q.abs().median()),biasA=f(z.A.median()),biasQ=f(z.Q.median()),rho=z.A.corr(z.Q,method="spearman")))).round(2).to_string())
# basis test: split-like jump after as-of, not NSE demerger
J=pd.read_csv(D+"/jumps.csv",parse_dates=["date"]); 
SP=["CGCL","GPIL","MOTILALOFS","PARAS","REDTAPE","SHARDAMOTR","BANSALWIRE","SBCL","JSLL","UEL","SILVERTUC","SADHNANIQ"]; 
Jm={t:max(J[J.ticker==t+".NS"].date) for t in SP if (J.ticker==t+".NS").any()}
bad=pd.Series([t in Jm and d<Jm[t] for t,d in zip(K.ticker,K.date)],index=K.index); bad|=K.ticker.isin(["PASHUPATI","VGL"]); print("basis rows",bad.sum(),"pids",K.pid[bad].nunique(),K[bad].groupby("h").size().to_dict())
fl=K.x_ev&(K.fv_base<=1.0001); print("floor rows",fl.sum(), K[K.x_ev&(K.fv_bear<=1.0001)].shape[0])
def acc(q): return pd.Series(dict(n=len(q),bias=f(q.err.median()),miss=f(q.err.abs().median()),mean_abs_log=q.err.abs().mean(),flat=f(q.r.abs().median())))
print(pd.concat([K.groupby("h").apply(acc),K[~bad&~fl].groupby("h").apply(acc)],keys=["now","clean"],axis=1).round(2).to_string())
def splt(q):
    q=q.copy(); 
    for k in("err","be","me","r","bg","mg"): q[k]=q[k]-q.groupby("date")[k].transform("median")
    c=lambda s:s.clip(*s.quantile([.01,.99])); e,b,m=c(q.err),c(q.be),c(q.me); r,x,y=c(q.r),c(q.bg),c(q.mg); return pd.Series(dict(err_from_earn=100*e.cov(b)/(e.cov(b)+e.cov(m)),ret_from=100*r.cov(x)/(r.cov(x)+r.cov(y))))
q=K[K.bg.notna()]; print(pd.concat([q.groupby("h").apply(splt),q[~bad&~fl].groupby("h").apply(splt),q[~bad&(~q.x_ev)].groupby("h").apply(splt)],keys=["now","clean","exEV"],axis=1).round(0).to_string())
# split by cohort err share
print("err_from_earn 1y by cohort",{str(d.date()):round(splt(z).err_from_earn) for d,z in q[q.h==1].groupby("date")}, "3y",{str(d.date()):round(splt(z).err_from_earn) for d,z in q[q.h==3].groupby("date")})
print("ret_from 1y",{str(d.date()):round(splt(z).ret_from) for d,z in q[q.h==1].groupby("date")}, "3y",{str(d.date()):round(splt(z).ret_from) for d,z in q[q.h==3].groupby("date")})
# types within cohort (confound) relative miss
K["rel"]=K.err-K.groupby(["date","h"]).err.transform("median")
for h in (1,3):
    z=K[K.h==h]; print(h,"cap bias vs cohort",z.groupby("cap").rel.median().pipe(f).round(0).to_dict(),"ae vs flat ratio",z.groupby("cap").apply(lambda g:g.err.abs().median()/g.r.abs().median()).round(2).to_dict(), "2021+ only miss",z[z.date>="2021-09-01"].groupby("cap").apply(lambda g:f(g.err.abs().median())).round(0).to_dict(),"px",z[z.date>="2021-09-01"].groupby("cap").apply(lambda g:f(g.r.median())).round(0).to_dict())
# e0 noise mechanical: bg vs r using clean? be sign flips; bzone->pzone with negative
# ok_data hindsight: ratio distribution of fails
a0=pd.read_csv(R+"/data/fundamentals_annual.csv"); hd=a0[a0.field.isin(["mcap_cr","price_scr"])].pivot_table(index="ticker",columns="field",values="value",aggfunc="last"); now=hd.mcap_cr/hd.price_scr; X["t2"]=X.ticker+".NS"; rt=(X.mcap/X.price)/X.t2.map(now); print("ratio NaN",rt.isna().sum(),"<.15",(rt<.15).sum(),">1.25",(rt>1.25).sum(), "0.15-0.4",(rt.between(.15,.4)).sum()); fz=X[rt>1.25]; print(fz.ticker.value_counts().head(25).to_dict()); print(X[rt<.15].ticker.value_counts().head(15).to_dict())
ar=pd.read_parquet(R+"/data/nse/peer_archive_2018_2024.parquet",columns=["symbol"]).symbol.astype(str).unique(); print({s:s in ar for s in ["DHFL","JETAIRWAYS","RELCAPITAL","ILFSTRANS","PCJEWELLER","MANPASAND","8KMILES","COX&KINGS","RCOM"]}, {s:s+".NS" in set(X.t2) for s in ["DHFL","JETAIRWAYS","RELCAPITAL","COX&KINGS","MANPASAND"]})
