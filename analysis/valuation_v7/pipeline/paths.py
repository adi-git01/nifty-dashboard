"""Layers B and C, walk-forward and new-company. usage: paths.py <dev|all> <h>"""
import sys; from lib import *; from sklearn.linear_model import Ridge
MODE,h=sys.argv[1],float(sys.argv[2]); hh={.5:"0.5",1:"1",2:"2",3:"3"}[h]; mo=H[h]
p=pd.read_parquet(S+"panel2.parquet").replace([np.inf,-np.inf],np.nan).assign(g5=lambda d:d.fold%5).merge(pd.read_parquet(S+"warrant.parquet"),on=["ticker","date"],how="left"); off=lambda d,m:d+pd.DateOffset(months=m)
if MODE=="dev": p=p[p.fold>=3]; p.loc[p.date.map(lambda d:off(d,mo))>CUT,[f"y_{hh}",f"fe_{hh}",f"fb_{hh}"]]=np.nan; p=p[p.date<=CUT].reset_index(drop=True)
FUN=["ep","ep_fy","cep","bp","sp","ebev","cfop","fcfp","normep","marep","cashp","oip","sg1","sg3","sg5","opg3","eqg3","mar","mar_avg","mar_sd","mar_pos","roe_t","roe_sd","roe_av","roce","roce_avg","cfo_np","cfo_op","lev","accr","ag","cwip_fa","fa_turn","wc","icov","payout","tg_np","tg_op","tg_sales","tg_core","qg_np","qg_op","qg_sales","qg_core","dmar","acc","runr","cycpos","gap","gap_own","fin"]
MKT=["m1","m3","m6","m12_1","m36","vol","vol3","hi52","lo52","hi3","d200","beta","turn","turn_ch","dist200","b50","b200","rs_63","score","i_m3","i_m6","i_m12","i_d200","i_up"]
SM=["m12_1","i_m6","hi52","vol","roe_t","tg_op","qg_op","gap","lmc","cfo_np","mar_pos","mar_sd","i_m12","m1"]
p["lmc"]=np.log(p.mcap); X=p[FUN+MKT+["lmc"]].astype(float); RK=X.groupby(p.date).rank(pct=True)-.5; REG=p[["mkdd","mk12","br200","mkt_nep","med_b200"]]; XB=pd.concat([RK[FUN+["m6","m12_1","rs_63","d200","lmc"]],X[["ep","roe_t","tg_np","qg_np","runr","cycpos","mar_pos"]].add_prefix("x_")],axis=1); LIN=RK.fillna(0)
y=p[f"y_{hh}"]; med=y.groupby(p.date).transform("median"); yr=(y-med)
sc=p.eps_t.abs()+.04*p.bvps.clip(lower=0); base=p.eps_t*np.where(p.eps_t>0,1.1**h,1); d=((p[f"fe_{hh}"]-base)/sc).clip(-3,6); d=d-d.groupby(p.date).transform("median"); gb=np.log((p[f"fb_{hh}"]/p.bvps).where(lambda z:z>0)).clip(-1.5,1.5)
dates=sorted(p.date.unique()); 
def lg(obj,n=220,**k): return lgb.LGBMRegressor(n_estimators=n,learning_rate=.03,num_leaves=8,min_child_samples=80,subsample=.6,subsample_freq=1,colsample_bytree=.35,reg_lambda=20,objective=obj,n_jobs=1,verbose=-1,seed=7,**k)
def job(t,k):
    done=p.date.map(lambda x:off(x,mo))<=t; w=done.values&(p.g5!=k).values; te=((p.date==t)&(p.g5==k)).values
    if p.date[done].nunique()<4 or not te.any(): return None
    o=dict(i=p.index[te]); dw=p.date.map(1/p.date[w].value_counts()).fillna(0).values
    a=w&yr.notna().values; sd=yr[a].std(); vw=1/(p.vol[a].fillna(.4)**1); z=yr[a].clip(-3*sd,3*sd)
    r=Ridge(alpha=4).fit(LIN[a],z,sample_weight=dw[a]*vw); o["c_lin"]=r.predict(LIN[te])
    r2=Ridge(alpha=4).fit(LIN.loc[a,SM],z,sample_weight=dw[a]*vw); o["c_sm"]=r2.predict(LIN.loc[te,SM]); o["c_gbm"]=lg("regression").fit(RK[a],z,sample_weight=dw[a]*vw).predict(RK[te]); o["c_l1"]=lg("l1").fit(RK[a],z,sample_weight=dw[a]*vw).predict(RK[te])
    b=w&d.notna().values; o["b_eps"]=0.0 if b.sum()<600 else lg("l1",300).fit(XB[b],d[b],sample_weight=dw[b]).predict(XB[te])
    c=w&gb.notna().values; o["b_bv"]=h*np.log(1.1) if c.sum()<600 else lg("l1",200).fit(XB[c],gb[c],sample_weight=dw[c]).predict(XB[te]); return pd.DataFrame(o)
T=[t for t in dates if t>=pd.Timestamp("2016-12-01") and y[p.date.map(lambda x:off(x,mo))<=t].groupby(p.date).count().gt(100).sum()>=4]; T=[t for t in T if (y[p.date==t].notna().any() or MODE=="all")]
R=[r for r in Parallel(int(sys.argv[3]) if len(sys.argv)>3 else 1)(delayed(job)(t,k) for t in T for k in range(5)) if r is not None]; o=pd.concat(R).set_index("i"); q=p.join(o,how="inner"); q["e_base"]=base; q["e_hat"]=base+q.b_eps*sc; q["bv_hat"]=q.bvps*np.exp(q.b_bv)
# drift known at t: median stock move over every finished window since 2012 (prices only)
C=pd.read_parquet("../valbt/data/close.parquet").ffill(limit=10); TV=pd.read_parquet("../valbt/data/turn.parquet").rolling(60,min_periods=30).median(); C=C[[c for c in C if c.endswith(".NS")]]; ix=C.index; dr={}
for s in pd.date_range("2012-06-01","2026-12-01",freq="3MS"):
    e=off(s,mo)
    if e>ix[-1]: break
    a,b=ix.searchsorted(s)-1,ix.searchsorted(e)-1; x=np.log(C.iloc[b]/C.iloc[a]); dr[s]=x[(TV.iloc[a].reindex(x.index)>=1)&(x.abs()<3)].median()
dr=pd.Series(dr); q["drift"]=q.date.map({t:dr[[off(s,mo)<=t for s in dr.index]].mean() for t in T}); q["h"]=h
q[["ticker","date","h","fold","industry","sector","state","price","eps_t","bvps","fin","vol","mcap","drift","c_lin","c_gbm","c_l1","b_eps","b_bv","e_hat","e_base","bv_hat","c_sm","gap",f"y_{hh}",f"fe_{hh}",f"fb_{hh}","mkdd","mk12","br200","mkt_nep","mkt_ep"]].rename(columns={f"y_{hh}":"y",f"fe_{hh}":"fe",f"fb_{hh}":"fb"}).to_parquet(S+f"pred_{MODE}_{hh}.parquet"); print(h,len(q),len(T))
