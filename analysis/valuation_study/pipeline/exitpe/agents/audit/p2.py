from pre import *; import hashlib,json
pd.set_option('display.width',250,'display.max_columns',60,'display.max_rows',300)
h_=lambda t:int(hashlib.sha256(("exitpe-v1|"+t).encode()).hexdigest(),16)%10<3; T0=pd.Timestamp("2022-09-01")
F={k:pd.read_parquet(O+k+".parquet") for k in("train/velocity_train","LOCKED/velocity_test","train/engine_train","LOCKED/engine_test")}
for k,a in F.items():
    e=a.date+a.h.map(lambda x:pd.DateOffset(months=int(12*x))); tc=a.ticker.map({t:h_(t) for t in a.ticker.unique()}); print(k,len(a),a.ticker.nunique(),"testco",tc.sum(),"new",(a.date>=T0).sum(),"end>T0",(e>T0).sum(),"dups",a.duplicated(["ticker","date","h"]).sum())
    if "test" in k: print("   locked rows that belong in train:",(~tc&(a.date<T0)&(e<=T0)).sum())
K=["ticker","date","h"]
for x in("velocity","engine"):
    a,b=[F[k][K] for k in F if x in k]; print(x,"shared rows",len(a.merge(b,on=K)))
m=pd.concat([F["train/engine_train"],F["LOCKED/engine_test"]]); print("rebuild",(np.maximum(m.E_base*m.m_base+m.K,1)/m.fv_base-1).abs().max(),((m.E0*m.m0+m.K)/m.price-1).abs().max(),((m.E_base*m.mstar+m.K)/m.p_h-1).abs().max(),"v cover",m.groupby("date").v_eps_yoy.apply(lambda s:s.notna().mean()).round(2).to_dict())
v=pd.concat([F["train/velocity_train"],F["LOCKED/velocity_test"]]); v["age"]=(v.date-v.last_q).dt.days
print("slope",v[["eps_slope","eps_accel2"]].corr(method="spearman").iloc[0,1],"pe max",v.pe0.max(),v.pe_h.max(),"mis-src",v.src.value_counts().to_dict())
u=v.drop_duplicates(["ticker","date"]); print(u.groupby("date").agg(n=("age","size"),old=("age",lambda s:(s>100).mean()),y=("eps_yoy",lambda s:s.notna().mean()),a=("eps_accel",lambda s:s.notna().mean()),t=("ttm_eps_q",lambda s:s.notna().mean()),repo=("src",lambda s:(s=="repo").mean())).round(2).T.to_string())
# outcomes from prices
C=pd.read_parquet("/tmp/valstudy/valbt/data/close.parquet").ffill(limit=10); idx=C.index; s=v.sample(3000,random_state=1)
pe=[C.at[idx[idx<z][-1],t+".NS"] for t,z in zip(s.ticker,s.date+s.h.map(lambda x:pd.DateOffset(months=int(12*x))))]; p0=[C.at[idx[idx<z][-1],t+".NS"] for t,z in zip(s.ticker,s.date)]; print("price outcomes max diff",np.nanmax(np.abs(s.p_h/pe-1)),np.nanmax(np.abs(s.price/p0-1)))
a=pd.read_parquet(O+"LOCKED/velocity_asof_all.parquet"); z=v.merge(a[["ticker","date","ttm_eps_q"]].rename(columns=dict(date="end",ttm_eps_q="x")),on=["ticker","end"],how="left"); print("eps_h mismatch",(~np.isclose(z.eps_h,z.x,equal_nan=True)).sum(),"rerate id",(np.log(v.pe_h/v.pe0)-v.rerate).abs().max())
J=ns()["J"]; jd=J.groupby("ticker").date.apply(list).to_dict(); print("any unadjusted jump inside window",sum(any(p<x<=q for x in jd.get(t+".NS",[])) for t,p,q in zip(v.ticker,v.date,v.end)))
print("mostly NSE->repo source change within window",(v.src!=v.src_h)[v.src_h.notna()].groupby(v.new_date).mean().round(3).to_dict())
z=v[v.src_h.notna()&v.rerate.notna()&v.new_date]; print("median rerate/eg by source change",z.groupby(z.src!=z.src_h)[["rerate","eg","r"]].median().round(3).to_string())
