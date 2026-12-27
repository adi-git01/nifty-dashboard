from h import *
X=pd.read_parquet(B+"/data/preds.parquet"); C=pd.read_parquet(B+"/data/close.parquet")
seam=dict(SILVERTUC="2026-01-01",TRENT="2026-01-01",GENESYS="2026-07-27",BANSALWIRE="2026-10-06",SBCL="2026-12-15",REDTAPE="2025-01-01",CONCOR="2025-01-01",IRISDOREME="2025-07-01",PARAS="2025-01-01",SHARDAMOTR="2025-01-01",THYROCARE="2020-11-17",IFGLEXPOR="2020-11-17",INDIAMART="2020-11-17",CGCL="2024-01-01",GPIL="2024-01-01",MOTILALOFS="2024-01-01")
A=pd.read_csv("/home/user/nifty-dashboard/data/fundamentals_annual.csv"); P=A[A.field.isin(["np","eps","eq_cap"])].pivot_table(index=["ticker","period"],columns="field",values="value")
aft=0
for t,d in seam.items():
    s=C[t+".NS"].dropna(); i=s.index.searchsorted(pd.Timestamp(d)); g=X[X.ticker==t]; a=g[(g.date>=d)&(g.date<pd.Timestamp(d)+pd.DateOffset(years=5))]; aft+=len(a)
    try: e=P.loc[t+".NS"]; e=e[e.eps.notna()].tail(4); sh=(e.np/e.eps).round(2).tolist()
    except KeyError: sh=None
    print(t,d,"px %.1f -> %.1f x%.3f"%(s.iloc[i-1],s.iloc[i],s.iloc[i]/s.iloc[i-1]),"np/eps",sh,"PE before",(g[g.date<d].price/g[g.date<d].ttm_eps).round(0).tolist(),"after",(a.price/a.ttm_eps).round(0).tolist(),"own after",a.own.round(0).tolist())
print("preds after a seam whose 5Y own history is polluted",aft,"before",sum(((X.ticker==t)&(X.date<d)).sum() for t,d in seam.items()))
