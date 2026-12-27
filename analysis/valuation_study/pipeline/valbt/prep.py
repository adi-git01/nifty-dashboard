import pandas as pd, numpy as np
D="data"; P=pd.read_parquet(f"{D}/px.parquet"); P["date"]=pd.to_datetime(P.date).dt.normalize(); P=P.drop_duplicates(["ticker","date"],keep="last")
C=P.pivot(index="date",columns="ticker",values="close").sort_index(); Ad=P.pivot(index="date",columns="ticker",values="adj").sort_index()
Tn=(P.assign(v=P.close*P.volume/1e7)).pivot(index="date",columns="ticker",values="v").sort_index()
ok=C.drop(columns=[c for c in C if c[0]=="^"]).notna().sum(axis=1); C=C[ok>50]
SEAM=dict(TRENT=("2026-01-01",2/3),MOTILALOFS=("2024-01-01",.25),CGCL=("2024-01-01",.25),GPIL=("2024-01-01",.2),REDTAPE=("2025-01-01",.25),CONCOR=("2025-01-01",.8),SBCL=("2026-12-15",1/3),GENESYS=("2026-07-27",.682),PARAS=("2025-01-01",.5),SHARDAMOTR=("2025-01-01",.5),IRISDOREME=("2025-07-01",.5),INDIAMART=("2020-11-17",.5),THYROCARE=("2020-11-17",1/3),IFGLEXPOR=("2020-11-17",.5),BANSALWIRE=("2026-10-06",.2))
for t,(d,k) in SEAM.items():      # splits Yahoo applied only from a later date; factor = new/old price
    t+=".NS"; c=C[t].dropna(); a,b=c[c.index<d].iloc[-1],c[c.index>=d].iloc[0]; good=abs(np.log(b/a/k))<.12; adj_=Ad[t].dropna(); q=adj_[adj_.index>=d].iloc[0]/adj_[adj_.index<d].iloc[-1]
    print(t,d,"step %.3f factor %.3f %s adj-step %.3f"%(b/a,k,"OK" if good else "MISMATCH",q))
    if good: C.loc[C.index<d,t]*=k
    if good and abs(np.log(q/k))<.12: Ad.loc[Ad.index<d,t]*=k
# unadjusted splits / glitches: a one-day halving (or doubling) that sticks
L=np.log(C.ffill()).diff(); j=L.where(L.abs()>0.6).stack().dropna(); j=j[~j.index.get_level_values(1).str.startswith("^")]
print("one-day moves beyond -45%/+82%:",len(j),"in",j.index.get_level_values(1).nunique(),"stocks"); print(j.groupby(j.index.get_level_values(0).year).size().to_dict())
j.rename("ln").reset_index().to_csv(f"{D}/jumps.csv",index=False)
C.to_parquet(f"{D}/close.parquet"); Tn.reindex(C.index).to_parquet(f"{D}/turn.parquet"); Ad.reindex(C.index).to_parquet(f"{D}/adj.parquet"); print(C.shape,C.index.min(),C.index.max())
