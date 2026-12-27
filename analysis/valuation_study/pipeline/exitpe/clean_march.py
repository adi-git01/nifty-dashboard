"""Second step of build_march: remove rows on the wrong split basis and outcomes that span an unadjusted jump or demerger."""
import os,re,numpy as np,pandas as pd
OUT="/tmp/valstudy/exitpe"; VB=OUT.replace("exitpe","valbt")
src=open(OUT+"/build_vel.py").read().split("\n"); exec("\n".join(l for l in src if l.startswith(("J=","DEM="))))      # same lists as the quarterly panel
by={t[:-3]:list(g.date) for t,g in J.groupby("ticker")}
for f in("train/march_train","LOCKED/march_all"):
    p=f"{OUT}/{f}.parquet"; m=pd.read_parquet(p); n=len(m)
    bad=m.ticker.isin(BAD)|(~m.ticker.isin(DEM)&(m.ticker.map(lambda t:max(by.get(t,[pd.Timestamp("1900-01-01")])))>m.date)); m=m[~bad].copy()
    w=np.array([any(a<z<=a+pd.DateOffset(years=1) for z in by.get(t,[])) for t,a in zip(m.ticker,m.date)]); out=[c for c in m if c.startswith("f_")]; k=(w&m.f_ret.notna()).sum(); m.loc[w,out]=np.nan
    m["mkt_f_ret"]=m.groupby("date").f_ret.transform("median"); m["mkt_pb"]=m.groupby("date").pb.transform("median"); m.to_parquet(p+".tmp"); os.replace(p+".tmp",p); print(f,"rows",n,"->",len(m),"outcomes blanked",k,"worst/best",m.f_ret.min().round(2),m.f_ret.max().round(2))
