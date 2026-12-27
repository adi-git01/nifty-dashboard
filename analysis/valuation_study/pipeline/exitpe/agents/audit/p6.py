from pre import *; import hashlib
a=pd.read_parquet(O+"train/march_train.parquet"); m=pd.read_parquet(O+"LOCKED/march_all.parquet"); T=pd.Timestamp("2022-09-01"); h_=lambda t:int(hashlib.sha256(("exitpe-v1|"+t).encode()).hexdigest(),16)%10<3
f=[c for c in a if c.startswith("f_") or c=="mkt_f_ret"]; print(a.shape,m.shape,"test cos",sum(map(h_,a.ticker.unique())),"max date",a.date.max(),"latest outcome",(a[a[f].notna().any(axis=1)].date.max()+pd.DateOffset(years=1)).date(),"dup",a.duplicated(["ticker","date"]).sum())
q=open(O+"build_vel.py").read().split("\n"); VB="/tmp/valstudy/valbt"; exec("\n".join(l for l in q if l.startswith(("J=","DEM=")))); jd=J.groupby("ticker").date.apply(list).to_dict()
for n,x in(("train",a),("all",m)): print(n,"jump in outcome window",sum(any(d<z<=d+pd.DateOffset(years=1) for z in jd.get(t+".NS",[])) for t,d,r in zip(x.ticker,x.date,x.f_ret) if np.isfinite(r)),"basis mismatch",sum(any(z>d for z in jd.get(t+".NS",[])) and t not in DEM for t,d in zip(x.ticker,x.date)))
# as-of: annual results public? compare with first NSE filing
nq=pd.read_parquet(O+"data/nse_q.parquet",columns=["tk","q","pub"]); z=m.merge(nq,left_on=["ticker","fy"],right_on=["tk","q"],how="inner"); z=z[z.fy>="2019-03-31"]; print("rows",len(z),"annual result used before its actual filing:",(z["pub"]>z.date).sum()); print("lag min",(m.date-m.fy).dt.days.min())
