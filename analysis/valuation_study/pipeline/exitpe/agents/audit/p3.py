# march panel + states
from pre import *; import hashlib
pd.set_option('display.width',250,'display.max_columns',60,'display.max_rows',300)
VB="/tmp/valstudy/valbt/"; T=pd.Timestamp("2022-09-01"); h_=lambda t:int(hashlib.sha256(("exitpe-v1|"+t).encode()).hexdigest(),16)%10<3
a=pd.read_parquet(O+"train/march_train.parquet"); m=pd.read_parquet(O+"LOCKED/march_all.parquet"); print(a.shape,m.shape,"test cos in train",sum(map(h_,a.ticker.unique())),"dates",a.date.min(),a.date.max(),"dup",a.duplicated(["ticker","date"]).sum())
f=[c for c in a if c.startswith("f_") or c=="mkt_f_ret"]; o=a[a[f].notna().any(axis=1)]; print("outcome cols",f,"latest end",(o.date.max()+pd.DateOffset(years=1)).date())
print("lag date-fy",(m.date-m.fy).dt.days.describe(percentiles=[.01,.05,.5,.99]).round(0).to_dict())
J=pd.read_csv(VB+"data/jumps.csv",parse_dates=["date"]); g_=J.sort_values(["ticker","date"]).groupby("ticker"); JJ=ns()["J"]; jd=JJ.groupby("ticker").date.apply(list).to_dict(); DEM=ns()["DEM"]
x=m[m.f_ret.notna()]; hit=np.array([any(d<z<=d+pd.DateOffset(years=1) for z in jd.get(t+".NS",[])) for t,d in zip(x.ticker,x.date)]); print("unadjusted jump inside outcome window, kept:",hit.sum(),x[hit].ticker.unique()[:20],"train",(hit&(x.date+pd.DateOffset(years=1)<=T).values&~x.test_co.values).sum(), x[hit].f_ret.describe().round(2).to_dict())
later=np.array([any(z>d for z in jd.get(t+".NS",[])) and t not in DEM for t,d in zip(m.ticker,m.date)]); print("price/EPS basis mismatch (unadjusted jump after date)",later.sum(),"rows",m[later].ticker.nunique(),"cos; train",(later&(m.date<=T).values&~m.test_co.values).sum(),m[later&m.cyc.notna().values].ticker.unique())
print("pb",m.pb.describe(percentiles=[.01,.05,.5,.95,.99]).round(2).to_dict()); print("pe",m.pe.describe(percentiles=[.01,.05,.5,.95,.99]).round(1).to_dict())
s=m.sort_values(["ticker","fy"]).drop_duplicates(["ticker","fy"]).copy(); s["g"]=np.log(s.bvps/s.groupby("ticker").bvps.shift()); print("yoy bvps jump |ln|>.69",(s.g.abs()>.69).mean().round(4),s[s.g.abs()>.69].cyc.notna().sum(),"cycle rows:",s[(s.g.abs()>.69)&s.cyc.notna()][["ticker","fy","bvps","eps","g"]].head(25).to_string())
S=pd.read_parquet(O+"LOCKED/v3_states_raw.parquet"); print("states",len(S),"asof>date",(S["asof"]>S.date).sum(),"asof==date",(S["asof"]==S.date).groupby(S.date).any()[lambda q:q].index.date)
z=S[S.m==0][["date","industry","v3_state"]].merge(m[["date","industry","state"]].drop_duplicates(),on=["date","industry"]); print("march vs panel states agree",(z.v3_state==z.state).mean().round(4)," disagreements by date",z[z.v3_state!=z.state].groupby("date").size().to_dict())
