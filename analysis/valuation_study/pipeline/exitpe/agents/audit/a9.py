# engine panel checks + split integrity
from pre import *; import hashlib
tr=pd.read_parquet(O+"train/engine_train.parquet"); te=pd.read_parquet(O+"LOCKED/engine_test.parquet"); m=pd.concat([tr,te]); T0=pd.Timestamp("2022-09-01")
h=lambda t:int(hashlib.sha256(("exitpe-v1|"+t).encode()).hexdigest(),16)%10<3
for n,a in(("engine",tr),("velocity",pd.read_parquet(O+"train/velocity_train.parquet"))):
    end=a.date+[pd.DateOffset(months=int(12*x)) for x in a.h]; print(n,len(a),a.ticker.nunique(),"test co",sum(map(h,a.ticker.unique())),"new",(a.date>=T0).sum(),"end max",end.max(),"dup",a.duplicated(["ticker","date","h"]).sum())
    if "dt_h" in a: print("dt_h max",a.dt_h.max(), "outcomes dated on/after T0",(a.dt_h>=T0).sum())
print("rebuild FV",(np.maximum(m.E_base*m.m_base+m.K,1)/m.fv_base-1).abs().max(),"m0",((m.E0*m.m0+m.K)/m.price-1).abs().max(),"mstar",((m.E_base*m.mstar+m.K)/m.p_h-1).abs().max(),"bear/bull",(np.maximum(m.E_bear*m.m_bear+m.K,1)/m.fv_bear-1).abs().max(),(np.maximum(m.E_bull*m.m_bull+m.K,1)/m.fv_bull-1).abs().max())
S=pd.read_parquet("/tmp/valstudy/valbt/data/scored.parquet"); print("r check",(np.log(m.p_h/m.price)-m.r).abs().max()); print(m.groupby(["kind","h"]).agg(n=("pid","size"),m0=("m0","median"),mb=("m_base","median"),ms=("mstar","median"),neg=("mstar",lambda s:(s<=0).mean()),e=("E0","median")).round(2).to_string())
q=m[m.kind=="P/E"]; r=q.spot/q.m0; print("reported spot PE / m0",r.describe(percentiles=[.05,.5,.95]).round(2).to_dict())
# basis of E0 vs E path at h=.5; growth sanity
print("E_base/E0 by h",np.log(m.E_base/m.E0).groupby([m.kind,m.h]).median().unstack().round(3).to_string())
import re
G=pd.read_parquet(O+"train/velocity_train.parquet")
nm=m.drop_duplicates("ticker").set_index("ticker").name; w=nm.astype(str).str.split().str[0].str.upper(); test={t:h(t) for t in nm.index}; z=pd.DataFrame(dict(w=w,t=pd.Series(test))); k=z.groupby("w").t.agg(["size","sum"]); k=k[(k["size"]>1)&(k["sum"]>0)&(k["sum"]<k["size"])]; print("same first-word groups split across train/test",len(k),"names",int(k["size"].sum()),"of",len(z)); print(k.sort_values("size",ascending=False).head(15).to_dict("index"))
