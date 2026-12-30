"""Frozen v7 assembly: turns layer outputs into fair value today, price path with bear/base/bull, EPS path. MODE all|dev"""
from lib import *; import sys
G=np.log(1.08)                                   # typical-company growth used for every stock and date
N={.5:"0.5",1:"1",2:"2",3:"3"}; PRI=(-1.5,1.3); K0=6
def assemble(M="all"):
    P={h:pd.read_parquet(S+f"pred_{M}_{n}.parquet") for h,n in N.items() if os.path.exists(S+f"pred_{M}_{n}.parquet")}; W=None
    for h in(.5,1,2):
        x=P[h][["ticker","date"]].copy(); x[f"e{h}"]=P[h][["c_lin","c_gbm","c_l1"]].mean(axis=1); x[f"e{h}"]-=x.groupby("date")[f"e{h}"].transform("median"); x[f"e{h}"]/=h**.75; W=x if W is None else W.merge(x,on=["ticker","date"],how="outer")
    W["edge"]=W[["e0.5","e1","e2"]].mean(axis=1); out=[]
    for h,q in P.items():
        q=q.merge(W[["ticker","date","edge"]],on=["ticker","date"],how="left"); q["rel"]=q.edge*h**.75; q["mid"]=G*h+q.rel; s=q.vol.clip(.15,.9)*h**.5; z=(q.y-q.mid)/s; ds=sorted(q.date.unique()); lo,hi={},{}
        eb=(.5*q.e_base+.5*q.e_hat); q["eps_f"]=np.where(q.eps_t>0,np.maximum(eb,.05*q.eps_t),eb); ez=np.log((q.fe/q.eps_f).where((q.fe>0)&(q.eps_f>0)&(q.eps_t>0))); el,eh={},{}
        for t in ds:
            d=q.date.map(lambda x:x+pd.DateOffset(months=H[h]))<=t; a=z[d&z.notna()]; n=q.date[a.index].nunique(); w=n/(n+K0); lo[t]=(1-w)*PRI[0]+w*(a.quantile(.1) if n else 0); hi[t]=(1-w)*PRI[1]+w*(a.quantile(.9) if n else 0)
            b=ez[d&ez.notna()]; m=q.date[b.index].nunique(); w=m/(m+K0); el[t]=(1-w)*-.6*h**.5+w*(b.quantile(.1) if m else 0); eh[t]=(1-w)*.5*h**.5+w*(b.quantile(.9) if m else 0)
        q["bear"]=q.mid+q.date.map(lo)*s; q["bull"]=q.mid+q.date.map(hi)*s; q["eps_bear"]=q.eps_f*np.exp(q.date.map(el)); q["eps_bull"]=q.eps_f*np.exp(q.date.map(eh)); q["fv0"]=q.price*np.exp(q.edge*2**.75); out.append(q)
    return pd.concat(out,ignore_index=True)
if __name__=="__main__": o=assemble(sys.argv[1]); o.to_parquet(S+f"v7_{sys.argv[1]}.parquet"); print(o.shape)
