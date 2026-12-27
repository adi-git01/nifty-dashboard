from base import *
Y,X,K=get(); C=pd.read_parquet(D+"/close.parquet").ffill(limit=10); o=[]
for r in K[K.h==3].itertuples():
    w=C[r.ticker+".NS"]; w=w[(w.index>r.date)&(w.index<=r.dt_h)].dropna(); o.append((r.date,w.max()/r.price,w.min()/r.price,r.fv_bear/r.price,r.fv_base/r.price,r.fv_bull/r.price))
T=pd.DataFrame(o,columns="d hi lo bear base bull".split()); rng=np.random.default_rng(0)
def st(T): a=T[T.base>1]; b=T[T.bull>1]; c=T[T.base<1]; e=T[T.bear<1]; return np.array([(a.hi>=a.base).mean(),(b.hi>=b.bull).mean(),(c.lo<=c.base).mean(),(e.lo<=e.bear).mean()])
p=[]
for _ in range(30):
    q=T.copy()
    for d,ix in T.groupby("d").groups.items(): q.loc[ix,["bear","base","bull"]]=T.loc[rng.permutation(ix),["bear","base","bull"]].values
    p.append(st(q))
print("touch actual",st(T).round(3),"random target from another stock",np.mean(p,0).round(3)); print({str(d.date()):st(z).round(2).tolist() for d,z in T.groupby("d")})
# jump-filter reach: genuine crash/demerger among dropped
g=Y[Y.ok_data&Y.gates&Y.jump&(Y.h>=1)]; print(g.groupby("ticker").h.size().to_dict()); print("NaN e_h in Q",K[(K["mode"]=="Q")&K.e_h.isna()].groupby("h").size().to_dict())
# uncaught 20-45% demergers inside window
dm={"STLTECH":"2025-04-24","CHEMBOND":"2025-05-09","CPCAP":"2025-05-09","TMPV":"2025-10-14","TRIVENI":"2026-07-22","DBREALTY":"2025-07-18","KHADIM":"2025-06-06","KMSUGAR":"2026-10-01"}
print("uncaught demerger rows",sum((d<pd.Timestamp(dm[t])<=x) for t,d,x in zip(K.ticker,K.date,K.dt_h) if t in dm))
# gate-dropped rows accuracy
z=Y[Y.ok_data&~Y.gates&~Y.jump&~Y.delist&(Y.h==1)]; print("gate-failed: EV",z.x_ev.sum(),"of",len(z),"of all EV",Y[(Y.h==1)&Y.x_ev&Y.ok_data].shape[0],"|err|",f(ln(z.p_h/z.fv_base.clip(lower=1)).abs().median()))
