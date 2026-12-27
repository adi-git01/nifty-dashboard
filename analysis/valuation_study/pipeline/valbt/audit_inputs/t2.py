from h import *
import sys
dt,mode=sys.argv[1],sys.argv[2]
D=pd.Timestamp(dt); rng=np.random.default_rng(1)
P=pd.read_parquet(f"{B}/data/pred_{D:%Y%m%d}_{mode}.parquet")
smp=[t+".NS" for t in P.ticker.sample(30,random_state=3)]+[x for x in ["HDFCBANK.NS","RELIANCE.NS","TCS.NS","BAJFINANCE.NS","TITAN.NS","TATASTEEL.NS","EICHERMOT.NS","CDSL.NS","ITC.NS","INFY.NS"]]
smp=list(dict.fromkeys(smp))
def pl(A,Q,F):
    A=A.copy();Q=Q.copy();F=F.copy()
    A.loc[A.period>D,"value"]*=rng.uniform(.01,50,(A.period>D).sum())
    A.loc[A.field.isin(["mcap_cr","price_scr"]),"value"]*=37.3
    lagq=np.where(Q.field.isin(["promoters","fii","dii","public","govt","holders"]),21,np.where(Q.period.dt.month==3,60,45))
    b=(Q.period+pd.to_timedelta(lagq,unit="D")>D); Q.loc[b,"value"]*=rng.uniform(.01,50,b.sum())
    b=A.period+pd.Timedelta(days=60)>D; A.loc[b,"value"]=A.loc[b,"value"]*3+7
    for c in F.columns:
        if c not in("name","sector","sector_granular"): F[c]=rng.uniform(1,99,len(F))
    F["beta"]=np.nan
    return A,Q,F
def rp(f,x):
    x=x.copy()
    if "throttle" in f: x.loc[x.index>D,"mkt_regime"]="CHRONIC_BEAR_CLAMP"; return x
    m=x.index>D; x.loc[m]=x.loc[m].values*rng.uniform(.1,9,(m.sum(),x.shape[1])); return x
t0=time.time()
M=make(smp,pl,rp); print(M.one((dt,mode))); X=M.LAST["X"].set_index("ticker"); P=P.set_index("ticker")
i=X.index.intersection(P.index); print(len(smp),len(X),len(i),"missing in study",set(X.index)-set(P.index)); 
num=[c for c in P if P[c].dtype.kind=="f"]; d=(X.loc[i,num]-P.loc[i,num]).abs()/(P.loc[i,num].abs()+1e-9)
bad=(d>1e-9).any(); print("columns differing after poison:",list(bad[bad].index),"max rel",d.max().max()); print("nan mismatch",(X.loc[i,num].isna()!=P.loc[i,num].isna()).sum().sum()); print("obj mismatch",{c:int((X.loc[i,c].astype(str)!=P.loc[i,c].astype(str)).sum()) for c in P if P[c].dtype.kind!="f"}, time.time()-t0)
