from load import *
import glob
C=pd.read_parquet(D+"/close.parquet")
P=pd.concat([pd.read_parquet(f).assign(f=f[-19:]) for f in glob.glob(D+"/pred_*")])
for f,g in P.groupby("f"):
    t=g.ticker+".NS"; m=~t.isin(C.columns); d0=g.date.iloc[0]; Cd=C.ffill(limit=10); Cd=Cd[Cd.index<=d0].iloc[-1]
    r=(g.price.values/Cd.reindex(t).values); print(f,len(g),"missing",list(g.ticker[m]),"price mismatch",[(a,round(b,2)) for a,b in zip(g.ticker,r) if np.isfinite(b) and abs(b-1)>.001][:10])
ca=pd.read_csv(R+"/data/corporate_actions.csv"); print(ca.shape); print(ca.head()); ca=pd.read_csv(R+"/data/nse/corp_actions.csv"); print(ca.shape); print(ca.head()); 
