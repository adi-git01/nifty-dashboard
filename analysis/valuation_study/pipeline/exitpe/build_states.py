"""The dashboard's own sector states (utils/v3_cycle_book._pit_cycle_pulse_at), rebuilt as of each forecast date and for the six months before it. Writes a side file only; join_states.py adds it to the panels."""
import sys,os,warnings,numpy as np,pandas as pd; warnings.filterwarnings("ignore")
from concurrent.futures import ProcessPoolExecutor
RP="/home/user/nifty-dashboard"; OUT="/tmp/valstudy/exitpe"; VB=OUT.replace("exitpe","valbt/data"); sys.path.insert(0,RP); os.chdir(RP); os.environ["REPO_STORE_DISABLED"]="1"
import utils.v3_cycle_book as B
C=pd.read_parquet(VB+"/close.parquet").loc["2016-06":]; T=pd.read_parquet(VB+"/turn.parquet").loc["2016-06":]
n=C["^NSEI"].ffill(); k=[c for c in C if c in B.SUB_INDUSTRY_MAP]; C=C[k].ffill(limit=10); T=T[k]; idx=C.index
P=dict(C=C.values.astype(float),TURN=T.values.astype(float),nifty50=n.values.astype(float),symbols=[c[:-3] for c in k],dates=idx)
eng=set(pd.concat([pd.read_parquet(f"{OUT}/{f}.parquet",columns=["date"]) for f in("train/engine_train","LOCKED/engine_test")]).date.unique()); vel=set(pd.read_parquet(OUT+"/LOCKED/velocity_asof_all.parquet",columns=["date"]).date.unique())
def job(a):
    dt,m=a; p=(idx.searchsorted(dt,side="right") if dt in eng else idx.searchsorted(dt,side="left"))-1; t=p-21*m
    if t<200: return None
    g,me=B._pit_cycle_pulse_at(P,t); g=g.drop(columns="_js",errors="ignore"); g["date"]=dt; g["m"]=m; g["asof"]=idx[t]
    for c in("throttle_pct","regime","med_b200","rot_6m","mkt_s4_pct"): g[c]=me.get(c)
    return g
if __name__=="__main__":
    J=[(pd.Timestamp(d),m) for d in sorted(eng|vel) for m in(0,1,2,3,4,5,6)]
    with ProcessPoolExecutor(2) as ex: S=pd.concat([x for x in ex.map(job,J,chunksize=8) if x is not None])
    S.to_parquet(OUT+"/LOCKED/v3_states_raw.parquet"); x=S[S.m==0]; print(len(x),"sector-dates"); print(pd.crosstab(x.date,x.v3_state).to_string())
