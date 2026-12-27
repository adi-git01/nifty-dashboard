"""Adds the dashboard's sector states (st_*) and the cycle group (cyc) to all four panels. Run last."""
import os,sys,re,numpy as np,pandas as pd
OUT="/tmp/valstudy/exitpe"; sys.path.insert(0,"/home/user/nifty-dashboard")
from utils.nifty1000_list import SUB_INDUSTRY_MAP as M
from utils.cycle_pulse import get_tier
S=pd.read_parquet(OUT+"/LOCKED/v3_states_raw.parquet"); w=S.pivot_table(index=["date","industry"],columns="m",values="v3_state",aggfunc="first")
z=S[S.m==0].set_index(["date","industry"])
def run(r):
    s=[r.get(k) for k in range(7)]; n=1
    while n<7 and s[n]==s[0]: n+=1
    return pd.Series(dict(st_months=n-1,st_from=s[n] if n<7 and isinstance(s[n],str) else "same 6m+"))
X=pd.DataFrame(dict(st_state=z.v3_state,st_score=z.v3_ew4_score,st_rank=z.v3_rank.astype(float),st_dist200=z.dist_dma200,st_b50=z.b50,st_b200=z.b200,st_rs63=z.rs_63,st_regime=z.regime,st_throttle=z.throttle_pct,st_med_b200=z.med_b200))
X["st_prev3m"]=w[3]; X["st_prev6m"]=w[6]; X=X.join(w.apply(run,axis=1)).reset_index(); X["st_tier"]=X.industry.map(get_tier)
MFI=set("CREDITACC SPANDANA FUSION MUTHOOTMF SATIN BANDHANBNK UJJIVANSFB UJJIVAN EQUITASBNK EQUITAS ESAFSFB SURYODAY UTKARSHBNK JSFB ARMANFIN".split())
SUG=set("BALRAMCHIN TRIVENI DHAMPURSUG DWARKESH BANARISUG BAJAJHIND RENUKA DALMIASUG AVADHSUGAR MAGADSUGAR UTTAMSUGAR DAVANGERE EIDPARRY DCMSRIND GODAVARIB ZUARIIND KCPSUGIND PONNIERODE".split())
PSU=set("SBIN PNB BANKBARODA CANBK UNIONBANK INDIANB BANKINDIA CENTRALBK IOB UCOBANK MAHABANK PSB J&KBANK".split())
def cyc(t):
    i=str(M.get(t+".NS",""))
    return "MFI/small finance" if t in MFI else "Sugar" if t in SUG else "PSU banks" if t in PSU else "Private banks" if i=="Banks" else "NBFC" if i=="Finance" else "Defence" if i=="Aerospace & Defense" else "Steel" if i=="Ferrous Metals" else "Other metals" if i in("Non - Ferrous Metals","Diversified Metals") else None
if __name__=="__main__":
  for f in("train/velocity_train","LOCKED/velocity_test","train/engine_train","LOCKED/engine_test"):
    p=f"{OUT}/{f}.parquet"; y=pd.read_parquet(p); y=y.drop(columns=[c for c in y if c.startswith("st_") or c in("industry","cyc")]); n=len(y); y["industry"]=y.ticker.map(lambda t:M.get(t+".NS")); y=y.merge(X,on=["date","industry"],how="left"); assert len(y)==n; y["cyc"]=y.ticker.map(cyc)
    y.to_parquet(p+".tmp"); os.replace(p+".tmp",p); print(f,y.shape,"state known",y.st_state.notna().mean().round(3)); u=y[y.cyc.notna()].groupby("cyc"); print(u.agg(cos=("ticker","nunique"),dates=("date","nunique"),first=("date","min"),last=("date","max")).to_string())
