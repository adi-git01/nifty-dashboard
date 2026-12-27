"""After the locked test: full time marches, engine forecast beside what happened."""
import numpy as np,pandas as pd
O="/tmp/valstudy/exitpe"; m=pd.read_parquet(O+"/LOCKED/march_all.parquet"); e=pd.concat([pd.read_parquet(f"{O}/{f}.parquet") for f in("train/engine_train","LOCKED/engine_test")]); e=e[e.h==1].sort_values("pid").drop_duplicates(["ticker","date"],keep="last")[["ticker","date","m0","m_base","fv_bear","fv_base","fv_bull","kind"]]
x=m.merge(e,on=["ticker","date"],how="left"); x["ret1y"]=(np.exp(x.f_ret)-1)*100; c="ticker cyc date price eps roe pe pb state m_base fv_bear fv_base fv_bull f_price ret1y f_eps f_pe".split()
P={"Autos":["HEROMOTOCO"],"Defence":["BEL","HAL"],"Steel":["TATASTEEL","JINDALSTEL"],"Sugar":["BALRAMCHIN","TRIVENI"],"PSU banks":["SBIN","CANBK"],"Private banks":["ICICIBANK","INDUSINDBK"],"NBFC":["BAJFINANCE","MUTHOOTFIN"],"MFI":["CREDITACC"],"Other metals":["HINDALCO"]}
L=[]
for g,t in P.items():
    for k in t:
        y=x[(x.ticker==k)][c].copy(); y["cyc"]=g; L.append(y)
Z=pd.concat(L); Z.round(3).to_csv(O+"/out/time_marches.csv",index=False); s=Z[Z.date.dt.month==9].copy(); s["date"]=s.date.dt.year; s["roe"]*=100
for a in("price","fv_base","fv_bull","f_price","ret1y"): s[a]=s[a].round(0)
print(s[["ticker","date","price","eps","roe","pe","pb","state","m_base","fv_base","fv_bull","f_price","ret1y"]].round(1).to_string(index=False))
