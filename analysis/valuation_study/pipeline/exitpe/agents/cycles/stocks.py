"""Time march of the best-covered names: actual price, predicted value, EPS, multiples, sector state. Writes march_stocks.csv"""
from lib import *
pd.set_option("display.width",260); pd.set_option("display.max_columns",40)
m=feats(march()); v=pd.read_parquet(O+"/train/velocity_train.parquet"); vc=[c for c in("eps_yoy","core_yoy","ttm_eps_q") if c in v] or [c for c in("v_eps_yoy","v_core_yoy","v_ttm_eps_q") if c in v]
m=pd.merge_asof(m.sort_values("date"),v[["ticker","date"]+vc].sort_values("date"),on="date",by="ticker",tolerance=pd.Timedelta(days=20))
e=pd.read_parquet(O+"/train/engine_train.parquet"); e=e[e.h==1]; e["keep_fv"]=np.maximum(e.E_base*e.m0+e.K,1); e["engine_fv"]=np.maximum(e.E_base*e.m_base+e.K,1); m=m.merge(e[["ticker","date","keep_fv","engine_fv"]],on=["ticker","date"],how="left")
P={"Defence":["BEL","HAL"],"Steel":["TATASTEEL","JINDALSTEL"],"Other metals":["HINDALCO","NMDC"],"Sugar":["TRIVENI","DHAMPURSUG"],"PSU banks":["CANBK","BANKBARODA"],"Private banks":["ICICIBANK","INDUSINDBK"],"NBFC":["BAJFINANCE","M&MFIN"],"MFI/small finance":["CREDITACC","BANDHANBNK"]}
o=m[m.ticker.isin(sum(P.values(),[]))].sort_values(["cyc","ticker","date"]); cols=["ticker","date","price","f_price","engine_fv","keep_fv","fy","eps","bvps","roe","roe_avg","pe","pb","pe_avg","state","f_ret","mkt_f_ret"]+vc
o[["cyc"]+cols].round(3).to_csv("march_stocks.csv",index=False)
for g,ts in P.items():
    for t in ts:
        x=o[o.ticker==t]; print("\n",g,t,len(x)); print(x[cols[1:]].assign(date=x.date.dt.strftime("%y-%m"),fy=x.fy.dt.strftime("%y-%m"),state=x.state.str[:8]).round(2).to_string(index=False))
