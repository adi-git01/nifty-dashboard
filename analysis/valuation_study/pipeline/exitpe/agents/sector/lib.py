import numpy as np,pandas as pd,zlib
R="/tmp/valstudy/exitpe/train/"
pd.set_option('display.width',230,'display.max_rows',400,'display.max_columns',40)
COV=pd.to_datetime(["2020-09-01","2021-09-01"])
def mk(d):
    for c in("mkt_b200","mkt_r6","mkt_r12","st_med_b200"): d[c]=d[c].fillna(d.groupby("date")[c].transform("median"))     # market figures are one number per date
    return d
def vel():
    v=pd.read_parquet(R+"velocity_train.parquet"); v=mk(v[~v.duplicated(["ticker","date","h"])].copy())
    v["ss"]=secstate(v); v["cs"]=costate(v.eps_yoy)
    v["dt"]=v.date.dt.strftime("%y-%m"); g=v.groupby(["date","h"])
    v["rx"]=v.r-g.r.transform("median"); v["rrx"]=v.rerate-g.rerate.transform("median"); v["fold"]=[zlib.crc32(t.encode())%5 for t in v.ticker]; return v
def eng():
    e=pd.read_parquet(R+"engine_train.parquet"); e=mk(e[~e.duplicated(["ticker","date","h"])].copy())
    e["ss"]=secstate(e); e["cs"]=costate(e.v_eps_yoy); e["L"]=np.log((e.mstar/e.m_base).where(e.mstar>0))     # right multiple on PLANNED earnings vs engine's
    e["be2"]=np.where(e.e_h.notna()&(e.e_h<=0),-np.inf,e.be); e["be2"]=e.be2.where(e.e_h.notna())
    e["A"]=e.L-e.be                                                                                          # multiple actually paid on ACTUAL earnings vs engine's
    e["S"]=np.log((e.mstar/e.m0).where(e.mstar>0)); e["B"]=np.log(e.m_base/e.m0); e["fold"]=[zlib.crc32(t.encode())%5 for t in e.ticker]
    e["rx"]=e.r-e.groupby(["date","h"]).r.transform("median"); e["Sx"]=e.S-e.groupby(["date","h"]).S.transform("median"); return e
# sector state = price trend terciles by rank of 12m relative return on that date
def secstate(d): return np.select([d.sec_r12_rank>=2/3,d.sec_r12_rank<=1/3,d.sec_r12_rank.notna()],["up","out","mid"],"na")
# company: symmetric growth; .3 = about +35%, -.1 = about -10%
def costate(y): return np.select([y>=.3,y<=-.1,y.notna()],["boom","fall","flat"],"na")
def cl(b): return b
