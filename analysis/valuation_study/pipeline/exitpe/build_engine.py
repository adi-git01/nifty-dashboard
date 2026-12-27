"""Engine panel: one row per forecast x horizon with everything needed to rebuild fair value under any exit multiple.
   FV = E*mult + K.  m0 = today's multiple on the engine's own basis (E0*m0+K = price). mstar = the multiple that would have been exactly right."""
import os,sys,io,contextlib,hashlib,numpy as np,pandas as pd
VB="/tmp/valstudy/valbt2"; OUT="/tmp/valstudy/exitpe"; os.chdir(VB); sys.path.insert(0,VB)
with contextlib.redirect_stdout(io.StringIO()): from analyse import M
X=pd.read_parquet("data/preds.parquet").set_index("pid"); hk=M.h.map({.5:"0.5",1:"1",2:"2",3:"3"}).values
m=M.reset_index(drop=True); x=X.loc[m.pid].reset_index(drop=True)
def pk(p,s): return np.choose([["0.5","1","2","3"].index(k) for k in hk],[x[f"{p}{k}_{s}"].values for k in("0.5","1","2","3")])
ev=x.ev.values; bf=(x.ident=="BFSI").values; K=np.where(ev,-x.nd,np.where(bf,0.0,x.xc)); m["K"]=K
for s in("bear","base","bull"): m["E_"+s]=np.where(ev,(pk("fv",s)+x.nd)/x["m_"+s],pk("l",s)); m.loc[ev&(pk("fv",s)<=1),"E_"+s]=np.nan
m["E0"]=np.where(ev,x.eb0,np.where(bf,x.bvps0,x.lev0)); m["m0"]=(m.price-m.K)/m.E0; m["mstar"]=(m.p_h-m.K)/m.E_base
m["ttm_eps"]=x.ttm_eps; m["kind"]=np.where(ev,"EV/EBITDA",np.where(bf,"P/B","P/E"))
m["fv_now"]=np.maximum(m.E_base*m.m0+m.K,1)
def is_test_co(t): return int(hashlib.sha256(("exitpe-v1|"+t).encode()).hexdigest(),16)%10<3
m["test_co"]=m.ticker.map(is_test_co); T0=pd.Timestamp("2022-09-01"); m["end"]=m.date+m.h.map(lambda h: pd.DateOffset(months=int(h*12))); m["new_date"]=m.date>=T0; m["straddle"]=(~m.new_date)&(m.end>T0)
keep="pid h ticker name date sector sub ident track kind price mcap turn cap type regime v3 conf spot own peer m_bear m_base m_bull m0 mstar E0 E_bear E_base E_bull K ttm_eps lev0 fv_bear fv_base fv_bull fv_now pb pm pu u hurdle g_base roce_med opm_rng s_cagr np_worst np_neg yrs raw p_h dt_h e0 e_h lv_base g_h g_0 r err be test_co new_date straddle".split()
for c in keep:
    if c not in m and c in x: m[c]=x[c]
m=m[keep]; m=m[(m.m0>0)&(m.E_base>0)]
tr=m[~m.test_co&~m.new_date&~m.straddle]; os.makedirs(OUT+"/train",exist_ok=True); os.makedirs(OUT+"/LOCKED",exist_ok=True)
tr.to_parquet(OUT+"/train/engine_train.parquet"); m[m.test_co|m.new_date|m.straddle].to_parquet(OUT+"/LOCKED/engine_test.parquet")
print("train",len(tr),tr.ticker.nunique()); print(tr.groupby(["h","date"]).size().unstack(0))
te=m[m.test_co|m.new_date]; print(te.groupby(["test_co","new_date","h"]).agg(n=("pid","size"),cos=("ticker","nunique")))
chk=np.log(np.maximum(m.E_base*m.m_base+m.K,1)/m.fv_base).abs(); print("rebuild error vs study FV: max",chk.max()); print("today's multiple check E0*m0+K=price",((m.E0*m.m0+m.K)/m.price-1).abs().max())
