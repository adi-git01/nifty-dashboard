from __future__ import annotations
import numpy as np, pandas as pd
O="/tmp/valstudy/exitpe"
G=["Defence","Steel","Other metals","Sugar","PSU banks","Private banks","NBFC","MFI/small finance"]
UP=("START_v3","CLEAN_STAGE2")
def march():
    m=pd.read_parquet(O+"/train/march_train.parquet").sort_values(["ticker","date"]).reset_index(drop=True)
    if m.med_b200.max()>1.5: m["med_b200"]=m.med_b200/100
    return m
def feats(m):
    """as-of features only; needs the quarterly march rows of each ticker"""
    m=m.copy(); g=m.groupby("ticker")
    # own past median of P/E on through-cycle earnings, strictly before the date, at least 6 quarters
    m["norm_pe"]=g.pe_avg.transform(lambda s:s.shift(1).expanding(6).median())
    m["st2"]=g.state.shift(2); d2=g.date.shift(2); m.loc[(m.date-d2).dt.days>200,"st2"]=np.nan
    on=(m.med_b200>=.25); up=m.state.isin(UP); m["on"]=on
    for s in("START_v3","CLEAN_STAGE2","SOFT_TRIM_50%","HARD_EXIT"): m["s_"+s]=((m.state==s)&on).astype(float)
    m["d_state"]=np.where(on,((m.st2=="HARD_EXIT")&up).astype(float)-(m.st2.isin(UP)&(m.state=="HARD_EXIT")).astype(float),0.)
    g1=np.where(m.eps_prev>0,m.eps/m.eps_prev-1,np.nan); m["eps_g"]=g1
    m["boom"]=np.where(on,(up&(g1>.15)).astype(float)-((m.state=="HARD_EXIT")&(g1<0)).astype(float),0.)
    m["roe_gap"]=(m.roe-m.roe_avg).clip(-.3,.3); m["opm_gap"]=((m.opm-m.opm_avg)/100 if m.opm.abs().median()>1.5 else m.opm-m.opm_avg).clip(-.3,.3)
    # P/B deserved by through-cycle ROE: fitted across the group on the same date (as-of data)
    m["pb_gap"]=np.nan; grp=m.cyc.fillna("control")
    for _,j in m.groupby([m.date,grp]).groups.items():
        x=m.loc[j]; ok=x.pb.gt(0)&x.roe_avg.notna(); x=x[ok]
        if len(x)<5: continue
        r=x.roe_avg.clip(-.2,.5); y=np.log(x.pb); v=r.var()
        b=max(((r-r.mean())*(y-y.mean())).sum()/(((r-r.mean())**2).sum()+len(x)*.0025),0.) if v>0 else 0.  # shrunk slope
        m.loc[x.index,"pb_gap"]=y.mean()+b*(r-r.mean())-y
    m["pe_gap"]=np.log(m.norm_pe/m.pe_avg)
    return m
