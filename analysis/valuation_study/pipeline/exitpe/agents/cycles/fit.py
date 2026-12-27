"""Held-out scoring on the quarterly march panel. Each row is predicted from other groups and dates at least 12 months away."""
from lib import *
pd.set_option("display.width",250); pd.set_option("display.max_columns",40)
f=lambda x:(np.exp(x)-1)*100
R={"B1 P/B to avg-ROE level":(["pb_gap"],"whole"),"B2 share of that":(["pb_gap"],"share"),"C1 through-cycle EPS x own normal PE":(["pe_gap"],"whole"),"C2 share of that":(["pe_gap"],"share"),
 "D1 sector state":(["s_START_v3","s_CLEAN_STAGE2","s_SOFT_TRIM_50%","s_HARD_EXIT"],"free"),"D2 state change":(["d_state"],"free"),"E1 ROE and margin vs own avg":(["roe_gap","opm_gap"],"free"),"U1 upswing + EPS boom":(["boom"],"free")}
def ols(tr,c):
    y=(tr.f_ret-tr.mkt_f_ret).clip(-1,1).values; X=tr[c].fillna(0).values; A=X.T@X; return np.linalg.solve(A+np.eye(len(c))*np.maximum(np.trace(A)/len(c)*.02,1e-6),X.T@y)
def tilt(tr,te,c,kind):
    X=te[c].fillna(0).values
    if kind=="whole": return X[:,0]
    b=ols(tr,c); 
    if kind=="share": b=np.clip(b,0,1)
    return X@b
def heldout(m,names=R):
    d=m[m.f_ret.notna()&m.cyc.notna()]; out=pd.DataFrame(0.,index=d.index,columns=list(names))
    for (g,dt),j in d.groupby(["cyc","date"]).groups.items():
        tr=d[(d.cyc!=g)&((d.date-dt).dt.days.abs()>=360)]
        for n,(c,k) in names.items(): out.loc[j,n]=tilt(tr,d.loc[j],c,k)
    return d,out
def ranks(d,t,mn=5):
    o=[]
    for (g,dt),j in d.groupby(["cyc","date"]).groups.items():
        if len(j)>=mn and t[j].std()>1e-9: o.append((g,dt,t[j].corr(d.f_ret[j],method="spearman")))
    return pd.DataFrame(o,columns=["cyc","date","rho"])
def table(d,T):
    q=[]
    for n in T:
        e=d.f_ret-T[n]; r=ranks(d,T[n]); ex=(d.f_ret-d.mkt_f_ret)-T[n]; a0=d.f_ret.abs(); by=lambda k:(e.abs().groupby(k).median()<a0.groupby(k).median()).sum()
        q.append(dict(rule=n,miss=f(e.abs().median()),bias=f(e.median()),miss_exmkt=f(ex.abs().median()),mean_abs=e.abs().mean(),groups_won=f"{by(d.cyc)}/{d.cyc.nunique()}",years_won=f"{by(d.date.dt.year)}/{d.date.dt.year.nunique()}",dates_won=f"{by(d.date)}/{d.date.nunique()}",dates_lost=int((e.abs().groupby(d.date).median()>a0.groupby(d.date).median()+1e-12).sum()),rank=r.rho.mean() if len(r) else np.nan,yrs_pos=f"{(r.groupby(r.date.dt.year).rho.mean()>0).sum()}/{r.date.dt.year.nunique()}" if len(r) else "-"))
    return pd.DataFrame(q).set_index("rule").round(3)
if __name__=="__main__":
    m=feats(march()); d,T=heldout(m); T.insert(0,"A0 price unchanged",0.)
    print("rows",len(d),"companies",d.ticker.nunique(),"dates",d.date.nunique()); print(table(d,T).to_string())
    print("\nmiss by group"); print(pd.DataFrame({n:f((d.f_ret-T[n]).abs().groupby(d.cyc).median()) for n in T}).T.round(1).to_string())
    print("\nmiss by start year"); print(pd.DataFrame({n:f((d.f_ret-T[n]).abs().groupby(d.date.dt.year).median()) for n in T}).T.round(1).to_string())
    k=~d.date.isin(pd.to_datetime(["2020-06-01","2021-06-01"])); print("\nwithout Jun-2020 and Jun-2021"); print(table(d[k],T[k]).to_string())
    print("\nIN-SAMPLE coefficients per group and in the control (diagnostic only)"); al=m[m.f_ret.notna()].copy(); al["cyc"]=al.cyc.fillna("CONTROL")
    print(pd.DataFrame({g:{f"{n[:2]} {k}":v for n,(c,kd) in R.items() if kd!="whole" for k,v in zip(c,ols(x,c))} for g,x in al.groupby("cyc")}).round(2).to_string())
