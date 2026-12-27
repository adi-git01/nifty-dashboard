"""Same tilts on the engine panel, 1y horizon. Centre = today's multiple x engine's forecast earnings. Coefficients from the march panel, other groups and dates 12+ months away."""
from fit import *
def run():
    m=feats(march()); d=pd.read_parquet(O+"/train/engine_train.parquet"); d=d[(d.h==1)&d.cyc.notna()].reset_index(drop=True)
    fund=["pb_gap","pe_gap","roe_gap","opm_gap","eps_g"]; d["i"]=d.index
    x=pd.merge_asof(d[["i","ticker","date","price"]].sort_values("date"),m[["ticker","date","price"]+fund].rename(columns={"price":"mp"}).assign(md=m.date).sort_values("date"),on="date",by="ticker",tolerance=pd.Timedelta(days=95)).set_index("i").sort_index()
    for c in fund: d[c]=x[c]
    s=np.log(x.price/x.mp); d["pb_gap"]-=s; d["pe_gap"]-=s                                      # price moved since the last quarterly row
    st=d.st_state; mb=d.st_med_b200/(100 if d.st_med_b200.max()>1.5 else 1); on=(mb>=.25); up=st.isin(UP)
    for c in("START_v3","CLEAN_STAGE2","SOFT_TRIM_50%","HARD_EXIT"): d["s_"+c]=((st==c)&on).astype(float)
    d["d_state"]=np.where(on,((d.st_prev6m=="HARD_EXIT")&up).astype(float)-(d.st_prev6m.isin(UP)&(st=="HARD_EXIT")).astype(float),0.)
    d["boom"]=np.where(on,(up&(d.eps_g>.15)).astype(float)-((st=="HARD_EXIT")&(d.eps_g<0)).astype(float),0.)
    print("engine rows",len(d),"with march match",x.md.notna().sum(),"breadth by date",mb.groupby(d.date).first().round(2).to_dict())
    d["mkt_f_ret"]=np.nan
    d["f_ret"]=np.log(d.p_h/d.price); al=pd.read_parquet(O+"/train/engine_train.parquet"); al=al[al.h==1]; d["mkt_f_ret"]=d.date.map(np.log(al.p_h/al.price).groupby(al.date).median())
    tr=m[m.f_ret.notna()&m.cyc.notna()]; keep=np.log(np.maximum(d.E_base*d.m0+d.K,1)/d.price); T=pd.DataFrame({"A0 price unchanged":0.,"A1 today's multiple x forecast EPS":keep,"A2 engine as is":np.log(np.maximum(d.E_base*d.m_base+d.K,1)/d.price)})
    for n,(c,k) in R.items():
        t=pd.Series(0.,index=d.index)
        for (g,dt),j in d.groupby(["cyc","date"]).groups.items(): t[j]=tilt(tr[(tr.cyc!=g)&((tr.date-dt).dt.days.abs()>=360)],d.loc[j],c,k)
        T["A1+"+n]=keep+t
    return d,T
if __name__=="__main__":
    d,T=run(); print("companies",d.ticker.nunique(),"dates",d.date.nunique()); print(table(d,T).to_string())
    print("\nmiss by group"); print(pd.DataFrame({n:f((d.f_ret-T[n]).abs().groupby(d.cyc).median()) for n in T}).T.round(1).to_string())
    print("\nmiss by date"); print(pd.DataFrame({n:f((d.f_ret-T[n]).abs().groupby(d.date.dt.date).median()) for n in T}).T.round(1).to_string())
