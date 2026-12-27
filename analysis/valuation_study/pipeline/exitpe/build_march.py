"""Time-march table: each stock on each quarter start from Dec-2016. As-of columns use only what was public then; f_* columns are what happened over the next year (outcomes)."""
import sys,os,hashlib,warnings,numpy as np,pandas as pd; warnings.filterwarnings("ignore")
from concurrent.futures import ProcessPoolExecutor
RP="/home/user/nifty-dashboard"; OUT="/tmp/valstudy/exitpe"; VB=OUT.replace("exitpe","valbt"); sys.path[:0]=[RP,VB,OUT]; os.environ["REPO_STORE_DISABLED"]="1"
import run as R; os.chdir(RP)
import utils.v3_cycle_book as B
C0=pd.read_parquet(VB+"/data/close.parquet").loc["2015-06":]; T0=pd.read_parquet(VB+"/data/turn.parquet").loc["2015-06":]; nf=C0["^NSEI"].ffill(); C=C0.ffill(limit=10); idx=C.index
k=[c for c in C if c in B.SUB_INDUSTRY_MAP]; P=dict(C=C[k].values.astype(float),TURN=T0[k].values.astype(float),nifty50=nf.values.astype(float),symbols=[c[:-3] for c in k],dates=idx)
D=pd.date_range("2016-12-01","2026-12-01",freq="3MS"); pos=lambda d: idx.searchsorted(d,side="left")-1      # last close before the date
def job(d):
    g,me=B._pit_cycle_pulse_at(P,pos(d)); return g.drop(columns="_js",errors="ignore").reset_index(drop=True).assign(date=d,regime=me["regime"],med_b200=me["med_b200"])
if __name__=="__main__":
    from join_states import cyc,M
    A,_,F=R.load(); A=A[A.period.dt.month.isin([3,6,12])&A.field.isin(["np","eps","eq_cap","reserves","sales","opm","roce","op","borrowings"])].drop_duplicates(["ticker","field","period"],keep="last")
    W=A.pivot_table(index=["ticker","period"],columns="field",values="value",aggfunc="last").reset_index().sort_values(["ticker","period"]); s=(W.np/W.eps).where((W.np/W.eps)>0); md=s.groupby(W.ticker).transform(lambda z:z.rolling(5,center=True,min_periods=2).median()); s=s.where((np.log(s/md).abs()<=.12)|md.isna(),md); W["sh"]=s.groupby(W.ticker).ffill()      # profit/EPS is meaningless when profit is near zero: replace one-year spikes by the neighbouring years' count
    W["bvps"]=((W.eq_cap+W.reserves)/W.sh).where(lambda z:z>0); W["roe"]=(W.np/(W.eq_cap+W.reserves).where(lambda z:z>0)).clip(-1,1); W["sps"]=W.sales/W.sh; W["pub"]=W.period+pd.Timedelta(days=60)
    W.loc[W.period=="2020-03-31","pub"]=pd.Timestamp("2020-07-31"); W.loc[W.period=="2021-03-31","pub"]=pd.Timestamp("2021-06-30")      # Covid extensions of the filing deadline
    nq=pd.read_parquet(OUT+"/data/nse_q.parquet",columns=["tk","q","pub"]); nq=nq[nq.q.dt.month.isin([3,6,12])&(nq.q>="2019-03-31")]      # earlier stamps are later bulk uploads, not announcements
    act=pd.to_datetime(nq["pub"]).dt.normalize()+pd.Timedelta(days=1); act=pd.Series(act.values,index=pd.MultiIndex.from_arrays([nq.tk+".NS",nq.q])).groupby(level=[0,1]).min()
    real=act.reindex(pd.MultiIndex.from_arrays([W.ticker,W.period])); W["pub"]=np.where(real.notna(),real.values,W["pub"].values); W["pub"]=pd.to_datetime(W["pub"]); print("actual publication date used for",round(float(real.notna().mean()),3),"of company-years")
    Ad=pd.read_parquet(VB+"/data/adj.parquet").reindex(idx).ffill(limit=10); tv=T0.rolling(60,min_periods=30).median(); rows=[]
    G={t:g for t,g in W.groupby("ticker") if t in C}
    def fund(g,d):
        h=g[g["pub"]<=d]
        if len(h)<2 or (d-h.period.iloc[-1]).days>640: return None
        l=h.iloc[-1]; q=h.tail(7); pv=h[(h.period<=l.period-pd.Timedelta(days=350))&(h.period>=l.period-pd.Timedelta(days=380))]
        return dict(fy=l.period,eps=l.eps,bvps=l.bvps,roe=l.roe,roe_avg=q.roe.mean(),roe_max=q.roe.max(),roe_min=q.roe.min(),opm=l.opm,opm_avg=q.opm.mean(),n_fy=len(h),debt_eq=l.borrowings/(l.eq_cap+l.reserves) if (l.eq_cap+l.reserves)>0 else np.nan,eps_prev=pv.eps.iloc[-1] if len(pv) else np.nan,sales_g=l.sps/pv.sps.iloc[-1]-1 if len(pv) and pv.sps.iloc[-1]>0 else np.nan)
    for d in D:
        p=pos(d); e=d+pd.DateOffset(years=1); pe=pos(e) if e<=idx[-1]+pd.Timedelta(days=9) else None
        for t,g in G.items():
            x=C[t].iat[p]
            if not np.isfinite(x) or not tv[t].iat[p]>=1: continue
            a=fund(g,d)
            if a is None: continue
            r=dict(ticker=t[:-3],date=d,price=x,**a)
            if pe is not None and np.isfinite(C[t].iat[pe]):
                r1,r2=np.log(C[t].iat[pe]/x),np.log(Ad[t].iat[pe]/Ad[t].iat[p]) if np.isfinite(Ad[t].iat[p]) else np.nan; b=fund(g,e)
                if not abs(r1-r2)>.25: r.update(f_price=C[t].iat[pe],f_ret=r1); 
                if b and "f_price" in r and 350<=(b["fy"]-a["fy"]).days<=380: r.update(f_eps=b["eps"],f_bvps=b["bvps"],f_roe=b["roe"])
            rows.append(r)
    m=pd.DataFrame(rows); m["industry"]=m.ticker.map(lambda t:M.get(t+".NS")); m["cyc"]=m.ticker.map(cyc)
    with ProcessPoolExecutor(1) as ex: S=pd.concat([x for x in ex.map(job,D)])
    m=m.merge(S.rename(columns=dict(v3_state="state",dist_dma200="dist200",v3_ew4_score="score",v3_rank="rank"))[["date","industry","state","dist200","b50","b200","rs_63","score","regime","med_b200"]],on=["date","industry"],how="left")
    m["pe"]=(m.price/m.eps).where(m.eps/m.price>.002); m["pb"]=m.price/m.bvps; m["pe_avg"]=(m.price/(m.bvps*m.roe_avg)).where(m.bvps*m.roe_avg/m.price>.002)      # P/E on through-cycle earnings
    m["f_pe"]=(m.f_price/m.f_eps).where(m.f_eps/m.f_price>.002); m["f_pb"]=m.f_price/m.f_bvps; m["mkt_f_ret"]=m.groupby("date").f_ret.transform("median"); m["mkt_pb"]=m.groupby("date").pb.transform("median")
    tc=m.ticker.map(lambda t:int(hashlib.sha256(("exitpe-v1|"+t).encode()).hexdigest(),16)%10<3); T=pd.Timestamp("2022-09-01"); m["test_co"]=tc; m.to_parquet(OUT+"/LOCKED/march_all.parquet")
    a=m[~tc&(m.date<=T)].copy(); late=a.date+pd.DateOffset(years=1)>T; a.loc[late,[c for c in a if c.startswith("f_") or c=="mkt_f_ret"]]=np.nan; a.drop(columns="test_co").to_parquet(OUT+"/train/march_train.parquet.tmp"); os.replace(OUT+"/train/march_train.parquet.tmp",OUT+"/train/march_train.parquet")
    print(m.shape,a.shape,"outcomes",a.f_ret.notna().sum(),"latest outcome date",(a[a.f_ret.notna()].date.max()+pd.DateOffset(years=1)).date()); print(a[a.cyc.notna()].groupby("cyc").agg(cos=("ticker","nunique"),rows=("price","size"),out=("f_ret","count"),bv=("bvps","count")).to_string())
