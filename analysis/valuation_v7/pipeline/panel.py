"""Point-in-time feature panel. Everything in a row was public before `date`; y_* columns are outcomes."""
import sys,os,hashlib,re,warnings,numpy as np,pandas as pd; warnings.filterwarnings("ignore")
S="/tmp/claude-0/s/451669388765/scratchpad/"; os.environ["REPO_STORE_DISABLED"]="1"; sys.path.insert(0,S+"valbt2"); import run as R
A,_,F=R.load(); M=pd.read_parquet(S+"exitpe/LOCKED/march_all.parquet")
C=pd.read_parquet(S+"valbt/data/close.parquet"); T=pd.read_parquet(S+"valbt/data/turn.parquet"); idx=C.index; nf=C["^NSEI"].ffill(); Cf=C.ffill(limit=10)
# ---------- annual ----------
flds=["np","eps","eq_cap","reserves","sales","op","dep","interest","pbt","cfo","cfi","borrowings","investments","fixed_assets","cwip","total_liab","roce","payout","debtor_days","inventory_days"]
W=A[A.period.dt.month.isin([3,6,12])&A.field.isin(flds)].drop_duplicates(["ticker","field","period"],keep="last").pivot_table(index=["ticker","period"],columns="field",values="value",aggfunc="last").reset_index().sort_values(["ticker","period"])
W["ticker"]=W.ticker.str[:-3]; W["equity"]=W.eq_cap+W.reserves; g=W.groupby("ticker")
W["oi"]=W.pbt-(W.op-W.dep.fillna(0)-W.interest.fillna(0)); W["core"]=W.op-W.dep.fillna(0)-W.interest.fillna(0); W["ebit"]=W.op-W.dep.fillna(0)
gap=lambda k: (W.period-g.period.shift(k)).dt.days.between(365*k-20,365*k+20)
for k in(1,3,5):
    s=g.sales.shift(k).where(gap(k)); W[f"sg{k}"]=np.log((W.sales/s).where((s>0)&(W.sales>0)))/k
    e=g.equity.shift(k).where(gap(k)); W[f"eqg{k}"]=np.log((W.equity/e).where((e>0)&(W.equity>0)))/k
o3=g.op.shift(3).where(gap(3)); W["opg3"]=np.log((W.op/o3).where((o3>0)&(W.op>0)))/3
W["mar"]=(W.op/W.sales).where(W.sales>0).clip(-1,1); W["nmar"]=(W.np/W.sales).where(W.sales>0).clip(-1,1)
rl=lambda c,f,n=5,m=3: getattr(W.groupby("ticker")[c].rolling(n,min_periods=m),f)().reset_index(level=0,drop=True)
W["mar_avg"]=rl("mar","mean"); W["mar_sd"]=rl("mar","std"); W["roe1"]=(W.np/W.equity.where(W.equity>0)).clip(-1,1); W["roe_sd"]=rl("roe1","std"); W["roe_av"]=rl("roe1","mean")
W["roce_avg"]=rl("roce","mean"); W["cfo3"]=rl("cfo","sum",3,3); W["np3"]=rl("np","sum",3,3); W["cfo_np"]=(W.cfo3/W.np3.where(W.np3>0)).clip(-2,4); W["op3"]=rl("op","sum",3,3); W["cfo_op"]=(W.cfo3/W.op3.where(W.op3>0)).clip(-2,2)
W["fcf3"]=(rl("cfo","sum",3,3)+rl("cfi","sum",3,3))/3; W["lev"]=(W.borrowings/W.equity.where(W.equity>0)).clip(0,15); W["accr"]=((W.np-W.cfo)/W.total_liab).clip(-1,1); W["ag"]=np.log((W.total_liab/g.total_liab.shift(1).where(gap(1))).where(lambda z:z>0)); W["cwip_fa"]=(W.cwip/(W.fixed_assets+W.cwip)).clip(0,1); W["fa_turn"]=np.log((W.sales/W.fixed_assets).where(lambda z:z>0)); W["wc"]=(W.debtor_days.fillna(0)+W.inventory_days.fillna(0)).where(W.debtor_days.notna()).clip(0,800); W["icov"]=(W.ebit/W.interest.where(W.interest>0)).clip(-5,50)
W["oi3"]=rl("oi","median",3,2); W["mar_max"]=rl("mar","max",7,3); W["mar_pos"]=W.mar/W.mar_avg.where(W.mar_avg>.01)
keep=["np","equity","sales","op","dep","interest","core","ebit","oi3","cfo","fcf3","borrowings","investments","sg1","sg3","sg5","opg3","eqg3","mar","nmar","mar_avg","mar_sd","mar_pos","roe_sd","roe_av","roce","roce_avg","cfo_np","cfo_op","lev","accr","ag","cwip_fa","fa_turn","wc","icov","payout"]
P=M[["ticker","date","price","fy","eps","bvps","n_fy","industry","cyc","state","dist200","b50","b200","rs_63","score","regime","med_b200"]].merge(W[["ticker","period"]+keep].rename(columns=dict(period="fy")),on=["ticker","fy"],how="left")
P["sh"]=(P.equity/P.bvps).where((P.bvps>0)&(P.equity>0)); P["sh"]=P.sh.fillna((P.np/P.eps).where(lambda z:z>0))
# ---------- quarterly: last four public quarters ----------
def ttm(x):
    x=x.sort_values(["tk","q"]).drop_duplicates(["tk","q"],keep="last").copy(); x["n"]=x.q.dt.year*4+x.q.dt.month//3; g=x.groupby("tk"); ok=(x.n-g.n.shift(3))==3; ok8=(x.n-g.n.shift(7))==7
    x["pubx"]=pd.to_datetime(x["pub"]).groupby(x.tk).cummax()
    for c in("np","core","op","sales"):
        x["t_"+c]=g[c].rolling(4,min_periods=4).sum().reset_index(level=0,drop=True).where(ok); x["p_"+c]=x.groupby("tk")["t_"+c].shift(4).where(ok8)
        x["q_"+c]=x[c]; x["y_"+c]=g[c].shift(4).where((x.n-g.n.shift(4))==4)
    x["n_ttm1"]=x.groupby("tk").t_np.shift(1); return x
nq=ttm(pd.read_parquet(S+"exitpe/data/nse_q.parquet")[["tk","q","pub","np","core","op","sales","bank"]].assign(src=1)); rq=ttm(pd.read_parquet(S+"exitpe/data/repo_q.parquet").assign(core=lambda d:d.op-d.interest.fillna(0),src=0)[["tk","q","pub","np","core","op","sales","src"]])
cols=["tk","q","pubx","src"]+[a+c for a in("t_","p_","q_","y_") for c in("np","core","op","sales")]
def asof(x): 
    x=x[x.t_np.notna()][cols].rename(columns=dict(tk="ticker")); x["pubx"]=pd.to_datetime(x.pubx).astype("datetime64[ns]")+pd.Timedelta(days=1); return pd.merge_asof(P[["ticker","date"]].assign(date=P.date.astype("datetime64[ns]"),i=P.index).sort_values("date"),x.sort_values("pubx"),left_on="date",right_on="pubx",by="ticker").set_index("i").sort_index()
a,b=asof(nq),asof(rq); use=(a.q.notna()&(b.q.isna()|(a.q>=b.q))).values; Qz=a.astype(object).where(np.repeat(use[:,None],a.shape[1],1),b.astype(object)); Qz['date']=pd.to_datetime(Qz.date); Qz['q']=pd.to_datetime(Qz.q); fresh=((Qz.date-Qz.q).dt.days<=170)&(pd.to_datetime(Qz.q)>=P.fy)
for c in cols[4:]: P[c]=pd.to_numeric(Qz[c]).where(fresh)
P["has_q"]=fresh.astype(int)
bank=P.industry.astype(str).str.contains("Bank|Financ|NBFC|Insurance|Housing Fin|Microfin|Holding",case=False); sec=P.ticker.map(lambda t:F.sector.get(t+".NS")).astype(str); P["sector"]=sec; P["fin"]=(bank|sec.str.contains("Bank|Financ",case=False)).astype(int)
# ---------- price ratios (yields, so losses are fine) ----------
P["mcap"]=P.price*P.sh; eps_t=(P.t_np/P.np*P.eps).where((P.np.abs()>0)&(P.t_np/P.np).between(-5,8)&(P.sh*P.eps/P.np).between(.2,5)); P["eps_t"]=eps_t.fillna(P.eps); own=(P.eps*P.sh/P.np).clip(.3,1.3).fillna(1)
flow=lambda c: P["t_"+c].fillna(P[c]) if "t_"+c in P else P[c]
P["ep"]=P.eps_t/P.price; P["ep_fy"]=P.eps/P.price; core=np.where(P.t_core.notna(),P.t_core,P.core); P["cep"]=.75*core*own/P.mcap; P["bp"]=P.bvps/P.price; P["sp"]=flow("sales")/P.mcap; ev=(P.mcap+P.borrowings.fillna(0)-P.investments.fillna(0).clip(upper=.5*P.mcap)).where(P.mcap>0); P["ebev"]=(flow("op")/ev).where(P.fin==0); P["cfop"]=(P.cfo/P.mcap).where(P.fin==0); P["fcfp"]=(P.fcf3/P.mcap).where(P.fin==0); P["normep"]=P.bvps*P.roe_av/P.price; P["marep"]=(.75*(flow("sales")*P.mar_avg-P.dep.fillna(0)-P.interest.fillna(0))*own/P.mcap).where(P.fin==0); P["cashp"]=((P.investments.fillna(0)-P.borrowings.fillna(0))/P.mcap).clip(-3,1).where(P.fin==0); P["oip"]=(P.oi3/P.mcap).clip(-.2,.3)
sg=lambda a,b:((a-b)/((a.abs()+b.abs())/2)).clip(-2,2)
for c in("np","core","op","sales"): P["tg_"+c]=sg(P["t_"+c],P["p_"+c]); P["qg_"+c]=sg(P["q_"+c],P["y_"+c])
P["acc"]=P.qg_op-P.tg_op; P["dmar"]=(P.q_op/P.q_sales-P.y_op/P.y_sales).clip(-.5,.5); P["roe_t"]=(P.eps_t/P.bvps).clip(-1,1); P["runr"]=(P.q_np*4/P.t_np.where(P.t_np>0)).clip(-2,4); P["cycpos"]=(P.ep/P.normep.where(P.normep>.003)).clip(-3,5)
# ---------- price behaviour ----------
L=np.log(Cf); D=sorted(P.date.unique()); pos={d:idx.searchsorted(d,side="left")-1 for d in D}; lr=L.diff().clip(-.25,.25); mk=np.log(nf); out=[]
for d in D:
    p=pos[d]; z=lambda k:L.iloc[p]-L.iloc[p-k]; w=lr.iloc[p-251:p+1]; m=mk.diff().iloc[p-251:p+1]; hi=Cf.iloc[p-251:p+1].max(); lo=Cf.iloc[p-251:p+1].min(); hi3=Cf.iloc[max(p-755,0):p+1].max(); beta=w.apply(lambda c:0).astype(float); mm=m-m.mean(); beta=(w.sub(w.mean())).mul(mm,axis=0).sum()/(mm**2).sum()
    out.append(pd.DataFrame(dict(m1=z(21),m3=z(63),m6=z(126),m12=z(252),m12_1=L.iloc[p-21]-L.iloc[p-252],m36=L.iloc[p]-L.iloc[p-756] if p>=756 else np.nan,vol=w.std()*252**.5,vol3=lr.iloc[p-62:p+1].std()*252**.5,hi52=L.iloc[p]-np.log(hi),lo52=L.iloc[p]-np.log(lo),hi3=L.iloc[p]-np.log(hi3),d200=L.iloc[p]-np.log(Cf.iloc[p-199:p+1].mean()),beta=beta,turn=np.log(T.iloc[p-59:p+1].median().clip(lower=.1)),turn_ch=np.log((T.iloc[p-20:p+1].median()/T.iloc[p-251:p+1].median()).clip(.05,20)),mk3=mk.iloc[p]-mk.iloc[p-63],mk12=mk.iloc[p]-mk.iloc[p-252],mk36=mk.iloc[p]-mk.iloc[p-756] if p>=756 else np.nan,mkdd=mk.iloc[p]-mk.iloc[p-251:p+1].max(),mkvol=m.iloc[-63:].std()*252**.5,date=d)).rename_axis("tk").reset_index())
X=pd.concat(out); X=X[X.tk.str.endswith(".NS")]; X["ticker"]=X.tk.str[:-3]; P=P.merge(X.drop(columns="tk"),on=["ticker","date"],how="left")
# ---------- outcomes ----------
src=open(S+"exitpe/build_vel.py").read().split("\n"); VB=S+"valbt"; exec("\n".join(l for l in src if l.startswith(("J=","DEM=")))); by={t[:-3]:list(g.date) for t,g in J.groupby("ticker")}
ix=dict(zip(zip(P.ticker,P.date),P.index))
for h,mo in((.5,6),(1,12),(2,24),(3,36)):
    y=np.full(len(P),np.nan)
    for d,gg in P.groupby("date"):
        e=d+pd.DateOffset(months=mo)
        if e>idx[-1]+pd.Timedelta(days=9): continue
        pe=idx.searchsorted(e,side="left")-1; pp=Cf.iloc[pe]; y[gg.index]=np.log(gg.ticker.map(lambda t:pp.get(t+".NS",np.nan)).values.astype(float)/gg.price.values)
        jb=[any(d<z<=e for z in by.get(t,[])) for t in gg.ticker]; y[gg.index[jb]]=np.nan
    P[f"y_{h}"]=y
    e=P.date.map(lambda d:d+pd.DateOffset(months=mo)); fut=P[["ticker","date","eps_t","bvps"]].rename(columns=dict(date="e",eps_t=f"fe_{h}",bvps=f"fb_{h}")); P=P.assign(e=e).merge(fut,on=["ticker","e"],how="left").drop(columns="e")
P["mkt_ep"]=P.groupby("date").ep.transform("median"); P["mkt_bp"]=P.groupby("date").bp.transform("median"); P["mkt_nep"]=P.groupby("date").normep.transform("median"); P["br200"]=P.groupby("date").d200.transform(lambda s:(s>0).mean()); P["disp"]=P.groupby("date").m6.transform("std")
P["fold"]=P.ticker.map(lambda t:int(hashlib.sha256(("fv7|"+t).encode()).hexdigest(),16)%10)
P.to_parquet(S+"fv7/panel.parquet"); print(P.shape); print(P[[f"y_{h}" for h in(.5,1,2,3)]].notna().sum().to_dict()); print(P.groupby("date").agg(n=("ep","size"),q=("has_q","mean"),ep=("ep","median"),y1=("y_1","median"),y3=("y_3","median")).round(3).to_string())
