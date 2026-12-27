"""Velocity panel: for each company and quarterly as-of date, what quarterly earnings were doing (public info only), and what P/E and price did next."""
import sys,os,hashlib,numpy as np,pandas as pd
VB="/tmp/valstudy/valbt"; OUT="/tmp/valstudy/exitpe"; sys.path.insert(0,VB); import run as R
A,_,F=R.load(); d=pd.read_parquet(OUT+"/data/nse_q.parquet"); w=pd.read_parquet(OUT+"/data/repo_q.parquet")
P=lambda f: A[(A.field==f)&(A.period.dt.month==3)].pivot_table(index="period",columns="ticker",values="value",aggfunc="last").sort_index()
npf,eps=P("np"),P("eps"); sh=(npf/eps).where((npf.abs()>0)&(eps.abs()>0)); sh=sh.where(sh>0)
_o=A[A.field.isin(["np","eps"])&~A.ticker.isin(set(A[(A.field=="eps")&(A.period.dt.month==3)].ticker))].pivot_table(index=["ticker","period"],columns="field",values="value",aggfunc="last").reset_index()      # December/June year-ends
_o=_o[(_o.np/_o.eps)>0]; _o["fy"]=[pd.Timestamp(p.year+(p.month>3),3,31) for p in _o.period]; _o["s"]=_o.np/_o.eps; _w=_o.pivot_table(index="fy",columns="ticker",values="s",aggfunc="last"); print("non-March year-end companies added:",_w.shape[1]); sh=pd.concat([sh,_w[[c for c in _w if c not in sh]]],axis=1).sort_index()        # share count on today's split basis, by fiscal year
_shf=sh.reindex(sorted(set(sh.index)|{pd.Timestamp(y,3,31) for y in range(2010,2029)})).ffill(); _SH={t:_shf[t].to_dict() for t in _shf}
def shares(t,q): return _SH.get(t,{}).get(pd.Timestamp(q.year+(q.month>3),3,31),np.nan)
def table(x,src):
    x=x[["tk","q","pub","np","core","op","sales","shares_f","eps_f"]].copy(); x["src"]=src; return x
w["shares_f"]=np.nan; N=table(d,"NSE"); W=table(w,"repo"); W["core"]=(w.op-w.interest.fillna(0)).values
_b=d.groupby("tk").bank.last(); W["bk"]=W.tk.map(_b); W.loc[W.bk=="B","core"]=W.np[W.bk=="B"]; W.loc[W.bk.isin(["B","F"]),"op"]=np.nan   # both: pre-tax profit without other income or one-offs
C=pd.read_parquet(VB+"/data/close.parquet"); Cf=C.ffill(limit=10); T=pd.read_parquet(VB+"/data/turn.parquet"); idx=C.index; END=idx.max()
# price-basis rules shared with the main study
J=pd.read_csv(VB+"/data/jumps.csv",parse_dates=["date"]).sort_values(["ticker","date"]); g_=J.groupby("ticker"); rev=((J.ln+g_.ln.shift(-1)).abs()<.15)&((g_.date.shift(-1)-J.date).dt.days<=7); J=J[~(rev|rev.groupby(J.ticker).shift(1,fill_value=False))]; J=J[~J.ticker.isin(["CCAVENUE.NS","YESBANK.NS"])]; JG=J.groupby("ticker").date.max().to_dict()
DEM=set("ABFRL RAYMOND QUESS SHANKARA SKFINDIA ALLCARGO DCMSRIND VEDL INDIAGLYCO NIITLTD MIRZAINT STAR TMPV".split()); BAD=set("SUVEN PASHUPATI VGL SILVERTUC".split())
sg=lambda a,b: (a-b)/((abs(a)+abs(b))/2) if np.isfinite(a) and np.isfinite(b) and (abs(a)+abs(b))>0 else np.nan        # symmetric growth, -2..+2, works through losses
def feats(h,t):
    """h: quarters public on the date, one source, sorted. Only consecutive quarters count."""
    l=h.q.iloc[-1]; n0=l.year*4+l.month//3; ix=dict(zip([a.year*4+a.month//3 for a in h.q],range(len(h)))); 
    s={}
    for c in("e","ce","op","sales"):
        v=h[c].values; s[c]=[v[ix[n0-k]] if n0-k in ix else np.nan for k in range(9)]
    e,ce,op,sa=s["e"],s["ce"],s["op"],s["sales"]; o={}
    for n,v in(("eps",e),("core",ce),("ebitda",op),("sales",sa)):
        y=[sg(v[k],v[k+4]) for k in range(5)]; o[f"{n}_yoy"]=y[0]; o[f"{n}_yoy1"]=y[1]; o[f"{n}_yoy2"]=y[2]; o[f"{n}_yoy3"]=y[3]
        o[f"{n}_accel"]=y[0]-y[1]; o[f"{n}_accel2"]=(y[0]+y[1])/2-(y[2]+y[3])/2; z=[a for a in y[:4]]
        o[f"{n}_slope"]=np.polyfit([3,2,1,0],z,1)[0]*-1 if np.isfinite(z).all() else np.nan
        o[f"{n}_npos"]=sum(a>0 for a in z) if np.isfinite(z).all() else np.nan; o[f"{n}_qoq"]=sg(v[0],v[1])
        a,b=sum(v[:4]),sum(v[4:8]); o[f"{n}_ttm_g"]=sg(a,b); a1=sum(v[1:5]); o[f"{n}_ttm_step"]=sg(a,a1)     # velocity of the trailing-year figure in the last quarter
        df=[v[k]-v[k+4] for k in range(5)]; sd=np.std(df[1:]) if np.isfinite(df).all() else np.nan; o[f"{n}_sue"]=np.clip((df[0]-np.mean(df[1:]))/sd,-5,5) if sd and sd>0 else np.nan
    m=[a/b if b and b>0 else np.nan for a,b in zip(op,sa)]; o["margin_yoy"]=m[0]-m[4]; o["ttm_eps_q"]=sum(e[:4]); o["runrate"]=e[0]*4/sum(e[:4]) if sum(e[:4])>0 else np.nan; o["last_q"]=l; o["age_days"]=np.nan
    return o
def prep(x):
    x=x[np.isfinite(x.np)].copy(); x=x.sort_values(["tk","q"]); x["s"]=[shares(t+".NS",q) for t,q in zip(x.tk,x.q)]
    if len(x) and x.src.iloc[0]=="NSE":      # paid-up shares from the filing itself; annual figures only supply the split factor
        f=x.shares_f.where((x.shares_f>0)&np.isfinite(x.shares_f)).groupby(x.tk).ffill(); seg=(np.log(f).groupby(x.tk).diff().abs()>.18).groupby(x.tk).cumsum(); k=(x.s/f).groupby([x.tk,seg]).transform("median"); x["s"]=(f*k).fillna(x.s); x["e"]=x.np/x.s
    else: x["s"]=[shares(t+".NS",q-pd.DateOffset(years=1)) for t,q in zip(x.tk,x.q)]; x["e"]=x.eps_f.fillna(x.np/x.s)      # last completed year: always public
    x["ce"]=x.core/x.s; x["op"]/=x.s; x["sales"]/=x.s; return {t:g.sort_values("q") for t,g in x.groupby("tk")}
D=pd.date_range("2019-06-01","2026-12-01",freq="3MS").union([pd.Timestamp("2020-03-31")])
LP=[idx[idx<dt][-1] for dt in D]; YP=[idx[idx<=p-pd.DateOffset(years=1)][-1] for p in LP]
PX=Cf.loc[LP].set_axis(D); PY=Cf.loc[YP].set_axis(D); TM=pd.DataFrame({dt:T.loc[:p].tail(60).median() for dt,p in zip(D,LP)}).T
QALL={}
for _t in(N,W):
    for a,b in zip(_t.tk,_t.q): QALL.setdefault(a,set()).add(b)
EXPQ={dt:max(q for q in pd.date_range("2017-12-31","2026-12-31",freq="QE") if q+pd.Timedelta(days=60)<dt) for dt in D}      # quarter that must be public by the date
def work(ts):
    GN,GW=prep(N[N.tk.isin(ts)]),prep(W[W.tk.isin(ts)]); rows=[]
    for t in ts:
        k=t+".NS"
        if k not in PX or t in BAD: continue
        A0,B0=GN.get(t),GW.get(t)
        for dt in D:
            px=PX.at[dt,k]
            if not np.isfinite(px) or not TM.at[dt,k]>=1: continue
            a=A0[A0["pub"]<dt] if A0 is not None else None; b=B0[B0["pub"]<dt] if B0 is not None else None; h=None
            ao,bo=a is not None and len(a)>=5,b is not None and len(b)>=5
            if ao and (not bo or a.q.iloc[-1]>=b.q.iloc[-1]): h=a; src="NSE"
            elif bo: h=b; src="repo"
            if h is None or (dt-h.q.iloc[-1]).days>155 or (EXPQ[dt]>h.q.iloc[-1] and EXPQ[dt] not in QALL[t]): continue      # quarter missing from the archive altogether
            o=dict(ticker=t,date=dt,src=src,price=px,turn=TM.at[dt,k],**feats(h,t)); o["jumpy"]=JG.get(k,pd.Timestamp("1900-01-01"))>dt and t not in DEM; o["dem"]=t in DEM
            o["mom12"]=px/PY.at[dt,k]-1; o["shares"]=h.s.iloc[-1]; o["mcap"]=px*o["shares"]; rows.append(o)
    return rows
import multiprocessing as mp
ts=sorted(set(N.tk)|set(W.tk)); ts=[t for t in ts if t in set(N.tk)] if len(sys.argv)>1 else ts
with mp.get_context("fork").Pool(3) as p: rows=[r for q in p.imap_unordered(work,[ts[i::24] for i in range(24)]) for r in q]
V=pd.DataFrame(rows).sort_values(["ticker","date"]).reset_index(drop=True); V["pe0"]=(V.price/V.ttm_eps_q).where(V.ttm_eps_q/V.price>.002)
# outcomes: price, trailing EPS, P/E, and the velocity at the horizon date
K=V[["ticker","date","price","ttm_eps_q","pe0","eps_yoy","core_yoy","eps_accel","src"]].rename(columns=dict(date="end",price="p_h",ttm_eps_q="eps_h",pe0="pe_h",eps_yoy="eps_yoy_h",core_yoy="core_yoy_h",eps_accel="eps_accel_h",src="src_h"))
out=[]; VQ=V[V.date!=pd.Timestamp("2020-03-31")]      # that date only feeds the engine panel
for h in(.5,1,2,3):
    x=VQ.copy(); x["h"]=h; x["end"]=x.date+pd.DateOffset(months=int(12*h)); x=x[x.end<=END+pd.Timedelta(days=1)]
    e2=[idx[idx<z][-1] for z in x.end]; _u={z:Cf.loc[z].to_dict() for z in set(e2)}; x["p_h"]=[_u[p].get(t+".NS",np.nan) for p,t in zip(e2,x.ticker)]; out.append(x.merge(K.drop(columns="p_h"),on=["ticker","end"],how="left"))
Y=pd.concat(out,ignore_index=True); _J={k[:-3]:list(g.date) for k,g in J.groupby("ticker") if k[:-3] in DEM}; _dm=np.array([any(a<z<=b for z in _J.get(t,[])) for t,a,b in zip(Y.ticker,Y.date,Y.end)]); print("demerger inside the window, dropped:",_dm.sum()); Y=Y[~Y.jumpy&Y.p_h.notna()&~_dm]; Y["r"]=np.log(Y.p_h/Y.price); Y["rerate"]=np.log(Y.pe_h/Y.pe0); Y["eg"]=np.log((Y.eps_h/Y.ttm_eps_q).where((Y.eps_h/Y.p_h>.002)&(Y.ttm_eps_q/Y.price>.002)))
from importlib import import_module
Y["sector"]=Y.ticker.map(lambda t: F.sector.get(t+".NS")); Y["bank"]=Y.sector.astype(str).str.contains("Bank|Financ",case=False)
Y["cap"]=pd.cut(Y.groupby(["date","h"]).mcap.rank(ascending=False),[0,100,250,500,9999],labels=["Large","Mid","Small","Micro"]).astype(str)
Y["test_co"]=Y.ticker.map(lambda t:int(hashlib.sha256(("exitpe-v1|"+t).encode()).hexdigest(),16)%10<3); T0=pd.Timestamp("2022-09-01"); Y["new_date"]=Y.date>=T0; Y["straddle"]=~Y.new_date&(Y.end>T0)
tr=Y[~Y.test_co&~Y.new_date&~Y.straddle]; tr.to_parquet(OUT+"/train/velocity_train.parquet"); Y[Y.test_co|Y.new_date|Y.straddle].to_parquet(OUT+"/LOCKED/velocity_test.parquet")
V.drop(columns=["jumpy"]).to_parquet(OUT+"/LOCKED/velocity_asof_all.parquet")
print("train",len(tr),tr.ticker.nunique()); print(tr.groupby(["h","date"]).size().unstack(0).to_string()); print(Y.groupby(["test_co","new_date","h"]).agg(n=("r","size"),c=("ticker","nunique"),pe=("pe_h","count")).to_string()); print(tr[["eps_yoy","core_yoy","eps_accel","sales_yoy","pe0","margin_yoy","runrate"]].describe().round(3).to_string())
