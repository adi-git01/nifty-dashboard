"""Point-in-time run of the repo's own v5 engine. One process per as-of date. Nothing after `as_of` is read here."""
import sys, os, re, warnings, types, time
warnings.filterwarnings("ignore")
R="/home/user/nifty-dashboard"; sys.path.insert(0,R); os.chdir(R)
import numpy as np, pandas as pd
D="/tmp/valstudy/valbt/data"
# engine maths untouched: one extra line exports the per-year pieces it already computed
src=open("utils/valuation.py").read(); hook='    out["blends"] = bl\n'; assert src.count(hook)==1
src=src.replace(hook, hook+'    out["_x"] = dict(eb=ebitda_ps_path, eb0=ebitda_ttm*attr/shares if np.isfinite(ebitda_ttm) else np.nan, nd=net_debt_ps, xc=excess_cash_ps, bvps=bvps, lev0=lev0, ev=ev_ebitda_mode)\n')
V=types.ModuleType("utils.valuation_bt"); V.__file__=os.path.join(R,"utils/valuation.py"); V.__package__="utils"; sys.modules["utils.valuation_bt"]=V
exec(compile(src,"valuation_bt","exec"),V.__dict__)

LAG=60
def load():
    from utils import fund_paths as fp
    def rd(f): 
        x=pd.read_csv(fp.resolve(f,root=".")); x["period"]=pd.to_datetime(x["period"]); return x
    A=rd("data/fundamentals_annual.csv")
    X=pd.concat([rd("data/fundamentals_ext_annual.csv"),rd("data/fundamentals_annual_extra.csv")]).drop_duplicates(["ticker","field","period"])
    A=pd.concat([A,X[~X.ticker.isin(set(A.ticker))]],ignore_index=True)
    Q=rd("data/fundamentals_quarterly.csv"); X=rd("data/fundamentals_ext_quarterly.csv")
    Q=pd.concat([Q,X[~X.ticker.isin(set(Q.ticker))]],ignore_index=True)
    F=pd.read_csv(fp.resolve("data/fundamentals_cache.csv",root=".")).drop_duplicates("ticker").set_index("ticker")
    from utils.nifty1000_list import SUB_INDUSTRY_MAP
    from utils.sector_mapping import consolidate_sector
    miss=[t for t in A.ticker.unique() if t not in F.index]
    if miss:
        G=pd.DataFrame(index=miss,columns=F.columns); G["sector_granular"]=[SUB_INDUSTRY_MAP.get(t,np.nan) for t in miss]
        G["sector"]=G.sector_granular.map(lambda s: consolidate_sector(s) if isinstance(s,str) else np.nan); G["name"]=miss
        F=pd.concat([F,G])
    F["beta"]=np.nan      # today's beta would be hindsight; the engine falls back to its default
    A=A[A.period.dt.month.isin(range(1,13))]
    return A,Q,F

def pseudo_quarters(a):
    """Annual results already public, spread evenly over their four quarters (used before real quarterlies exist)."""
    w=a[a.field.isin(["np","sales","op","interest","opm"])]
    w=w[w.period.dt.month==3]
    parts=[]
    for k in (0,3,6,9):
        x=w.copy(); x["value"]=np.where(x.field=="opm",x.value,x.value/4.0)
        x["period"]=(x.period-pd.DateOffset(months=k)) + pd.offsets.MonthEnd(0); parts.append(x)
    return pd.concat(parts)[["ticker","field","period","value"]].sort_values(["ticker","field","period"])

def pulse(C,T,gran,dt,regime):
    c=C[C.index<=dt].tail(220); t=T[T.index<=dt].tail(25); last=c.ffill().iloc[-1]; m50=c.tail(50).mean(); m200=c.tail(200).mean(); liq=t.median()>=2
    d=pd.DataFrame(dict(a=last>m50,b=last>m200,g=pd.Series(gran))); d=d[liq.reindex(d.index).fillna(False).astype(bool)].dropna()
    out={}
    for g,x in d.groupby("g"):
        if len(x)<3: continue
        b50,b200=100*x.a.astype(float).mean(),100*x.b.astype(float).mean()
        st="HARD_EXIT" if b50<40 and b200<45 else "SOFT_TRIM_50%" if b50<50 else "CLEAN_STAGE2"
        out[g]=dict(v3_state=st,b50=b50,b200=b200,v3_crash_shield=bool(st=="HARD_EXIT" and b200<40),mkt_regime=regime,throttle_pct=np.nan)
    return out

def one(args):
    dt,mode=args; dt=pd.Timestamp(dt); t0=time.time()
    A,Q,F=load()
    C=pd.read_parquet(f"{D}/close.parquet"); T=pd.read_parquet(f"{D}/turn.parquet")
    C=C[C.index<=dt]; T=T[T.index<=dt]                      # the future is dropped before anything runs
    A=A[~A.field.isin(["mcap_cr","price_scr"]) & (A.period+pd.Timedelta(days=LAG)<=dt)]
    if mode=="Q": Q=Q[Q.period<=dt]
    else:
        Q=pseudo_quarters(A)
        if (dt-Q.period.max()).days>270: Q["period"]=Q.period+pd.DateOffset(months=6)+pd.offsets.MonthEnd(0)   # Mar-2020 cohort only
    px=C.ffill(limit=10).iloc[-1].dropna(); tv=T.tail(60).median()
    px=px[px.index.isin(A.ticker.unique())]
    M=C.resample("ME").last(); M.index=[min(i,dt) for i in M.index]
    TH=pd.read_parquet("/tmp/valstudy/funnel/data/market_throttle_monthly.parquet"); th=TH[TH.index<=dt]
    base=V.Context(A,Q,M,F,{}); gran=F.sector_granular.dropna().astype(str).to_dict()
    ctx=V.build_pit_context(base,dt,prices_at_date=px.to_dict(),pulse_at_date=pulse(C,T,gran,dt,str(th.mkt_regime.iloc[-1])))
    # business-model peer fingerprints, as the live engine builds them, from the same sliced data
    al=ctx.annual; piv=al[al.field.isin(["np","eps"])].sort_values("period").groupby(["ticker","field"]).value.last().unstack()
    sh=(piv.np/piv.eps)[(piv.np>0)&(piv.eps>0)]; k=[t for t in sh.index if t in px.index]
    hd=pd.concat([pd.DataFrame(dict(ticker=k,field="price_scr",period=dt,value=px[k].values)),pd.DataFrame(dict(ticker=k,field="mcap_cr",period=dt,value=(px[k]*sh[k]).values))])
    ctx.features=V._features(pd.concat([al,hd]),ctx.funda,ctx.monthly,ctx.quarterly)
    rows=[]; fails={}
    hist={t:g.pivot_table(index="period",columns="field",values="value",aggfunc="last").sort_index() for t,g in al[al.field.isin(["sales","np","roce","opm","eq_cap","reserves","fixed_assets"])].groupby("ticker")}
    for t in px.index:
        if not tv.get(t,0)>=1.0: continue                 # Rs 1 cr/day median turnover
        try: r=V.value_stock(t,ctx,price=float(px[t]),n=1500,knobs=False,as_of=dt)
        except Exception as e: fails["ERR "+type(e).__name__+str(e)[:50]]=fails.get("ERR "+type(e).__name__+str(e)[:50],0)+1; continue
        if r.get("status")!="OK": k_=r["status"]+": "+str(r.get("reason",""))[:45]; fails[k_]=fails.get(k_,0)+1; continue
        x,l,m=r["_x"],r["lever"],r["multiple"]; h=hist[t]
        g=dict(ticker=t[:-3],name=r["name"],date=dt,mode=mode,sector=r["sector"],sub=r["sub_industry"],ident=r["identity"],track=r["track"],price=float(px[t]),mcap=r["snapshot"]["mcap_cr"],turn=tv[t],
            rating=r["rating"],raw=r["verdict_raw"],cmp_pct=r["dist"]["cmp_pct"],gates=r["gates_ok"],conf=r["confidence"],u=r["u_mult"],hurdle=r["hurdle"],pb=r["probs"][0],pm=r["probs"][1],pu=r["probs"][2],
            lev0=x["lev0"],eb0=x["eb0"],nd=x["nd"],xc=x["xc"],ev=x["ev"],spot=m["spot"],own=m["own_5y_median"],peer=m["peer_median"],roce=r["snapshot"]["roce"],g_base=(r["scenario_inputs"].get("growth") or {}).get("base",np.nan),
            ttm_eps=r["snapshot"]["ttm_eps"],bvps0=x["bvps"],v3=r["v3_cycle"]["state"],regime=str(th.mkt_regime.iloc[-1]),traps="|".join(r["trap_flags"]),yrs=r["snapshot"]["years"])
        for s in("bear","base","bull"):
            g["m_"+s]=m[s]; g["pv_"+s]=r["blends"][s]
            for j in range(3):
                g[f"l{j+1}_{s}"]=l[s][j]
                g[f"fv{j+1}_{s}"]=max(x["eb"][s][j]*m[s]-x["nd"],1.0) if x["ev"] else max(l[s][j]*m[s]+x["xc"],1.0)
            # 6 months: halfway (geometrically) along the first year of the same path, same exit multiple
            a0,a1=(x["eb0"],x["eb"][s][0]) if x["ev"] else (x["lev0"],l[s][0]); half=np.sqrt(a0*a1) if a0>0 and a1>0 else np.nan
            g["fv0.5_"+s]=max(half*m[s]-x["nd"],1.0) if x["ev"] else half*m[s]+x["xc"]
            g["l0.5_"+s]=np.sqrt(x["lev0"]*l[s][0]) if x["lev0"]>0 and l[s][0]>0 else np.nan
        n=h["np"].dropna() if "np" in h else pd.Series(dtype=float); s_=h["sales"].dropna() if "sales" in h else pd.Series(dtype=float)
        g["np_worst"]=float((n/n.shift(1)-1)[n.shift(1)>0].min()) if len(n)>=2 else np.nan; g["np_neg"]=bool((n<=0).any())
        g["roce_med"]=float(h["roce"].dropna().tail(5).median()) if "roce" in h and h["roce"].notna().any() else np.nan
        g["opm_rng"]=float(h["opm"].dropna().tail(5).max()-h["opm"].dropna().tail(5).min()) if "opm" in h and h["opm"].notna().sum()>=2 else np.nan
        k_=min(len(s_)-1,5); g["s_cagr"]=float((s_.iloc[-1]/s_.iloc[-1-k_])**(1/k_)-1) if k_>=1 and s_.iloc[-1-k_]>0 and s_.iloc[-1]>0 else np.nan
        rows.append(g)
    X=pd.DataFrame(rows); X.to_parquet(f"{D}/pred_{dt:%Y%m%d}_{mode}.parquet")
    return f"{dt:%Y-%m-%d} {mode}: {len(X)} valued of {len(px)} priced in {time.time()-t0:.0f}s; skipped {dict(sorted(fails.items(),key=lambda z:-z[1])[:7])}"
if __name__=="__main__":
    import multiprocessing as mp
    J=[(f"{y}-09-01","A") for y in range(2017,2025)]+[("2020-03-31","A"),("2024-09-01","Q"),("2025-03-01","Q"),("2025-09-01","Q"),("2026-03-01","Q")]
    if len(sys.argv)>1: J=[tuple(a.split(":")) for a in sys.argv[1:]]
    with mp.Pool(4,maxtasksperchild=1) as p:
        for s in p.imap_unordered(one,J,chunksize=1): print(s,flush=True)
