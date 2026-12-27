"""Sector state known on each date: is the group in favour (price) and are its earnings booming (reported quarters)? Adds the same columns to the training and locked files."""
import sys,numpy as np,pandas as pd
VB="/tmp/valstudy/valbt"; OUT="/tmp/valstudy/exitpe"; sys.path.insert(0,VB); import run as R
A,_,F=R.load(); C=pd.read_parquet(VB+"/data/close.parquet").ffill(limit=10); T=pd.read_parquet(VB+"/data/turn.parquet"); idx=C.index
G=F.sector_granular.where(F.sector_granular.notna(),F.sector).dropna().astype(str); G.index=[t[:-3] for t in G.index]; G=G[~G.index.duplicated()]
V=pd.read_parquet(OUT+"/LOCKED/velocity_asof_all.parquet"); V=V[~V.ticker.duplicated()|True]; V["grp"]=V.ticker.map(G)
eng=pd.concat([pd.read_parquet(OUT+"/train/engine_train.parquet",columns=["date"]),pd.read_parquet(OUT+"/LOCKED/engine_test.parquet",columns=["date"])]).date.unique()
dates=sorted(set(V.date.unique())|set(eng)); P,E=[],[]
for dt in dates:
    p=idx[idx<=dt][-1] if dt in set(eng) else idx[idx<dt][-1]; c=C.loc[:p].tail(260); liq=T.loc[:p].tail(60).median()>=1; k=c.columns[liq.reindex(c.columns).fillna(False).values]; c=c[k]; l=c.iloc[-1]
    x=pd.DataFrame(dict(r6=np.log(l/c.iloc[-126]),r12=np.log(l/c.iloc[-250]),a200=(l>c.tail(200).mean()).astype(float).where(l.notna()),hi=l/c.max())); x.index=[t[:-3] for t in x.index]; x["grp"]=x.index.map(G); x=x[x.grp.notna()&x.r12.notna()]
    g=x.groupby("grp"); y=pd.DataFrame(dict(sec_n=g.size(),sec_r6=g.r6.median()-x.r6.median(),sec_r12=g.r12.median()-x.r12.median(),sec_b200=g.a200.mean(),sec_hi=g.hi.median())); y=y[y.sec_n>=4]; y["mkt_r6"],y["mkt_r12"],y["mkt_b200"]=x.r6.median(),x.r12.median(),x.a200.mean(); y["sec_r12_rank"]=y.sec_r12.rank(pct=True); y["date"]=dt; P.append(y.reset_index())
P=pd.concat(P); V["pos"]=(V.core_yoy>0).astype(float).where(V.core_yoy.notna())
g=V[V.grp.notna()].groupby(["date","grp"]); E=pd.DataFrame(dict(sec_ne=g.core_yoy.count(),sec_core_yoy=g.core_yoy.median(),sec_eps_yoy=g.eps_yoy.median(),sec_core_accel=g.core_accel.median(),sec_sales_yoy=g.sales_yoy.median(),sec_pos=g.pos.mean(),sec_pe=g.pe0.median())).reset_index(); E=E[E.sec_ne>=4]
E["sec_core_rank"]=E.groupby("date").sec_core_yoy.rank(pct=True); q=E[["date","grp","sec_pe"]].assign(date=lambda z:z.date+pd.DateOffset(years=1)).rename(columns=dict(sec_pe="pe_1y_ago")); E=E.merge(q,on=["date","grp"],how="left"); E["sec_rerate12"]=np.log(E.sec_pe/E.pe_1y_ago); E=E.drop(columns="pe_1y_ago")
S=P.merge(E,on=["date","grp"],how="outer"); S.to_parquet(OUT+"/LOCKED/sector_state.parquet")
vel=[c for c in V if c.startswith(("eps_","core_","ebitda_","sales_"))]+["margin_yoy","ttm_eps_q","runrate"]
for f in("train/velocity_train","LOCKED/velocity_test","train/engine_train","LOCKED/engine_test"):
    y=pd.read_parquet(f"{OUT}/{f}.parquet"); y=y.drop(columns=[c for c in y if c.startswith(("sec_","mkt_"))or c=="grp" or(f.endswith(("engine_train","engine_test")) and c.startswith("v_"))]); y["grp"]=y.ticker.map(G)
    y=y.merge(S,on=["date","grp"],how="left")
    if "engine" in f: y=y.merge(V[["ticker","date"]+vel].rename(columns={c:"v_"+c for c in vel}),on=["ticker","date"],how="left")
    y.to_parquet(f"{OUT}/{f}.parquet"); print(f,y.shape,"sector price state",y.sec_r12.notna().mean().round(2),"sector earnings state",y.sec_core_yoy.notna().mean().round(2),*( ["velocity",y.v_core_yoy.notna().mean().round(2)] if "engine" in f else []))
