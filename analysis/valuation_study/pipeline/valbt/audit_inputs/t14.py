# fidelity: the study runner at the live date vs the live snapshot
from h import *
pd.set_option("display.width",220); np.seterr(all="ignore")
V=pd.read_csv("/home/user/nifty-dashboard/data/valuation_snapshot.csv"); V=V[V.status=="OK"].copy(); smp=[t+".NS" for t in V.ticker.sample(250,random_state=2)]
M=make(smp); print(M.one(("2026-12-24","Q"))); X=M.LAST["X"].set_index("ticker"); X.to_parquet(O+"/live_rerun.parquet"); v=V.set_index("ticker").loc[X.index]
lr=lambda a,b:np.log(a/b)
for a,b in [("price","price"),("m_base","base_mult"),("m_bear","bear_mult"),("m_bull","bull_mult"),("spot","spot_mult"),("own","own_5y_med"),("peer","peer_med"),("pv_base","base_blend"),("pv_bear","bear_blend"),("pv_bull","bull_blend"),("hurdle","hurdle")]:
    d=lr(X[a],v[b]).replace([np.inf,-np.inf],np.nan).dropna(); print(a,len(d),"median %+.1f%%"%((np.exp(d.median())-1)*100),"IQR",d.quantile([.25,.75]).round(3).tolist(),"|d|>.15: %.0f%%"%(100*(d.abs()>.15).mean()))
print("spot/base: study",(X.spot/X.m_base).median(),"live",(v.spot_mult/v.base_mult).median()); print("track",(X.track==v.track).mean()); print(pd.crosstab(X.v3,v.v3_state)); print("missing",[t for t in smp if t[:-3] not in X.index][:20],M.LAST["fails"])
