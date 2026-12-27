# sector inputs: rebuild from prices that stop at the date (future rows deleted), compare with the panels
from pre import *
sys.path.insert(0,"/tmp/valstudy/valbt"); import run as R
VB="/tmp/valstudy/valbt/data/"; A,_,Fu=R.load(); C0=pd.read_parquet(VB+"close.parquet"); T0=pd.read_parquet(VB+"turn.parquet")
G=Fu.sector_granular.where(Fu.sector_granular.notna(),Fu.sector).dropna().astype(str); G.index=[t[:-3] for t in G.index]; G=G[~G.index.duplicated()]
cols=["ticker","date","grp","sec_r12_rank","mkt_b200"]; E=pd.concat([pd.read_parquet(O+f+".parquet") for f in("train/engine_train","LOCKED/engine_test")]); print("eps_yoy column in engine panel:", "eps_yoy" in E, "| v_eps_yoy:", "v_eps_yoy" in E)
V=pd.read_parquet(O+"LOCKED/velocity_asof_all.parquet")[["ticker","date","eps_yoy","core_sue"]]; z=E[["ticker","date","v_eps_yoy","v_core_sue"]].merge(V,on=["ticker","date"],how="left"); print("v_eps_yoy equals the velocity panel:",np.allclose(z.v_eps_yoy,z.eps_yoy,equal_nan=True),"v_core_sue:",np.allclose(z.v_core_sue,z.core_sue,equal_nan=True))
for dt in sorted(E.date.unique()):
    dt=pd.Timestamp(dt); C=C0.loc[:dt].ffill(limit=10); T=T0.loc[:dt]; c=C.tail(260); liq=T.tail(60).median()>=1; c=c[[k for k in c if liq.get(k,False)]]; l=c.iloc[-1]
    x=pd.DataFrame(dict(r12=np.log(l/c.iloc[-250]),a=(l>c.tail(200).mean()).astype(float).where(l.notna()))); x["g"]=[G.get(t[:-3]) for t in x.index]; x=x[x.g.notna()&x.r12.notna()]; g=x.groupby("g").r12.agg(["size","median"]); g=g[g["size"]>=4]; rk=(g["median"]-x.r12.median()).rank(pct=True)
    q=E[(E.date==dt)].drop_duplicates("ticker"); d=(q.grp.map(rk)-q.sec_r12_rank).abs(); b=q.mkt_b200.dropna(); print(dt.date(),"last price",C.index[-1].date(),"rank max diff",d.max(),"missing differs",int((q.grp.map(rk).isna()!=q.sec_r12_rank.isna()).sum()),"b200 diff",abs(b.iloc[0]-x.a.mean()) if len(b) else None)
