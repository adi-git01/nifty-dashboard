from h import *
import glob
pd.set_option("display.width",220); pd.set_option("display.max_columns",40)
X=pd.concat([pd.read_parquet(f) for f in glob.glob(B+"/data/pred_*.parquet")],ignore_index=True); X["bvps0"]=X.bvps0
f=lambda s:(np.exp(s.median())-1)*100
N=X[X.ident!="BFSI"].copy(); N["l0_eps"]=np.log(N.lev0/N.ttm_eps); N["l1_l0"]=np.log(N.l1_base/N.lev0); N["l1_eps"]=np.log(N.l1_base/N.ttm_eps)
print("lever level vs reported EPS (median %, IQR)"); print(N.groupby(["mode","track"]).agg(n=("price","size"),lev0_vs_eps=("l0_eps",f),l1_vs_lev0=("l1_l0",f),l1_vs_eps=("l1_eps",f),gate_ok=("gates","mean")).round(2)); print(N.groupby("track").l0_eps.quantile([.1,.25,.75,.9]).unstack().round(2))
N["floor"]=N.fv1_bear<0.5*N.bvps0; e=N[N.ev]; print("EV rows",len(e),"fv<=1:",{s:int((e["fv1_"+s]<=1).sum()) for s in("bear","base","bull")},"fv1 below .5 book:",{s:int((e["fv1_"+s]<.5*e.bvps0).sum()) for s in("bear","base","bull")}, "gates ok among fv1_base<.5book:",e[e.fv1_base<.5*e.bvps0].gates.mean())
print("fv0.5 nan",X["fv0.5_base"].isna().sum())
# non-monotone half-year: fv0.5 vs price
for s in ["CYCLICAL_MIDCYCLE","CAPEX_EV_EBITDA","COMPOUNDER_2STAGE","BFSI_EXCESS_RETURN"]:
    z=X[(X.track==s)&X.gates]; print(s,len(z),"base fv/px at .5,1,2,3:",[round((z[f"fv{h}_base"]/z.price).median(),2) for h in("0.5",1,2,3)],"spot/m_base",round((z.spot/z.m_base).median(),2))
# A vs Q 2024-09-01
a=X[(X.date=="2024-09-01")&(X["mode"]=="A")].set_index("ticker"); q=X[(X.date=="2024-09-01")&(X["mode"]=="Q")].set_index("ticker"); i=a.index.intersection(q.index); a_,q_=a.loc[i],q.loc[i]; print("A",len(a),"Q",len(q),"both",len(i))
for c in ["ttm_eps","lev0","m_base","l1_base","l3_base","fv1_bear","fv1_base","fv1_bull","fv3_base","spot","own","peer"]:
    d=np.log(q_[c].clip(lower=1e-6)/a_[c].clip(lower=1e-6)); print(c,"Q/A median %+.1f%%"%f(d),"IQR",d.quantile([.25,.75]).round(2).tolist(),"|d|>.2: %.0f%%"%(100*(d.abs()>.2).mean()),"corr",round(np.log(q_[c].clip(lower=1e-6)).corr(np.log(a_[c].clip(lower=1e-6))),3))
up=lambda z:np.log(z.fv1_base.clip(lower=1)/z.price); print("upside spearman A vs Q",up(a_).corr(up(q_),method="spearman"),"median upside",f(up(a_)),f(up(q_)),"only-A set upside",f(up(a.drop(i)))); print("track same",(a_.track==q_.track).mean(),"width bull/bear",np.log(a_.fv1_bull/a_.fv1_bear.clip(lower=1)).median(),np.log(q_.fv1_bull/q_.fv1_bear.clip(lower=1)).median()); print(pd.crosstab(a_.v3,q_.v3)); print("g_base",a_.g_base.median(),q_.g_base.median(),"u",a_.u.mean(),q_.u.mean(),"pb",a_.pb.mean(),q_.pb.mean(),"pu",a_.pu.mean(),q_.pu.mean())
