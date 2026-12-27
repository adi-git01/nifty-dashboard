from lib import *
from formula import velocity_adj,velocity_score
v,e=load()
print("== does P/E rise when EPS booms? groups by EPS growth over the window (date-relative fifths): median EPS chg, price chg, P/E chg")
for h in(.5,1,2):
    d=v[(v.h==h)&v.eg.notna()].copy(); d["q"]=d.groupby("date").eg.transform(lambda z:pd.qcut(z.rank(method="first"),5,labels=False)); print(h,"n",len(d)); print(d.groupby("q")[["eg","r","rerate"]].median().round(2).T.to_string())
    x=d.eg-d.groupby("date").eg.transform("mean"); y=d.r-d.groupby("date").r.transform("mean"); print("  price log move per log point of EPS growth",round((x@y)/(x@x),2),"by date",[round(((a:=z.eg-z.eg.mean())@(z.r-z.r.mean()))/(a@a),2) for _,z in d.groupby("date")])
    s=d[(d.ttm_eps_q>0)&(d.pe0.between(8,60))&(d.eg.abs()<1)]; x=s.eg-s.groupby("date").eg.transform("mean"); y=s.r-s.groupby("date").r.transform("mean"); print("  same, start P/E 8-60 and |EPS growth|<1:",round((x@y)/(x@x),2))
print("\n== frozen formula on final engine_train"); e0=pd.read_parquet(B+"engine_train.parquet"); v0=pd.read_parquet(B+"velocity_train.parquet"); a=velocity_adj(e0); print("engine nonzero",(a!=0).mean().round(3),"range",a.min(),a.max(),"velocity nonzero",(velocity_adj(v0)!=0).mean().round(3))
e0["s"]=velocity_score(e0); e0["up"]=np.log(np.maximum(e0.E_base*e0.m0+e0.K,1)/e0.price)
for h in(.5,1,2):
    d=e0[(e0.h==h)&e0.s.notna()]; print(h,"n",len(d))
    for w in(1,.5,0):
        m=np.exp(w*np.log(d.m0)+(1-w)*np.log(d.m_base)); f=lambda k:np.abs(np.log(np.maximum(d.E_base*m*np.exp(k)+d.K,1)/d.p_h)); z0,z1=f(0),f(.05*np.clip(d.s/2,-1,1) if h<=1 else 0); g=(z1-z0).groupby(d.date).mean(); print("   w",w,"FV miss mean",round(z0.mean(),4),"->",round(z1.mean(),4),"median",round(z0.median(),4),"->",round(z1.median(),4),g.round(4).to_list())
    print("   score rank corr with price: ",bydate(d,"s","r").round(3).to_dict(),"| engine upside (today's multiple):",bydate(d,"up","r").round(3).to_dict())
for h in(.5,1,2): d=v0[v0.h==h].assign(s=velocity_score(v0[v0.h==h])); print("panel score IC price",h,bydate(d,"s","r").round(3).to_list())
