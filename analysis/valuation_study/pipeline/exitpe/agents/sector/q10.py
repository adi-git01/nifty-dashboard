from q5 import *
from formula import *
for nm,d,p in(("velocity",v,""),("engine",e,"v_")):
    d["adj"]=sector_adj(d); print(nm,"non-zero",(d.adj!=0).mean().round(2),"range",d.adj.min().round(3),d.adj.max().round(3))
    ok=d.adj!=0
    for y in(["r","rerate"] if p=="" else ["S","r","L"]):
        for lab,q in(("ALL",d),("exCov",d[~d.date.isin(COV)])):
            s=score(q,q.adj.values,(ok.reindex(q.index)),y,y); print(" ",y,lab,{h:(round(k.dmed.mean(),4),f"{(k.dmed>0).sum()}/{len(k)}","ic",round(k.ic.mean(),3),f"{(k.ic>0).sum()}/{len(k)}") for h,k in s.groupby("h")})
z=e[(e.adj!=0)&(e.h>=1)]; f=lambda c:np.log(z.p_h/c).abs(); K=lambda m:np.maximum(z.E_base*m+z.K,1)
o=pd.DataFrame(dict(engine=f(K(z.m_base)),engine_adj=f(K(z.m_base*np.exp(z.adj))),today=f(K(z.m0)),today_adj=f(K(z.m0*np.exp(z.adj))),flat=z.r.abs()))
print("in-sample median abs log error"); print(o.groupby([z.h,z.date]).median().assign(n=z.groupby(["h","date"]).size()).round(3)); print(o.groupby(z.h).median().round(3))
x=v[v.h<=1].copy(); x["q"]=x.groupby(["date","h"]).adj.transform(lambda s:pd.qcut(s.rank(method="first"),5,labels=False)); w=x.groupby(["h","date","q"]).rx.median().unstack(); g=(w[4]-w[0]); print("top minus bottom fifth of score",g.groupby("h").agg(["mean",lambda s:f"{(s>0).sum()}/{len(s)}"]))
