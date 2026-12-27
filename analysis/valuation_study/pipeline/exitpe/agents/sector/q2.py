from lib import *
v=vel(); rng=np.random.default_rng(0)
# sector's own price move during the holding period: end-date sec_r12 / sec_r6 where that date is in train
m=pd.concat([v[["date","grp","sec_r12","sec_r6"]]]).drop_duplicates(["date","grp"]).rename(columns=dict(date="end",sec_r12="e12",sec_r6="e6"))
v=v.merge(m,on=["end","grp"],how="left"); v["during"]=np.where(v.h==1,v.e12,np.where(v.h==.5,v.e6,np.nan)); 
g=v[v.grp.notna()].groupby(["date","h","grp"]).r; v["loo"]=((g.transform("sum")-v.r)/(g.transform("size")-1)).where(g.transform("size")>=4); v["loo"]-=v.groupby(["date","h"]).loo.transform("median")
v["during"]=v.during.fillna(v.loo); rk=v.groupby(["date","h"]).during.rank(pct=True); v["ds"]=np.select([rk>=2/3,rk<=1/3,rk.notna()],["up","out","mid"],"na")
x=v[v.eg.notna()&v.r.notna()].copy(); x["eg"]=x.eg.clip(-1.5,1.5); x["r"]=x.r.clip(-2,2)
def fit(d,col="eg"):
    """price change on EPS change, separate up/down slopes through a date-specific level"""
    if len(d)<60: return [np.nan]*3
    up=d[col].clip(lower=0); dn=d[col].clip(upper=0); D=pd.get_dummies(d.date).astype(float); D=D.loc[:,D.sum()>0]
    X=np.column_stack([up,dn,D]); b=np.linalg.lstsq(X,d.r.values,rcond=None)[0]; X1=np.column_stack([d[col],D]); b1=np.linalg.lstsq(X1,d.r.values,rcond=None)[0]; return [b1[0],b[0],b[1]]
def bydate(d):
    o=[]
    for dt,k in d.groupby("date"):
        f=fit(k)
        if np.isfinite(f[0]): o.append(f)
    return np.array(o) if o else np.full((1,3),np.nan)
for lab,xx in(("ALL",x),("ex covid starts",x[~x.date.isin(COV)])):
  for S in("ss","ds"):
    print("\n####",lab,"state at start" if S=="ss" else "sector trend DURING period"); T=[]
    for h in(.5,1,2):
        for s in("up","mid","out"):
            d=xx[(xx.h==h)&(xx[S]==s)]; f=fit(d); p=[]
            for _ in range(20):
                q=d.copy(); q["eg"]=q.groupby("date").eg.transform(lambda c: rng.permutation(c.values)); p.append(fit(q))
            p=np.nanmean(p,0); b=bydate(d); bm=np.nanmedian(b,0)
            T.append([h,s,len(d),*f,*p,len(b),*bm,(b[:,1]>1).mean(),d.rerate.median(),(d.eg>0).mean()])
    print(pd.DataFrame(T,columns="h state n slope up_slope dn_slope pl pl_up pl_dn ndates med_slope med_up med_dn sh_up>1 med_rerate sh_epsup".split()).round(2).to_string(index=False))
    print("median P/E change and price change by EPS-change bucket"); x2=xx[xx.h.isin([.5,1,2])&(xx[S]!="na")].copy(); x2["b"]=pd.cut(x2.eg,[-9,-.3,-.1,0,.1,.3,9],labels=["<-30","-30:-10","-10:0","0:10","10:30",">30"])
    print(x2.pivot_table(index=["h",S],columns="b",values="rrx",aggfunc="median",observed=True).round(2)); print("price rel. to date median"); print(x2.pivot_table(index=["h",S],columns="b",values="rx",aggfunc="median",observed=True).round(2)); print(x2.pivot_table(index=["h",S],columns="b",values="rx",aggfunc="size",observed=True))
    # small-EPS-dip test: extra price fall in out vs up for EPS change -30..0, by date
    for h in(.5,1,2):
        z=xx[(xx.h==h)&xx.eg.between(-.3,0)&xx[S].isin(["up","out"])]; w=z.groupby(["date",S]).rx.agg(["median","size"]).unstack(); 
        if ("median","out") in w: k=w[(w["size"]>=8).all(axis=1)]; q=(k["median"]["out"]-k["median"]["up"]); print("dip -30..0 h",h,"out minus up, mean of date medians",round(q.mean(),3),"dates negative",(q<0).sum(),"/",len(q))
        z=xx[(xx.h==h)&(xx.eg>.3)&xx[S].isin(["up","out"])]; w=z.groupby(["date",S]).rx.agg(["median","size"]).unstack()
        if ("median","out") in w: k=w[(w["size"]>=8).all(axis=1)]; q=(k["median"]["up"]-k["median"]["out"]); print("boom >30 h",h,"up minus out",round(q.mean(),3),"dates positive",(q>0).sum(),"/",len(q))
