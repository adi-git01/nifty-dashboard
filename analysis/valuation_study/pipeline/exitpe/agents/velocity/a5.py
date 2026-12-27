from lib import *
import hashlib
v,e=load(); rng=np.random.default_rng(3); fold=lambda t:int(hashlib.md5(t.encode()).hexdigest(),16)%5
v["f"]=v.ticker.map(fold); F=[f"{m}_{k}" for m in MET for k in("yoy","accel","slope","sue","ttm_step","ttm_g")]+["runrate","margin_yoy","mom12","sec_core_yoy"]
print("== common sample (all definitions present): IC, median across dates")
c=v[v[F[:-3]].notna().all(axis=1)]
print(pd.DataFrame({f:{f"{y} h{h}":fmt(bydate(c[c.h==h],f,y,k)) for y,k in(("r",None),("lpeh","lpe0")) for h in(.5,1)} for f in F}).T.to_string()); print(c.groupby(["h","date"]).size().unstack(0))
print("\n== core_sue: by date price IC; controls"); 
for h in(.5,1):
    d=v[v.h==h]; print(h,"plain",bydate(d,"core_sue","r").round(2).to_dict()); print("  within sector",fmt(bydate(d,"core_sue","r",g="sector")),"| given mom12",fmt(bydate(d,"core_sue","r","mom12")),"| given ttm_g",fmt(bydate(d,"core_sue","r","core_ttm_g")),"| given yoy",fmt(bydate(d,"core_sue","r","core_yoy")),"| yoy given sue",fmt(bydate(d,"core_yoy","r","core_sue")),"| non-overlap dates Sep only",bydate(d[d.date.dt.month==9],"core_sue","r").round(2).to_list())
    print("  by company fold",[fmt(bydate(d[d.f==k],"core_sue","r")) for k in range(5)]); print("  cycle groups:",fmt(bydate(d[d.cyc.notna()],"core_sue","r")),"others:",fmt(bydate(d[d.cyc.isna()],"core_sue","r")))
    q=d[d.core_sue.notna()].copy(); q["q"]=q.groupby("date").core_sue.transform(lambda z:pd.qcut(z.rank(method="first"),5,labels=False)); m=q.groupby(["date","q"]).agg(r=("r","median")).r.unstack(); print("  quintile median ln return less date median\n",m.sub(q.groupby("date").r.median(),axis=0).round(3).to_string())
print("\n== selection placebo: max |median IC| over all definitions when outcomes are shuffled within date")
for h in(.5,1):
    d=v[v.h==h]; G=[]
    for t,z in d.groupby("date"):
        L=[]
        for f in F[:26]:
            x=z[f].values.astype(float); k=np.isfinite(x); L.append((k,rk(x[k])) if k.sum()>=30 else None)
        G.append((rk(z.r),L))
    out=[]
    for _ in range(200):
        I=np.full((len(G),26),np.nan)
        for i,(y,L) in enumerate(G):
            p=rng.permutation(y)
            for j,a in enumerate(L):
                if a is not None: I[i,j]=np.corrcoef(p[a[0]],a[1])[0,1]
        out.append(np.nanmax(np.abs(np.nanmedian(I,axis=0))))
    print(h,"95% of best-of-26:",round(np.quantile(out,.95),3),"max",round(max(out),3))
print("\n== fixed small add-on b*clip(core_sue/2,-1,1): change in mean |error| (raw) and de-meaned by date; engine and panel")
for b in(.03,.05,.08):
    for nm,d,y in[(f"engine h{h} w{w}",e[e.h==h],(e[e.h==h].tb-w*e[e.h==h].gap)) for h in(.5,1,2) for w in(1,.5,0)]+[(f"panel price h{h}",v[v.h==h],v[v.h==h].r) for h in(.5,1,2)]+[(f"panel exitPE h{h}",v[v.h==h],v[v.h==h].rerate) for h in(.5,1,2)]:
        x=(d.core_sue/2).clip(-1,1); k=x.notna()&y.notna(); z=pd.DataFrame(dict(date=d.date,y=y,x=x))[k]; z["e1"]=z.y-b*z.x; g=z.groupby("date"); a=(z.e1.abs()-z.y.abs()).groupby(z.date).mean(); s=((z.e1-g.e1.transform("median")).abs()-(z.y-g.y.transform("median")).abs()).groupby(z.date).mean()
        print(b,nm,"n",len(z),"base",round(z.y.abs().mean(),3),"raw",round((z.e1.abs()-z.y.abs()).mean(),4),f"{(a<0).sum()}/{len(a)}","xs",round(s.mean(),4),f"{(s<0).sum()}/{len(s)}")
