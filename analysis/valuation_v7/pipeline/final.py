from lib import *; from engine import assemble,G
o=assemble("all"); o.to_parquet(S+"v7_all.parquet"); D=[pd.read_pickle(f) for f in __import__("glob").glob(S+"v61_*.pkl")]; V=pd.concat(D) if D else None
F=o[(o.date>=CUT)&o.y.notna()].copy()
if V is not None:
    e=np.array(V.path.tolist()); 
    for h in(1,2,3):
        x=e[:,h-1]; ok=(V.e0>0)&(x>0)&(V.m0>0); fv=x*V.m0*np.clip(V.e0/np.where(x>0,x,np.nan),.25,2.5)**.5; fv=np.where(V.ev,np.maximum(fv-V.nd,.5*V.bvps.clip(lower=0)),fv+V.xc); V[f"f{h}"]=np.where(ok,np.maximum(fv,1),np.nan); V[f"l{h}"]=np.array(V.lev.tolist())[:,h-1]
    F=F.merge(V[["ticker","date","p50","ev","clean","ttm"]+[f"{a}{h}" for a in "fl" for h in(1,2,3)]],on=["ticker","date"],how="left",suffixes=("","_v"))
for h in(.5,1,2,3):
    q=F[F.h==h].copy(); hold=q.fold<3; q["flat"]=0.0; q["drift8"]=G*h; q["d12"]=h*np.log(1.12)
    if h>=1 and V is not None: q["v61"]=np.log(q[f"f{int(h)}"]/q.price); q["v61t"]=np.log(q.p50/q.price)
    for nm,z in(("ALL companies",q),("only companies held out of design",q[hold])):
        if h>=1 and V is not None: z=z[z.v61.notna()]
        c=[k for k in("flat","drift8","d12","v61","mid") if k in z]; d=pd.DataFrame({k:(z.y-z[k]).groupby(z.date).apply(miss) for k in c}); print(f"\nH{h} {nm}: rows {len(z)} dates {len(d)} stocks {z.ticker.nunique()}"); print("  miss",d.mean().round(1).to_dict(),"| v7 beats flat",f"{(d.mid<d.flat).sum()}/{len(d)}","+8%",f"{(d.mid<d.drift8).sum()}/{len(d)}","v6.1" if "v61" in d else "",f"{(d.mid<d.v61).sum()}/{len(d)}" if "v61" in d else "")
        for k in("rel","v61","v61t"):
            if k in z: 
                g=z[z[k].notna()].groupby("date"); ic=g.apply(lambda x:x[k].corr(x.y,method="spearman")); tb=g.apply(lambda x:x[x[k]>=x[k].quantile(.8)].y.median()-x[x[k]<=x[k].quantile(.2)].y.median()); print("  ",k,"link",round(ic.mean(),3),f"{(ic>0).sum()}/{len(ic)}","top-bottom fifth",f"{(np.exp(tb.mean())-1)*100:+.1f}% {(tb>0).sum()}/{len(tb)}")
        print("   inside bear-bull",round(((z.y>=z.bear)&(z.y<=z.bull)).mean()*100,1),"below",round((z.y<z.bear).mean()*100,1),"above",round((z.y>z.bull).mean()*100,1),"typical width x%.2f-%.2f"%(np.exp(z.bear.median()),np.exp(z.bull.median())))
        b=z[(z.fe>0)&(z.eps_t>0)]; E={"flat":np.log(b.fe/b.eps_t),"+10%":np.log(b.fe/b.eps_t)-h*np.log(1.1),"v7":np.log(b.fe/b.eps_f)}
        if h>=1 and V is not None: l=b[f"l{int(h)}"]; m=((b.clean>0)&(l>0)&(b.fin==0)); E={k:v[m] for k,v in E.items()}; E["v61raw"]=np.log(b.fe/l)[m]; E["v61 growth"]=(np.log(b.fe/b.eps_t)-np.log(l/b.clean))[m]
        dd=pd.DataFrame({k:v.groupby(b.date).apply(miss) for k,v in E.items()}); print("   EPS miss",dd.mean().round(1).to_dict(),"v7 beats +10%",f"{(dd.v7<dd['+10%']).sum()}/{len(dd)}","| inside EPS range",round(((b.fe>=b.eps_bear)&(b.fe<=b.eps_bull)).mean()*100))
    if h==1: print((pd.DataFrame({k:(q.y-q[k]).groupby(q.date).apply(miss) for k in c}).round(1).assign(link=q.groupby("date").apply(lambda x:x.rel.corr(x.y,method="spearman")).round(2),mkt=q.groupby("date").y.median().round(2))).to_string())
