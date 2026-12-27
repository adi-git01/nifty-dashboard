from lib import *
import hashlib
v,e=load(); fold=lambda t:int(hashlib.md5(t.encode()).hexdigest(),16)%5
for d in(v,e): d["f"]=d.ticker.map(fold)
CL={"yoy":1,"accel":1,"accel2":1,"slope":.5,"sue":2,"npos":2,"ttm_step":.3,"ttm_g":1,"qoq":1}
def feat(d,f):
    if f=="runrate": return (d[f]/.7).clip(-1,1)
    if f=="margin_yoy": return (d[f]/.1).clip(-1,1)
    if f.startswith("combo"): 
        a=pd.concat([d.core_yoy.clip(-1,1),d.sales_yoy.clip(-.5,.5)*2,d.eps_yoy.clip(-1,1)],axis=1) if f=="combo_yoy" else pd.concat([d.core_accel.clip(-1,1),d.sales_accel.clip(-.5,.5)*2,d.eps_accel.clip(-1,1)],axis=1); return a.mean(axis=1).where(a.notna().sum(axis=1)>=2)
    m,k=f.split("_",1); x=d[f]-(2 if k=="npos" else 0); s=CL[k]*(.5 if m=="sales" and k not in("npos","sue") else 1); return (x/s).clip(-1,1)
FS=[f"{m}_{k}" for m in MET for k in("yoy","accel","accel2","slope","sue","npos","ttm_step","ttm_g")]+["runrate","margin_yoy","combo_yoy","combo_accel"]
dm=lambda s,g: s-s.groupby(g).transform("mean")
def oof(d,x,y,g):
    """date-demeaned slope fitted on other dates AND other companies"""
    p=np.zeros(len(d)); B=[]
    for t in d.date.unique():
        for f in range(5):
            tr=((d.date!=t)&(d.f!=f)).values; te=((d.date==t)&(d.f==f)).values
            X=dm(x[tr],g[tr]); Y=dm(y[tr],g[tr]); b=(X@Y)/(X@X); B.append(b); p[te]=b*x[te]
    return p,np.array(B)
def run(d,y,label,rank,ref):
    print(f"\n== {label}"); R=[]
    for f in FS:
        x=feat(d,f); k=(x.notna()&y.notna()&d[ref].notna()).values; q=d[k]; 
        if q.date.nunique()<2 or q.groupby("date").size().min()<30: q=q[q.groupby("date").ticker.transform("size")>=30]
        if q.date.nunique()<2: R.append(dict(f=f)); continue
        xx,yy=x[q.index],y[q.index]; g=q.date; p,B=oof(q,xx,yy,g); a0,a1=yy.abs(),(yy-p).abs(); c0,c1=(yy-yy.groupby(g).transform("median")).abs(),((yy-p)-(yy-p).groupby(g).transform("median")).abs()
        q=q.assign(s=np.sign(B.mean())*xx,up0=q[ref],up1=q[ref]+p); i0=bydate(q,"up0",rank); i1=bydate(q,"up1",rank); dd=a1.groupby(g).mean()-a0.groupby(g).mean(); dc=c1.groupby(g).mean()-c0.groupby(g).mean()
        R.append(dict(f=f,n=len(q),dates=g.nunique(),b=B.mean(),b_lo=B.min(),b_hi=B.max(),mae0=a0.mean(),dmae=a1.mean()-a0.mean(),dmed=a1.median()-a0.median(),better=f"{(dd<0).sum()}/{len(dd)}",xs0=c0.mean(),dxs=c1.mean()-c0.mean(),xsbetter=f"{(dc<0).sum()}/{len(dc)}",rank0=i0.mean(),rank1=i1.mean(),rk_better=f"{(i1>i0.reindex(i1.index)).sum()}/{len(i1)}"))
    print(pd.DataFrame(R).set_index("f").round(3).to_string())
for h in(.5,1,2):
    d=e[e.h==h].reset_index(drop=True)
    for w,l in((1,"today's multiple kept"),(.5,"half today's, half engine"),(0,"engine multiple")):
        d["up"]=np.log(np.maximum(d.E_base*np.exp(w*np.log(d.m0)+(1-w)*np.log(d.m_base))+d.K,1)/d.price); d["y"]=(d.tb-w*d.gap); d["y"]=d.y.clip(*d.y.quantile([.01,.99])); run(d,d.y,f"ENGINE h={h}, base = {l}; error = ln multiple","r","up")
for h in(.5,1,2):
    d=v[(v.h==h)].reset_index(drop=True); d["zero"]=0.0
    run(d,d.r,f"VELOCITY PANEL h={h}, today's P/E kept and flat EPS: error in price","r","zero")
    run(d,d.rerate,f"VELOCITY PANEL h={h}, today's P/E kept: error in exit P/E","rerate","zero")
