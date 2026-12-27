from lib import *
v,e=load(); rng=np.random.default_rng(1)
def r2(d,y,xs):
    k=np.isfinite(d[[y]+xs].astype(float)).all(axis=1); d=d[k]
    if len(d)<40: return np.nan
    Y=rk(d[y]); X=np.c_[np.ones(len(d)),*[rk(d[x]) for x in xs]]; b=np.linalg.lstsq(X,Y,rcond=None)[0]; return 1-((Y-X@b)**2).sum()/((Y-Y.mean())**2).sum()
print("== Q3 added R2 over start P/E (rank, within date; median over dates), common sample")
R=[]
for h in(.5,1,2,3):
    for y in("lpeh","r"):
        for a,b in(("eps_yoy","eps_yoy_h"),("core_yoy","core_yoy_h"),("eps_accel","eps_accel_h")):
            z=[]
            for t,d in v[v.h==h].groupby("date"):
                d=d[np.isfinite(d[[a,b,y,"lpe0"]].astype(float)).all(axis=1)]; b0=r2(d,y,["lpe0"]); z.append((b0,r2(d,y,["lpe0",a])-b0,r2(d,y,["lpe0",b])-b0,pic(d[a].values,d[y].values,d.lpe0.values),pic(d[b].values,d[y].values,d.lpe0.values)))
            z=pd.DataFrame(z).dropna(); R.append(dict(h=h,y=y,vel=a,n=len(z),R2_startPE=z[0].median(),add_start=z[1].median(),add_end=z[2].median(),ic_start=z[3].median(),ic_end=z[4].median(),end_pos=f"{(z[4]>0).sum()}/{len(z)}"))
print(pd.DataFrame(R).round(3).to_string())
print("\n== persistence start->end"); print(pd.DataFrame({a:{h:fmt(bydate(v[v.h==h],a,b)) for h in(.5,1,2,3)} for a,b in(("eps_yoy","eps_yoy_h"),("core_yoy","core_yoy_h"),("eps_accel","eps_accel_h"))}).to_string())
print("\n== by date, h=1: IC with r and exit P/E|start P/E"); d=v[v.h==1]; print(pd.DataFrame({(f,y):bydate(d,f,y,c) for f in("eps_yoy","core_yoy","core_accel","sales_yoy","sales_accel","eps_ttm_g","core_sue") for y,c in(("r",None),("lpeh","lpe0"))}).round(2).T.to_string())
print("\n== common-sample contest: quarterly yoy vs trailing-year growth (and each controlling for the other), target r and exit P/E|pe0")
for m in MET:
    for h in(.5,1,2):
        d=v[(v.h==h)&v[m+"_yoy"].notna()&v[m+"_ttm_g"].notna()&v[m+"_accel"].notna()]
        print(m,h,"| r: yoy",fmt(bydate(d,m+"_yoy","r")),"accel",fmt(bydate(d,m+"_accel","r")),"ttm_g",fmt(bydate(d,m+"_ttm_g","r")),"| yoy given ttm",fmt(bydate(d,m+"_yoy","r",m+"_ttm_g")),"ttm given yoy",fmt(bydate(d,m+"_ttm_g","r",m+"_yoy")),"| exitPE: yoy",fmt(bydate(d,m+"_yoy","lpeh","lpe0")),"ttm",fmt(bydate(d,m+"_ttm_g","lpeh","lpe0")))
print("\n== placebo A: outcomes shuffled within date, 95% band of |median IC| (h: r | exitPE)")
for f in("core_yoy","sales_yoy","eps_yoy"):
    for h in(.5,1,2):
        o=[]
        dd=v[(v.h==h)&v[f].notna()]
        for y in("r","rerate"):
            q=dd[dd[y].notna()]; gs=[(rk(z[f])-(len(z)+1)/2,rk(z[y])-(len(z)+1)/2) for _,z in q.groupby("date") if len(z)>=30]; gs=[(a/np.sqrt(a@a),b/np.sqrt(b@b)) for a,b in gs]
            s=[np.median([a@rng.permutation(b) for a,b in gs]) for _ in range(300)]; o.append(f"{np.quantile(np.abs(s),.95):.3f}")
        print(f,h,o)
print("\n== placebo B: EPS at horizon swapped with another company's (same date). IC of velocity with re-rating: real vs swapped vs price only")
for f in("eps_yoy","core_yoy","eps_ttm_g","sales_yoy","runrate"):
    for h in(.5,1,2):
        d=v[(v.h==h)&v.eg.notna()].copy(); re=bydate(d,f,"rerate").median(); s=[]
        for _ in range(20): d["pl"]=d.r-d.groupby("date").eg.transform(lambda z:rng.permutation(z.values)); s.append(bydate(d,f,"pl").median())
        # end velocity: mechanical check
        print(f,h,"real",round(re,3),"swapped",round(np.mean(s),3),"price",round(bydate(d,f,"r").median(),3),"EPS growth",round(bydate(d,f,"eg").median(),3))
print("\n== placebo B for END velocity: exit P/E rebuilt with someone else's EPS growth")
for h in(.5,1,2):
    d=v[(v.h==h)&v.eg.notna()].copy(); s=[]
    for _ in range(20): d["pl"]=d.lpe0+d.r-d.groupby("date").eg.transform(lambda z:rng.permutation(z.values)); s.append(bydate(d,"eps_yoy_h","pl","lpe0").median())
    print(h,"real",round(bydate(d,"eps_yoy_h","lpeh","lpe0").median(),3),"swapped",round(np.mean(s),3),"price",round(bydate(d,"eps_yoy_h","r").median(),3))
