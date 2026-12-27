from lib import *
v=vel(); e=eng()
for nm,d in(("velocity",v),("engine",e)): print(nm,"market state by date"); print(d.groupby("date")[["mkt_b200","mkt_r6","mkt_r12"]].first().round(2).T.to_string())
# market state on the date: fixed in advance at 30% / 50% of stocks above their 200-day average
ms=lambda d: np.select([d.mkt_b200<.3,d.mkt_b200>=.5,d.mkt_b200.notna()],["washed","healthy","middling"],"na")
v["ms"]=ms(v); e["ms"]=ms(e); e["hard"]=e.st_state=="HARD_EXIT"; v["hard"]=v.st_state=="HARD_EXIT"
# comparison is with the rest of the same date and horizon; one number per date, then dates are counted
def cmp(d,mask,val,m=8):
    T=[]
    for (s,h),k in d[d[val].notna()].groupby(["ms","h"]):
        o=[]
        for dt,z in k.groupby("date"):
            a,b=z[mask.reindex(z.index)][val],z[~mask.reindex(z.index)][val]
            if len(a)>=m and len(b)>=m: o.append((dt.strftime("%y-%m"),len(a),a.median()-b.median()))
        if not o: continue
        g=np.array([x[2] for x in o]); T.append([s,h,sum(x[1] for x in o),len(o),g.mean(),np.median(g),f"{(g<0).sum()}/{len(g)}"," ".join(f"{a}:{c:+.2f}({n})" for a,n,c in o)])
    return pd.DataFrame(T,columns="mkt h n dates mean_gap med_gap neg by_date".split()).round(3).to_string(index=False)
print("\nENGINE st HARD_EXIT vs others, price change"); print(cmp(e,e.hard,"r")); print("ln(mstar/m0)"); print(cmp(e,e.hard,"S")); print("ln(mstar/m_base): positive = engine cut too much relative to other names"); print(cmp(e,e.hard,"L")); print("m_base vs m0"); print(cmp(e,e.hard,"B"))
print("\nENGINE bottom-third sector vs rest"); print(cmp(e[e.ss!="na"],e.ss=="out","r"))
print("\nVELOCITY bottom-third sector vs rest, price"); print(cmp(v[v.ss!="na"],v.ss=="out","r")); print("P/E"); print(cmp(v[v.ss!="na"],v.ss=="out","rerate"))
k=v[(v.ss!="na")&v.eps_yoy.notna()]; print("\nVELOCITY out & slightly weak EPS (-.3..0) vs rest"); print(cmp(k,(k.ss=="out")&k.eps_yoy.between(-.3,0),"r"))
print("\nVELOCITY boom & upswing vs rest"); print(cmp(k,(k.ss=="up")&(k.eps_yoy>=.3),"r")); print("P/E"); print(cmp(k,(k.ss=="up")&(k.eps_yoy>=.3),"rerate"))
b=k[k.eps_yoy>=.3]; print("\nbooming only: upswing sector vs other sectors"); print(cmp(b,b.ss=="up","r"))
k=e[(e.ss!="na")&e.v_eps_yoy.notna()]; print("\nENGINE boom & upswing vs rest"); print(cmp(k,(k.ss=="up")&(k.v_eps_yoy>=.3),"r")); print("S"); print(cmp(k,(k.ss=="up")&(k.v_eps_yoy>=.3),"S"))
print("\nVELOCITY HARD_EXIT vs others, price"); print(cmp(v[v.st_state.notna()],v.hard,"r")); print("P/E"); print(cmp(v[v.st_state.notna()],v.hard,"rerate"))
