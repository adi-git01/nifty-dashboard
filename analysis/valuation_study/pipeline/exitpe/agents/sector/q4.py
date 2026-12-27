from lib import *
v=vel(); e=eng()
def ic(d,s,y,m=30):
    o={}
    for dt,k in d.groupby("date"):
        k=k[[s,y]].dropna()
        if len(k)>=m and k[s].nunique()>3: o[dt]=k[s].rank().corr(k[y].rank())
    return pd.Series(o,dtype=float)
def add(d,p=""):
    r=lambda c: d.groupby(["date","h"])[c].rank(pct=True)-.5
    d["price_12"]=d.sec_r12; d["price_6"]=d.sec_r6; d["breadth"]=d.sec_b200; d["near_high"]=d.sec_hi; d["earn_yoy"]=d.sec_core_yoy; d["earn_eps"]=d.sec_eps_yoy; d["earn_breadth"]=d.sec_pos; d["earn_accel"]=d.sec_core_accel; d["rerated12"]=d.sec_rerate12; d["sec_pe_"]=d.sec_pe
    d["combo_pe"]=r("sec_r12")+r("sec_core_yoy"); d["combo_all"]=r("sec_r6")+r("sec_b200")+r("sec_pos")+r("sec_core_accel")
    d["turning"]=r("sec_r6")-r("sec_r12"); d["earn_not_price"]=r("sec_core_yoy")-r("sec_r12"); d["co_eps"]=d[p+"eps_yoy"]; d["co_accel"]=d[p+"eps_accel"]; d["co_core"]=d[p+"core_yoy"]
    d["co_x_sec"]=r(p+"eps_yoy")+r("sec_r12"); return "price_12 price_6 breadth near_high earn_yoy earn_eps earn_breadth earn_accel rerated12 sec_pe_ combo_pe combo_all turning earn_not_price co_eps co_accel co_core co_x_sec".split()
def run(d,N,y,lab):
    T=[]
    for n in N:
        o=[n]
        for h in(.5,1,2,3):
            c=ic(d[d.h==h],n,y); c2=c[~c.index.isin(COV)]; o+=[c.mean(),c2.mean(),f"{(c>0).sum()}/{len(c)}"]
        T.append(o)
    print("\n##",lab,"rank corr with",y,"| mean, ex-covid mean, dates>0"); print(pd.DataFrame(T,columns=["def"]+[f"{h}{k}" for h in("6m","1y","2y","3y") for k in("","x","+")]).round(3).to_string(index=False))
N=add(v); run(v,N,"r","velocity"); run(v,N,"rerate","velocity"); M=add(e,"v_"); run(e,M,"S","engine"); run(e,M,"L","engine")
# early vs mature
for nm,d in(("velocity",v),("engine",e)):
    rk6=d.groupby(["date","h"]).sec_r6.rank(pct=True); r12=d.sec_r12_rank
    d["ph"]=np.select([(rk6>=.6)&(r12<.5),(rk6>=.6)&(r12>=2/3),(rk6<.4)&(r12>=2/3),(rk6<.4)&(r12<1/3),rk6.notna()],["early_up","mature_up","fading_up","still_down","other"],"na")
    for lab,z in(("ALL",d),("EXCOVID",d[~d.date.isin(COV)])):
        w=z[z.ph!="na"].groupby(["h","ph","date"]).rx.agg(["median","size"]); w=w[w["size"]>=8].reset_index(); print(nm,lab,"phase: avg date-median rel return, dates>0"); print(w.groupby(["h","ph"]).agg(ret=("median","mean"),pos=("median",lambda c:f"{(c>0).sum()}/{len(c)}"),n=("size","sum")).unstack(0).to_string(float_format=lambda f:f"{f:.3f}"))
    z=d[(d.co_eps>=.3)&(d.ph!="na")]; w=z.groupby(["h","ph","date"]).rx.agg(["median","size"]); w=w[w["size"]>=5].reset_index(); print(nm,"booming companies only"); print(w.groupby(["h","ph"]).agg(ret=("median","mean"),pos=("median",lambda c:f"{(c>0).sum()}/{len(c)}"),n=("size","sum")).unstack(0).to_string(float_format=lambda f:f"{f:.3f}"))
