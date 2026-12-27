from lib import *
v=vel(); e=eng()
def tab(d,val,m=8):
    T=[]
    for (h,s,c),k in d.groupby(["h","ss","cs"]):
        if "na" in(s,c): continue
        w=k.groupby("date")[val].agg(["median","count"]); w=w[w["count"]>=m]; T.append([h,s,c,k[val].count(),k[val].median(),k[val].mean(),w["median"].mean(),len(w),(w["median"]>0).mean() if len(w) else np.nan])
    return pd.DataFrame(T,columns="h sector company n median mean date_avg ndates sh_dates>0".split()).round(3).to_string(index=False)
for lab,q in(("ALL",v),("EX COVID",v[~v.date.isin(COV)])):
    print("\n##",lab,"velocity: price change relative to date median"); print(tab(q,"rx")); print("P/E change rel. to date median"); print(tab(q,"rrx"))
for lab,q in(("ALL",e),("EX COVID",e[~e.date.isin(COV)])):
    print("\n##",lab,"engine: ln(mstar/m0) rel. to date median"); print(tab(q,"Sx"))
    print("engine raw S and P/B..: mstar vs m0"); print(tab(q,"S"))
print("\nper-date, boom+up and weak+out")
v["weak"]=v.eps_yoy.between(-.3,0); 
for nm,k in(("boom in up",v[(v.ss=="up")&(v.cs=="boom")]),("boom in out",v[(v.ss=="out")&(v.cs=="boom")]),("slightly weak in out",v[(v.ss=="out")&v.weak]),("slightly weak in up",v[(v.ss=="up")&v.weak])):
    print(nm); print(k.pivot_table(index="h",columns="dt",values="rx",aggfunc="median").round(2)); print(k.pivot_table(index="h",columns="dt",values="rx",aggfunc="size"))
    print({h:(z.rx.median().round(3),len(z)) for h,z in k.groupby("h")},"P/E",{h:z.rrx.median().round(3) for h,z in k.groupby("h")})
