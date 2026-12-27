from lib import *
v=vel()
z=v[(v.h==1)&(v.st_state=="START_v3")]; print("START_v3 names by date & group, 1y rel return"); print(z.groupby(["date","grp"]).rx.agg(["size","median"]).round(2).to_string())
print("groups per state-date"); print(v[v.h==.5].groupby(["st_state","date"]).grp.nunique().unstack(0))
# groups as the unit: one value per sector group per date
g=v[v.grp.notna()&v.st_state.notna()].groupby(["h","date","grp"]).agg(rx=("rx","median"),n=("rx","size"),st=("st_state","first"),fr=("st_from","first"),mo=("st_months","first")).reset_index(); g=g[g.n>=3]
print("group-level"); print(g.groupby(["h","st"]).agg(groups=("rx","size"),dates=("date","nunique"),med=("rx","median"),mean=("rx","mean"),pos=("rx",lambda c:(c>0).mean())).round(3))
# slope robustness: EPS change limited to +-50 log points and well-behaved base; medians by date
x=v[v.eg.notna()&v.r.notna()]
def sl(d):
    y=d.r-d.groupby("date").r.transform("mean"); a=d.eg-d.groupby("date").eg.transform("mean"); return (a*y).sum()/(a*a).sum()
print("\nslope of price change on EPS change, |EPS change|<=0.5, split by sign"); T=[]
for h in(.5,1,2):
    for s in("up","mid","out"):
        d=x[(x.h==h)&(x.ss==s)&(x.eg.abs()<=.5)]; pe=d[d.pe0.between(5,60)]; T.append([h,s,len(d),sl(d),sl(d[d.eg>0]),sl(d[d.eg<0]),(d.eg<0).sum(),sl(pe)])
print(pd.DataFrame(T,columns="h state n all up dn n_dn all_pe5to60".split()).round(2).to_string(index=False))
print("\nby date, 1y & 6m: slope for EPS up (0..0.5), upswing vs out-of-favour, and placebo")
rng=np.random.default_rng(1)
for h in(.5,1,2):
    o=[]
    for dt,k in x[(x.h==h)&x.eg.between(0,.5)].groupby("date"):
        a,b=k[k.ss=="up"],k[k.ss=="out"]
        if len(a)>=15 and len(b)>=15: o.append((dt.strftime("%y-%m"),round(sl(a),2),round(sl(b),2)))
    print(h,o,"up steeper:",sum(q[1]>q[2] for q in o),"/",len(o))
d=x[(x.eg.abs()<=.5)].copy(); print("placebo slope, EPS shuffled within date & horizon:",[round(np.mean([sl(k.assign(eg=k.groupby("date").eg.transform(lambda c:rng.permutation(c.values)))) for _ in range(20)]),2) for h,k in d[d.h<3].groupby("h")])
print("placebo state gap (EPS up, 1y): share of 200 state-shuffles with gap >= actual")
k=x[(x.h==1)&x.eg.between(0,.5)&x.ss.isin(["up","out"])].copy(); act=sl(k[k.ss=="up"])-sl(k[k.ss=="out"]); gp=k[["date","grp","ss"]].drop_duplicates(["date","grp"]); c=0
for _ in range(200):
    q=gp.copy(); q["s2"]=q.groupby("date").ss.transform(lambda s:rng.permutation(s.values)); z=k.merge(q[["date","grp","s2"]],on=["date","grp"]); c+=(sl(z[z.s2=="up"])-sl(z[z.s2=="out"]))>=act
print("actual gap",round(act,2),"share",c/200)
