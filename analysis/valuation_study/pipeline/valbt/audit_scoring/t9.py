from base import *
Y,X,K=get(); rng=np.random.default_rng(0)
# placebo for mechanical correlation
def sp(a,b): return a.corr(b,method="spearman")
def split(e,b,m):
    c=lambda s:s.clip(*s.quantile([.01,.99])); e,b,m=c(e),c(b),c(m); return e.cov(b)/(e.cov(b)+e.cov(m))
print("h | rho(be,err) actual vs placebo | rho(bg,mg) act/plac | err share act/plac | ret share act/plac | rho(up,r)")
for h in (1,2,3):
    g=K[(K.h==h)&K.bg.notna()&K.be.notna()].copy(); gb=g.groupby("date"); acc=[]
    def stats(g):
        gb=g.groupby("date"); w=gb.size(); av=lambda a,b: np.average([sp(x[a],x[b]) for _,x in gb],weights=w)
        d=g.copy()
        for k in ("r","bg","err","be","me","mg"): d[k]=d[k]-gb[k].transform("median")
        return av("be","err"),av("bg","mg"),split(d.err,d.be,d.me),split(d.r,d.bg,d.mg),av("bg","r")
    act=stats(g); pl=[]
    for _ in range(20):
        p=g.copy(); lp=ln(p.lv_base/p.e0); p["bg"]=p.groupby("date").bg.transform(lambda s: rng.permutation(s.values)); p["be"]=p.bg-lp; p["me"]=p.err-p.be; p["mg"]=p.r-p.bg; pl.append(stats(p))
    print(h,np.round(act,3),np.round(np.mean(pl,0),3))
# noise in e0: does bg share e0 noise with up? partial
# Mar 2020 timing
A=pd.read_parquet("A.parquet"); x=A[(A.field=="eps")&(A.period.dt.month==3)].pivot_table(index="period",columns="ticker",values="value",aggfunc="last")
g=K[(K.date=="2020-03-31")]; 
for h in (1,2,3):
    z=g[(g.h==h)&(g.ident!="BFSI")]; a=z.ticker.map(lambda t:x.at[pd.Timestamp(2020,3,31),t+".NS"]); b=z.ticker.map(lambda t:x.at[pd.Timestamp(2020+h,3,31),t+".NS"]); ok=(a>0)&(b>0); print("Mar20 h",h,"rho printed",round(sp(z.bg,z.r),3),"rho FY20->FY",2020+h,round(sp(ln(b[ok]/a[ok]),z.r[ok]),3),"med bg printed",round(f(z.bg.median()),1),"shifted",round(f(ln(b[ok]/a[ok]).median()),1))
# Sep cohorts shifted similarly for lag compare
# mean w/o each cohort
for h in (1,3):
    g=K[(K.h==h)&K.bg.notna()]; print(h,"rho biz/price",{str(d.date()):round(sp(z.bg,z.r),2) for d,z in g.groupby("date")}, "upside",{str(d.date()):round(sp(z.up,z.r),2) for d,z in g.groupby("date")})
# pit
from scipy.special import ndtr
from utils.valuation import simulate_lognormal
s=Y[Y.pit.notna()&np.isfinite(Y.p_h)].sample(300,random_state=1); o=[]
for r in s.itertuples():
    V,_,_=simulate_lognormal(r.fv_bear,r.fv_base,r.fv_bull,(r.pb,r.pm,r.pu),u_mult=r.u,n=20000,seed=3); o.append((V<r.p_h).mean())
d=np.abs(np.array(o)-s.pit.values); print("pit max diff",d.max().round(4),"mean",d.mean().round(5))
# zones
def Z3(v,a,b,c,kind):
    m1,m2=(np.sqrt(a*b),np.sqrt(b*c)) if kind=="geo" else ((a+b)/2,(b+c)/2); return np.select([v<a,v<m1,v<m2,v<=c],["below bear","bear","base","bull"],"above bull")
Zs=["below bear","bear","base","bull","above bull"]
for h in (1,3):
    g=K[K.h==h]; print(h,{k:(pd.Series(Z3(g.p_h,g.fv_bear,g.fv_base,g.fv_bull,k)).value_counts(normalize=True).reindex(Zs)*100).round(1).tolist() for k in("geo","ari")},"inside bear-bull",round(100*g.p_h.between(g.fv_bear,g.fv_bull).mean(),1))
    print("   band width bull/bear median",(g.fv_bull/g.fv_bear).median().round(2),"actual vol 80% range factor of r",np.exp(g.r.quantile(.9)-g.r.quantile(.1)).round(2))
