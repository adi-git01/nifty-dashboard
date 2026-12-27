"""Uncertainty of the lead-lag: same correlation, one number per fiscal year (years are the independent unit); and group turning points."""
from lib import *
m=feats(march()); ps=m.pivot(index="date",columns="ticker",values="price"); q=np.log(ps).diff(); rel=q.sub(q.median(axis=1),axis=0)
E=m[["ticker","cyc","fy","eps","eps_prev","price"]].drop_duplicates(["ticker","fy"]); E=E[E.eps_prev.notna()&(E.fy.dt.month==3)&E.cyc.notna()]; E["step"]=((E.eps-E.eps_prev)/E.price).clip(-.3,.3)
o={}
for k in range(-4,5):
    for y,x in E.groupby(E.fy.dt.year):
        dt=pd.Timestamp(y,6,1)+pd.DateOffset(months=3*k)
        if dt in rel.index:
            r=x.ticker.map(rel.loc[dt]); ok=r.notna()
            if ok.sum()>15: o[(k,y)]=x.step[ok].corr(r[ok],method="spearman")
print("per fiscal year (columns), quarter offset k (rows; k=0 ends 1 June after year end)"); print(pd.Series(o).unstack().round(2).to_string())
print("\nturning points, median company: P/B low and high dates against published annual EPS index")
for g in G:
    x=m[m.cyc==g]; c=x.groupby("ticker").date.nunique(); x=x[x.ticker.isin(c[c>=18].index)]
    if x.ticker.nunique()<1: print(g,"no company with 18+ quarters"); continue
    a=x.pivot(index="date",columns="ticker",values="pb"); r=x.pivot(index="date",columns="ticker",values="roe")
    w=(a.index>="2018-06-01"); w2=(a.index<"2020-03-01")
    lo=a[w].idxmin(); rl=r[w&(a.index<="2021-12-01")]; rt=rl.idxmin(); hi=a[w2].idxmax(); rh=r[a.index<="2020-12-01"].idxmax()
    q=lambda u,vv:((vv-u).dt.days/91.3).round().median()
    print(f"{g:18s} n={a.shape[1]} P/B high {hi.median().date()} vs reported-ROE high {rh.median().date()} (P/B leads by {q(hi,rh):.0f}q) | P/B low {lo.median().date()} vs reported-ROE low {rt.median().date()} (leads by {q(lo,rt):.0f}q)")
