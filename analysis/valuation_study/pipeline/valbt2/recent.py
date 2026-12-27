import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): from analyse import *
C=pd.read_parquet("data/close.parquet").ffill(limit=10); M["rt"]=M.raw.str.replace("STRONG ","")
rec=pd.Timestamp("2025-01-01"); last=C.index.max()
N=M[M.date>=rec]
print("== forecasts MADE in 2025-26"); print(N.groupby(["date","h"]).apply(acc).round(1).to_string())
print("== earlier forecasts, same horizons"); print(M[(M.date<rec)&M.h.isin([.5,1])].groupby("h").apply(acc).round(1).to_string())
print("== price zones"); print(N.groupby(["date","h"]).apply(lambda g:pd.Series(zs(g),index=Z)).round(0).to_string())
B=N[N.bzone!="NA"]; print("== business zones"); print(B.groupby(["date","h"]).apply(lambda g:pd.Series(zs(g,"bzone"),index=Z).round(0)).to_string())
def link(g):
    b=g[g.gr.notna()]; e=g[g.be.notna()]
    return pd.Series(dict(n=len(b),rho_biz=b.gr.corr(b.r,method="spearman"),rho_up=g.up.corr(g.r,method="spearman"),biz_err=f(e.be.median()),biz_miss=f(e.be.abs().median()),mult_err=f(e.me.median())))
print("== links"); print(N.groupby(["date","h"]).apply(link).round(2).to_string())
print("== forecasts LANDING in 2025-26 (any start)"); L=M.assign(land=M.date+pd.to_timedelta(M.h*365.25,unit="D")); L=L[(L.land>=rec)]; print(L.groupby(["date","h"]).apply(acc).round(1).to_string())
print("== rating, median price change"); print(f(N.groupby(["date","h","rt"]).r.median()).unstack().round(1).to_string()); print(N.groupby(["date","h","rt"]).size().unstack().to_string())
u=N.assign(q=N.groupby(["date","h"]).up.transform(lambda s:pd.qcut(s,5,labels=False))); print("== upside fifths (0 = least upside)"); print(f(u.groupby(["date","h","q"]).r.median()).unstack().round(1).to_string())
print("== to date",last.date()); P=N.drop_duplicates("pid"); P=P.assign(td=[C.at[last,t]/p-1 if t in C and np.isfinite(C.at[last,t]) else np.nan for t,p in zip(P.ticker+".NS" if not P.ticker.str.endswith(".NS").all() else P.ticker,P.price)]) if "price" in P else P
if "td" in P: print((100*P.groupby(["date","rt"]).td.median()).unstack().round(1).to_string())
for c in ("type","cap"):
    print("==",c,"1y"); print(N[N.h==1].groupby(c).apply(acc).round(0)[["n","price_vs_base","miss","miss_flat","in25","px"]].to_string())
import extra as E
E_=E.ok[E.ok.date>=rec]; print("== variants"); print(E_.groupby(["date","h"]).apply(lambda g:pd.Series(E.v(g))).round(1).to_string())
big=N[(N.h==1)&(N.cap=="Large")]; print("== sample of names, 1y"); print(big.assign(px=f(big.r),er=f(big.err)).sort_values("ae")[["ticker","date","rt","zone","bzone","px","er"]].iloc[np.r_[0:6,-10:0]].round(0).to_string())
