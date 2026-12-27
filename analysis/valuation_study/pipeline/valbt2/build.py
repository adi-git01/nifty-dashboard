import io, contextlib, json, math
buf=io.StringIO()
with contextlib.redirect_stdout(buf):
    import extra as E, panel as PN
    from analyse import *
X=pd.read_parquet(f"{D}/preds.parquet").set_index("pid"); C=pd.read_parquet(f"{D}/close.parquet").ffill(limit=10); C=C[C.index>="2016-09-01"]
r1=lambda v,n=1: None if v is None or not np.isfinite(v) else round(float(v),n)
S={}
H=(0.5,1,2,3)
S["n_dates"]=int(M.pid.nunique()); S["n_stocks"]=int(M.ticker.nunique()); S["cohorts"]=int(M.date.nunique()); S["end"]=str(C.index.max().date())
S["acc"]={str(h):{k:r1(v) for k,v in acc(M[M.h==h]).items()} for h in H}
ok=E.ok; S["var"]={str(h):{k:r1(v) for k,v in E.v(ok[ok.h==h]).items()} for h in H}
S["price"]={str(h):[r1(x) for x in zs(M[M.h==h])] for h in H}
B=M[M.bzone!="NA"]; S["biz"]={str(h):[r1(x) for x in zs(B[B.h==h],"bzone")] for h in (1,2,3)}
S["said"]=[r1(100*M[c].mean()) for c in ("pb","pm","pu")]
def lk(h):
    g=M[(M.h==h)&M.gr.notna()]; n=[(len(x),x.gr.corr(x.r,method="spearman"),x.up.corr(x.r,method="spearman")) for _,x in g.groupby("date") if len(x)>50]; n=np.array(n); q=ok[(ok.h==h)&(ok.x_lev0>0)&ok.gr.notna()&~ok.ev]; s=np.mean([np.log(x.lv_base/x.e0).corr(x.gr,method="spearman") for _,x in q.groupby("date")])
    return dict(biz=r1(np.average(n[:,1],weights=n[:,0]),2),lo=r1(n[:,1].min(),2),hi=r1(n[:,1].max(),2),up=r1(np.average(n[:,2],weights=n[:,0]),2),ulo=r1(n[:,2].min(),2),uhi=r1(n[:,2].max(),2),plan=r1(s,2),biz_err=r1(f(g.be.median())),mult_err=r1(f(g.me.median())),biz_miss=r1(f(g.be.abs().median())))
S["link"]={str(h):lk(h) for h in (1,2,3)}
S["cross"]={str(h):[dict(z=z,n=int((B[(B.h==h)].bzone==z).sum()),px=r1(f(B[(B.h==h)&(B.bzone==z)].r.median()),0),zones=[r1(x,0) for x in zs(B[(B.h==h)&(B.bzone==z)])]) for z in Z] for h in (1,3)}
def cut(c,g): return [dict(k=str(k),n=int(len(x)),miss=r1(f(x.ae.median()),0),flat=r1(f(x.n0.median()),0),bias=r1(f(x.err.median()),0),px=r1(f(x.r.median()),0),zones=[r1(v) for v in zs(x)],rho=r1(x[x.gr.notna()].gr.corr(x[x.gr.notna()].r,method="spearman"),2)) for k,x in g.groupby(c)]
S["type"]={str(h):cut("type",M[M.h==h]) for h in (1,3)}
S["cap"]={str(h):cut("cap",M[(M.h==h)&(M.date>="2021-06")]) for h in (1,3)}
S["coh"]={str(h):cut("date",M[M.h==h]) for h in (1,3)}
for h in S["coh"]:
    for x in S["coh"][h]: x["k"]=x["k"][:10]
R_=M.assign(rt=M.raw.str.replace("STRONG ","")); S["rating"]={rt:{str(h):r1(f(R_[(R_.rt==rt)&(R_.h==h)].r.median()),0) for h in (1,2,3)} for rt in ("BUY","ACCUMULATE","HOLD","REDUCE","SELL/AVOID")}
S["wins"]={str(h):(lambda p:[int((p["BUY"]>p["SELL/AVOID"]).sum()),len(p)])(R_[R_.h==h].groupby(["date","rt"]).r.median().unstack()) for h in (1,3)}
S["panel"]=[dict(t=M[M.pid==p].ticker.iloc[0],d=str(M[M.pid==p].date.iloc[0].date())) for p in PN.out]
json.dump(S,open("page/summary.json","w"))
# per-stock file
keep=M[M.pid.isin(M.pid.unique())]; recs=[]
sg=lambda v: None if not np.isfinite(v) else float(f"{v:.4g}")
for t,g in keep.groupby("ticker"):
    runs=[]
    for p,q in g.groupby("pid"):
        r=X.loc[p]; q=q.set_index("h"); a=q.iloc[0]
        runs.append(dict(d=str(r.date.date()),m=r["mode"],p=sg(r.price),c=a.cap,y=a.type,v=r.raw,pb=[round(100*r.pb),round(100*r.pm),round(100*r.pu)],mk="P/B" if r.ident=="BFSI" else "EV/EBITDA" if r.ev else "P/E",sm=sg(r.spot),bm=sg(r.m_base),
          fv=[[sg(r[f"fv{k}_{s}"]) for s in ("bear","base","bull")] for k in ("0.5","1","2","3")],
          o={("%g"%h):[sg(q.at[h,"p_h"]),q.at[h,"zone"],sg(f(np.log(q.at[h,"lv_base"]/q.at[h,"e0"]))) if q.at[h,"lv_base"]>0 and q.at[h,"e0"]>0 else None,sg((q.at[h,"e_h"]/q.at[h,"e0"]-1)*100) if q.at[h,"e0"]>0 else None,q.at[h,"bzone"]] for h in q.index}))
    runs.sort(key=lambda z:z["d"]); recs.append(dict(t=t,n=str(g.name.iloc[0]) if False else str(X.loc[g.pid.iloc[0],"name"]),r=runs))
open("page/stocks.json","w").write("[\n"+",\n".join(json.dumps(r,separators=(",",":")).replace("NaN","null") for r in recs)+"\n]")
mth=C.resample("ME").last(); mth.index=[min(i,C.index.max()) for i in mth.index]; ks=[r["t"] for r in recs]
open("page/prices.json","w").write("[\n"+",\n".join([json.dumps(dict(t="_",v=[str(i.date()) for i in mth.index]))]+[json.dumps(dict(t=k,v=[sg(x) if np.isfinite(x) else None for x in mth[k+".NS"]]),separators=(",",":")) for k in ks])+"\n]")
import os; print({x:os.path.getsize("page/"+x)//1024 for x in os.listdir("page")}); print(json.dumps({k:S[k] for k in ("n_dates","n_stocks","cohorts","said","link","rating","var")})); print(S["panel"])
