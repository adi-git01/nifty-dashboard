import io,contextlib,json
with contextlib.redirect_stdout(io.StringIO()): from analyse import *
C=pd.read_parquet("data/close.parquet").ffill(limit=10).iloc[-1]; M["rt"]=M.raw.str.replace("STRONG ","")
N=M[M.date>="2025-01-01"]; r=lambda v,n=0: round(float(v),n)
out=[]
for (d,h),g in N.groupby(["date","h"]):
    a=acc(g); b=g[g.gr.notna()]; e=g[g.be.notna()]
    out.append(dict(d=str(d.date()),h="%g"%h,n=len(g),px=r(a["px"]),bias=r(a["price_vs_base"]),miss=r(a["miss"]),flat=r(a["miss_flat"]),in80=r(a["in80"]),biz=r(b.gr.corr(b.r,method="spearman"),2),up=r(g.up.corr(g.r,method="spearman"),2),be=r(f(e.be.median())),me=r(f(e.me.median())),zones=[r(v,1) for v in zs(g)]))
P=N.drop_duplicates("pid").copy(); t=P.ticker.where(P.ticker.str.endswith(".NS"),P.ticker+".NS"); P["px0"]=pd.read_parquet("data/preds.parquet").set_index("pid").price.reindex(P.pid).values; P["td"]=100*(C.reindex(t).values/P.px0-1)
td=P[P.rt.isin(["BUY","SELL/AVOID"])].groupby(["date","rt"]).td.agg(["median","size"]).unstack().round(0)
print(td); q=dict(rows=out,buy=[[str(d.date()),r(td.loc[d,("median","BUY")]),r(td.loc[d,("median","SELL/AVOID")])] for d in td.index]); json.dump(q,open("page_recent.json","w")); print(json.dumps(q))
