import sys,io,contextlib,os,numpy as np,pandas as pd
v=sys.argv[1]; os.chdir(v); sys.path.insert(0,os.getcwd())
with contextlib.redirect_stdout(io.StringIO()): from analyse import M
M["e"]=np.log(M.p_h/M.fv_base); f=lambda x:round((np.exp(x)-1)*100,1); g=M.groupby("h")
print(v,len(M)); print(pd.DataFrame(dict(n=g.size(),miss=g.e.apply(lambda s:f(s.abs().median())),price_vs_base=g.e.median().map(f),above_bull=(M.p_h>M.fv_bull).groupby(M.h).mean().round(3),below_bear=(M.p_h<M.fv_bear).groupby(M.h).mean().round(3))).to_string())
M["up"]=np.log(M.fv_base/M.price); M["r"]=np.log(M.p_h/M.price); print("rank link",{h:round(np.mean([x.up.corr(x.r,method="spearman") for _,x in d.groupby("date")]),3) for h,d in M.groupby("h")}); print(M.drop_duplicates("pid").rating.value_counts(normalize=True).round(3).to_dict())
b=M[M.rating.isin(["BUY","STRONG BUY","SELL","AVOID","REDUCE","ACCUMULATE"])]; x=b.pivot_table(index=["h","date"],columns="rating",values="r",aggfunc="median"); print((np.exp(x)-1).mul(100).round(0).to_string())
h=M[(M.ticker=="HEROMOTOCO")&(M.date>="2024-09-01")&(M.h.isin([.5,1]))]; print(h[["date","mode","h","price","m_bear","m_base","m_bull","fv_base","fv_bull","p_h","rating"]].round(1).to_string())
