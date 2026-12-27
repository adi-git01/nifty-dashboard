"""Point-in-time quarterly earnings table. NSE as-filed results (Mar-2018..Dec-2024, real publication time) + repo quarterlies after that (assumed 45/60 day lag)."""
import json,sys,os,numpy as np,pandas as pd
VB="/tmp/valstudy/valbt"; OUT="/tmp/valstudy/exitpe"; sys.path.insert(0,VB); import run as R
L=[json.loads(l) for l in open(OUT+"/data/rows.jsonl")]; d=pd.DataFrame(L).drop_duplicates("u")
num=[c for c in d if c not in("t","u","to","fr","bt","c","bank","aud")]
for c in num: d[c]=pd.to_numeric(d[c],errors="coerce")
d["q"]=pd.to_datetime(d.to,format="%d-%b-%Y",errors="coerce"); d["fr"]=pd.to_datetime(d.fr,format="%d-%b-%Y",errors="coerce"); d["pub"]=pd.to_datetime(d.bt,errors="coerce")
d=d[d.q.notna()&d.pub.notna()&(d.q-d.fr).dt.days.between(80,100)]; print("quarterly filings",len(d),d.t.nunique())
def first(*c):
    s=pd.Series(np.nan,index=d.index)
    for k in c:
        if k in d: s=s.fillna(d[k])
    return s
d["np"]=first("np_all","np_all2","np_bank","np_bank2")/1e7; d["sales"]=first("rev","int_earned","income")/1e7      # total profit, as in the repo and the annual share counts
d["core"]=(d.pbt-d.exc.fillna(0)-d.oi.fillna(0)+d.dep.fillna(0))/1e7      # pre-tax, before depreciation, no other income or one-offs (same as repo op - interest)
d["op"]=((first("pbe","pbt")+d.fin.fillna(0)+d.dep.fillna(0)-d.oi.fillna(0))/1e7).where(d.bank=="N")
d.loc[d.bank=="B","core"]=d.np[d.bank=="B"]      # banks: profit itself
d["eps_f"]=first("eps","eps_b","eps_b2"); d["shares_f"]=d.cap/d.fv/1e7
d["exc"]=d.get("exc",np.nan)/1e7; d["tk"]=d.t
# one basis per company: consolidated when it covers the whole span, else whichever has more quarters
out=[]
for t,g in d.groupby("tk"):
    c,s=g[g.c],g[~g.c]; g=c if len(c)>=len(s)*.8 and len(c) else s if len(s)>len(c) else c
    out.append(g.sort_values("pub").drop_duplicates("q"))
d=pd.concat(out).sort_values(["tk","q"]); d["src"]="NSE"
A,Q,F=R.load(); Q=Q[Q.period.dt.month.isin([3,6,9,12])&(Q.period>="2023-06-30")]; w=Q[Q.field.isin(["np","sales","op","eps","other_income","interest"])].copy(); w["period"]=w.period+pd.offsets.MonthEnd(0); w=w.pivot_table(index=["ticker","period"],columns="field",values="value",aggfunc="last").reset_index().rename(columns={"ticker":"tk","period":"q","eps":"eps_f"}); w["tk"]=w.tk.str[:-3]
w["pub"]=w.q+pd.to_timedelta(np.where(w.q.dt.month==3,60,45),unit="D"); w["src"]="repo"; w["core"]=np.nan
o=d.merge(w,on=["tk","q"],suffixes=("","_r")); rat=(o.np/o.np_r).replace([np.inf,-np.inf],np.nan); print("overlap n",len(o),"| NSE np within 5% of repo:",(rat.sub(1).abs()<.05).mean().round(3),"within 20%:",(rat.sub(1).abs()<.2).mean().round(3)); print("scale errors (x10..):",((rat.abs()>5)|(rat.abs()<.2)).mean().round(3)); srat=o.sales/o.sales_r; print("sales within 5%",(srat.sub(1).abs()<.05).mean().round(3)); print("publication lag days",(d['pub']-d.q).dt.days.describe(percentiles=[.05,.5,.95,.99]).round(0).to_dict())
o["bad"]=(rat.sub(1).abs()>.2); print("tickers with mostly mismatching basis",(o.groupby("tk").bad.mean()>.5).sum(),"of",o.tk.nunique())
d.to_parquet(OUT+"/data/nse_q.parquet"); w.to_parquet(OUT+"/data/repo_q.parquet"); o[["tk","q","np","np_r","sales","sales_r","c","eps_f","eps_f_r"]].to_parquet(OUT+"/data/overlap.parquet")
