import json,re
from pre import *
pd.set_option('display.width',250,'display.max_columns',60,'display.max_rows',200,'display.max_colwidth',90)
L=[json.loads(l) for l in open(O+"data/lists.jsonl")]; print(len(L),"tickers; empty",sum(not r["x"] for r in L),[r["t"] for r in L if not r["x"]][:60])
x=pd.DataFrame([dict(t=r["t"],**z) for r in L for z in r["x"]]); print(len(x)); print(x.cumulative.value_counts().to_dict(),x.consolidated.value_counts().to_dict(),x.bank.value_counts().to_dict())
x["bt"]=pd.to_datetime(x.broadCastDate,format="%d-%b-%Y %H:%M:%S",errors="coerce"); x["fd"]=pd.to_datetime(x.filingDate,errors="coerce",format="%d-%b-%Y %H:%M"); print("bt null",x.bt.isna().mean(),"filing vs broadcast hours",((x.bt-x.fd).dt.total_seconds()/3600).describe(percentiles=[.01,.05,.5,.95,.99]).round(2).to_dict())
x["q"]=pd.to_datetime(x.toDate,format="%d-%b-%Y"); x["f"]=pd.to_datetime(x.fromDate,format="%d-%b-%Y"); x["sp"]=(x.q-x.f).dt.days; print("span",x.sp.value_counts().head(12).to_dict()); print("non quarter-end",(~x.q.dt.month.isin([3,6,9,12])).sum())
# url embedded date vs broadcast
def ud(u):
    m=re.search(r"_(\d{2})(\d{2})(20\d{2})\d{4,6}",u); return pd.Timestamp(int(m[3]),int(m[2]),int(m[1])) if m else pd.NaT
def sd(u):
    try: return ud(u)
    except Exception: return pd.NaT
x["ud"]=x.xbrl.map(sd); l=(x.bt.dt.normalize()-x.ud).dt.days; print("broadcast minus url date",l.describe(percentiles=[.01,.05,.5,.9,.95,.99]).round(1).to_dict(),"bt earlier than url date",(l<0).mean())
x["c"]=~x.consolidated.str.lower().str.startswith("non"); fst=x.sort_values("bt").drop_duplicates(["t","q","c"]); lag=(fst.bt-fst.q).dt.days; print("first filing lag by q"); print(lag.groupby(fst.q).describe(percentiles=[.05,.5,.95])[["count","min","5%","50%","95%","max"]].to_string())
print("never earlier filing: lag>120",(lag>120).mean(),fst[lag>120].groupby("q").size().tail(30).to_dict())
g=x.groupby(["t","q","c"]).size(); print("multiple filings",(g>1).mean())
# first filing span wrong while later one right (cumulative first)
b=fst[~fst.sp.between(80,100)]; print("first filing not a quarter",len(b),"of which a proper quarter exists later",b.merge(x[x.sp.between(80,100)][["t","q","c"]].drop_duplicates(),on=["t","q","c"]).shape[0])
