import json,numpy as np,pandas as pd
O="/tmp/valstudy/exitpe/"
pd.set_option('display.width',220,'display.max_columns',50,'display.max_rows',200)
d=pd.DataFrame([json.loads(l) for l in open(O+"data/rows.jsonl")]).drop_duplicates("u")
for c in d.columns:
    if c not in("t","u","to","fr","bt","c","bank","aud"): d[c]=pd.to_numeric(d[c],errors="coerce")
print(d.shape,d.t.nunique()); print(d.notna().mean().round(3).to_dict()); print(d.groupby("bank").agg(n=("u","size"),pbt=("pbt","count"),np_all=("np_all","count"),np_own=("np_own","count"),oi=("oi","count"),exc=("exc","count"),fin=("fin","count"),dep=("dep","count"),pbe=("pbe","count")))
z=d[(d.exc.fillna(0)!=0)&d.pbt.notna()&d.pbe.notna()]
print("exc nonzero",len(z),"income-sign",((z.pbe+z.exc-z.pbt).abs()<1e5+.001*z.pbt.abs()).mean().round(3),"expense-sign",((z.pbe-z.exc-z.pbt).abs()<1e5+.001*z.pbt.abs()).mean().round(3))
b=d[d.bank!="N"]; print(b.bank.value_counts()); print(b.dropna(axis=1,how="all").head(4).T)
print('np missing',(d[[c for c in('np_all','np_all2','np_own','np_bank','np_bank2') if c in d]].isna().all(axis=1)).groupby(d.bank).agg(['mean','sum']))
d["q"]=pd.to_datetime(d.to,format="%d-%b-%Y");d["f"]=pd.to_datetime(d.fr,format="%d-%b-%Y"); print("span",((d.q-d.f).dt.days).describe(),(~(d.q-d.f).dt.days.between(80,100)).mean())
print("own==0 & all!=0",((d.np_own==0)&(d.np_all!=0)).sum()); r=d.np_own/d.np_all; print("own/all",r.describe(percentiles=[.01,.05,.25,.5,.75,.95,.99]))
print("scale: rev median by month", (d.rev/1e7).groupby(d.q.dt.year).median()); print("tiny rev", (d.rev.abs()<1e5).sum(), d[(d.rev.abs()<1e6)&(d.rev!=0)][["t","to","rev","np_all","eps","cap"]].head(10))
o=pd.read_parquet(O+"data/overlap.parquet"); o["rat"]=o.np/o.np_r; print(o.rat.describe(percentiles=[.02,.05,.1,.25,.5,.75,.9,.95,.98])); 
m=o.merge(d[["t","to","c","np_all","np_own","q"]].rename(columns={"t":"tk"}),on=["tk","q","c"]); m["all_r"]=m.np_all/1e7/m.np_r; print("all within5",(m.all_r.sub(1).abs()<.05).mean(),"own within5",(m.rat.sub(1).abs()<.05).mean(),"when own!=all by>5%:",(lambda k:(len(k),(k.all_r.sub(1).abs()<.05).mean(),(k.rat.sub(1).abs()<.05).mean()))(m[(m.np_own/m.np_all-1).abs()>.05]))
