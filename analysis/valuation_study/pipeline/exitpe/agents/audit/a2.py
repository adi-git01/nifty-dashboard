import json,numpy as np,pandas as pd,sys
O="/tmp/valstudy/exitpe/"
pd.set_option('display.width',240,'display.max_columns',50,'display.max_rows',200)
d=pd.DataFrame([json.loads(l) for l in open(O+"data/rows.jsonl")]).drop_duplicates("u")
for c in d.columns:
    if c not in("t","u","to","fr","bt","c","bank","aud"): d[c]=pd.to_numeric(d[c],errors="coerce")
d["q"]=pd.to_datetime(d.to,format="%d-%b-%Y"); d["all_"]=d.np_all.fillna(d.np_all2)
d["impl"]=d.eps*d.cap/d.fv/1e7; d["A"]=d.all_/1e7; d["OW"]=d.np_own/1e7
z=d[d.np_own.notna()&(d.np_own!=0)&((d.OW/d.A-1).abs()>.05)]
print("own nonzero & differs >5%",len(z),z.t.nunique(),"eps matches own",((z.impl/z.OW-1).abs()<.05).mean(),"eps matches all",((z.impl/z.A-1).abs()<.05).mean())
n=z[((z.impl/z.OW-1).abs()>.2)&((z.impl/z.A-1).abs()<.05)]; print("own wrong, all right",len(n),n.t.nunique()); print(n[["t","to","c","A","OW","impl"]].head(25))
y=z[((z.impl/z.OW-1).abs()<.05)]; print("true minorities",y.t.nunique(),sorted(y.t.unique())[:60])
k=d[(d.np_own==0)&(d.A!=0)&d.c]; print("own=0",len(k),"all matches eps",((k.impl/k.A-1).abs()<.05).mean(), "not match >10%", ((k.impl/k.A-1).abs()>.1).mean()); print(k[(k.impl/k.A-1).abs()>.1][["t","to","A","impl","eps","cap","fv"]].head(12))
k=d[d.np_own.isna()&d.c&d.np_all.notna()]; print("own missing consolidated",len(k),"all mismatch>10%",((k.impl/k.A-1).abs()>.1).mean())
o=pd.read_parquet(O+"data/overlap.parquet"); m=o.merge(d[["t","q","c","A","OW","impl"]].rename(columns={"t":"tk"}),on=["tk","q","c"]); m["ra"]=m.A/m.np_r; m["rr"]=m.np/m.np_r
b=m[(m.rr-1).abs()>.05]; print(len(m),len(b),"of which all matches repo",((b.ra-1).abs()<.05).mean()); print(b.head(40)[["tk","q","c","np","A","OW","impl","np_r","sales","sales_r","eps_f","eps_f_r"]])
