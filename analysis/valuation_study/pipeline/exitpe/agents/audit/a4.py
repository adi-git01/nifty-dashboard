from pre import *
pd.set_option('display.width',240,'display.max_columns',60,'display.max_rows',200)
g=ns(); d=g["d"].copy(); sh=g["shares"]; d["s"]=[sh(t+".NS",q) for t,q in zip(d.tk,d.q)]; d["shf"]=d.shares_f.where(np.isfinite(d.shares_f)&(d.shares_f>0))
import json
r=pd.DataFrame([json.loads(l) for l in open(O+"data/rows.jsonl")]).drop_duplicates("u"); 
for c in("np_all","np_all2","np_own"): r[c]=pd.to_numeric(r[c],errors="coerce")
d=d.merge(r[["u","np_all","np_all2"]].rename(columns=dict(np_all="NA1",np_all2="NA2")),on="u"); d["all_"]=d.NA1.fillna(d.NA2)/1e7
d["all_"]=d["all_"].fillna(d.np)
d["n"]=d.q.dt.year*4+d.q.dt.month//3; k=d[["tk","n","np","all_","s","shf","eps_f","core","fv"]]; 
m=k.merge(k.assign(n=k.n+4),on=["tk","n"],suffixes=("","4"))
sg=lambda a,b:(a-b)/((a.abs()+b.abs())/2)
m["panel"]=sg(m.np/m.s,m.np4/m.s4); m["fixed"]=sg(m.all_/m.s,m.all_4/m.s4); same=(m.shf/m.shf4-1).abs()<.005; same&=m.fv==m.fv4
m["truth"]=sg(m.eps_f,m.eps_f4); m["noshare"]=sg(m.np,m.np4); m["noshare_all"]=sg(m.all_,m.all_4)
q=m[same&m.truth.notna()&m.panel.notna()&(m.eps_f.abs()>.5)&(m.eps_f4.abs()>.5)]
print("yoy pairs, unchanged paid-up shares",len(q)); 
for c in("panel","fixed","noshare","noshare_all"): e=(q[c]-q.truth).abs(); print(c,"median abs err",e.median().round(4),"p90",e.quantile(.9).round(3),"share>0.2",(e>.2).mean().round(3),"sign flips",(np.sign(q[c])!=np.sign(q.truth)).mean().round(3))
q=q.assign(sr=q.s/q.s4); print("share-count ratio yoy though paid-up shares unchanged",q.sr.describe(percentiles=[.01,.05,.1,.25,.5,.75,.9,.95,.99]).round(3).to_dict(),"|.|>5%",((q.sr-1).abs()>.05).mean().round(3),">20%",((q.sr-1).abs()>.2).mean().round(3))
b=q[(q.sr-1).abs()>.2]; print(b.tk.nunique(),b[["tk","n","np","all_","s","s4","shf","eps_f","eps_f4","panel","truth"]].drop_duplicates("tk").head(30))
# level: ttm EPS vs filed EPS where no split since (s/shf near 1)
d["ra"]=(d.np/d.s)/d.eps_f; d["rb"]=(d.all_/d.s)/d.eps_f; t=d[(d.s/d.shf).between(.5,1.5)&(d.eps_f.abs()>.5)]
for c in("ra","rb"): print(c,"EPS used / filed EPS",t[c].describe(percentiles=[.05,.1,.25,.5,.75,.9,.95]).round(3).to_dict(),"off >10%",((t[c]-1).abs()>.1).mean().round(3))
print("s missing",d.s.isna().mean(), d[d.s.isna()].tk.nunique()); print("pub-lag neg",((d["pub"]-d.q).dt.days<5).sum())
