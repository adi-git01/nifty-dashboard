from pre import *; import json
g=ns(); d=g["d"].copy(); sh=g["shares"]; r=pd.DataFrame([json.loads(l) for l in open(O+"data/rows.jsonl")]).drop_duplicates("u")
r["NA_"]=pd.to_numeric(r.np_all,errors="coerce").fillna(pd.to_numeric(r.np_all2,errors="coerce"))/1e7; d=d.merge(r[["u","NA_"]],on="u"); d["na"]=d.NA_.fillna(d.np)
d=d.sort_values(["tk","q"]); d["s"]=[sh(t+".NS",q) for t,q in zip(d.tk,d.q)]; d["shf"]=d.shares_f.where(np.isfinite(d.shares_f)&(d.shares_f>0)); d["shf"]=d.groupby("tk").shf.ffill()
d["seg"]=(np.log(d.shf).groupby(d.tk).diff().abs()>.18).groupby(d.tk).cumsum(); d["k"]=(d.s/d.shf).groupby([d.tk,d.seg]).transform("median"); d["s2"]=(d.shf*d.k).fillna(d.s)
d["n"]=d.q.dt.year*4+d.q.dt.month//3; k=d[["tk","n","np","na","s","s2","shf","eps_f","fv"]]; m=k.merge(k.assign(n=k.n+4),on=["tk","n"],suffixes=("","4"))
sg=lambda a,b:(a-b)/((a.abs()+b.abs())/2); T=sg(m.eps_f,m.eps_f4); same=((m.shf/m.shf4-1).abs()<.005)&(m.fv==m.fv4)&(m.eps_f.abs()>.5)&(m.eps_f4.abs()>.5)
for nm,a,s in(("current",'np','s'),("np_all",'na','s'),("np + clean shares",'np','s2'),("np_all + clean shares",'na','s2')):
    y=sg(m[a]/m[s],m[a+"4"]/m[s+"4"]); e=(y-T).abs()[same&y.notna()]; f=(d[a]/d[s]/d.eps_f)[(d[s]/d.shf).between(.5,1.5)&(d.eps_f.abs()>.5)]; print(nm,len(e),"yoy err p90",e.quantile(.9).round(3),">.2",(e>.2).mean().round(3),"flip",(np.sign(y)!=np.sign(T))[same&y.notna()].mean().round(3),"| level off>10%",((f-1).abs()>.1).mean().round(3),"median",f.median().round(3))
# source switch in the as-of panel: eps_h from repo over NSE eps same quarter set, minority groups
o=d.merge(g["w"][["tk","q","np","eps_f"]],on=["tk","q"],suffixes=("","_r")); h=((o.na/o.np-1)).where(o.np>0); 
z=o[(h.abs()>.1)]; print("quarters where owners profit differs >10% from total:",len(z),"of",len(o),z.tk.nunique(),"co; median NSE/repo np there",(z.np/z.np_r).median())
