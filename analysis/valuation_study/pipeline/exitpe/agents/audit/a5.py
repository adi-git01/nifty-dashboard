from pre import *
pd.set_option('display.width',240,'display.max_columns',60,'display.max_rows',200)
g=ns(); w=g["w"].copy(); sh=g["shares"]; print(sorted(w.columns)); print(w.notna().mean().round(2).to_dict())
Q=g["R"].load()[1]; print(Q.field.value_counts().to_dict())
w["s"]=[sh(t+".NS",q) for t,q in zip(w.tk,w.q)]; w["n"]=w.q.dt.year*4+w.q.dt.month//3; w["e"]=w.np/w.s; w["core0"]=w.op-w.interest.fillna(0)
sg=lambda a,b:(a-b)/((a.abs()+b.abs())/2)
print("np integer share",(w.np==w.np.round()).mean(),"median |np|",w.np.abs().median(),"share |np|<10",(w.np.abs()<10).mean())
m=w.merge(w.assign(n=w.n+4)[["tk","n","np","e","s","eps_f"]],on=["tk","n"],suffixes=("","4")); m["y"]=sg(m.e,m.e4); m["t"]=sg(m.eps_f,m.eps_f4); m=m[m.y.notna()&m.t.notna()]
e=(m.y-m.t).abs(); print("repo eps_yoy panel vs repo's own EPS n",len(m),"median",e.median().round(4),"p90",e.quantile(.9).round(3),">0.2",(e>.2).mean().round(3),"sign flip",(np.sign(m.y)!=np.sign(m.t)).mean().round(3)); print(e.groupby(m.q).agg(["median",lambda s:(s>.2).mean()]).round(3))
r=(w.e/w.eps_f)[w.eps_f.abs()>.5]; print("repo e/eps",r.describe(percentiles=[.02,.05,.1,.25,.5,.75,.9,.95,.98]).round(3).to_dict())
x=w[(w.e/w.eps_f-1).abs()>.5]; print(x[x.eps_f.abs()>.5].groupby("tk").size().sort_values(ascending=False).head(25).to_dict())
# is repo EPS on today's split basis?
A=g["A"]; tk=w.tk.unique()
s=w[w.q.between("2023-06-30","2024-03-31")].groupby("tk").agg(n=("q","size"),e=("eps_f","sum")).query("n==4").e; ae=g["eps"].loc["2024-03-31"]; ae.index=[i[:-3] for i in ae.index]; q=(s/ae).replace([np.inf,-np.inf],np.nan).dropna(); print("sum of 4 quarterly EPS FY24 / annual EPS:",q.describe(percentiles=[.02,.05,.1,.5,.9,.95,.98]).round(3).to_dict(),(q.sub(1).abs()>.2).mean())
# core comparability on overlap
d=g["d"]; o=d.merge(w[["tk","q","core0","op","np","sales","other_income","interest"]],on=["tk","q"],suffixes=("","_r")); print("core NSE / core repo",(o.core/o.core0).replace([np.inf,-np.inf],np.nan).describe(percentiles=[.05,.25,.5,.75,.95]).round(3).to_dict(),"op ratio",(o.op/o.op_r).replace([np.inf,-np.inf],np.nan).describe(percentiles=[.05,.25,.5,.75,.95]).round(3).to_dict(), "dep/coreRepo",(o.dep/1e7/o.core0).replace([np.inf,-np.inf],np.nan).median())
o2=o[(o.core>0)|(o.core0>0)]; print("core sign disagree",(np.sign(o.core)!=np.sign(o.core0)).mean()); f=o[o.bank=="F"]; print("F op ratio",(f.op/f.op_r).describe().round(2).to_dict())
n=o.assign(n=o.q.dt.year*4+o.q.dt.month//3); k=n.merge(n.assign(n=n.n+4)[["tk","n","core","core0"]],on=["tk","n"],suffixes=("","4")); a,b=sg(k.core,k.core4),sg(k.core0,k.core04); print("core_yoy corr between sources",len(k),a.corr(b,method="spearman").round(3),"median abs",a.abs().median(),b.abs().median())
