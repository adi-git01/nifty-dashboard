# final EPS accuracy against filed EPS + NSE/repo hand checks
from pre import *
g=ns(); N=g["prep"](g["N"]); W=g["prep"](g["W"]); n=pd.concat(N.values()); w=pd.concat(W.values()); print("no EPS:",n.groupby("tk").e.apply(lambda s:s.isna().all())[lambda s:s].index.tolist()[:30],"rows",n.e.isna().mean().round(4),w.e.isna().mean().round(4))
n["n"]=n.q.dt.year*4+n.q.dt.month//3; m=n.merge(n.assign(n=n.n+4),on=["tk","n"],suffixes=("","4")); sg=lambda a,b:(a-b)/((a.abs()+b.abs())/2); ok=((m.shares_f/m.shares_f4-1).abs()<.005)&(m.eps_f.abs()>.5)&(m.eps_f4.abs()>.5); e=(sg(m.e,m.e4)-sg(m.eps_f,m.eps_f4)).abs()[ok]; print("eps_yoy vs filed n",len(e),"median",e.median().round(4),"p90",e.quantile(.9).round(3),">.2",(e>.2).mean().round(3),"flip",(np.sign(sg(m.e,m.e4))!=np.sign(sg(m.eps_f,m.eps_f4)))[ok].mean().round(3))
k=n.merge(w[["tk","q","e","ce","op","sales"]],on=["tk","q"],suffixes=("","_r")); 
for c in("e","ce","op","sales"): r=(k[c]/k[c+"_r"])[k.e_r.abs()>.5].replace([np.inf,-np.inf],np.nan).dropna(); print("same quarter NSE/repo",c,len(r),r.quantile([.05,.25,.5,.75,.95]).round(2).tolist(),"off>10%",((r-1).abs()>.1).mean().round(3))
