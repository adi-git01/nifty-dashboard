from h import *
import sys
dt,mode=sys.argv[1],sys.argv[2]; P=pd.read_parquet(f"{B}/data/pred_{pd.Timestamp(dt):%Y%m%d}_{mode}.parquet"); smp=[t+".NS" for t in P.ticker.sample(150,random_state=5)]
M=make(smp); print(M.one((dt,mode))); X=M.LAST["X"].set_index("ticker"); W={"BALANCED":M.V.WEIGHTS["BALANCED"],"BACK":M.V.WEIGHTS["BACK"]}; print(W)
ctx=M.LAST["ctx"]; rows=[]
for t,r in M.RAW.items():
    k=t[:-3]
    if k not in X.index: continue
    x=X.loc[k]; w=W[r["weights"]]; rr=r["hurdle"]; dy=r["div_yield"]; g=r["scenario_inputs"].get("growth") or {}
    for s in("bear","base","bull"):
        pv=pvf=0
        for j,h in enumerate((1,2,3)):
            dv=sum((x.price*dy*((1+max(g.get(s,.05),0))**(q-1)))/((1+rr)**q) for q in range(1,h+1))
            fv=x[f"fv{h}_{s}"]; bv=r["snapshot"]["bvps"]
            pv+=w[j]*((fv-x.xc)/(1+rr)**h+dv); f2=max(fv,.5*bv if bv>0 else 1) if x.ev else fv-x.xc; pvf+=w[j]*(f2/(1+rr)**h+dv)
        pv+=x.xc; pvf+=x.xc; y3=x.price*(1+r["cagr"][s]-dy)**3
        rows.append(dict(t=k,s=s,ev=x.ev,ident=x.ident,pv=pv/r["blends"][s]-1,pvf=pvf/r["blends"][s]-1,y3=x[f"fv3_{s}"]/y3-1,w=r["weights"]))
R=pd.DataFrame(rows); print("n",R.t.nunique()); print("max|fv3/engine y3-1|",R.y3.abs().max()); print("rebuild w/o EV floor: max",R.pv.abs().max(),"n>0.1%",(R.pv.abs()>1e-3).sum(),"by ev",R[R.pv.abs()>1e-3].groupby(["ev","s"]).size().to_dict()); print("rebuild with .5*bvps floor: max",R.pvf.abs().max(), (R.pvf.abs()>1e-3).sum()); print(R[R.pvf.abs()>1e-3].head(10)); print(R.drop_duplicates("t").w.value_counts().to_dict())
