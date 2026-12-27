from q5 import *
print("switch threshold on mkt_b200 for the sector-rank term; 0 = never off")
for nm,d0,p,y in(("velocity r",v,"","r"),("engine S",e,"v_","S"),("engine r",e,"v_","r")):
    q=d0[d0.h.isin([.5,1,2])].reset_index(drop=True); R=(q.sec_r12_rank-.5); c=q[p+"eps_yoy"].clip(-1,1).fillna(0)
    for th in(0,.2,.28,.35,.45,.6):
        X=np.column_stack([R*(q.mkt_b200>=th)]); ok=R.notna(); f,cs,pr=cv(q,X,ok,y,True); s=score(q,pr,ok,y,y); print(nm,th,"coef",f.round(3),"gain",round(s.dmean.mean(),4),f"{(s.dmean>0).sum()}/{len(s)}","ic",round(s.ic.mean(),3),f"{(s.ic>0).sum()}/{len(s)}")
print("\nengine multiple vs today's by company earnings state"); print(e[e.h==1].groupby(["cs"]).B.describe().round(2)); print(e[e.h==1].groupby(["date","cs"]).B.median().unstack().round(2))
