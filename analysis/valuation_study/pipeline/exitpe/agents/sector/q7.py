from lib import *
import sys
v=vel(); e=eng(); ST=["START_v3","CLEAN_STAGE2","SOFT_TRIM_50%","HARD_EXIT"]
v["egx"]=v.eg-v.groupby(["date","h"]).eg.transform("median"); e["egx"]=e.be2-e.groupby(["date","h"]).be2.transform("median")
def tab(d,keys,val,m=8,show=True):
    """one median per date (relative to that date's median stock), then average and count dates"""
    T=[]
    for k,z in d[d[val].notna()].groupby(["h"]+keys):
        w=z.groupby("date")[val].agg(["median","size"]); w=w[w["size"]>=m]
        if len(w): T.append([*k,int(w["size"].sum()),len(w),w["median"].mean(),w["median"].drop([c for c in COV if c in w.index]).mean(),f"{(w['median']>0).sum()}/{len(w)}"])
    print(f"-- {val}"); print(pd.DataFrame(T,columns=["h"]+keys+"n dates avg exCov pos".split()).round(3).to_string(index=False))
for nm,d,vals in(("VELOCITY",v,["rx","rrx","egx"]),("ENGINE",e,["rx","Sx","egx"])):
    y=d.groupby("date"); print("\n#######",nm); print(pd.crosstab(d[d.h==.5].date,d[d.h==.5].st_state).to_string()); print(y[["st_med_b200","mkt_b200"]].first().round(2).T.to_string())
    eps="eps_yoy" if nm=="VELOCITY" else "v_eps_yoy"; d["cs"]=np.select([d[eps]>=.3,d[eps]<0,d[eps].notna()],["boom","weak","flat"],"na")
    d["path"]=(d.st_from.astype(str).str[:9]+">"+d.st_state.astype(str).str[:9]).where(d.st_from.notna()&d.st_state.notna()); d["age"]=np.where(d.st_months>=6,"6m+","new")
    d["wash"]=np.where(d.st_med_b200<30,"washed",np.where(d.st_med_b200>=50,"healthy","middle"))
    print("\nQ1 state"); [tab(d,["st_state"],k) for k in vals]
    print("\nQ2 path (from>to)"); tab(d[d.path.notna()],["path"],"rx")
    print("\nQ3 state x company earnings"); tab(d[d.cs!="na"],["st_state","cs"],"rx"); tab(d[d.cs!="na"],["cs"],"rx")
    print("\nQ4 state x market washout"); tab(d,["wash","st_state"],"rx")
    print("\nstate x age"); tab(d[d.st_months.notna()],["st_state","age"],"rx")
    print("\nCYCLES: cycle group x state, x earnings"); tab(d[d.cyc.notna()],["cyc"],"rx",3); tab(d[d.cyc.notna()],["cyc"],vals[1],3); z=d[d.cyc.notna()&d.h.isin([1,2])]; tab(z,["cyc","st_state"],"rx",3); tab(z[z.cs!="na"],["cyc","cs"],"rx",3)
