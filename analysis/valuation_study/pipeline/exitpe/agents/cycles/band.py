from lib import *
Hs=(.5,1,2,3); Z=1.2816; CF={"Large":.75,"Mid":.92,"Small":1.21,"Micro":1.21}; SK=dict(zip(Hs,(.32,.52,.77,.82)))
d=pd.read_parquet(O+"/train/engine_train.parquet").reset_index(drop=True); d["ae"]=(np.log(d.p_h)-np.log(np.maximum(d.E_base*d.m0+d.K,1))).abs(); d["cf"]=d.cap.map(CF).fillna(1.); c=d[d.cyc.notna()]
for n,cf in(("one width",False),("cap scaled",True)):
    for h in Hs:
        x=c[c.h==h]; w=x.cf if cf else pd.Series(1.,index=x.index); z=x.ae/w; cov=pd.Series(np.nan,index=x.index); wd=cov.copy()
        for (g,dt),j in x.groupby(["cyc","date"]).groups.items():
            tr=z[(x.cyc!=g)&(x.date!=dt)]
            if len(tr)>20: s=tr.quantile(.8); cov[j]=(z[j]<=s).astype(float); wd[j]=s*w[j]
        print(n,h,"rows",len(x),"sd all-cycle",round(z.quantile(.8)/Z,3),"| held-out cover",round(cov.mean(),3),"width",round(wd.mean(),2),"| other agent's table covers",round((x.ae<=Z*SK[h]*x.cf).mean(),3), "| by date",cov.groupby(x.date.dt.strftime("%y%m")).mean().round(2).to_dict())
