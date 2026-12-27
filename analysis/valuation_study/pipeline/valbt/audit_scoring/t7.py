from load import *
Y=pd.read_parquet("sb/scored.parquet"); X=pd.read_parquet("sb/preds.parquet").set_index("pid"); ln=np.log
f=lambda x:(np.exp(x)-1)*100
Y=Y.join(X[["ev","nd","xc","eb0"]].rename(columns=lambda c:"x_"+c),on="pid")
# 5 filters
Y["r"]=ln(Y.p_h/Y.price)
print("FILTERS rows h=1/3 by cohort"); 
for h in (1,3):
    g=Y[Y.h==h]; o=[]
    for d,x in g.groupby("date"):
        a=x.ok_data; b=a&x.gates; c=b&~x.jump; e=c&~x.delist
        o.append(dict(d=d.date(),n=len(x),share_fail=(~a).sum(),gate_fail=(a&~x.gates).sum(),jump=(b&x.jump).sum(),delist=(c&x.delist).sum(),kept=e.sum(),r_kept=f(x.r[e].median()),r_share=f(x.r[~a].median()),r_gate=f(x.r[a&~x.gates].median()),r_jump=f(x.r[b&x.jump].median())))
    print(h); print(pd.DataFrame(o).round(0).to_string())
g=Y[Y.h==1]; print("gate fail by type",pd.crosstab(g.type,g.gates,normalize="index").round(2).to_dict()[False], pd.crosstab(g.x_ev,g.gates).to_dict())
gf=g[~g.gates&g.ok_data]; print("gate fail ratio l1/lev0", (gf.lv_base/gf.lev0).describe().round(2).to_dict(), "FV/px", (gf.fv_base/gf.price).median(), "kept", (g[g.gates].fv_base/g[g.gates].price).median())
K=Y[Y.ok_data&Y.gates&~Y.jump&~Y.delist&~((Y.date=="2024-09-01")&(Y["mode"]=="A"))].copy()
K["be"]=np.where((K.e_h>0)&(K.lv_base>0),ln(K.e_h.clip(lower=1e-9)/K.lv_base.clip(lower=1e-9)),np.nan); K["bg"]=np.where((K.e_h>0)&(K.e0>0),ln(K.e_h.clip(lower=1e-9)/K.e0),np.nan)
K["err"]=ln(K.p_h/K.fv_base.clip(lower=1e-6)); K["off"]=ln(K.e0/K.lev0.where(K.lev0>0)); K["g1"]=ln(K.lv_base/K.lev0.where(K.lev0>0)); K["g1r"]=ln(K.lv_base/K.e0)
K["trk"]=np.where(K.x_ev,"EV",K.ident)
print("\nreported/clean base offset, engine growth vs lev0 & vs reported, actual"); print(K[K.h>=1].groupby(["trk","h"]).apply(lambda g: pd.Series(dict(n=len(g),rep_vs_clean=f(g.off.median()),eng_g_clean=f(g.g1.median()),eng_g_rep=f(g.g1r.median()),act_g=f(g.bg.median()),be=f(g.be.median()),off_iqr=f(g.off.quantile(.75))-f(g.off.quantile(.25)),neg_eh=100*(g.e_h<=0).mean(),na_eh=100*g.e_h.isna().mean()))).round(1).to_string())
print("\nfv floors: fv_base<=1.0001 EV", K[K.x_ev&(K.fv_base<=1.0001)].groupby("h").size().to_dict(),"bear floor",K[K.x_ev&(K.fv_bear<=1.0001)].groupby("h").size().to_dict(),"n EV",K[K.x_ev].groupby("h").size().to_dict())
b=K[K.e_h.notna()]
Z=["below bear","bear","base","bull","above bull"]
print(pd.crosstab([b.h,b.trk],b.bzone,normalize="index").reindex(columns=Z).mul(100).round(0).to_string())
# neg eps
print("\nneg later EPS rows"); 
for h in (1,2,3):
    x=K[(K.h==h)&K.e_h.notna()]; n=x.e_h<=0; w=[(len(z), z.bg.corr(z.r,method="spearman"), (z.e_h/z.e0).corr(z.r,method="spearman")) for _,z in x.groupby("date")]; w=np.array(w)
    print(h,len(x),"neg",n.sum(),"px neg",f(x.r[n].median()),"px pos",f(x.r[~n].median()),"rho excl/incl neg",np.average(w[:,1],weights=w[:,0]).round(3),np.average(w[:,2],weights=w[:,0]).round(3), "median bg excl", f(x.bg.median()), "incl", ((x.e_h/x.e0).median()-1)*100)
