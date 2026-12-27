import pandas as pd, numpy as np, json, warnings; warnings.filterwarnings("ignore")
D="data"; Y=pd.read_parquet(f"{D}/scored.parquet"); pd.set_option("display.width",220); pd.set_option("display.max_columns",40)
raw=len(Y); Y=Y[Y.ok_data]; print("rows",raw,"after share-count filter",len(Y)); Y=Y[Y.gates]; print("after engine's own sanity gate",len(Y))
Y=Y[~Y.jump]; print("after dropping unadjusted price jumps",len(Y)); print("no price at horizon:",Y.delist.sum()); Y=Y[~Y.delist]
print("base fair value wiped out by debt (floored at Rs 1):",(Y.fv_base<=1).sum()); Y=Y[Y.fv_base>1]; Y["fv_bear"]=Y.fv_bear.clip(lower=1)
ln=np.log; Y["r"]=ln(Y.p_h/Y.price); Y["up"]=ln(Y.fv_base/Y.price); Y["err"]=ln(Y.p_h/Y.fv_base); Y["ae"]=Y.err.abs(); Y["n0"]=Y.r.abs(); Y["n12"]=(Y.r-Y.h*ln(1.12)).abs()
Y["be"]=np.where((Y.e_h>0)&(Y.lv_base>0),ln(Y.e_h.clip(lower=1e-9)/Y.lv_base.clip(lower=1e-9)),np.nan); Y["bg"]=np.where((Y.g_h>0)&(Y.g_0>0),ln(Y.g_h.clip(lower=1e-9)/Y.g_0),np.nan); Y["gr"]=np.where(Y.g_0>0,Y.g_h/Y.g_0,np.nan); Y["me"]=Y.err-Y.be; Y["mg"]=Y.r-Y.bg
Y["m"]=Y["mode"]; # main sample: annual-mode Sep cohorts 2017-23 + Covid + the real-quarterly cohorts (2024 annual run is only a cross-check)
M=Y[~((Y.m=="A")&(Y.date==pd.Timestamp("2024-09-01")))].copy(); M["coh"]=M.date.dt.strftime("%b-%y"); order=[d.strftime("%b-%y") for d in sorted(M.date.unique())]
f=lambda x: (np.exp(x)-1)*100
def acc(g): return pd.Series(dict(n=len(g),price_vs_base=f(g.err.median()),miss=f(g.ae.median()),miss_flat=f(g.n0.median()),miss_12=f(g.n12.median()),in25=100*(g.ae<ln(1.25)).mean(),in80=100*g.pit.between(.1,.9).mean(),beats_flat=100*(g.ae<g.n0).mean(),px=f(g.r.median()),fv_vs_px=f(g.up.median())))
Z=["below bear","bear","base","bull","above bull"]
zs=lambda g,c="zone": (g[c].value_counts(normalize=True).reindex(Z).fillna(0)*100)
if __name__=="__main__":
    print("\n== accuracy by horizon"); print(M.groupby("h").apply(acc).round(1).to_string())
    print("\n== price zone by horizon"); print(M.groupby("h").apply(zs).round(1).to_string())
    B=M[M.bzone!="NA"]; print("\n== business zone by horizon (EPS / book)"); print(B[(B.h>=1)].groupby("h").apply(lambda g: zs(g,"bzone")).round(1).assign(n=B[B.h>=1].groupby("h").size()).to_string())
    print("\n== by cohort"); 
    for h in (1,3): print(h); print(M[M.h==h].groupby("date").apply(lambda g: pd.concat([acc(g),zs(g)])).round(0).to_string())
    for c in ("type","cap","ident"):
        for h in (1,3): print("\n==",c,h); print(M[M.h==h].groupby(c).apply(lambda g: pd.concat([acc(g)[["n","price_vs_base","miss","miss_flat","in25","in80","px"]],zs(g)])).round(0).to_string())
    print("\n== business vs price"); out=[]
    for h in (0.5,1,2,3):
        g=M[(M.h==h)&M.gr.notna()]; w=[(len(x),x.gr.corr(x.r,method="spearman"),x.up.corr(x.r,method="spearman"),x.be.corr(x.err,method="spearman"),x.r.corr(x.mg,method="spearman")) for _,x in g.groupby("date") if len(x)>50]; w=np.array(w)
        dm=g.assign(**{k:g[k]-g.groupby("date")[k].transform("median") for k in("r","bg","err","be","me","mg")}); c=lambda s: s.clip(*s.quantile([.01,.99])); e,b,m_=c(dm.err),c(dm.be),c(dm.me); vs=e.cov(b)/(e.cov(b)+e.cov(m_)); r,bg,mg=c(dm.r),c(dm.bg),c(dm.mg)
        out.append(dict(h=h,n=len(g),cohorts=len(w),rho_biz_price=np.average(w[:,1],weights=w[:,0]),lo=w[:,1].min(),hi=w[:,1].max(),rho_upside_ret=np.average(w[:,2],weights=w[:,0]),ulo=w[:,2].min(),uhi=w[:,2].max(),rho_err=np.average(w[:,3],weights=w[:,0]),ret_vs_mult=np.average(w[:,4],weights=w[:,0]),err_from_earn=vs*100,ret_from_earn=100*r.cov(bg)/(r.cov(bg)+r.cov(mg)),biz_err=f(g.be.median()),biz_miss=f(g.be.abs().median()),mult_err=f(g.me.median()),med_biz_growth=f(g.bg.median())))
    print(pd.DataFrame(out).round(2).to_string())
    # placebo: shuffle business outcomes inside each cohort
    rng=np.random.default_rng(1); pl=[]
    for h in (1,2,3):
        g=M[(M.h==h)&M.be.notna()].copy(); g["act"]=g.be+0; g["ab"]=g.be+ln(g.lv_base); 
        def stat(z): 
            q=z.assign(e=z.err-z.groupby("date").err.transform("median"),b=z.be-z.groupby("date").be.transform("median")); e=q.e.clip(*q.e.quantile([.01,.99])); b=q.b.clip(*q.b.quantile([.01,.99])); return z.groupby("date").apply(lambda x:x.be.corr(x.err,method="spearman")).mean(),100*e.cov(b)/e.var()
        r0=stat(g); G=ln((g.lv_base)); g["gact"]=g.be+ln(g.lv_base/g.e0.where(g.e0>0)); z=g.copy(); z["gs"]=z.groupby("date").gact.transform(lambda s: rng.permutation(s.values)); z["be"]=z.gs-ln(z.lv_base/z.e0.where(z.e0>0)); r1=stat(z.dropna(subset=["be"])); pl.append((h,*r0,*r1))
    print("\n== share of forecast miss from the business, with shuffled placebo"); print(pd.DataFrame(pl,columns="h rho share_pct placebo_rho placebo_share".split()).round(2).to_string())
    print("\n== caps on 2021+ cohorts"); print(M[(M.date>="2021-06")&M.h.isin([1,3])].groupby(["h","cap"]).apply(acc).round(0).to_string())
    print("\n== business zone -> price zone (row %), 1y and 3y")
    for h in(1,3): g=B[B.h==h]; print(h); print((pd.crosstab(g.bzone,g.zone,normalize="index").reindex(Z)[Z]*100).round(0).assign(n=g.bzone.value_counts(),med_px=f(g.groupby("bzone").r.median())).to_string())
    print("\n== upside buckets (base FV at 1y vs price)"); 
    U=M.merge(M[M.h==1][["pid","up"]].rename(columns={"up":"u1"}),on="pid",how="left"); U["b"]=pd.cut(np.exp(U.u1)-1,[-1,-.5,-.25,0,.25,9e9],labels=["FV<50% of px","-50..-25","-25..0","0..+25",">+25"]); U["ex"]=U.r-U.groupby(["date","h"]).r.transform("median")
    print(U.groupby(["b","h"]).apply(lambda g: pd.Series(dict(n=len(g),px=f(g.r.median()),vs_typical=f(g.ex.median()),up=100*(g.r>0).mean(),err=f(g.err.median())))).round(0).unstack("h").to_string())
    print("\n== annual-input vs real-quarterly engine, Sep 2024"); print(Y[Y.date==pd.Timestamp("2024-09-01")].groupby(["m","h"]).apply(acc).round(1).to_string())
