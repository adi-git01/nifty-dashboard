import io, contextlib, json
import analyse as Z; from analyse import *
X=pd.read_parquet(f"{D}/preds.parquet").set_index("pid"); C=pd.read_parquet(f"{D}/close.parquet").ffill(limit=10)
# --- variants of the forecast: same earnings path, different exit multiple
def fv(M_,k,mult,xc_on=True):
    h=M_.h.map({0.5:"0.5",1:"1",2:"2",3:"3"}); 
    return None
m=M.join(X[["lev0","eb0","nd","xc","ev","l1_base","l2_base","l3_base","fv0.5_base","fv1_base","fv2_base","fv3_base"]].rename(columns=lambda c:"x_"+c),on="pid")
lvl=m.lv_base; m["eb_h"]=np.where(m.x_ev,(m.fv_base+m.x_nd)/m.m_base,np.nan)
raw_l=m.set_index(["pid","h"]).index.map(lambda q: 0); L=X[["l0.5_base","l1_base","l2_base","l3_base"]]; raw_l=np.select([m.h==.5,m.h==1,m.h==2],[m.pid.map(L["l0.5_base"]),m.pid.map(L.l1_base),m.pid.map(L.l2_base)],m.pid.map(L.l3_base))
same=np.where(m.x_ev,m.eb_h*m.spot-m.x_nd,np.where(m.ident=="BFSI",raw_l*m.spot,raw_l/m.x_lev0*(m.price-m.x_xc)+m.x_xc)); m["same"]=np.where(same>0,same,np.nan)
m["fv_same"]=m.same; m["half"]=np.sqrt(m.fv_base*m.same)
m["t75"]=m.fv_base**.25*m.same**.75
var={"Engine as is":"fv_base","Halfway to today's multiple":"half","Today's multiple kept":"fv_same","Three-quarters today's":"t75"}
ok=m[m.fv_same.notna()]
def v(g): 
    o={"price unchanged":f(g.n0.median()),"price +12%/yr":f(g.n12.median())}
    for k,c in var.items(): e=np.log(g.p_h/g[c]); o[k]=f(e.abs().median()); o[k+" bias"]=f(e.median())
    return pd.Series(o)
if __name__=="__main__":
    print("== typical miss by variant"); print(ok.groupby("h").apply(v).round(0).T.to_string())
    print("3y by cohort"); print(ok[ok.h==3].groupby("date").apply(v).round(0)[["price unchanged","price +12%/yr"]+list(var)].to_string()); print(ok[ok.h==1].groupby("date").apply(v).round(0)[["price unchanged","price +12%/yr"]+list(var)].to_string())
    # rank skill of each: does upside rank future returns
    for k,c in var.items(): print(k,{h:round(np.mean([np.log(x[c]/x.price).corr(x.r,method="spearman") for _,x in ok[ok.h==h].groupby("date")]),3) for h in (1,2,3)})
    g=ok[ok.h.isin([1,3])]; print("earnings-path growth rank skill",{h:round(np.mean([(np.log(x.lv_base/x.x_lev0)).corr(x.bg,method="spearman") for _,x in ok[(ok.h==h)&(ok.x_lev0>0)].groupby("date")]),3) for h in (1,2,3)})
    # touched at any time in 3 years
    T=[]
    for r in M[M.h==3].itertuples():
        p=C[r.ticker+".NS"]; w=p[(p.index>r.date)&(p.index<=r.dt_h)].dropna(); T.append((r.date,r.price,w.max(),w.min(),r.fv_bear,r.fv_base,r.fv_bull))
    T=pd.DataFrame(T,columns="date p0 hi lo bear base bull".split()); A_=T[T.base>T.p0]; print("3y: base FV above price at start:",len(A_),"hit base sometime",(A_.hi>=A_.base).mean().round(3),"bull",(T[T.bull>T.p0].hi>=T[T.bull>T.p0].bull).mean().round(3)); rng=np.random.default_rng(0); T["rt"]=T.groupby("date",group_keys=False).apply(lambda g: pd.Series(rng.permutation((g.base/g.p0).values),index=g.index)); q_=T[T.rt>1]; print("placebo target hit:",((q_.hi/q_.p0)>=q_.rt).mean().round(3)); B_=T[T.base<T.p0]; print("base below price:",len(B_),"fell to base sometime",(B_.lo<=B_.base).mean().round(3), "bear below price fell to bear",(T[T.bear<T.p0].lo<=T[T.bear<T.p0].bear).mean().round(3))
    print("\nrating -> later"); R_=M.assign(rt=M.raw.str.replace("STRONG ","")); R_["ex"]=R_.r-R_.groupby(["date","h"]).r.transform("median"); print(R_.groupby(["rt","h"]).apply(lambda g: pd.Series(dict(n=len(g),px=f(g.r.median()),ex=f(g.ex.median()),up=100*(g.r>0).mean()))).round(0).unstack("h").to_string())
    print("\nexpected zone probs from engine"); from scipy.special import ndtr
    print("engine says bear/base/bull:",M.pb.mean().round(2),M.pm.mean().round(2),M.pu.mean().round(2))
    # real CAPM of regimes: cohort-average move
    print(M[M.h==1].groupby("date").apply(lambda g: pd.Series(dict(med_px=f(g.r.median()),med_biz=f(g.bg.median()),med_mult=f(g.mg.median()),rho=g.bg.corr(g.r,method="spearman"),rho_up=g.up.corr(g.r,method="spearman")))).round(2).to_string()); print(M[M.h==3].groupby("date").apply(lambda g: pd.Series(dict(med_px=f(g.r.median()),med_biz=f(g.bg.median()),med_mult=f(g.mg.median()),rho=g.bg.corr(g.r,method="spearman"),rho_up=g.up.corr(g.r,method="spearman")))).round(2).to_string())
