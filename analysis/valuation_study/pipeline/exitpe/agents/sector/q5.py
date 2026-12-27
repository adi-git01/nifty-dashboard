from lib import *
v=vel(); e=eng()
def F(d,p=""):
    y=d[p+"eps_yoy"].astype(float); cy=d[p+"core_yoy"].astype(float); ac=d[p+"eps_accel"].astype(float); R12=d.sec_r12_rank-.5; ER=d.sec_core_rank-.5; r6=d.groupby(["date","h"]).sec_r6.rank(pct=True)-.5
    ok=y.notna()&R12.notna(); ok2=y.notna()&ER.notna(); c=y.clip(-1,1)
    D={}
    D["H1 hypothesis cells: up&boom, out&weak"]=(np.column_stack([(R12>=1/6)&(y>=.3),(R12<=-1/6)&(y<0)]),ok)
    D["H2 sector rank + co EPS"]=(np.column_stack([R12,c]),ok)
    D["H3 H2 + interaction"]=(np.column_stack([R12,c,R12*c]),ok)
    D["H4 co EPS only"]=(np.column_stack([c]),y.notna())
    D["H5 sector price rank only"]=(np.column_stack([R12]),R12.notna())
    D["H6 sector earnings rank + co EPS"]=(np.column_stack([ER,c]),ok2)
    D["H7 sector earnings accel + breadth"]=(np.column_stack([d.sec_core_accel.clip(-1,1),d.sec_pos-.5]),d.sec_core_accel.notna()&d.sec_pos.notna())
    D["H8 co core EPS + accel"]=(np.column_stack([cy.clip(-1,1),ac.clip(-1,1)]),cy.notna()&ac.notna())
    D["H9 out&weak only"]=(np.column_stack([(R12<=-1/6)&(y<0)]),ok)
    st=d.st_state; so=st.notna(); on=(d.mkt_b200>=.28).values.astype(float); fr=d.st_from.astype(str)
    D["S1 START, HARD"]=(np.column_stack([st=="START_v3",st=="HARD_EXIT"]),so)
    D["S2 START, long CLEAN, HARD"]=(np.column_stack([st=="START_v3",(st=="CLEAN_STAGE2")&(d.st_months>=6),st=="HARD_EXIT"]),so)
    D["S3 START, HARD(switch)"]=(np.column_stack([st=="START_v3",(st=="HARD_EXIT")*on]),so)
    D["S4 START, HARD(switch), co EPS"]=(np.column_stack([st=="START_v3",(st=="HARD_EXIT")*on,c]),so&y.notna())
    D["S5 H2 with switch on sector rank"]=(np.column_stack([R12*on,c]),ok)
    D["S6 H2 switch + START"]=(np.column_stack([R12*on,c,st=="START_v3"]),ok&so)
    return D
def ols(X,y,w):
    s=np.sqrt(w)[:,None]; return np.linalg.lstsq(X*s,y*s[:,0],rcond=None)[0]
def cv(d,X,ok,ycol,purge):
    """fit on other dates AND other company folds; demeaned within date, so only the cross-section is learnt"""
    y=(d[ycol]-d.groupby(["date","h"])[ycol].transform("median")).clip(-1.5,1.5); X=X.astype(float); use=ok&y.notna(); Xd=X.copy()
    k=d.date.astype(str)+d.h.astype(str); M=pd.DataFrame(X,index=d.index).where(use); Xd=(M-M.groupby(k).transform("mean")).values; yd=(y.where(use)-y.where(use).groupby(k).transform("mean")).values
    w=1/use.groupby(k).transform("sum").clip(lower=1).values; u=use.values; full=ols(Xd[u],yd[u],w[u]); pr=np.full(len(d),0.); cs=[]
    off=pd.to_timedelta(d.h*365,unit="D"); end=d.date+off
    for (dt,h),_ in d[use].groupby(["date","h"]):
        te=((d.date==dt)&(d.h==h)).values; e1=dt+pd.Timedelta(days=int(h*365)); far=((end<=dt+pd.Timedelta(days=5))|(d.date>=e1-pd.Timedelta(days=5))).values   # training windows never overlap the tested window
        for f in range(5):
            tr=u&far&(d.fold!=f).values; T=te&(d.fold==f).values&u
            if tr.sum()<150 or not T.any(): continue
            b=ols(Xd[tr],yd[tr],w[tr]); cs.append(b); pr[T]=X[T]@b
    if not cs: cs=[full]
    return full,np.array(cs),pr
def score(d,pr,ok,ycol,base):
    """per date x horizon: gain in median abs log error vs adj=0, rank corr"""
    o=[]
    for (h,dt),k in d.assign(p=pr,ok=ok).groupby(["h","date"]):
        k=k[k.ok&k[base].notna()]
        if len(k)<30 or k.p.abs().sum()==0: continue
        o.append((h,dt,len(k),(k[base]).abs().median()-(k[base]-k.p).abs().median(),(k[base]).abs().mean()-(k[base]-k.p).abs().mean(),k.p.rank().corr(k[base].rank())))
    return pd.DataFrame(o,columns="h date n dmed dmean ic".split())
if __name__=="__main__":
 for nm,d0,p,ycol in(("ENGINE target ln(mstar/m0): baseline = keep today's multiple",e,"v_","S"),("ENGINE target ln(mstar/m_base): baseline = engine multiple",e,"v_","L"),("ENGINE target price change: baseline = no price change",e,"v_","r"),("VELOCITY target price change: baseline = no price change",v,"","r"),("VELOCITY target P/E change: baseline = today's P/E",v,"","rerate")):
  for lab,q in(("ALL",d0),("EXCOVID",d0[~d0.date.isin(COV)])):
    q=q[q.h.isin([.5,1,2])].reset_index(drop=True); T=[]
    for n,(X,ok) in F(q,p).items():
        full,cs,pr=cv(q,X,ok,ycol,purge=(p=="")); s=score(q,pr,ok,ycol,ycol)
        if not len(s): T.append([n]); continue
        T.append([n,int(ok.sum()),np.round(full,3).tolist(),(np.round(cs.min(0),2).tolist(),np.round(cs.max(0),2).tolist()),s.dmed.mean(),s.dmean.mean(),f"{(s.dmean>0).sum()}/{len(s)}",s.ic.mean(),f"{(s.ic>0).sum()}/{len(s)}"]+[s[s.h==h].ic.mean() for h in(.5,1,2)])
    print("\n##",nm,lab); print(pd.DataFrame(T,columns="form n coef cv_range gain_med gain_mean cells+ ic ic+ ic6m ic1y ic2y".split()[:max(map(len,T))]).round(3).to_string(index=False))
# plain three-way fair-value error table
print("\nmedian |ln(actual price / estimate)|"); y=e[e.h>=1]; f=lambda c:np.log(y.p_h/c).abs()
print(pd.DataFrame(dict(engine=f(y.fv_base),todays_mult=f(y.fv_now),flat=y.r.abs())).groupby([y.h,y.date]).median().round(3))
