from lib import *
d=load(); hv=d.h.values; dc=pd.factorize(d.date)[0]; L=d.L.values; lb=np.log(d.m_base.values); pr=d.prem.values; eg=d.eg.values; E=d.E_base.values;K=d.K.values;P=d.price.values
up=lambda lm:np.log(np.maximum(E*np.exp(lm)+K,1)/P)
def rep(o,L=L):
    e=pd.Series(np.abs(L-o)); a=e.groupby(hv).median(); b=e.groupby([hv,dc]).median().groupby(level=0).mean(); return a.round(3).tolist()+b.round(3).tolist()
print('FIXED (unfitted) w, c=0'); 
for w in(0,.25,.5,.75,.85,.9,1,1.1): print(w,rep(up(lb+w*pr)),'ic',spear(d,up(lb+w*pr)).groupby('h').mean().round(3).tolist())
print('FIXED c, w=1')
for c in(0,.25,.5,.75,1): print(c,rep(up(lb+pr-c*eg)))
print('drift only g/yr'); 
for g in(0,.04,.06,.08,.1,.12,.15): print(g,rep(np.log(1+g)*hv))
# paired bootstrap by ticker: difference of median miss versus no change and 12%
rng=np.random.default_rng(1); tk=d.ticker.unique(); ix=d.groupby('ticker').indices
C={'today':up(lb+pr),'half giveback':up(lb+pr-.5*eg),'nochg':0*hv,'12%':np.log(1.12)*hv,'w=.9':up(lb+.9*pr)}
BS=[]
for _ in range(300):
    j=np.concatenate([ix[k] for k in rng.choice(tk,len(tk))]); BS.append([[np.median(np.abs(L[j]-o[j])[hv[j]==h]) for h in H] for o in C.values()])
BS=np.array(BS); n=list(C)
for a,b in(('today','nochg'),('half giveback','nochg'),('today','12%'),('half giveback','12%'),('w=.9','today'),('half giveback','today')):
    q=np.percentile(BS[:,n.index(a)]-BS[:,n.index(b)],[5,50,95],axis=0).round(3); print(a,'-',b,dict(zip(H,q.T.tolist())))
# placebo: shuffle later returns within date x horizon
gr=pd.Series(range(len(d))).groupby([hv,dc]).indices
def shuf():
    j=np.arange(len(d))
    for v in gr.values(): j[v]=rng.permutation(v)
    return L[j]
W=np.arange(0,1.41,.05); CC=np.arange(-.5,1.6,.1); Uw=[up(lb+w*pr) for w in W]; Uc=[up(lb+pr-c*eg) for c in CC]
def dm(x): 
    x=x.copy()
    for v in gr.values(): x[v]-=np.median(x[v])
    return x
def best(U,L): M=np.array([[np.abs(dm(L-u))[hv==h].mean() for h in H] for u in U]); return M.argmin(0)
print('REAL best w',W[best(Uw,L)],'c',CC[best(Uc,L)],'engine miss',rep(up(lb))[:4],'ic',spear(d,up(lb)).groupby('h').mean().round(3).tolist())
R=[]
for _ in range(60):
    y=shuf(); q=d.copy(); q['L']=y; R.append(np.r_[W[best(Uw,y)],CC[best(Uc,y)],rep(up(lb),y)[:4],rep(up(lb+pr),y)[:4],spear(q,up(lb)).groupby('h').mean(),spear(q,up(lb+pr)).groupby('h').mean()])
R=np.array(R); 
for i,nm in enumerate(('best w','best c','engine miss','today miss','ic engine','ic today')): print('PLACEBO',nm,'mean',R[:,4*i:4*i+4].mean(0).round(3),'p5',np.percentile(R[:,4*i:4*i+4],5,axis=0).round(3),'p95',np.percentile(R[:,4*i:4*i+4],95,axis=0).round(3))
# bands: leave-one-date+fold out
fd=d.fold.values
for nm,o in(('today',C['today']),('half',C['half giveback'])):
    e=np.abs(L-o); S={h:np.quantile(e[hv==h],.8)/1.2816 for h in H}; print(nm,'full s_h',{k:round(v,3) for k,v in S.items()},'by date',{h:[round(np.quantile(e[(hv==h)&(dc==k)],.8)/1.2816,2) for k in np.unique(dc[hv==h])] for h in H})
    eq={h:np.mean([np.quantile(e[(hv==h)&(dc==k)],.8)/1.2816 for k in np.unique(dc[hv==h])]) for h in H}; print(' date-equal',{k:round(v,3) for k,v in eq.items()})
    for lab,key in(('h',np.zeros(len(d),int)),('h x type',pd.factorize(d.type)[0]),('h x cap',pd.factorize(d.cap)[0]),('h x u',pd.qcut(d.u,3,labels=False,duplicates='drop').values)):
        cov=np.full(len(d),np.nan)
        for h in H:
            for k in np.unique(dc[hv==h]):
                for z in range(5):
                    for g in np.unique(key):
                        tr=(hv==h)&(dc!=k)&(fd!=z)&(key==g); te=(hv==h)&(dc==k)&(fd==z)&(key==g)
                        if te.any(): cov[te]=e[te]<=np.quantile(e[tr if tr.sum()>30 else (hv==h)&(dc!=k)&(fd!=z)],.8)
        c=pd.Series(cov); g1=c[hv==1].groupby(key[hv==1]).mean().round(2).tolist(); t1=c[hv==1].groupby(d.type[hv==1].values).mean().round(2).to_dict(); print(' ',lab,'cov',c.groupby(hv).mean().round(3).tolist(),'by date',c.groupby([hv,dc]).mean().round(2).groupby(level=0).apply(list).to_dict(),t1)
    for ky in('type','cap'): print({k:[round(np.quantile(e[(hv==h)&(d[ky]==k)],.8)/1.2816,2) for h in H if ((hv==h)&(d[ky]==k)).sum()>30] for k in d[ky].unique()})
en=np.maximum(d.fv_bear,1),d.fv_bull; ins=pd.Series((d.p_h>=en[0])&(d.p_h<=en[1])); print('engine bear-bull range contains price',ins.groupby(hv).mean().round(3).tolist())
