from lib import *
pd.set_option('display.width',240,'display.max_columns',99)
d=load(); hv=d.h.values; dc=pd.factorize(d.date,sort=True)[0]; L=d.L.values; lb=np.log(d.m_base.values); pr=d.prem.values; eg=d.eg.values; E=d.E_base.values;K=d.K.values;P=d.price.values
up=lambda lm:np.log(np.maximum(E*np.exp(lm)+K,1)/P)
V={'nochg':0*hv,'12%':np.log(1.12)*hv,'today':up(lb+pr),'c.5':up(lb+pr-.5*eg),'clip0-15':up(lb+pr-(eg-np.clip(eg,0,.15*hv))),'clip0-20':up(lb+pr-(eg-np.clip(eg,0,.2*hv))),'c.5 w.9':up(lb+.9*pr-.5*eg)}
t=pd.DataFrame({k:pd.Series(np.abs(L-v)).groupby([hv,dc]).median() for k,v in V.items()}); print(t.round(3)); print(pd.DataFrame({k:pd.Series(np.abs(L-v)).groupby(hv).median() for k,v in V.items()}).round(3))
print('mean abs',pd.DataFrame({k:pd.Series(np.abs(L-v)).groupby(hv).mean() for k,v in V.items()}).round(3))
print('date wins c.5 over today',[(t['c.5']<t['today']).loc[h].sum() for h in H],'over nochg',[(t['c.5']<t['nochg']).loc[h].sum() for h in H],'today over nochg',[(t['today']<t['nochg']).loc[h].sum() for h in H])
# interval score (80%): width + 2/a*miss ; OOF, sd = s_h * factor(group), factor pooled over horizons
fd=d.fold.values; z=1.2816; vt=d.type.replace({'Asset-heavy':'calm','Ordinary':'calm','Steady compounder':'calm','Lender':'calm'}).replace({'Cyclical / erratic':'wild','Commodity':'wild'}).values
KEY={'h':np.zeros(len(d),int).astype(str),'cap':d.cap.values,'type':d.type.values,'wild':vt,'cap x wild':(d.cap+'|'+vt).values,'u':pd.cut(d.u,[0,1.05,1.2,9]).astype(str).values}
def fitS(e,m,key):
    s={h:np.quantile(e[m&(hv==h)],.8)/z for h in H}; r=e/np.array([s[h] for h in hv]); f={g:np.quantile(r[m&(key==g)],.8)/z for g in np.unique(key)}; return s,f
for nm in('today','c.5'):
    e=np.abs(L-V[nm])
    for kn,key in KEY.items():
        sd=np.full(len(d),np.nan)
        for k in range(6):
            for q in range(5):
                te=(dc==k)&(fd==q); s,f=fitS(e,(dc!=k)&(fd!=q),key); sd[te]=[s[h]*f.get(g,1) for h,g in zip(hv[te],key[te])]
        w=z*sd; IS=pd.Series(2*w+10*np.maximum(e-w,0)); cov=pd.Series(e<=w); base=IS if kn=='h' else base
        print(nm,kn,'IS',IS.groupby(hv).mean().round(3).tolist(),'cov',cov.groupby(hv).mean().round(3).tolist(),'date wins vs h',int((IS.groupby([hv,dc]).mean()<base.groupby([hv,dc]).mean()).sum()),'/20')
    s,f=fitS(e,np.ones(len(d),bool),KEY['cap']); print(nm,'S',{k:round(v,3) for k,v in s.items()},'F cap',{k:round(v,3) for k,v in f.items()}, 'wild',{k:round(v,3) for k,v in fitS(e,np.ones(len(d),bool),vt)[1].items()})
