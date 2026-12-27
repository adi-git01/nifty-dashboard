from lib import *
import sys,warnings; from scipy.optimize import minimize
warnings.filterwarnings('ignore')
pd.set_option('display.width',240,'display.max_columns',99,'display.max_rows',300)
d=load(); d['lb']=np.log(d.m_base); d['l0']=np.log(d.m0)
for c in('own','peer'): d['a_'+c]=d['a_'+c].fillna(0).clip(-1.5,1.5)
T=sorted(d.type.unique()); C=['Large','Mid','Small','Micro']; Ty=d.type.map({t:i for i,t in enumerate(T)}).values; Cy=d.cap.map({t:i for i,t in enumerate(C)}).values
rk=lambda c:(d[c]-d[c].median()).fillna(0)/(d[c].quantile(.75)-d[c].quantile(.25))/1.35
d['zq']=rk('roce_med').clip(-2,2); d['zg']=rk('g_base').clip(-2,2); V={c:d[c].values for c in d.columns}
# variant: (n params, x0, fn(theta, idx)->ln mult)
lb,l0,pr,eg=V['lb'],V['l0'],V['prem'],V['eg']; hv=V['h']
def f_blend(t,i): return lb[i]+t[0]*pr[i]
VAR={
 'blend w_h':([.9],f_blend),
 'blend+own anchor':([.9,0],lambda t,i:lb[i]+t[0]*pr[i]+(1-t[0])*t[1]*V['a_own'][i]),
 'blend+peer anchor':([.9,0],lambda t,i:lb[i]+t[0]*pr[i]+(1-t[0])*t[1]*V['a_peer'][i]),
 'own/peer mix anchor':([.9,.5,.5],lambda t,i:lb[i]+t[0]*pr[i]+(1-t[0])*(t[1]*V['a_own'][i]+t[2]*V['a_peer'][i])),
 'asym premium/discount':([.9,.9],lambda t,i:lb[i]+np.where(pr[i]>0,t[0],t[1])*pr[i]),
 'w by type':([.9]*len(T),lambda t,i:lb[i]+np.asarray(t)[Ty[i]]*pr[i]),
 'w by cap':([.9]*4,lambda t,i:lb[i]+np.asarray(t)[Cy[i]]*pr[i]),
 'w by roce+growth':([.9,0,0],lambda t,i:lb[i]+(t[0]+t[1]*V['zq'][i]+t[2]*V['zg'][i])*pr[i]),
 'blend + growth give-back c':([.9,.3],lambda t,i:lb[i]+t[0]*pr[i]-t[1]*eg[i]),
 'today mult, give-back c only':([.3],lambda t,i:l0[i]-t[0]*eg[i]),
 'LEVEL blend+intercept':([.9,0],lambda t,i:lb[i]+t[0]*pr[i]+t[1]),
 'LEVEL give-back+intercept':([.3,0],lambda t,i:l0[i]-t[0]*eg[i]+t[1]),
}
E_,K_,P_,L_=V['E_base'],V['K'],V['price'],V['L']; dc=pd.factorize(d.date)[0]
def up(lm,i): return np.log(np.maximum(E_[i]*np.exp(np.clip(lm,-8,9))+K_[i],1)/P_[i])
def loss(t,f,i,free):
    x=L_[i]-up(f(t,i),i)
    if free:
        for k in np.unique(dc[i]): s=dc[i]==k; x=x.copy(); x[s]-=np.median(x[s])
    return np.abs(x).mean()
def fit(x0,f,i,free):
    if len(x0)==1:
        g=np.arange(-.2,1.41,.05); v=[loss([a],f,i,free) for a in g]; a=g[int(np.argmin(v))]; g=a+np.arange(-.04,.041,.01); return [g[int(np.argmin([loss([b],f,i,free) for b in g]))]]
    r=minimize(loss,x0,args=(f,i,free),method='Powell',options=dict(xtol=.01,ftol=1e-4,maxiter=8)); return np.atleast_1d(r.x)
free=len(sys.argv)>1 and sys.argv[1]=='free'
fd=d.fold.values; O={}; PAR={}
for n,(x0,f) in VAR.items():
    if free and 'LEVEL' in n: continue
    o=np.full(len(d),np.nan)
    for h in H:
        a=hv==h; ds=np.unique(dc[a]); PAR[n,h]=np.round(fit(x0,f,np.where(a)[0],free),2)
        for k in ds:
            for z in range(5):
                t=fit(x0,f,np.where(a&(dc!=k)&(fd!=z))[0],free); j=np.where(a&(dc==k)&(fd==z))[0]; o[j]=up(f(t,j),j)
    O[n]=o; print(n,{h:PAR[n,h].tolist() for h in H},flush=True)
# half-life, one parameter for all horizons
g=np.array([.5,1,2,3,4,6,8,12,20,40,1e6]); fh=lambda hl,i:lb[i]+2**(-hv[i]/hl)*pr[i]
def fhl(i): v=[np.mean([loss(None,lambda t,j:fh(hl,j),i[hv[i]==h],free) for h in H if (hv[i]==h).any()]) for hl in g]; return g[int(np.argmin(v))],np.round(v,4)
print('half-life',fhl(np.arange(len(d)))); o=np.full(len(d),np.nan)
for k in np.unique(dc):
    for z in range(5): hl=fhl(np.where((dc!=k)&(fd!=z))[0])[0]; j=np.where((dc==k)&(fd==z))[0]; o[j]=up(fh(hl,j),j)
O['half-life']=o; al=np.arange(len(d))
B={'engine':up(lb,al),'no change':np.zeros(len(d)),'12%/yr':np.log(1.12)*hv,'hurdle/yr':np.log(1+V['hurdle'])*hv,'today mult':up(l0,al)}
A={**B,**O}; pd.DataFrame(A).assign(pid=d.pid,h=d.h).to_parquet('oof_%s.parquet'%('free' if free else 'raw'))
r=[]
for n,o in A.items():
    e=pd.Series(np.abs(L_-o)); m=e.groupby(hv).median(); md=e.groupby([hv,dc]).median(); m0=pd.Series(np.abs(L_)).groupby([hv,dc]).median(); m1=pd.Series(np.abs(L_-B['12%/yr'])).groupby([hv,dc]).median()
    s=spear(d,o).groupby('h').mean(); eqd=md.groupby(level=0).mean()
    r.append([n]+m.round(3).tolist()+['|']+eqd.round(3).tolist()+['|']+[f'{(md[h]<m0[h]-1e-9).sum()}/{(md[h]<m1[h]-1e-9).sum()} of {len(md[h])}' for h in H]+s.round(3).tolist())
print(pd.DataFrame(r,columns=['var','m.5','m1','m2','m3','|','dt.5','dt1','dt2','dt3','|','win nochg/12%_.5','_1','_2','_3','ic.5','ic1','ic2','ic3']).to_string())
