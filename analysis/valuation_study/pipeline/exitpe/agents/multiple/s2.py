from lib import *
pd.set_option('display.width',200,'display.max_columns',99,'display.max_rows',200)
d=load(); t=d[d.mstar>0].copy(); t['fut']=np.log(t.mstar/t.m_base)
print('conv check: own/peer basis P/E: spot*conv vs m0',np.log(d.spot*d.ttm_eps/d.lev0/d.m0)[d.kind=='P/E'].describe().round(3).to_dict()); print('P/B spot/m0',np.log(d.spot/d.m0)[d.kind=='P/B'].describe().round(3).to_dict())
rng=np.random.default_rng(0)
def pers(g):
    D=pd.get_dummies(g.date).astype(float).values; return lad(np.c_[g.prem.values,D],g.fut.values)[0]
print('PERSISTENCE (median reg, date effects): slope, ticker bootstrap CI')
for h in H:
    g=t[t.h==h]; b=pers(g); tk=g.ticker.unique(); idx=g.groupby('ticker').indices; bs=[]
    for _ in range(40): bs.append(pers(g.iloc[np.concatenate([idx[k] for k in rng.choice(tk,len(tk))])]))
    bd={str(k.date()):round(lad(np.c_[q.prem,np.ones(len(q))],q.fut.values)[0],2) for k,q in g.groupby('date')}
    bk={k:round(pers(q),2) for k,q in g.groupby('kind')}; bs2={k:round(pers(q),2) for k,q in g.groupby(np.where(g.prem>0,'premium','discount'))}
    bt={k:round(pers(q),2) for k,q in g.groupby('type')}; bc={k:round(pers(q),2) for k,q in g.groupby('cap') if len(q)>60}
    w=g[g.prem.abs()<1.2]
    print(h,round(b,3),np.percentile(bs,[5,95]).round(2),'|prem|<1.2:',round(pers(w),3),'OLS',round(np.polyfit(w.prem-w.groupby('date').prem.transform('mean'),w.fut-w.groupby('date').fut.transform('mean'),1)[0],3),bd,bk,bs2,bt,bc)
print('multivariate within-date LAD of L (log return) on: eg, prem  => b_eg, b_prem (w=1+b_prem)')
for h in H:
    g=d[d.h==h]; D=pd.get_dummies(g.date).astype(float).values; e=g.eg.clip(-1,1);p=g.prem.clip(-1.5,1.5)
    b=lad(np.c_[e,p,D],g.L.values); bd=[lad(np.c_[q.eg.clip(-1,1),q.prem.clip(-1.5,1.5),np.ones(len(q))],q.L.values)[:2].round(2).tolist() for _,q in g.groupby('date')]; print(h,b[:2].round(3),bd)
