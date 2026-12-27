import pandas as pd,numpy as np
pd.set_option('display.width',220,'display.max_columns',99,'display.max_rows',200)
d=pd.read_parquet('../../train/engine_train.parquet')
d['date']=pd.to_datetime(d.date)
print(d.groupby(['h','date']).size().unstack(0))
fv=lambda m:np.maximum(d.E_base*m+d.K,1)
d['L']=np.log(d.p_h/d.price)
print('check r==log ret',(d.r-d.L).abs().max(), (np.log(fv(d.m_base)/d.fv_base)).abs().max(), ((d.E0*d.m0+d.K)/d.price-1).abs().max())
e={'eng':fv(d.m_base),'nochg':d.price,'12%':d.price*1.12**d.h,'today_m':fv(d.m0)}
for k,v in e.items(): d['x_'+k]=np.log(d.p_h/v)
xs=['x_'+k for k in e]
print('median abs');print(d.groupby('h')[xs].agg(lambda s:s.abs().median()).round(3))
print('median signed');print(d.groupby('h')[xs].median().round(3))
print('by date');print(d.groupby(['h','date'])[xs].agg(lambda s:s.abs().median()).round(3)); print(d.groupby(['h','date']).r.median().unstack(0).round(3))
d['prem']=np.log(d.m0/d.m_base); d['fut']=np.log((d.mstar/d.m_base).where(d.mstar>0)); d['eg']=np.log(d.E_base/d.E0)
print(d[['prem','fut','eg']].describe(percentiles=[.01,.05,.25,.5,.75,.95,.99]).T.round(3)); print('mstar<=0',(d.mstar<=0).mean())
d['premq']=pd.cut(d.prem,[-9,-.5,-.2,0,.2,.5,1,9])
for c in ['kind','type','cap','regime','v3','conf','premq']:
    g=d[d.h.isin([1,3])].groupby([c,'h'],observed=True); o=g[xs].agg(lambda s:s.abs().median()); o['sg_eng']=g.x_eng.median(); o['prem']=g.prem.median(); o['r']=g.r.median(); o['n']=g.size(); print(o.round(3))
for c in ['g_base','roce_med','s_cagr','opm_rng','mcap']:
    q=d[c].groupby(d.date).transform(lambda s:pd.qcut(s,4,labels=False,duplicates='drop')); g=d[d.h==1].groupby(q[d.h==1]); print(c,g[xs].agg(lambda s:s.abs().median()).assign(sg=g.x_eng.median(),prem=g.prem.median(),r=g.r.median()).round(3))
