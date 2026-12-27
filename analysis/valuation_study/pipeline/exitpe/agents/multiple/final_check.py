import numpy as np,pandas as pd,formula as F
from scipy.stats import spearmanr
D=pd.read_parquet('/tmp/valstudy/exitpe/train/engine_train.parquet').reset_index(drop=True)
out=['p_h','dt_h','e_h','lv_base','g_h','g_0','r','err','be','mstar']; X=D.drop(columns=out); L=np.log(D.p_h/D.price); h=D.h
print('Micro rows by date',D[D.cap=='Micro'].groupby('date').size().to_dict())
def line(n,u): 
    e=(L-u).abs(); t=pd.DataFrame(dict(u=u,r=D.r,h=h,d=D.date)); ic=t.groupby(['h','d']).apply(lambda g:spearmanr(g.u,g.r)[0] if g.u.nunique()>1 else np.nan,include_groups=False).groupby('h').agg(['mean',lambda s:(s>0).sum()])
    print(n,'miss',e.groupby(h).median().round(3).tolist(),'signed',(L-u).groupby(h).median().round(3).tolist(),'IC',ic.iloc[:,0].round(3).tolist(),'pos dates',ic.iloc[:,1].tolist())
line('engine',np.log(np.maximum(D.E_base*D.m_base+D.K,1)/D.price)); line('nochange',0*h); line('12%',np.log(1.12)*h)
for n in('simple','rich','exit_multiple'):
    f=getattr(F,n); m=f(X); assert m.equals(f(D)) and m.notna().all().all() and (m.mult_bear<=m.mult_base).all() and (m.mult_base<=m.mult_bull).all()
    fv=np.maximum(D.E_base*m.mult_base+D.K,1); lo=np.maximum(D.E_bear.fillna(D.E_base)*m.mult_bear+D.K,1); hi=np.maximum(D.E_bull*m.mult_bull+D.K,1)
    line(n,np.log(fv/D.price)); c=(np.log(D.p_h/fv).abs()<=F.Z80*m.sd); c2=(D.p_h>=lo)&(D.p_h<=hi)
    print('   sd-band cover',c.groupby(h).mean().round(3).tolist(),'bear-bull cover',c2.groupby(h).mean().round(3).tolist(),'by date 1y',c[h==1].groupby(D.date).mean().round(2).tolist(),'limits bind bear/bull',round((m.mult_bear==m.mult_base).mean(),3),round((m.mult_bull==m.mult_base).mean(),3)); print('   median mult/today bear,base,bull',{k:[round(float((m[c]/D.m0)[h==k].median()),2) for c in('mult_bear','mult_base','mult_bull')] for k in F.H})
N=X.head(6).copy(); N.loc[0,'m0']=np.nan; N.loc[1,['m0','E0']]=np.nan; N.loc[2,'E_bear']=np.nan; N.loc[3,'K']=np.nan; N['cap']=N.cap.astype(object); N.loc[4,'cap']=None; print(F.exit_multiple(N)); print(F.rich(N.drop(columns=['cap'])).isna().sum().sum())
