import os; os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import pandas as pd,numpy as np,hashlib
from scipy.optimize import linprog
from scipy.stats import spearmanr
H=[.5,1,2,3]
def load():
    d=pd.read_parquet('/tmp/valstudy/exitpe/train/engine_train.parquet').reset_index(drop=True)
    d['date']=pd.to_datetime(d.date); d['L']=np.log(d.p_h/d.price)
    d['prem']=np.log(d.m0/d.m_base); d['eg']=np.log(d.E_base/d.E0)
    d['fold']=[int(hashlib.md5(t.encode()).hexdigest(),16)%5 for t in d.ticker]
    conv=np.where(d.kind=='P/E',d.ttm_eps/d.lev0,np.nan)   # reported-PE -> clean-PE basis
    for c in('own','peer'):
        d['a_'+c]=np.where(d.kind=='P/E',np.log(d[c]*conv/d.m_base),np.where(d.kind=='P/B',np.log(d[c]/d.m_base),np.nan))
    return d
def lad(X,y,w=None):
    """median regression via LP (HiGHS dual-friendly)"""
    n,k=X.shape; c=np.r_[np.zeros(k),np.ones(2*n)]
    from scipy.sparse import hstack,eye,csr_matrix
    A=hstack([csr_matrix(X),eye(n),-eye(n)]).tocsr()
    r=linprog(c,A_eq=A,b_eq=y,bounds=[(None,None)]*k+[(0,None)]*(2*n),method='highs')
    return r.x[:k]
def lnfv(d,lm): return np.log(np.maximum(d.E_base*np.exp(lm)+d.K,1))
def spear(d,up):
    t=pd.DataFrame(dict(u=np.asarray(up),r=d.L.values,h=d.h.values,dt=d.date.values)); return t.groupby(['h','dt']).apply(lambda g:spearmanr(g.u,g.r)[0] if g.u.nunique()>1 else np.nan,include_groups=False)
