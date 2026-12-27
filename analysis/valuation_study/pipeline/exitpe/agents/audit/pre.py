"""load build_vel definitions (up to the pool) with optional input poisoning; no outputs written"""
import numpy as np,pandas as pd,sys
O="/tmp/valstudy/exitpe/"
def ns(poison=None,parts=("A","N","W","P"),npcol=None):
    s=open(O+"build_vel.py").read(); s=s.split("import multiprocessing as mp")[0]
    s=s.replace("import run as R\n","import run as R\n",1)
    if poison is not None:
        X=repr(poison); rng="np.random.default_rng(0)"
        h=f"_X=pd.Timestamp({X}); _r={rng}\n"
        if "A" in parts: h+="_m=(A.period+pd.Timedelta(days=60)>_X); A=A.copy(); A.loc[_m,'value']=A.loc[_m,'value']*_r.uniform(.2,5,_m.sum())\n"
        if "N" in parts: h+="for _c in ('np','core','op','sales'):\n    _m=d['pub']>=_X; d.loc[_m,_c]=_r.normal(0,1e4,_m.sum())\n"
        if "W" in parts: h+="for _c in ('np','op','sales','interest','other_income'):\n    _m=w['pub']>=_X; w.loc[_m,_c]=_r.normal(0,1e4,_m.sum())\n"
        i=s.index("P=lambda f:"); s=s[:i]+h+s[i:]
        if "P" in parts:
            j=s.index("C=pd.read_parquet("); k=s.index("\n",j); s=s[:k]+"\n_m=C.index>=_X; C.loc[_m]=_r.uniform(1,1e4,(_m.sum(),C.shape[1])); Cf=C.ffill(limit=10); T.loc[T.index>=_X]=_r.uniform(0,1e3,((T.index>=_X).sum(),T.shape[1]))"+s[k:]
    g={"__name__":"bv"}; sys.argv=["x"]; exec(compile(s,"bv","exec"),g); return g
