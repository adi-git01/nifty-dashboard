import importlib.util
from fit import *
s=importlib.util.spec_from_file_location("cyf",O+"/agents/cycles/formula.py"); M=importlib.util.module_from_spec(s); s.loader.exec_module(M)
d=pd.read_parquet(O+"/train/engine_train.parquet").reset_index(drop=True); OUT="p_h dt_h e_h lv_base g_h g_0 r err be mstar e0".split()
p=M.predict(d.drop(columns=OUT)); assert p.index.equals(d.index) and np.isfinite(p.values).all() and (p.fv_lo<=p.fv_base).all() and (p.fv_base<=p.fv_hi).all()
assert np.allclose(p,M.predict(d)); q=M.predict(d.drop(columns=OUT+["cyc","cap"]).iloc[::-1]); assert np.allclose(q.fv_base.sort_index(),p.fv_base)
e=np.log(d.p_h/p.fv_base); a=np.log(d.p_h/d.price); g=np.log(d.p_h/np.maximum(d.E_base*d.m_base+d.K,1)); d["set"]=np.where(d.cyc.notna(),"cycles","control"); inb=(d.p_h>=p.fv_lo)&(d.p_h<=p.fv_hi)
print(pd.DataFrame({"n":d.groupby(["set","h"]).size(),"frozen":f(e.abs().groupby([d.set,d.h]).median()),"price unchanged":f(a.abs().groupby([d.set,d.h]).median()),"engine":f(g.abs().groupby([d.set,d.h]).median()),"bias":f(e.groupby([d.set,d.h]).median()),"in band":100*inb.groupby([d.set,d.h]).mean()}).round(1).to_string())
h=(d.h==1)&(d.cyc.notna()); print("\n1y, cycle names, by state: median miss, engine's cut to the multiple (m_base/m0-1)"); print(pd.DataFrame({"n":d[h].groupby("st_state").size(),"engine":f(g[h].abs().groupby(d.st_state).median()),"frozen":f(e[h].abs().groupby(d.st_state).median()),"price unch":f(a[h].abs().groupby(d.st_state).median()),"engine cut %":(100*(d.m_base/d.m0-1))[h].groupby(d.st_state).median(),"engine bias":f(g[h].groupby(d.st_state).median())}).round(1).to_string())
