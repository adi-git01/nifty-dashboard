import pandas as pd,numpy as np,glob,os
B="/tmp/valstudy/"
for p in sorted(glob.glob(B+"valbt2/data/pred_*.parquet")):
    a=pd.read_parquet(p); b=pd.read_parquet(p.replace("valbt2","valbt")); m=b.merge(a,on="ticker",suffixes=("","_n"),how="outer",indicator=True); i=m._merge=="both"; z=m[i]; num=[c for c in b.select_dtypes("number")]
    ch={c:round(float((~np.isclose(z[c].astype(float),z[c+"_n"].astype(float),rtol=1e-9,equal_nan=True)).mean()),3) for c in num}; ch={k:v for k,v in ch.items() if v>0}
    r=np.log(z.m_base_n/z.m_base); print(os.path.basename(p),len(b),len(a),"both",i.sum(),"changed",ch,"| state changed",(z.v3!=z.v3_n).mean().round(2),"m_base moved",(r.abs()>1e-9).mean().round(2),"max",r.abs().max().round(2),"m moves where state same",((r.abs()>1e-9)&(z.v3==z.v3_n)).sum(), pd.crosstab(z.v3,z.v3_n).to_dict() if "2021" in p else "")
