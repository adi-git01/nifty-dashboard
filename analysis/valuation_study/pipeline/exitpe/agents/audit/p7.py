from pre import *; import hashlib,importlib.util
pd.set_option('display.width',250,'display.max_columns',60)
h_=lambda t:int(hashlib.sha256(("exitpe-v1|"+t).encode()).hexdigest(),16)%10<3; T0=pd.Timestamp("2022-09-01")
F={k:pd.read_parquet(O+k+".parquet") for k in("train/velocity_train","LOCKED/velocity_test","train/engine_train","LOCKED/engine_test")}
for k,a in F.items():
    e=pd.Series([d+pd.DateOffset(months=int(12*x)) for d,x in zip(a.date,a.h)],index=a.index); tc=a.ticker.map({t:h_(t) for t in a.ticker.unique()}); print(k,a.shape,a.ticker.nunique(),"testco",tc.sum(),"new",(a.date>=T0).sum(),"end>T0",(e>T0).sum(),"dups",a.duplicated(["ticker","date","h"]).sum(),"misplaced",(~tc&(a.date<T0)&(e<=T0)).sum() if "test" in k else "")
tr,te=F["train/engine_train"],F["LOCKED/engine_test"]; m=pd.concat([tr,te],ignore_index=True)
print("rebuild",[float(x) for x in((np.maximum(m.E_base*m.m_base+m.K,1)/m.fv_base-1).abs().max(),((m.E0*m.m0+m.K)/m.price-1).abs().max(),((m.E_base*m.mstar+m.K)/m.p_h-1).abs().max(),(m.r-np.log(m.p_h/m.price)).abs().max())])
# old panel comparison from the previous study
sys.path.insert(0,"/tmp/valstudy/valbt")
V="/tmp/valstudy/"; a=pd.read_parquet(V+"valbt/data/scored.parquet"); b=pd.read_parquet(V+"valbt2/data/scored.parquet"); k=["ticker","date","mode","h"]; z=a.merge(b,on=k,suffixes=("","_n"),how="outer",indicator=True); print("scored old/new",len(a),len(b),z._merge.value_counts().to_dict()); 
for c in("price","p_h","e0","e_h","fv_base","m_base","lv_base","jump","cap","type","gates"):
    if c in z: x,y=z[c],z[c+"_n"]; d=(~np.isclose(x.astype(float),y.astype(float),rtol=1e-9,equal_nan=True)) if x.dtype.kind in"fi" else (x.astype(str)!=y.astype(str)); print("  ",c,"changed",round(float(d.mean()),4))
print("v3 states in engine vs st_state agree",(m.v3==m.st_state)[m.st_state.notna()].mean().round(4),"cov",m.st_state.notna().mean().round(3)); print("core_sue coverage by date",m[m.h==.5].groupby("date").v_core_sue.apply(lambda s:s.notna().mean()).round(2).to_dict())
OUTC="p_h dt_h e_h lv_base g_h g_0 r err be mstar e0".split()
print("columns in panel:",[c for c in m if c not in OUTC and not c.startswith(("v_","st_","sec_","mkt_"))])
def mod(n): s=importlib.util.spec_from_file_location(n+"_f",O+f"agents/{n}/formula.py"); q=importlib.util.module_from_spec(s); s.loader.exec_module(q); return q
# invariance: outputs identical after outcomes, ticker, name and pid are scrambled; row-order independence on TRAIN; no LOCKED scoring
rng=np.random.default_rng(0)
for nm,d in(("train",tr.reset_index(drop=True)),("locked",te.reset_index(drop=True))):
    s=d.copy()
    for c in OUTC+["pid","ticker","name","test_co","new_date","straddle"]:
        if c in s: s[c]=s[c].values[rng.permutation(len(s))]
    for n,fs in(("multiple",("exit_multiple","simple","rich")),("velocity",("velocity_adj","velocity_score")),("sector",("sector_adj","sector_score")),("cycles",("predict",))):
        M=mod(n)
        for f in fs:
            A,B=np.asarray(getattr(M,f)(d),float),np.asarray(getattr(M,f)(s),float); C=np.asarray(getattr(M,f)(d.drop(columns=[c for c in OUTC if c in d])),float); half=d[d.date==d.date.max()]; E=np.asarray(getattr(M,f)(half),float); full=A[(d.date==d.date.max()).values]
            print(nm,n,f,"same after scramble",np.allclose(A,B,equal_nan=True),"without outcomes",np.allclose(A,C,equal_nan=True),"same when a date is scored alone",np.allclose(E,full,equal_nan=True),"nan",round(float(np.isnan(A).mean()),3),"inf",np.isinf(A).any())
