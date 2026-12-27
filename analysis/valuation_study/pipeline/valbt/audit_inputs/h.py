"""harness: runs the study's run.py code unchanged except stock sample, output path, and hooks"""
import sys,os; sys.dont_write_bytecode=True; os.environ["REPO_STORE_DISABLED"]="1"
import re,types,numpy as np,pandas as pd,time
B="/tmp/valstudy/valbt"; O=B+"/audit_inputs"
s=open(B+"/run.py").read()
s=s.replace("for t in px.index:\n","for t in (SAMPLE if SAMPLE is not None else px.index):\n        if t not in px.index: continue\n",1)
s=s.replace('X=pd.DataFrame(rows); X.to_parquet(f"{D}/pred_{dt:%Y%m%d}_{mode}.parquet")','X=pd.DataFrame(rows); LAST.update(X=X,ctx=ctx,px=px,fails=fails,raw=RAW,tv=tv)',1)
s=s.replace("rows.append(g)","rows.append(g); RAW[t]=r",1)
s=s.replace("A,Q,F=load()\n    C=pd","A,Q,F=load()\n    RAW.clear()\n    C=pd",1)
s=s.replace("    ctx.features=V._features(","    HOOK(ctx)\n    ctx.features=V._features(",1)
assert all(k in s for k in("SAMPLE","LAST.update","RAW[t]=r","HOOK(ctx)"))
def make(sample=None,load=None,rp=None,hook=None,src=lambda x:x):
    M=types.ModuleType("runx"+str(time.time())); M.__dict__.update(SAMPLE=sample,LAST={},RAW={},HOOK=hook or (lambda c:None),__file__=B+"/run.py")
    exec(compile(src(s),"runx","exec"),M.__dict__)
    if load: M.load=(lambda f0: (lambda: load(*f0())))(M.load)
    if rp:
        P=types.ModuleType("pdx"); P.__dict__.update(pd.__dict__); P.read_parquet=lambda f,*a,**k: rp(f,pd.read_parquet(f,*a,**k)); M.pd=P
    return M
