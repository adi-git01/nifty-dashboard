"""Engine v6.1 on the same dates, companies and prices as v7."""
import sys,time,importlib.util,numpy as np,pandas as pd,warnings,os;warnings.filterwarnings('ignore'); S='/tmp/claude-0/s/451669388765/scratchpad/'; RP=S+'v62/repo'; sys.path.insert(0,RP); os.chdir(S+'v62')
from utils import valuation_x as V
sp=importlib.util.spec_from_file_location('f1','/root/.claude/uploads/aecff668-5099-51f4-a55e-e1f7ae42dacb/67e1f132-01_run_pit_forensics.py'); f1=importlib.util.module_from_spec(sp); sp.loader.exec_module(f1)
t0=pd.Timestamp(sys.argv[1]); p=pd.read_parquet(S+'fv7/panel.parquet',columns=['ticker','date','price']); b=p[p.date==t0]
c=V.load_context(root='repo'); tk=set(b.ticker+'.NS'); c.quarterly=c.quarterly[c.quarterly.ticker.isin(tk)]; pq=f1._build_pseudo_quarters(c.annual[c.annual.ticker.isin(tk)]); rq=c.quarterly.copy(); rq['period']=pd.to_datetime(rq.period); mn=rq.groupby('ticker').period.min(); pq=pq[pq.period.values<pq.ticker.map(mn).fillna(pd.Timestamp('2099-01-01')).values]; c.quarterly=pd.concat([pq,rq[['ticker','field','period','value']]],ignore_index=True); f1.ROOT='repo'; c.monthly,_=f1._build_stitched_monthly(c.monthly,list(b.ticker)); x=V.build_pit_context(c,as_of=str(t0.date())); R=[]
for r in b.itertuples():
    try:o=V.value_stock(r.ticker,x,price=r.price,n=300,knobs=False,as_of=str(t0.date()))
    except Exception: continue
    if '_x' in o and 'dist' in o: R.append(dict(ticker=r.ticker,date=t0,p0=r.price,p50=o['dist']['P50'],base=o['blends']['base'],bear=o['blends']['bear'],bull=o['blends']['bull'],**{k:v for k,v in o['_x'].items()}))
pd.DataFrame(R).to_pickle(S+f'fv7/v61_{t0.date()}.pkl'); print(t0.date(),len(b),len(R))
