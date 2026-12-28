import numpy as np,pandas as pd,lightgbm as lgb,warnings,os; warnings.filterwarnings("ignore")
from joblib import Parallel,delayed
S="/tmp/claude-0/s/451669388765/scratchpad/fv7/"; H={.5:6,1:12,2:24,3:36}; CUT=pd.Timestamp("2022-09-01")
def load(): 
    p=pd.read_parquet(S+"panel.parquet").replace([np.inf,-np.inf],np.nan); p["g5"]=p.fold%5; return p
miss=lambda e:(np.exp(np.nanmedian(np.abs(e)))-1)*100
def rank(p,c): return p.groupby("date")[c].rank(pct=True)-.5
