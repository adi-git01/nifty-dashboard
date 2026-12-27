from load import *
C=pd.read_parquet(D+"/close.parquet"); print(C.shape,C.index.min(),C.index.max())
from utils import fund_paths as fp
for f in ["annual","ext_annual","annual_extra","quarterly","ext_quarterly"]:
    x=pd.read_csv(fp.resolve(f"data/fundamentals_{f}.csv",root=R)); x["period"]=pd.to_datetime(x.period); print(f,fp.resolve(f"data/fundamentals_{f}.csv",root=R),len(x),x.ticker.nunique(),list(x.columns),x.period.max()); print(x.field.unique()[:40])
    y=x[x.field=="np"]; print(y.groupby("period").ticker.nunique().tail(12).to_dict())
J=pd.read_csv(D+"/jumps.csv",parse_dates=["date"]); print(len(J)); print(J[J.date>="2017-09-01"].to_string())
