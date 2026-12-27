from h import *
TH=pd.read_parquet("/tmp/valstudy/funnel/data/market_throttle_monthly.parquet"); print(TH.tail(3).T, TH.index[:5], TH.index[-5:]); print(TH.mkt_regime.value_counts())
for d in ["2017-09-01","2018-09-01","2019-09-01","2020-03-31","2020-09-01","2021-09-01","2022-09-01","2023-09-01","2024-09-01","2025-03-01","2025-09-01","2026-03-01"]: x=TH[TH.index<=d]; print(d,x.index[-1],x.mkt_regime.iloc[-1])
C=pd.read_parquet(B+"/data/close.parquet"); print(C.shape,C.index[0],C.index[-1])
