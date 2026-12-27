from h import *
import glob
pd.set_option("display.width",200); pd.set_option("display.max_rows",200)
C=pd.read_parquet(B+"/data/close.parquet")
M=pd.read_csv("/home/user/nifty-dashboard/data/monthly_prices.csv",parse_dates=["date"]).pivot_table(index="date",columns="ticker",values="close"); print(M.shape,M.index[0],M.index[-1])
cm=C.ffill(limit=10).reindex(M.index,method="ffill"); k=[t for t in M if t in cm]; q=(cm[k]/M[k]); print("tickers",len(k)); print(q.stack().describe(percentiles=[.01,.05,.5,.95,.99]))
for d in ["2021-08","2022-08","2023-08","2024-08","2025-02","2025-08","2026-02","2026-11"]:
    x=q[q.index.strftime("%Y-%m")==d]
    if len(x): x=x.iloc[-1].dropna(); print(d,len(x),"off>15%:",((x-1).abs()>.15).sum(), "median",x.median())
lm=q.median(); off=q.apply(lambda s:((s-1).abs()>.15).mean()); o=off[off>.05].sort_values(ascending=False); print(len(o)); 
print(pd.DataFrame({t:dict(share=off[t],first=q[t].dropna().iloc[0],last=q[t].dropna().iloc[-1],med=q[t].median()) for t in o.index}).T.round(3).to_string())
P=pd.read_parquet("/tmp/valstudy/funnel/data/prices_10y.parquet"); print(P.columns.tolist(),P.shape,P.head(2))
