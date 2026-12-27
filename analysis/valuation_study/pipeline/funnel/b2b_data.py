import pandas as pd, numpy as np
A = pd.read_parquet("data/prices_10y.parquet"); R = pd.read_parquet("data/prices_recent.parquet")
for X in (A, R): X["date"] = pd.to_datetime(X.date).astype("datetime64[ns]")
cut = A.date.max()
ov = A[A.date == cut].set_index("ticker").Close / R[R.date == cut].set_index("ticker").Close
R = R[R.date > cut].copy()
f = R.ticker.map(ov).fillna(1.0)
for c in ("Open", "High", "Low", "Close"): R[c] *= f
P = pd.concat([A, R], ignore_index=True).sort_values(["ticker", "date"])
P.to_parquet("data/prices_daily.parquet", index=False)
for t in ("HLEGLAS.NS", "BAJAJHCARE.NS"):
    x = P[P.ticker == t].tail(60).copy()
    x["vx"] = x.Volume / P[P.ticker == t].Volume.shift(1).rolling(50).mean().tail(60)
    print(t); print(x.tail(6)[["date", "Open", "Close", "Volume", "vx"]].round(2).to_string(index=False))
print(P.groupby("date").ticker.size().tail(5))
