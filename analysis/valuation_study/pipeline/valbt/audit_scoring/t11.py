from load import *
a=pd.read_parquet(R+"/data/nse/peer_archive_2018_2024.parquet"); print(a.shape); print(a.dtypes); print(a.head(3)); 
p=R+"/data/nse/prices"; print(sorted(os.listdir(p))[:5],len(os.listdir(p)))
X=pd.read_parquet("sb/preds.parquet"); print(X.groupby("date").mcap.describe(percentiles=[.5]).round(0)); X["rk"]=X.where(X.ok_data).groupby(["date","mode"]).mcap.rank(ascending=False)
print(X.groupby(["date","mode"]).apply(lambda g: pd.Series({k:g.mcap[(g.rk-k).abs()<1].mean() for k in (100,250,500)})).round(0))
