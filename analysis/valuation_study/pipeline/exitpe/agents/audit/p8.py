import pandas as pd,numpy as np
V="/tmp/valstudy/"; pd.set_option('display.width',220,'display.max_columns',40)
a=pd.read_parquet(V+"valbt/data/scored.parquet"); b=pd.read_parquet(V+"valbt2/data/scored.parquet"); z=a.merge(b,on=["ticker","date","mode","h"],suffixes=("","_n")); c=z[z.cap.astype(str)!=z.cap_n.astype(str)]; print(len(c),c.groupby(["date","mode"]).size().to_dict()); print(pd.crosstab(c.cap,c.cap_n)); print((~np.isclose(z.mcap,z.mcap_n,equal_nan=True)).sum(),"ok_data changed",(z.ok_data!=z.ok_data_n).sum(),(z.ok_data!=z.ok_data_n)[z.date.isin(c.date)].sum()); print(c[["ticker","date","mode","mcap","mcap_n","rk","rk_n","cap","cap_n","ok_data","ok_data_n"]].head(8).to_string())
w=c.drop_duplicates(["ticker","date","mode"]); print("max rank move",(z.rk-z.rk_n).abs().max())
f=z[(z.fv_base>1)!=(z.fv_base_n>1)]; print("floor flips",len(f),f[["ticker","date","h","fv_base","fv_base_n"]].head(8).to_string())
O=V+"exitpe/"; new=pd.concat([pd.read_parquet(O+"train/engine_train.parquet",columns=["ticker","date","h","cap"]),pd.read_parquet(O+"LOCKED/engine_test.parquet",columns=["ticker","date","h","cap"])]); print(new.cap.value_counts().to_dict())
v=pd.read_parquet(O+"data/repo_q.parquet"); print("repo first quarter by company",v.groupby("tk").q.min().value_counts().head(4).to_dict())
