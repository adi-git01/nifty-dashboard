import pandas as pd,numpy as np
B="/tmp/valstudy/exitpe/train/"
v=pd.read_parquet(B+"velocity_train.parquet"); e=pd.read_parquet(B+"engine_train.parquet")
print(v.shape,v.ticker.nunique(),v.ticker.min(),v.ticker.max()); print(list(v.columns)); print(v.groupby(["h","date"]).size().unstack(0)); print(v.date.max(),v.end.max(),v.src.value_counts().to_dict())
print(v[["eps_yoy","eps_accel","eps_slope","eps_accel2"]].corr().round(2))
print(v[["eps_yoy","core_yoy","ebitda_yoy","sales_yoy","pe0","pe_h","rerate","r","eg","eps_sue","runrate","margin_yoy"]].describe(percentiles=[.01,.5,.99]).round(2).to_string())
print(e.shape,e.ticker.nunique()); print(list(e.columns)); print(e.groupby(["h","date"]).size().unstack(0)); print(e.kind.value_counts().to_dict(),e.date.max(),e.end.max() if "end" in e else "")
print(e[["m0","m_base","mstar","E0","E_base","K","price","p_h"]].describe(percentiles=[.01,.5,.99]).round(2).to_string())
