from pre import *
pd.set_option('display.width',240,'display.max_columns',60,'display.max_rows',200)
V=pd.read_parquet(O+"LOCKED/velocity_asof_all.parquet"); print(V.groupby(["date","src"]).agg(n=("ticker","size"),eps=("eps_yoy","count"),acc=("eps_accel","count"),slope=("eps_slope","count"),pe=("pe0","count")).unstack(1).to_string())
E=pd.concat([pd.read_parquet(O+"train/engine_train.parquet").assign(f="tr"),pd.read_parquet(O+"LOCKED/engine_test.parquet").assign(f="te")]); print(E.groupby(["f","date"]).agg(n=("ticker","size")).unstack(0)); print([c for c in E])
t=pd.read_parquet(O+"train/velocity_train.parquet"); print([c for c in t]); print(t.date.min(),t.date.max(),t.end.max(),t.test_co.any(),t.new_date.any()); print(set(E.date)-set(V.date))
