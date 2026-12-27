from pre import *
pd.set_option('display.width',250,'display.max_columns',60,'display.max_rows',300)
VB="/tmp/valstudy/valbt/"; R="/home/user/nifty-dashboard"
a=pd.read_parquet(R+"/data/nse/peer_archive_2018_2024.parquet",columns=["symbol","date","close"]); a["date"]=pd.to_datetime(a.date); X=a.pivot_table(index="date",columns="symbol",values="close",aggfunc="last").ffill(limit=10); print("archive",X.shape,X.index.min(),X.index.max())
C=pd.read_parquet(VB+"data/close.parquet").ffill(limit=10)
for f in("train/velocity_train","LOCKED/velocity_test"):
    Y=pd.read_parquet(O+f+".parquet"); u=Y.drop_duplicates(["ticker","date"]).copy(); 
    def cf(t,d,p):
        if t not in X or not X.index[0]<=d<=X.index[-1]: return np.nan
        v=X[t].loc[:d- pd.Timedelta(days=1)].iloc[-1]; return p/v
    u["cf"]=[cf(t,d,p) for t,d,p in zip(u.ticker,u.date,u.price)]; b=u[u.cf.notna()&~u.cf.between(.8,1.25)]; print(f,"stock-dates",len(u),"checked",u.cf.notna().sum(),"conflict",len(b),b.ticker.nunique()); print(b.groupby("ticker").agg(n=("cf","size"),cf=("cf","median"),pe=("pe0","median")).head(40).T.round(2).to_string())
    z=Y[Y.r.abs()>1.8]; print("extreme r",len(z)); print(z.sort_values("r").drop_duplicates("ticker")[["ticker","date","end","h","price","p_h","r","pe0","pe_h","dem"]].iloc[np.r_[0:min(15,z.ticker.nunique()),-10:0]].to_string())
    z=Y[Y.rerate.abs()>2.5]; print("extreme rerate",len(z)); print(z.drop_duplicates("ticker")[["ticker","date","h","price","ttm_eps_q","pe0","eps_h","pe_h","r","src","src_h"]].head(12).to_string())
    print("bad runrate etc; mcap check: corr r with", Y[["eps_yoy","core_yoy","rerate","r","eg"]].describe(percentiles=[.01,.5,.99]).round(2).to_string())
