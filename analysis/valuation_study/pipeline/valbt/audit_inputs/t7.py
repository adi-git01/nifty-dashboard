from h import *
import glob
pd.set_option("display.width",220); pd.set_option("display.max_rows",300)
C=pd.read_parquet(B+"/data/close.parquet"); Ad=pd.read_parquet(B+"/data/adj.parquet")
X=pd.concat([pd.read_parquet(f) for f in glob.glob(B+"/data/pred_*.parquet")]); X["t"]=X.ticker+".NS"; print("pred rows",len(X))
M=pd.read_csv("/home/user/nifty-dashboard/data/monthly_prices.csv",parse_dates=["date"]).pivot_table(index="date",columns="ticker",values="close")
am=Ad.resample("ME").last(); am.index=am.index.to_period("M"); M.index=M.index.to_period("M"); M=M[~M.index.duplicated(keep="last")]
k=[t for t in M if t in am]; q=am[k].reindex(M.index)/M[k]; print(q.stack().describe(percentiles=[.01,.05,.5,.95,.99]))
bad={}
for t in k:
    s=q[t].dropna()
    if len(s)<6: continue
    m=(s/ s.iloc[-3:].median()); off=(m>1.2)|(m<.83)
    if off.sum()>=3: bad[t]=dict(n=int(off.sum()),first=round(m.iloc[0],3),med_off=round(m[off].median(),3),lastoff=str(s.index[off][-1]),npred=int((X.t==t).sum()))
W=pd.DataFrame(bad).T; print(len(W)); print(W.sort_values("med_off").to_string())
