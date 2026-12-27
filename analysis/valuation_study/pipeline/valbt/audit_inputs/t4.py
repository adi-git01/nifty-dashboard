from h import *
import glob
pd.set_option("display.width",220); pd.set_option("display.max_rows",80)
C=pd.read_parquet(B+"/data/close.parquet"); T=pd.read_parquet(B+"/data/turn.parquet"); Ad=pd.read_parquet(B+"/data/adj.parquet")
X=pd.concat([pd.read_parquet(f) for f in glob.glob(B+"/data/pred_*.parquet")]); X["t"]=X.ticker+".NS"
L=np.log(C.ffill()).diff()
j=L.where(L.abs()>0.235).stack().dropna().rename("ln").reset_index(); j.columns=["date","t","ln"]; j=j[~j.t.str.startswith("^")]
print("moves >|.235|",len(j)); print(pd.cut(j.ln,[-9,-.6,-.45,-.35,-.235,.235,.35,.45,.6,9]).value_counts().sort_index())
# reversal inside 15 sessions => bad tick
R=C.ffill()
def rev(r):
    s=R[r.t]; i=s.index.get_loc(r.date); a=s.iloc[max(i-3,0):i].median(); b=s.iloc[i+1:i+16]
    return bool(len(b) and (np.abs(np.log(b/a))<0.12).any())
j["rev"]=j.apply(rev,axis=1); print(j.groupby([pd.cut(j.ln,[-9,-.6,-.235,.235,.6,9]),"rev"]).size())
j.to_csv("jumps_small.csv",index=False)
s=j[(j.ln.abs()<=.6)&j.ln.lt(0)&~j.rev]; print("sub-threshold drops that stick:",len(s),s.t.nunique()); print(s.groupby(s.date.dt.year).size().to_dict()); print(s[s.t.isin(X.t)].sort_values("ln").head(60).to_string())
# rows hit within 3y
hit=0; rows=[]
for r in s.itertuples():
    z=X[(X.t==r.t)&(X.date<r.date)&(X.date+pd.DateOffset(years=3)>=r.date)]; hit+=len(z)
print("prediction rows with such a drop inside 3y:",hit,"of",len(X))
F=C.ffill(limit=10).iloc[-1]
A=pd.concat([pd.read_csv("/home/user/nifty-dashboard/data/"+f) for f in("fundamentals_annual.csv","fundamentals_ext_annual.csv","fundamentals_annual_extra.csv")]).drop_duplicates(["ticker","field","period"])
hd=A[A.field.isin(["mcap_cr","price_scr"])]; w=hd.pivot_table(index="ticker",columns="field",values="value",aggfunc="last"); dts=hd.groupby("ticker").period.max(); print(dts.value_counts().head(8))
q=(F/w.price_scr).dropna(); print("yahoo last/screener px",q.describe(percentiles=[.01,.05,.5,.95,.99]))
bad=q[(q>1.6)|(q<.62)]; print(len(bad)); print(pd.DataFrame(dict(r=bad,dt=dts.reindex(bad.index))).to_string())
