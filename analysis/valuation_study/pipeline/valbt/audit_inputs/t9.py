from h import *
import glob
pd.set_option("display.width",220); pd.set_option("display.max_rows",300)
Craw=pd.read_parquet(B+"/data/close.parquet"); C=Craw.ffill(); X=pd.concat([pd.read_parquet(f) for f in glob.glob(B+"/data/pred_*.parquet")],ignore_index=True); X["t"]=X.ticker+".NS"
J=pd.read_csv(B+"/data/jumps.csv",parse_dates=["date"]).rename(columns={"ticker":"t"})
CA=pd.read_csv("/home/user/nifty-dashboard/data/corporate_actions.csv",parse_dates=["date"]); N=pd.read_csv("/home/user/nifty-dashboard/data/nse/corp_actions.csv",parse_dates=["ex_date"]); N=N[N.factor.notna()]; N["t"]=N.symbol+".NS"
ca=pd.concat([CA.rename(columns={"ticker":"t"})[["t","date","factor"]],N.rename(columns={"ex_date":"date"})[["t","date","factor"]]]).drop_duplicates(["t","date"])
print("known CAs",len(ca), ca.date.min())
# for every known CA: is there a leftover discontinuity ~= factor anywhere in the Yahoo series within 24 months before..+10d
L=np.log(C).diff(); out=[]
for r in ca.itertuples():
    if r.t not in L or not (0<r.factor<.9): continue
    s=L[r.t][(L.index<=r.date+pd.Timedelta(days=15))]; tol=.12
    m=s[(s<-0.2)&((s-np.log(r.factor)).abs()<tol)]
    if len(m): out.append((r.t,r.date.date(),r.factor,m.index[-1].date(),round(m.iloc[-1],2),int((X.t==r.t).sum()),int(((X.t==r.t)&(X.date<m.index[-1])).sum())))
print(pd.DataFrame(out,columns=["t","ca_date","factor","yahoo_jump","ln","npred","npred_before"]).drop_duplicates(["t","yahoo_jump"]).to_string())
# year-start seams
ys=[d for y in range(2013,2027) for d in [C.index[C.index>=f"{y}-01-01"][0]]]
z=L.loc[ys].stack(); z=z[z.abs()>.2]; print("year-start seams\n",z.round(2).to_string())
# as-of price vs neighbourhood
b=[]
for r in X.itertuples():
    s=Craw[r.t].dropna(); i=s.index.searchsorted(r.date,side="right")-1; med=s.iloc[max(0,i-10):i+11].median(); b.append(r.price/med)
X["nb"]=b; print("as-of price >30% off its +-10d median:"); print(X[(X.nb>1.3)|(X.nb<.77)][["ticker","date","mode","price","nb"]].to_string())
# extra file staleness: CA after scrape
A=pd.concat([pd.read_csv("/home/user/nifty-dashboard/data/"+f).assign(src=f) for f in("fundamentals_annual.csv","fundamentals_ext_annual.csv","fundamentals_annual_extra.csv")]).drop_duplicates(["ticker","field","period"])
sd=A[A.field=="price_scr"].groupby("ticker").period.max(); src=A.groupby("ticker").src.first(); ca["scr"]=pd.to_datetime(ca.t.map(sd)); st=ca[(ca.date>ca.scr)&(ca.factor<.95)]; print("CA after fundamentals scrape:",st.assign(npred=[int((X.t==t).sum()) for t in st.t]).to_string())
print("rows by source file:",X.t.map(src).value_counts().to_dict())
