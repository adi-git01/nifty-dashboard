# better share count for the march table: paid-up equity x split factor
from pre import *
g=ns(); A=g["R"].load()[0]; A=A[A.period.dt.month.isin([3,6,12])&A.field.isin(["np","eps","eq_cap","reserves"])].drop_duplicates(["ticker","field","period"],keep="last"); W=A.pivot_table(index=["ticker","period"],columns="field",values="value",aggfunc="last").reset_index().sort_values(["ticker","period"])
s=(W.np/W.eps).where((W.np/W.eps)>0); md=s.groupby(W.ticker).transform(lambda z:z.rolling(5,center=True,min_periods=2).median()); a=s.where((np.log(s/md).abs()<=.12)|md.isna(),md); W["sh"]=a.groupby(W.ticker).ffill()
q=W.eq_cap.where(W.eq_cap>0); seg=(np.log(q).groupby(W.ticker).diff().abs()>.08).groupby(W.ticker).cumsum(); W["sh2"]=(q*(s/q).groupby([W.ticker,seg]).transform("median")).fillna(W.sh)
from importlib import import_module
sys.path.insert(0,O); import join_states as js
W["cyc"]=[js.cyc(t[:-3]) for t in W.ticker]; tot=(W.eq_cap+W.reserves)
for c in("sh","sh2"):
    b=(tot/W[c]).where(lambda z:z>0); j=np.log(b/b.groupby(W.ticker).shift()); eq=np.log(tot.where(tot>0)/tot.where(tot>0).groupby(W.ticker).shift()); W["j"]=j; ok=W.period>="2016-03-31"; bad=(j.abs()>.69)&(eq.abs()<.35)&ok; print(c,"BVPS doubles/halves though net worth did not:",bad.sum(),"company-years,",W[bad].ticker.nunique(),"cos | cycle groups",W[bad].cyc.notna().sum(),"of",(ok&W.cyc.notna()).sum()); print("   ",W[bad&W.cyc.notna()][["ticker","period"]].astype(str).agg(" ".join,axis=1).tolist()[:40])
    f=W.np/W[c]; e=(f/W.eps)[W.eps.abs()>1]; print("    implied EPS off reported by >20%",((e-1).abs()>.2).mean().round(3))
m=pd.read_parquet(O+"LOCKED/march_all.parquet"); W["ticker"]=W.ticker.str[:-3]; z=m.merge(W[["ticker","period","sh","sh2"]],left_on=["ticker","fy"],right_on=["ticker","period"]); r=np.log(z.sh2/z.sh).abs(); u=z.cyc.notna(); print("march rows whose bvps would move >20%",(r>.2).mean().round(3),"cycle rows",(r[u]>.2).mean().round(3),"cycle train rows",(r[u&(z.date<="2022-09-01")&~z.test_co]>.2).mean().round(3))
