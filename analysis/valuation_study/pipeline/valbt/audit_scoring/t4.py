from load import *
c=pd.read_csv(R+"/data/nse/corp_actions.csv",parse_dates=["ex_date"]); print(c.kind.value_counts()); C=pd.read_parquet(D+"/close.parquet")
s=c[c.factor.notna()&(c.factor!=1)]; print(len(s),s.ex_date.min(),s.ex_date.max()); o=[]
for r in s.itertuples():
    t=r.symbol+".NS"
    if t not in C: continue
    x=C[t].dropna(); a=x[x.index<r.ex_date]; b=x[x.index>=r.ex_date]
    if len(a) and len(b): o.append((r.symbol,r.ex_date,r.kind,r.factor,round(b.iloc[0]/a.iloc[-1],3)))
o=pd.DataFrame(o,columns="sym ex kind factor yratio".split()); o["unadj"]=(np.log(o.yratio)-np.log(o.factor)).abs()<np.log(o.factor).abs()*.35
print(o.unadj.sum(),"of",len(o)); print(o[o.unadj|(o.kind.str.contains("demerg"))].to_string())
