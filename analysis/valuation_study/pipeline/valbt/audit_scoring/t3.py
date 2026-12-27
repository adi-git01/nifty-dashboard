from load import *
C=pd.read_parquet(D+"/close.parquet")
M=pd.read_csv(R+"/data/monthly_prices.csv"); print(M.shape, list(M.columns)[:5], M.iloc[[0,-1],:3])
dc=M.columns[0]; M[dc]=pd.to_datetime(M[dc]); M=M.set_index(dc)
if "ticker" in M: M=M.reset_index().pivot_table(index=dc,columns="ticker",values=[c for c in M if c!="ticker"][-1])
Cd=C.ffill(limit=10); com=[c for c in M if c in C]; print(len(com))
idx=C.index; rows=[]
for d in M.index:
    p=idx[idx<=d]
    if len(p): rows.append((d,p[-1]))
r=pd.DataFrame({d:np.log(M.loc[d,com].astype(float)/Cd.loc[p,com]) for d,p in rows}).T
print(r.abs().median(axis=1).round(3).iloc[::12].to_dict())
for y in range(2017,2027):
    x=r[(r.index.year==y)].median(); b=x[x.abs()>.25].sort_values(); print(y,len(b),{k[:-3]:round(v,2) for k,v in b.items()})
r.to_parquet("ratio_monthly.parquet")
# current: screener price vs yahoo at end
fr=[]
for f in ["annual","ext_annual","annual_extra"]:
    x=pd.read_csv(f"{R}/data/fundamentals_{f}.csv"); fr.append(x[x.field.isin(["price_scr","mcap_cr"])].assign(f=f))
h=pd.concat(fr); h["period"]=pd.to_datetime(h.period); print(h.groupby("f").period.agg(["min","max"]))
h=h[h.field=="price_scr"].sort_values("period").drop_duplicates("ticker",keep="last")
o=[]
for t,d,v,f in zip(h.ticker,h.period,h.value,h.f):
    if t in Cd: p=idx[idx<=d][-1]; o.append((t,d,v,Cd.at[p,t],f))
o=pd.DataFrame(o,columns="t d scr yh f".split()); o["ln"]=np.log(o.scr/o.yh); b=o[o.ln.abs()>.2]; print(len(o),len(b)); print(b.to_string())
