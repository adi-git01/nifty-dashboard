from load import *
a=pd.read_parquet(R+"/data/nse/peer_archive_2018_2024.parquet"); a["symbol"]=a.symbol.astype(str); a["to"]=a.close*a.volume/1e7
C=pd.read_parquet(D+"/close.parquet"); have={c[:-3] for c in C}; sc=pd.read_csv(R+"/data/nse/symbol_changes.csv"); print(sc.head(2)); cols=list(sc.columns)
old,new=[c for c in cols if "old" in c.lower()][0],[c for c in cols if "new" in c.lower()][0]; mp=dict(zip(sc[old],sc[new]))
def cur(s,k=0): return cur(mp[s],k+1) if s in mp and k<6 and s not in have else s
X=pd.read_parquet("sb/preds.parquet"); last=a.date.max(); print(a.date.min(),last,a.symbol.nunique())
for d in ["2018-09-01","2019-09-01","2020-09-01","2021-09-01"]:
    d=pd.Timestamp(d); w=a[(a.date<=d)&(a.date>d-pd.Timedelta(days=90))]; m=w.groupby("symbol").to.median(); m=m[m>=1]; lp=w.sort_values("date").groupby("symbol").close.last()
    miss=[s for s in m.index if cur(s) not in have]; o=[]
    for s in miss:
        z=a[(a.symbol==s)&(a.date>d)].sort_values("date"); e=z[z.date<=d+pd.DateOffset(years=3)]
        if len(e): o.append((s,e.date.iloc[-1].date(),round(100*(e.close.iloc[-1]/lp[s]-1))))
    o=pd.DataFrame(o,columns="s last ret".split()); print(d.date(),"liquid",len(m),"missing from price table",len(miss),"median ret to last/3y",o.ret.median(),"share<-50%",(o.ret<-50).mean().round(2)); 
    if d.year==2018: print(o.sort_values("ret").head(40).values.tolist())
