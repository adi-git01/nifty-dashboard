"""Adds 2013-2016 price-only rows and uniform industry features to the panel -> panel2.parquet"""
from lib import *; import sys,hashlib; sys.path.insert(0,"/home/user/nifty-dashboard"); from utils.nifty1000_list import SUB_INDUSTRY_MAP as SM
p=load().drop(columns="g5"); VB=S+"../valbt/"; C=pd.read_parquet(VB+"data/close.parquet"); T=pd.read_parquet(VB+"data/turn.parquet"); idx=C.index; Cf=C.ffill(limit=10); L=np.log(Cf); lr=L.diff().clip(-.25,.25); mk=np.log(C["^NSEI"].ffill())
src=open(S+"../exitpe/build_vel.py").read().split("\n"); VBx=VB; VB=VB.rstrip("/"); exec("\n".join(l for l in src if l.startswith(("J=","DEM="))))
last=J.groupby("ticker").date.max(); by={t:list(g.date) for t,g in J.groupby("ticker")}; IM=dict(zip(p.ticker+".NS",p.industry)); IM={**SM,**{k:v for k,v in IM.items() if isinstance(v,str)}}
def feats(d,tk):
    q=idx.searchsorted(d,side="left")-1; z=lambda k:(L.iloc[q]-L.iloc[q-k])[tk] if q>=k else np.nan; w=lr[tk].iloc[max(q-251,0):q+1]; m=mk.diff().iloc[max(q-251,0):q+1]; c=Cf[tk]; mm=m-m.mean(); win=c.iloc[max(q-251,0):q+1]
    return pd.DataFrame(dict(price=c.iloc[q],m1=z(21),m3=z(63),m6=z(126),m12=z(252),m12_1=L.iloc[q-21][tk]-L.iloc[max(q-252,0)][tk],m36=z(756),vol=w.std()*252**.5,vol3=lr[tk].iloc[q-62:q+1].std()*252**.5,hi52=L.iloc[q][tk]-np.log(win.max()),lo52=L.iloc[q][tk]-np.log(win.min()),hi3=L.iloc[q][tk]-np.log(c.iloc[q-755:q+1].max()) if q>=756 else np.nan,d200=L.iloc[q][tk]-np.log(c.iloc[q-199:q+1].mean()),beta=(w.sub(w.mean())).mul(mm,axis=0).sum()/(mm**2).sum(),turn=np.log(T[tk].iloc[q-59:q+1].median().clip(lower=.1)),turn_ch=np.log((T[tk].iloc[q-20:q+1].median()/T[tk].iloc[max(q-251,0):q+1].median()).clip(.05,20)),mk3=mk.iloc[q]-mk.iloc[q-63],mk12=mk.iloc[q]-mk.iloc[max(q-252,0)],mkdd=mk.iloc[q]-win.pipe(lambda x:mk.loc[x.index].max()))),q
rows=[]
for d in pd.date_range("2013-03-01","2016-09-01",freq="3MS"):
    q=idx.searchsorted(d,side="left")-1; tv=T.iloc[q-59:q+1].median(); tk=[t for t in C if t.endswith(".NS") and tv[t]>=1 and np.isfinite(Cf[t].iat[q]) and np.isfinite(L[t].iat[max(q-252,0)]) and not (last.get(t,pd.Timestamp("1900-01-01"))>d and t[:-3] not in DEM)]
    f,_=feats(d,tk); f["date"]=d; f["ticker"]=[t[:-3] for t in tk]; f["industry"]=[IM.get(t) for t in tk]
    for h in(.5,1,2,3):
        e=d+pd.DateOffset(months=H[h]); pe=idx.searchsorted(e,side="left")-1; y=(L.iloc[pe]-L.iloc[q])[tk]; bad=[any(d<z<=e for z in by.get(t,[])) for t in tk]; f[f"y_{h}"]=y.where(~np.array(bad))
    f["fold"]=[int(hashlib.sha256(("fv7|"+t[:-3]).encode()).hexdigest(),16)%10 for t in tk]; rows.append(f)
x=pd.concat(rows,ignore_index=True); x["y_1"]=x["y_1"]; a=pd.concat([x,p],ignore_index=True); a["br200"]=a.groupby("date").d200.transform(lambda s:(s>0).mean())
g=a.groupby(["date","industry"]); n=g.ticker.transform("size")
for c in("m3","m6","m12","d200"): 
    dm=a[c]-a.groupby("date")[c].transform("median"); s=dm.groupby([a.date,a.industry]).transform("sum"); a["i_"+c]=((s-dm.fillna(0))/(n-1+3))      # others in the industry, shrunk
a["i_up"]=((g.d200.transform(lambda s:(s>0).sum())-(a.d200>0))/(n-1).where(n>3)); a.to_parquet(S+"panel2.parquet"); print(a.shape,x.groupby("date").agg(n=("price","size"),y1=("y_1","median"),y2=("y_2","median")).round(2).to_string())
