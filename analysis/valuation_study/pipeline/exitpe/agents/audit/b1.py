import json
from pre import *
pd.set_option('display.width',250,'display.max_columns',60,'display.max_rows',300)
g=ns(); g["D"]=g["D"]
r=pd.DataFrame([json.loads(l) for l in open(O+"data/rows.jsonl")]).drop_duplicates("u")
for c in r: 
    if c not in("t","u","to","fr","bt","c","bank","aud"): r[c]=pd.to_numeric(r[c],errors="coerce")
r["q"]=pd.to_datetime(r.to,format="%d-%b-%Y"); r["pub"]=pd.to_datetime(r.bt)
have=set(r.t); W="AXISBANK BANDHANBNK ADANIENT BAJFINANCE BEL CANBK AVANTIFEED ABFRL ABB ACC AMBUJACEM ADANIENSOL ARE&M BAJAJFINSV ANGELONE AJANTPHARM CGPOWER BHARTIARTL AARTIIND BHEL ASTRAL CASTROLIND".split(); W=[t for t in W if t in have]; print(W)
C=g["Cf"]; idx=C.index; cols="ticker date src price ttm_eps_q pe0 eps_yoy core_yoy eps_accel shares last_q".split()
D0=[pd.Timestamp(x) for x in("2020-12-01","2021-12-01","2022-06-01","2024-06-01")]
i=[list(g["D"]).index(x) for x in D0]; g["D"]=D0=pd.DatetimeIndex(D0); V=pd.DataFrame(g["work"](W)); V["pe0"]=(V.price/V.ttm_eps_q).where(V.ttm_eps_q>0)
sg=lambda a,b:(a-b)/((abs(a)+abs(b))/2) if abs(a)+abs(b)>0 else np.nan
rows=[]
for x in V.itertuples():
    z=r[(r.t==x.ticker)&(r["pub"]<x.date)]; d_=g["d"]; bas=d_[d_.tk==x.ticker].c.iloc[0]
    z=z[z.c==bas].sort_values("pub").drop_duplicates("q").set_index("q").sort_index(); 
    if len(z)==0 or x.src!="NSE": continue
    qs=[z.index[-1]-pd.DateOffset(months=3*k)+pd.offsets.MonthEnd(0) for k in range(6)]; np_=z.np_all.fillna(z.get("np_all2")).fillna(z.np_bank if "np_bank" in z else np.nan); eps=z.eps.fillna(z.get("eps_b")); core=z.pbt-z.exc.fillna(0)-z.oi+z.dep.fillna(0)
    f=lambda s,k: s.get(qs[k],np.nan)
    ycol=sg(f(np_,0),f(np_,4)); ttme=sum(f(eps,k) for k in range(4))
    rows.append(dict(t=x.ticker,date=x.date,basis="C" if bas else "S",last=qs[0],pub=z["pub"].iloc[-1],np_yoy=ycol,feps_yoy=sg(f(eps,0),f(eps,4)),panel_yoy=x.eps_yoy,core_yoy=sg(f(core,0),f(core,4)),panel_core=x.core_yoy,acc=ycol-sg(f(np_,1),f(np_,5)),panel_acc=x.eps_accel,ttm_filed=ttme,ttm_panel=x.ttm_eps_q,ratio=x.ttm_eps_q/ttme,pe=x.pe0,px=x.price,raw_close=C.loc[idx[idx<x.date][-1],x.ticker+".NS"]))
print(pd.DataFrame(rows).round(3).to_string())
for t in("ABB","ACC","AMBUJACEM","CASTROLIND"): print(t,{str(k.date()):round(v,2) for k,v in g["sh"][t+".NS"].dropna().items()} if t+".NS" in g["sh"] else None)
