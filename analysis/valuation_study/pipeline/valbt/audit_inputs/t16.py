from h import *
np.seterr(all="ignore"); P=pd.read_parquet(f"{B}/data/pred_20190901_A.parquet"); smp=[t+".NS" for t in P.ticker.sample(120,random_state=4)]
old="        if (dt-Q.period.max()).days>270:"; 
M=make(smp,src=lambda x:(x.replace(old,"        Q['period']=Q.period-pd.DateOffset(months=3)+pd.offsets.MonthEnd(0)\n"+old) if old in x else 1/0)); print(M.one(("2019-09-01","A"))); a=M.LAST["X"].set_index("ticker"); b=P.set_index("ticker").loc[a.index]
for c in ["m_base","l1_base","l3_base","fv1_bear","fv1_base","fv3_bull","pb","u"]: d=np.log(a[c]/b[c]); print(c,"max|dln|",round(d.abs().max(),4),"share>1%",round((d.abs()>.01).mean(),3))
px=pd.read_parquet(B+"/data/px.parquet",columns=["ticker","date","close"]); I=px[px.ticker=="^CRSLDX"].set_index("date").close; I.index=pd.to_datetime(I.index).normalize(); I=I[~I.index.duplicated()]
X=pd.read_parquet(B+"/data/preds.parquet"); C=pd.read_parquet(B+"/data/close.parquet").ffill(limit=10)
for d,g in X[X["mode"].eq("A")|X.date.gt("2024-09-01")].groupby("date"):
    for h in (1,3):
        e=d+pd.DateOffset(years=h)
        if e>C.index[-1]: continue
        p1=C[:e].iloc[-1]; r=np.array([p1[t]/p for t,p in zip(g.t,g.price)])-1; i0=I[:d].iloc[-1]; ix=I[:e].iloc[-1]/i0-1; print(d.date(),h,"sample mean %.0f%% median %.0f%%  Nifty500 %.0f%%"%(100*np.nanmean(r),100*np.nanmedian(r),100*ix))
