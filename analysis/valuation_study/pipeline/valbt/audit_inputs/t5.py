from h import *
import glob
C=pd.read_parquet(B+"/data/close.parquet")
for t in "TRENT TRIVENI GRAUWEIL GOODYEAR POLICYBZR GENESYS SPAL INTERARCH KMEW SBCL VGL MVGJL SHANTIGOLD QUICKHEAL SETL PASHUPATI MODISONLTD".split():
    s=C[t+".NS"].dropna(); L=np.log(s).diff(); k=L.abs().nlargest(2); print(t,"last",s.index[-1].date(),s.iloc[-1].round(2),"first",s.index[0].date(),{str(i.date()):round(L[i],2) for i in k.index}, "monthly end-2025",s[s.index<="2025-12-31"].tail(1).round(1).tolist())
A=pd.concat([pd.read_csv("/home/user/nifty-dashboard/data/"+f) for f in("fundamentals_annual.csv","fundamentals_ext_annual.csv","fundamentals_annual_extra.csv")]).drop_duplicates(["ticker","field","period"]); A["period"]=pd.to_datetime(A.period)
P=A[A.field.isin(["np","eps","eq_cap","mcap_cr","price_scr"])].pivot_table(index=["ticker","period"],columns="field",values="value")
for t in "TRENT INTERARCH KMEW SPAL SBCL VGL GRAUWEIL".split(): x=P.loc[t+".NS"].tail(5).copy(); x["sh"]=x.np/x.eps; x["shnow"]=x.mcap_cr/x.price_scr; print(t); print(x)
