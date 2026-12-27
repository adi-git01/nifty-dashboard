from h import *
import glob
pd.set_option("display.width",220); pd.set_option("display.max_columns",40)
A=pd.concat([pd.read_csv("/home/user/nifty-dashboard/data/"+f) for f in("fundamentals_annual.csv","fundamentals_ext_annual.csv","fundamentals_annual_extra.csv")]).drop_duplicates(["ticker","field","period"]); A["period"]=pd.to_datetime(A.period)
pv=A[A.field.isin(["np","eps","eq_cap"])&(A.period.dt.month==3)].pivot_table(index=["ticker","period"],columns="field",values="value")
C=pd.read_parquet(B+"/data/close.parquet").ffill(limit=10)
for n in ["HDFCBANK","RELIANCE","TCS","BAJFINANCE","TITAN","TATASTEEL","EICHERMOT","CDSL"]:
    for d in ["2018-09-01","2021-09-01"]:
        D=pd.Timestamp(d); f=glob.glob(f"{B}/data/pred_{D:%Y%m%d}_A.parquet")[0]; P=pd.read_parquet(f).set_index("ticker")
        px=C[C.index<=D].iloc[-1][n+".NS"]; e=pv.loc[(n+".NS",pd.Timestamp(D.year,3,31))]
        r=P.loc[n] if n in P.index else None
        print(n,d,"close",round(px,2),"eps",e.eps,"np",e.np,"sh",round(e.np/e.eps,1),"eqcap",e.eq_cap,"PE",round(px/e.eps,1), "| study:",None if r is None else dict(pe=round(r.price/r.ttm_eps,1),mcap=round(r.mcap),spot=round(r.spot,1),own=round(r.own,1),peer=round(r.peer,1),mb=round(r.m_base,1),lev0=round(r.lev0,2),ev=r.ev,fv1=round(r.fv1_base),fv3=round(r.fv3_base)))
