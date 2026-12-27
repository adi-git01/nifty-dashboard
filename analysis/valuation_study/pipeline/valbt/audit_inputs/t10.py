from h import *
import glob
pd.set_option("display.width",220); pd.set_option("display.max_rows",300)
C=pd.read_parquet(B+"/data/close.parquet"); END=C.index.max(); Cf=C.ffill(); L=np.log(Cf).diff()
X=pd.concat([pd.read_parquet(f) for f in glob.glob(B+"/data/pred_*.parquet")],ignore_index=True); X["t"]=X.ticker+".NS"
for d in ["2020-11-17","2025-02-03","2025-07-01","2026-10-06","2026-12-15","2026-07-27","2026-04-20"]:
    z=L.loc[d]; z=z[z.abs()>.2]; print(d,z.round(2).to_dict())
J=pd.read_csv(B+"/data/jumps.csv",parse_dates=["date"]).rename(columns={"ticker":"t"})
seam={"SILVERTUC":"2026-01-01","TRENT":"2026-01-01","GENESYS":"2026-07-27","BANSALWIRE":"2026-10-06","SBCL":"2026-12-15","REDTAPE":"2025-01-01","CONCOR":"2025-01-01","IRISDOREME":"2025-07-01","PARAS":"2025-01-01","SHARDAMOTR":"2025-01-01","THYROCARE":"2020-11-17","IFGLEXPOR":"2020-11-17","CGCL":"2024-01-01","GPIL":"2024-01-01","MOTILALOFS":"2024-01-01"}
main=X[~((X["mode"]=="A")&(X.date=="2024-09-01"))]
JG=J.groupby("t").date.apply(list).to_dict()
a0=pd.read_csv("/home/user/nifty-dashboard/data/fundamentals_annual.csv"); hd=a0[a0.field.isin(["mcap_cr","price_scr"])].pivot_table(index="ticker",columns="field",values="value",aggfunc="last"); now=hd.mcap_cr/hd.price_scr
rt=(X.mcap/X.price)/X.t.map(now); X["ok"]=rt.between(.15,1.25)|rt.isna(); print("ok fails",(~X.ok).sum(),"low",(rt<.15).sum(),"high",(rt>1.25).sum(),"nan rt (passes unchecked)",rt.isna().sum(), "of",len(X)); print("high examples",X[rt>1.25].groupby("ticker").size().sort_values(ascending=False).head(40).to_dict())
main=X[~((X["mode"]=="A")&(X.date=="2024-09-01"))]
n=0;surv=[];tot=0
for r in main.itertuples():
    for h in (.5,1,2,3):
        d=r.date+pd.DateOffset(months=int(h*12))
        if d>END: continue
        tot+=1
        if not(r.ok and r.gates): continue
        if any(r.date<x<=d for x in JG.get(r.t,[])): continue
        n+=1
        if r.ticker in seam and r.date<pd.Timestamp(seam[r.ticker]): surv.append((r.ticker,r.date,h,r.price/r.ttm_eps))
S=pd.DataFrame(surv,columns=["t","date","h","pe"]); print("scored rows",tot,"surviving filters",n,"wrong basis rows surviving",len(S),"preds",S.groupby(["t","date"]).ngroups); print(S.groupby("t").agg(n=("h","size"),pe=("pe","median")).round(0).T.to_string())
# all other sticking >.6 jumps: predictions before
