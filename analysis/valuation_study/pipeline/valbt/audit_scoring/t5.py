from load import *
sys.path.insert(0,"/tmp/valstudy/valbt"); os.environ["REPO_STORE_DISABLED"]="1"
import run as RR
A,Q,F=RR.load(); A.to_parquet("/tmp/valstudy/valbt/audit_scoring/A.parquet"); Q.to_parquet("/tmp/valstudy/valbt/audit_scoring/Q.parquet")
def P(f): 
    x=A[(A.field==f)&(A.period.dt.month==3)]; return x.pivot_table(index="period",columns="ticker",values="value",aggfunc="last")
e,n=P("eps"),P("np"); sh=(n/e).where((n.abs()>0)&(e.abs()>0)); sh=sh.where(sh>0)
C=pd.read_parquet(D+"/close.parquet").ffill(limit=10)
c=pd.read_csv(R+"/data/nse/corp_actions.csv",parse_dates=["ex_date"]); s=c[c.kind.isin(["split","bonus"])&(c.ex_date<"2026-12-27")]
o=[]
for r in s.itertuples():
    t=r.symbol+".NS"
    if t not in sh: continue
    x=sh[t].dropna(); a=x[x.index+pd.Timedelta(days=0)<r.ex_date]; b=x[x.index>=r.ex_date]
    if len(a) and len(b): o.append((r.symbol,r.ex_date.date(),r.kind,r.factor,a.iloc[-1]/b.iloc[0], (sh[t].loc["2022":]).round(2).tolist(), (P("eq_cap")[t].loc["2022":]).tolist()))
o=pd.DataFrame(o,columns="s ex kind f shr sh eq".split()); o["unadj"]=(np.log(o.shr)-np.log(o.f)).abs()<np.log(o.f).abs()*.35
print(len(o),"eps not restated:",o.unadj.sum()); print(o[o.unadj].to_string())
for t in ["GPIL","MOTILALOFS","CGCL","SILVERTUC","PARAS","SHARDAMOTR","AQYLON","VHLTD","UEL","JSLL","BCG","CDSL","PATANJALI","KOVAI","NIITLTD","MIRZAINT","DIACABS","PASHUPATI","VGL","GOODYEAR","AURUM","FCL","AHLUCONT","POCL","REDTAPE","INDIAGLYCO","BANSALWIRE","VERANDA","BHAGYANGR","SBCL","HEGAM","SHANKARA"]:
    k=t+".NS"
    if k not in e: print(t,"no fund"); continue
    pr=pd.Series({d:C[k].asof(d) for d in e.index if d>=pd.Timestamp("2017-01-01")}) if k in C else pd.Series(dtype=float)
    print(t,"PE",(pr/e[k]).loc["2017":].round(1).tolist(),"px",pr.round(0).tolist())
