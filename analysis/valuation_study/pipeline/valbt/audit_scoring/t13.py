# independent recompute, own code from raw csv
from load import *
import csv
Y=pd.read_parquet("sb/scored.parquet"); px=pd.read_parquet(D+"/px.parquet"); px["date"]=pd.to_datetime(px.date).dt.normalize()
files=["fundamentals_annual","fundamentals_ext_annual","fundamentals_annual_extra"]; ann=[pd.read_csv(f"{R}/data/{f}.csv") for f in files]
for a in ann: a["period"]=pd.to_datetime(a.period)
qs=[pd.read_csv(f"{R}/data/{f}.csv") for f in ("fundamentals_quarterly","fundamentals_ext_quarterly")]
for a in qs: a["period"]=pd.to_datetime(a.period)
def frame(t,L):
    for a in L:
        x=a[a.ticker==t]
        if len(x): return x
    return L[0].iloc[:0]
S=pd.concat([Y[(Y["mode"]=="A")].sample(120,random_state=5),Y[(Y["mode"]=="Q")].sample(100,random_state=6)]); bad=[]; n=0
for r in S.itertuples():
    t=r.ticker+".NS"; d1=r.date+pd.DateOffset(months=int(r.h*12)); p=px[(px.ticker==t)&(px.date<=d1)&(px.date>d1-pd.Timedelta(days=20))].sort_values("date"); ph=p.close.iloc[-1] if len(p) else np.nan
    a=frame(t,ann); g=lambda f:a[(a.field==f)].drop_duplicates("period",keep="last").set_index("period").value.sort_index()
    np_,ep,eq,rs=g("np"),g("eps"),g("eq_cap"),g("reserves")
    val=np.nan
    if r.mode=="A":
        if r.h>=1:
            last=max([d for d in np_.index if d.month==3 and d+pd.Timedelta(days=60)<=r.date]); fy=pd.Timestamp(last.year+int(r.h),3,31)
            if r.ident=="BFSI": val=(eq.get(fy,0)+rs.get(fy,np.nan))/(np_.get(fy,np.nan)/ep.get(fy,np.nan)) if ep.get(fy,0) else np.nan
            else: val=ep.get(fy,np.nan)
    else:
        fy=[d for d in np_.index if d.month==3 and d+pd.Timedelta(days=60)<=d1 and ep.get(d,0)!=0]; 
        if not fy: print("no fy",t,r.e_h,r.ident); continue
        fy=fy[-1]; sh=np_[fy]/ep[fy]
        if r.ident=="BFSI": val=(eq.get(fy,0)+rs.get(fy,np.nan))/sh
        else:
            q=frame(t,qs); q=q[(q.field=="np")&q.period.dt.month.isin([3,6,9,12])].drop_duplicates("period",keep="last").set_index("period").value.sort_index()
            k=q[[d+pd.Timedelta(days=60 if d.month==3 else 45)<=d1 for d in q.index]].iloc[-4:]; val=k.sum()/sh if len(k)==4 and (k.index[-1]-k.index[0]).days<300 else np.nan
            if len(k)==4 and (d1-k.index[-1]).days>150: val=np.nan
    fvb=max(r.fv_base,1e-9); a_,b_,c_=r.fv_bear,r.fv_base,r.fv_bull
    z="NA" if not np.isfinite(ph) else "below bear" if ph<a_ else "bear" if ph*ph<a_*b_ else "base" if ph*ph<b_*c_ else "bull" if ph<=c_ else "above bull"
    n+=1; ok1=(np.isnan(ph) and np.isnan(r.p_h)) or abs(ph/r.p_h-1)<1e-4; ok2=(np.isnan(val) and np.isnan(r.e_h)) or abs(val-r.e_h)<=1e-3*max(1,abs(val)); ok3=z==r.zone
    if not(ok1 and ok2 and ok3): bad.append((r.ticker,r.mode,str(r.date.date()),r.h,r.ident,ph,r.p_h,val,r.e_h,z,r.zone))
print(n,"rows; mismatches",len(bad)); [print(b) for b in bad]
