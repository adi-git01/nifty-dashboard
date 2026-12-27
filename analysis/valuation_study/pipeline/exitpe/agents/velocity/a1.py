from lib import *
v,e=load(); v1=v.drop_duplicates(["ticker","date"]); F=[f"{m}_{d}" for m in MET for d in DEF]+["runrate","margin_yoy","mom12"]
print("dates/rows per h",v.groupby("h").date.nunique().to_dict(),v.groupby("h").size().to_dict(),v.ticker.nunique()); 
print("\n== Q1 LEVEL: rank corr within date x sector with ln P/E today | price over 2y-avg EPS | engine m0 (P/E rows, h=1)")
ep=e[(e.kind=="P/E")]
T=pd.DataFrame({f:dict(pe0=fmt(bydate(v1,f,"lpe0",g="sector")),pe0_exCov=fmt(bydate(v1[~v1.date.isin(COV)],f,"lpe0",g="sector")),pe_2yEPS=fmt(bydate(v1,f,"lpen",g="sector")),eng_m0=fmt(bydate(ep[ep.h==1],f,"lm0",g="sector")) if f!="mom12" else "-") for f in F}).T; print(T.to_string())
for name,ex in(("ALL DATES",0),("EX 2020-09, 2021-09",1)):
    d=v[~v.date.isin(COV)] if ex else v
    print(f"\n== Q2 {name}: today's velocity vs outcome")
    for lab,y,c in(("exit P/E | start P/E","lpeh","lpe0"),("re-rating raw (mechanical)","rerate",None),("price change","r",None),("price change | start P/E","r","lpe0"),("EPS growth ahead","eg",None)):
        print("--",lab); print(pd.DataFrame({f:{f"h{h}":fmt(bydate(d[d.h==h],f,y,c)) for h in(.5,1,2,3)} for f in F}).T.to_string())
