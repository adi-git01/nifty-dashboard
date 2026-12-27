"""Secondary locked tests T3-T8 of PREREG.md. python final_score2.py train|LOCKED"""
import sys,importlib.util,warnings,numpy as np,pandas as pd; warnings.filterwarnings("ignore"); pd.set_option("display.width",220); pd.set_option("display.max_columns",40)
O="/tmp/valstudy/exitpe"; W=sys.argv[1]; tr=W=="train"; f=lambda x:(np.exp(x)-1)*100
def mod(n):
    s=importlib.util.spec_from_file_location(n,f"{O}/agents/{n}/formula.py"); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
d=pd.read_parquet(f"{O}/{'train/velocity_train' if tr else 'LOCKED/velocity_test'}.parquet").reset_index(drop=True)
OUTC="end p_h eps_h pe_h eps_yoy_h core_yoy_h eps_accel_h src_h r rerate eg".split(); A=d.drop(columns=OUTC); d["vs"]=mod("velocity").velocity_score(A); d["ss"]=mod("sector").sector_score(A)
d["x"]=d.r-d.groupby(["date","h"]).r.transform("median"); d["px"]=d.rerate-d.groupby(["date","h"]).rerate.transform("median")
cells={"tuning":d.index} if tr else {"NEW companies, NEW dates":d.index[d.test_co&d.new_date],"all NEW dates":d.index[d.new_date],"NEW companies, old dates":d.index[d.test_co&~d.new_date]}
for n,ix in cells.items():
    y=d.loc[ix]; print(f"\n######## {n}: rows {len(y)}, companies {y.ticker.nunique()}, dates {y.date.nunique()}")
    print("T3/T4 ranking skill: mean rank correlation within date, dates positive")
    for s,l in(("vs","velocity"),("ss","sector")):
        for h in(.5,1,2):
            g=[(dt,j[s].corr(j.r,method="spearman")) for dt,j in y[(y.h==h)&y[s].notna()].groupby("date") if len(j)>=25 and j[s].std()>0]; c=np.array([v for _,v in g]); w=[(dt,q.r.median()-j.r.median()) for dt,j in y[(y.h==h)&y[s].notna()].groupby("date") if len(j)>=50 for q in[j[j[s]>=j[s].quantile(.8)]]]
            if len(c): print(f"  {l:9s} h={h:g}: {c.mean():+.3f}  positive {int((c>0).sum())}/{len(c)}; non-overlapping September dates {[round(v,2) for dt,v in g if dt.month==9]}; top fifth vs median {f(np.mean([v for _,v in w])) if w else np.nan:+.1f}%, ahead {sum(v>0 for _,v in w)}/{len(w)}")
    def grp(q,lab,h=1):
        q=q[(q.h==h)]; k=q.groupby("date").agg(n=("x","count"),x=("x","median"),p=("px","median")); k=k[k.n>=5]
        if not len(k): print(f"  {lab:34s} too few"); return
        sd=q.groupby(["date","industry"]).x.median(); print(f"  {lab:34s} rows {q.x.count():5d} dates {len(k):2d} | return vs date median {f(k.x.mean()):+6.1f}%  positive {int((k.x>0).sum())}/{len(k)} | each sector-date once: median {f(sd.median()):+5.1f}% (n={len(sd)}) | P/E change vs median {f(k.p.mean()):+6.1f}%")
    for h in(.5,1):
        print(f"T5 sector states, h={h:g}")
        for s in("START_v3","CLEAN_STAGE2","SOFT_TRIM_50%","HARD_EXIT"): grp(y[y.st_state==s],s,h)
        grp(y[(y.st_state=="START_v3")&((y.st_from=="HARD_EXIT")|(y.st_prev3m=="HARD_EXIT"))],"HARD_EXIT -> START_v3",h); grp(y[(y.st_state=="CLEAN_STAGE2")&(y.st_from=="same 6m+")],"CLEAN held 6m+",h)
        print(f"T6 upswing idea, h={h:g}"); up=y.st_state.isin(["START_v3","CLEAN_STAGE2"]); bo=y.eps_yoy>.15; grp(y[up&bo],"healthy sector + EPS boom",h); grp(y[up&~bo&y.eps_yoy.notna()],"healthy sector, no boom",h); grp(y[(y.st_state=="HARD_EXIT")&(y.eps_yoy<0)],"HARD_EXIT + EPS falling",h); grp(y[(y.st_state=="HARD_EXIT")&bo],"HARD_EXIT + EPS boom",h)
        print(f"T7 HARD_EXIT by market health, h={h:g}"); z=y[y.st_state=="HARD_EXIT"]; grp(z[z.mkt_b200>=.28],"healthy market",h); grp(z[z.mkt_b200<.28],"washed-out market",h)
        k=z[z.h==h].groupby("date").agg(b=("mkt_b200","first"),x=("x","median"),n=("x","count")); k=k[k.n>=5]; print("     by date:",{str(a.date())[:7]:(round(r.b,2),round(f(r.x))) for a,r in k.iterrows()})
m=pd.read_parquet(f"{O}/{'train/march_train' if tr else 'LOCKED/march_all'}.parquet").sort_values(["ticker","date"]); m["norm"]=m.groupby("ticker").pe_avg.transform(lambda s:s.shift(1).expanding(4).median()); m["fv_avg"]=m.bvps*m.roe_avg*m.norm
if not tr: m=m[m.date>="2022-09-01"]
q=m[m.cyc.notna()&m.f_price.notna()&(m.fv_avg>0)&(m.pe>0)].copy(); q["a"]=np.log(q.f_price/q.fv_avg).abs(); q["b"]=np.log(q.f_price/q.price).abs(); q["w"]=q.med_b200<25
print("\nT8 cycle sectors, 1y miss: average-cycle earnings x own normal P/E vs price unchanged (= today's P/E on unchanged EPS)"); t=q.groupby(["w","date"]).agg(n=("a","size"),breadth=("med_b200","first"),cycle=("a","median"),today=("b","median")); t[["cycle","today"]]=f(t[["cycle","today"]]).round(0); print(t.to_string())
