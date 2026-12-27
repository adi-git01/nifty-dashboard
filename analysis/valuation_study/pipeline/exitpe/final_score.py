"""One-shot scoring of frozen formulas. python final_score.py train|LOCKED . Rules fixed in advance:
   PRIMARY: median |ln(price/FV_base)| at 1 year on companies AND dates never used for tuning, versus (a) engine as is, (b) price unchanged.
   A formula 'adds value' only if it beats price-unchanged as well, in most test dates, and/or its upside ranks later returns (Spearman within date)."""
import sys,importlib.util,numpy as np,pandas as pd
O="/tmp/valstudy/exitpe"; W=sys.argv[1]; pd.set_option("display.width",230); pd.set_option("display.max_columns",40)
def mod(n):
    s=importlib.util.spec_from_file_location(n,f"{O}/agents/{n}/formula.py"); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
OUTC="p_h dt_h e_h lv_base g_h g_0 r err be mstar e0".split()
d=pd.read_parquet(f"{O}/{'train/engine_train' if W=='train' else 'LOCKED/engine_test'}.parquet").reset_index(drop=True); f=lambda x:(np.exp(x)-1)*100
asof=d.drop(columns=[c for c in OUTC if c in d])                    # formulas never receive an outcome column
fv=lambda m,s="base": np.maximum(d["E_"+s]*m+d.K,1.0)
V={"Engine as is":fv(d.m_base),"Price unchanged":d.price,"Price +12%/yr":d.price*1.12**d.h,"Today's multiple kept":fv(d.m0),"75% today's":fv(d.m_base**.25*d.m0**.75)}; band={}
try:
    M=mod("multiple"); e=M.exit_multiple(asof); V["NEW multiple (primary)"]=fv(e.mult_base.values); band["NEW multiple (primary)"]=e.sd.values
    for n in("simple","rich"): V["NEW multiple "+n]=fv(getattr(M,n)(asof).mult_base.values)
    base=np.log(e.mult_base.values)
except Exception as x: print("multiple formula not ready:",x); base=np.log(d.m0.values)
adj={}
for n,k in(("velocity","velocity_adj"),("sector","sector_adj")):
    try: adj[n]=np.nan_to_num(np.asarray(getattr(mod(n),k)(asof),float)); V["NEW + "+n]=fv(np.exp(base+adj[n]))
    except Exception as x: print(n,"not ready:",x)
if len(adj)==2: V["NEW + velocity + sector"]=fv(np.exp(base+adj["velocity"]+adj["sector"]))
try:
    cy=mod("cycles").predict(asof).reindex(d.index); V["Cycle approach"]=cy.fv_base.fillna(pd.Series(fv(d.m0),index=d.index)).clip(lower=1)
except Exception as x: print("cycles not ready:",x); cy=None
L=pd.DataFrame({k:np.log(np.asarray(v,float)) for k,v in V.items()}); lp=np.log(d.p_h); r=np.log(d.p_h/d.price); ok=L.notna().all(axis=1); print("rows",len(d),"scored on all variants",ok.sum())
def tab(ix):
    q=[]
    for k in L:
        o=dict(variant=k)
        for h in(.5,1,2,3):
            i=ix[(d.h[ix]==h)&ok[ix]]; e=(lp-L[k])[i]; o[f"miss_{h:g}"]=f(e.abs().median()); o[f"bias_{h:g}"]=f(e.median())
            c=[(L[k]-np.log(d.price))[j].corr(r[j],method="spearman") for _,j in d.loc[i].groupby("date").groups.items() if len(j)>25 and (L[k]-np.log(d.price))[j].std()>1e-9]; o[f"rank_{h:g}"]=np.mean(c) if c and k!="Price +12%/yr" else np.nan
        q.append(o)
    t=pd.DataFrame(q).set_index("variant"); return t[[c for c in t if "miss" in c]].round(1).join(t[[c for c in t if "bias" in c]].round(1)).join(t[[c for c in t if "rank" in c]].round(3))
cells={"train":d.index} if W=="train" else {"NEW companies, NEW dates (primary)":d.index[d.test_co&d.new_date],"Known companies, NEW dates":d.index[~d.test_co&d.new_date],"NEW companies, old dates":d.index[d.test_co&~d.new_date]}
if "cyc" in d:
    cells["SECTOR CYCLES, tuning data" if W=="train" else "SECTOR CYCLES, NEW dates (fitted on the earlier cycles)"]=d.index[d.cyc.notna()&(True if W=="train" else d.new_date)]
rng=np.random.default_rng(0)
for n,ix in cells.items():
    print(f"\n===== {n}"); print("rows by horizon",d.loc[ix].groupby("h").size().to_dict(),"companies",d.loc[ix].ticker.nunique()); print(tab(ix).to_string())
    i1=ix[(d.h[ix]==1)&ok[ix]]; print("-- 1y miss by date"); print(pd.DataFrame({k:f((lp-L[k])[i1].abs().groupby(d.date[i1]).median()) for k in L}).round(0).T.to_string())
    for h in(1,2,3):
        i=ix[(d.h[ix]==h)&ok[ix]]; co=d.ticker[i].unique(); A=(lp.values[:,None]-L.values)[i]; A=np.abs(A); g=pd.Series(range(len(i))).groupby(d.ticker[i].values).apply(list).to_dict(); B=[]
        for _ in range(300): s=np.concatenate([g[c] for c in rng.choice(co,len(co))]); B.append(np.median(A[s],axis=0))
        B=np.array(B); j=list(L).index("Price unchanged"); print(f"-- {h}y: chance (resampling companies) that a variant beats price-unchanged:",{k:round(float((B[:,m]<B[:,j]).mean()),2) for m,k in enumerate(L) if k!="Price unchanged"})
    for h in(.5,1,2,3):
        i=ix[(d.h[ix]==h)&ok[ix]]; g=(lp.values[:,None]-L).loc[i].abs().groupby(d.date[i]).median(); print(f"-- {h:g}y: dates won against price-unchanged:",{k:f"{int((g[k]<g['Price unchanged']).sum())}/{len(g)}" for k in L if k!="Price unchanged"})
    for k,s in band.items(): print("80% band holds:",{h:round(100*float((((lp-L[k]).abs()/s)[ix[(d.h[ix]==h)&ok[ix]]]<=1.2816).mean())) for h in(.5,1,2,3)})
    for a,z in(("velocity","velocity_score"),("sector","sector_score")):
        try:
            sc=pd.Series(np.asarray(getattr(mod(a),z)(asof),float),index=d.index); o={}
            for h in(.5,1,2,3):
                c=[(dt.date().isoformat()[:7],round(sc[j].corr(r[j],method="spearman"),2)) for dt,j in d.loc[ix[d.h[ix]==h]].groupby("date").groups.items() if sc[j].notna().sum()>25]; o[h]=(round(np.mean([v for _,v in c]),3) if c else None,c)
            print("ranking skill of",z,o)
        except Exception as x: print(z,"not ready:",x)

if "cyc" in d:
    q=d.index[d.cyc.notna()&(d.h==1)&ok&(True if W=="train" else d.new_date)]; print("\n===== 1y miss by cycle group"); print(pd.DataFrame({k:f((lp-L[k])[q].abs().groupby(d.cyc[q]).median()) for k in L}).round(0).assign(rows=d.cyc[q].value_counts(),cos=d.loc[q].groupby("cyc").ticker.nunique()).T.to_string())
    if cy is not None: z=cy.dropna().index.intersection(q); print("cycle 80% band holds",round(100*float(((d.p_h[z]>=cy.fv_lo[z])&(d.p_h[z]<=cy.fv_hi[z])).mean())))
