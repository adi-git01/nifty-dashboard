from load import *
import glob
c=pd.read_csv(R+"/data/nse/corp_actions.csv",parse_dates=["ex_date"])
for s in ["BANSALWIRE","VERANDA","BHAGYANGR","INDIAGLYCO","SBCL","HEGAM","SHANKARA","SADHNANIQ","JSLL","ROSSELLIND","STAR","SKFINDIA","DCMSRIND","ALLCARGO","RAYMOND","QUESS","IRISDOREME","PASHUPATI","VGL"]: print(s, c[(c.symbol==s)&(c.kind!="dividend")][["ex_date","subject","kind","factor"]].values.tolist())
J=pd.read_csv(D+"/jumps.csv",parse_dates=["date"]); X=pd.concat([pd.read_parquet(f) for f in glob.glob(D+"/pred_*.parquet") if "20240901_Q" not in f]); X["t"]=X.ticker+".NS"
o=[]
for t,g in J.groupby("ticker"):
    x=X[X.t==t]
    if not len(x): continue
    o.append((t,[f"{d:%y-%m-%d}:{l:.2f}" for d,l in zip(g.date,g.ln) if d>=pd.Timestamp("2017-01-01")][:6],[(f"{d:%y%m}",round(a,1),round(b,2)) for d,a,b in zip(x.date,x.price/x.ttm_eps,x.fv1_base/x.price)]))
for r in o: print(*r)
# frozen prices
C=pd.read_parquet(D+"/close.parquet"); T=pd.read_parquet(D+"/turn.parquet")
for d,g in X.groupby("date"):
    w=C[(C.index<=d)].tail(120)[g.t.unique()]; z=(w.diff()==0).mean(); print(d.date(), z[z>.5].round(2).to_dict())
    w=C[(C.index>d)].head(250)[g.t.unique()]; z=(w.ffill().diff()==0).mean(); print("  after", z[z>.5].round(2).to_dict())
