"""What leads what: does the P/E on through-cycle earnings, or price, move before EPS? Company-year EPS steps; price relative to the market in the quarters around the fiscal year."""
from lib import *
pd.set_option("display.width",220)
m=feats(march()); g=m.groupby("ticker")
m["mret"]=np.nan
ps=m.pivot(index="date",columns="ticker",values="price"); q=np.log(ps).diff(); rel=q.sub(q.median(axis=1),axis=0)   # quarterly return over the market's median stock
E=m[["ticker","cyc","fy","eps","eps_prev","price"]].drop_duplicates(["ticker","fy"]); E=E[(E.eps_prev.notna())&(E.fy.dt.month==3)]; E["step"]=((E.eps-E.eps_prev)/E.price).clip(-.3,.3)   # EPS change as a share of price
R=[]
for e in E.itertuples():
    for k in range(-5,7):                                   # quarters relative to the quarter that begins at fiscal-year end (k=0: Mar-1..Jun-1 after the year)
        dt=pd.Timestamp(e.fy.year,6,1)+pd.DateOffset(months=3*k)
        if dt in rel.index and e.ticker in rel: R.append((e.cyc if isinstance(e.cyc,str) else "CONTROL",e.fy,k,e.step,rel.at[dt,e.ticker]))
R=pd.DataFrame(R,columns=["cyc","fy","k","step","rel"]).dropna()
out={}
for c,x in list(R.groupby("cyc"))+[("ALL CYCLES",R[R.cyc!="CONTROL"])]: out[c]=x.groupby("k").apply(lambda z:z.step.corr(z.rel,method="spearman") if len(z)>=12 else np.nan)
print("rank correlation of the year's EPS change with the stock's quarterly return over the market. k=0 is the quarter ending 1 June, just after the fiscal year; k=-4..-1 fall inside the year or just before"); print(pd.DataFrame(out).T.round(2).to_string())
# cyclical trap: P/E and next-year return by where ROE sits in its own range
m["pos"]=((m.roe-m.roe_min)/(m.roe_max-m.roe_min)).where((m.roe_max-m.roe_min)>.01); m.loc[m.n_fy<4,"pos"]=np.nan; m["b"]=pd.cut(m.pos,[-.01,.33,.67,1.01],labels=["ROE near low","middle","ROE near high"]); m["ex"]=m.f_ret-m.mkt_f_ret
m["cy"]=m.cyc.fillna("CONTROL"); a=m.groupby(["cy","b"],observed=True).agg(n=("ex","count"),pe=("pe","median"),pe_avg=("pe_avg","median"),pb=("pb","median"),next_yr_vs_mkt=("ex","median")).round(2); print(a.unstack().to_string())
# user's re-rating test: change in P/E (log) over next year, by state x EPS
m["rr"]=np.log(m.f_pe/m.pe); m["cell"]=np.where(m.state.isin(UP),"up","")+np.where(m.state=="HARD_EXIT","exit","")+np.where(m.state=="SOFT_TRIM_50%","trim","")+np.where(m.eps_g>.15,"/boom",np.where(m.eps_g<0,"/fall","/flat"))
fe=np.where((m.eps>0)&(m.f_eps>0),np.log(m.f_eps/m.eps),np.nan); m["feg"]=fe; m["feb"]=pd.cut(m.feg,[-9,-.0001,.15,9],labels=["EPS falls","EPS 0-15%","EPS >15%"])
print("\nWITH HINDSIGHT on next year's EPS (description, not a forecast): median P/E change and return over market"); print(m[m.state.isin(UP+("HARD_EXIT",))].assign(st=np.where(m[m.state.isin(UP+("HARD_EXIT",))].state=="HARD_EXIT","HARD_EXIT","upswing"),grp=lambda x:np.where(x.cyc.notna(),"cycles","control")).groupby(["grp","st","feb"],observed=True).agg(n=("rr","count"),pe_chg=("rr","median"),ex=("ex","median")).round(2).to_string())
print("\nKNOWN AT THE DATE: state x last EPS growth"); print(m.assign(grp=np.where(m.cyc.notna(),"cycles","control")).groupby(["grp","cell"]).agg(n=("ex","count"),pe_chg=("rr","median"),ex=("ex","median")).round(2).to_string())
print("\nstate -> next-year return over market, by group"); print(m[m.cyc.notna()].pivot_table(index="cyc",columns="state",values="ex",aggfunc=["median","count"]).round(2).to_string())
