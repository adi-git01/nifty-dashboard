from base import *
Y,X,K=get()
# extra.py xc
m=K.copy(); xcn=(~m.x_ev)&(m.x_xc>0); print("xc names share",round(100*xcn.mean(),1),"xc/price med",(m.x_xc/m.price)[xcn].median().round(2))
base=np.where(m.x_ev,m.x_eb0*m.spot-m.x_nd,m.lev0*m.spot+m.x_xc)/m.price; m["b0"]=base; print("identity today's-multiple FV at t0 / price: ex xc",m.b0[~xcn].describe().round(3).to_dict(),"xc names",m.b0[xcn].describe().round(3).to_dict())
eb=(m.fv_base+m.x_nd)/m.m_base; same=np.where(m.x_ev,eb*m.spot-m.x_nd,m.lv_base*m.spot+m.x_xc); fix=np.where(m.x_ev,eb*m.spot-m.x_nd,m.lv_base/m.lev0*(m.price-m.x_xc)+m.x_xc); m["same"]=same; m["fix"]=fix
print("same<=0/NaN dropped",(~(m.same>0)).groupby(m.h).sum().to_dict(), "their px", f(m.r[(m.h==1)&~(m.same>0)].median()),"engine miss there",f(m.err[(m.h==1)&~(m.same>0)].abs().median()))
for h in (1,3):
    g=m[(m.h==h)&(m.same>0)&(m.fix>0)]; e=lambda c,q=g: (f(ln(q.p_h/q[c]).abs().median()).round(1),f(ln(q.p_h/q[c]).median()).round(1)); qx=g[xcn.reindex(g.index)]; print(h,"all same",e("same"),"fixed",e("fix"),"| xc names n",len(qx),"same",e("same",qx),"fixed",e("fix",qx),"flat",f(g.r.abs().median()).round(1))
# floor
print("EV floor=1 rows, |err| median", f(K.err[K.x_ev&(K.fv_base<=1.0001)].abs().median()))
# basis errors
bad=["CGCL","GPIL","MOTILALOFS","PARAS","REDTAPE","SHARDAMOTR","BANSALWIRE","SILVERTUC","SBCL","PASHUPATI","VGL","JSLL","UEL","SADHNANIQ","DIACABS","AQYLON"]
b=K.ticker.isin(bad); print("basis-suspect kept rows",b.sum(),K[b].groupby("ticker").size().to_dict(),"miss",f(K.err[b&(K.h==1)].abs().median()),"FV/px",f(K.up[b&(K.h==1)].median()))
# pre-as-of jumps (own multiple/hi52 corrupted)
J=pd.read_csv(D+"/jumps.csv",parse_dates=["date"])
# frozen after
C=pd.read_parquet(D+"/close.parquet"); fr=[]
for r in K[K.h>=1].itertuples():
    w=C[r.ticker+".NS"]; w=w[(w.index>r.date)&(w.index<=r.dt_h)].tail(60); 
    if len(w.dropna())==0 or (w.diff().dropna()==0).mean()>.9: fr.append((r.ticker,str(r.date.date()),r.h,round(f(r.r),1),len(w.dropna())))
print("frozen price at horizon",len(fr),fr[:40])
# cross: yahoo price gaps bigger than .2 matched with demergers
L=ln(C.ffill()).diff(); c=pd.read_csv(R+"/data/nse/corp_actions.csv",parse_dates=["ex_date"]); dm=c[(c.kind=="demerger")]; o=[]
for r in dm.itertuples():
    t=r.symbol+".NS"
    if t in L and r.ex_date in L.index: o.append((r.symbol,str(r.ex_date.date()),round(L.at[r.ex_date,t],2)))
print("NSE demergers Yahoo move",o)
# survivors
