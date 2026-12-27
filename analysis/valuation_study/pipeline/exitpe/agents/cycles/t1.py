from lib import *
pd.set_option("display.width",250); pd.set_option("display.max_columns",40); pd.set_option("display.max_rows",500)
m=feats(march()); print(m.shape,m.date.min(),m.date.max(),"last outcome date",m[m.f_ret.notna()].date.max())
c=m[m.cyc.notna()]; print(c.groupby("cyc").agg(cos=("ticker","nunique"),rows=("price","size"),out=("f_ret","count"),pe=("pe","count"),roe=("roe_avg","count"),st=("state","count"),npe=("norm_pe","count"),pbg=("pb_gap","count")))
print("washout dates",m[~m.on].date.dt.date.unique()); print(m.groupby("date")[["med_b200","mkt_pb","mkt_f_ret"]].first().round(2).T.to_string())
for g in G:
    x=c[c.cyc==g]; print("\n=====",g,sorted(x.ticker.unique()))
    a=x.groupby("date").agg(n=("price","size"),pe=("pe","median"),pb=("pb","median"),pe_avg=("pe_avg","median"),roe=("roe","median"),roe_avg=("roe_avg","median"),eps_g=("eps_g","median"),state=("state",lambda s:s.mode().iat[0] if s.notna().any() else "-"),f_ret=("f_ret","median"),f_feps=("f_eps",lambda s:np.nanmedian((s/x.loc[s.index,"eps"]).where(x.loc[s.index,"eps"]>0)) if s.notna().any() else np.nan))
    a["mkt"]=x.groupby("date").mkt_f_ret.first(); a.index=a.index.date; print(a.round(2).to_string())
