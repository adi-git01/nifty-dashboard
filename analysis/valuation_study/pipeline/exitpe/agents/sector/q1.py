from lib import *
e=eng()
def cell(x):
    k=x[x.e_h.notna()]
    return pd.Series(dict(n=len(x),n_e=len(k),be_med=k.be2.median(),miss=(k.be2<0).mean(),loss=(k.be2==-np.inf).mean(),L=x.L.median(),A=k.A.median(),B=x.B.median(),S=x.S.median(),r=x.r.median()))
print("be_med=actual/planned earnings (ln), L=ln(mstar/m_base) on planned E, A=multiple paid on actual E vs engine's; B=engine vs today's multiple; S=ln(mstar/m0)")
for lab,x in(("ALL",e),("ex covid",e[~e.date.isin(COV)])):
    print("\n#####",lab); print(x.groupby("h").apply(cell).round(2)); print(x.groupby(["date","h"]).apply(cell).round(2))
    y=x[x.h.isin([1,2])]
    for k in("ss","st_state","v3","cs","sector","kind","regime"): print(y.groupby(k).apply(cell).round(2))
    z=y[(y.ss!="na")&(y.cs!="na")]; print(z.groupby(["ss","cs"]).apply(cell).round(2)); print(z.groupby(["h","ss","cs"]).apply(cell).round(2))
