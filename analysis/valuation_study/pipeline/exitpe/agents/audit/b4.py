from pre import *; import time
def run(X,poison,parts):
    g=ns(X if poison else None,parts); i=list(g["D"]).index(pd.Timestamp(X)); g["D"]=g["D"][i:i+1]; ts=sorted(set(g["N"].tk)|set(g["W"].tk))[::4]
    return pd.DataFrame(g["work"](ts)).set_index("ticker")
for X in("2020-12-01","2024-12-01","2025-12-01"):
    P=("A","N","W","P"); a=run(X,0,P)
    for parts in(P,("N","W","P")):
        b=run(X,1,parts); f=list(a.select_dtypes("number")); ix=a.index.intersection(b.index); A,B=a.loc[ix,f].astype(float),b.loc[ix,f].astype(float); D=pd.DataFrame(~np.isclose(A,B,equal_nan=True,rtol=1e-9),index=ix,columns=f); Dy=(A.eps_yoy-B.eps_yoy).abs(); print(X,parts,len(a),len(b),"any changed",D.any(axis=1).mean().round(3),{c:round(D[c].mean(),2) for c in("eps_yoy","core_yoy","eps_accel","sales_yoy","ttm_eps_q","mcap","price","mom12","turn")},"eps_yoy change >.02",(Dy>.02).mean().round(3),"growth-only unchanged when ttm scaled:",(np.log(A.ttm_eps_q/B.ttm_eps_q).abs()>.05).mean().round(3))
