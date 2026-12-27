from pre import *; import time
pd.set_option('display.width',240,'display.max_columns',60)
def run(X,poison,parts=("A","N","W","P")):
    g=ns(X if poison else None,parts); i=list(g["D"]).index(pd.Timestamp(X)); 
    g["D"]=g["D"][i:i+1]; ts=sorted(set(g["N"].tk)|set(g["W"].tk))
    return pd.DataFrame(g["work"](ts)).set_index("ticker")
for X in("2020-12-01","2021-06-01","2024-12-01","2025-12-01"):
    t=time.time(); a=run(X,0)
    for parts in(("A","N","W","P"),("A",),("N","W","P")):
        b=run(X,1,parts); f=[c for c in a.select_dtypes("number")]; ix=a.index.intersection(b.index)
        A,B=a.loc[ix,f],b.loc[ix,f]; diff=~(np.isclose(A,B,equal_nan=True,rtol=1e-9)); D=pd.DataFrame(diff,index=ix,columns=f)
        print(X,parts,"rows",len(a),len(b),"rows changed",D.any(axis=1).mean().round(3),"cols",D.mean()[lambda s:s>0].sort_values(ascending=False).round(2).head(12).to_dict(),round(time.time()-t))
