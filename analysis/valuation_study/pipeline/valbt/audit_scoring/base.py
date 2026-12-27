from load import *
ln=np.log; f=lambda x:(np.exp(x)-1)*100
def get(path="sb"):
    Y=pd.read_parquet(path+"/scored.parquet"); X=pd.read_parquet(path+"/preds.parquet").set_index("pid")
    Y=Y.join(X[["ev","nd","xc","eb0"]].rename(columns=lambda c:"x_"+c),on="pid")
    Y["r"]=ln(Y.p_h/Y.price); K=Y[Y.ok_data&Y.gates&~Y.jump&~Y.delist&~((Y.date=="2024-09-01")&(Y["mode"]=="A"))].copy()
    K["fv_bear"]=K.fv_bear.clip(lower=1); p=(K.e_h>0)
    K["be"]=ln(K.e_h.where(p)/K.lv_base.where(K.lv_base>0)); K["bg"]=ln(K.e_h.where(p)/K.e0.where(K.e0>0)); K["err"]=ln(K.p_h/K.fv_base); K["me"]=K.err-K.be; K["mg"]=K.r-K.bg; K["up"]=ln(K.fv_base/K.price)
    K["trk"]=np.where(K.x_ev,"EV",K.ident)
    return Y,X,K
