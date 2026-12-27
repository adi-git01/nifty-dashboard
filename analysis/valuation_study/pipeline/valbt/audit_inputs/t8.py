from h import *
import glob
pd.set_option("display.width",220); pd.set_option("display.max_rows",300)
C=pd.read_parquet(B+"/data/close.parquet").ffill(); X=pd.concat([pd.read_parquet(f) for f in glob.glob(B+"/data/pred_*.parquet")]); X["t"]=X.ticker+".NS"
J=pd.read_csv(B+"/data/jumps.csv",parse_dates=["date"]).rename(columns={"ticker":"t"}); S=pd.read_csv("jumps_small.csv",parse_dates=["date"])
print("jumps.csv",len(J),J.columns.tolist()); 
def rev(r):
    s=C[r.t]; i=s.index.get_loc(r.date); a=s.iloc[max(i-3,0):i].median(); b=s.iloc[i+1:i+16]
    return bool(len(b) and (np.abs(np.log(b/a))<0.12).any())
S=S[["date","t","ln"]].copy(); S["rev"]=S.apply(rev,axis=1); st=S[~S.rev].copy(); st["f"]=np.exp(st.ln)
fr=[1/2,1/3,2/3,3/4,1/4,1/5,1/10,2/5,3/5,4/5,3/10,1/20,5/6,1/6,5/7,3/8]
def near(f):
    g=f if f<1 else 1/f; k=min(fr,key=lambda x:abs(np.log(g/x))); return k if abs(np.log(g/k))<.05 else np.nan
st["near"]=st.f.map(near); st=st[st.t.isin(X.t)&(st.date>"2012-02-01")]
rows=[]
for r in st.itertuples():
    b=X[(X.t==r.t)&(X.date<r.date)]; rows.append((len(b), (b.price/b.ttm_eps).round(0).tolist()[:12]))
st["n_pred_before"]=[a for a,_ in rows]; st["pe"]=[b for _,b in rows]
print("BIG >.6 sticking"); print(st[st.ln.abs()>.6].sort_values("date").to_string()); print("SMALL sticking, near CA ratio"); print(st[(st.ln.abs()<=.6)&st.near.notna()&(st.ln<0)].sort_values("date").to_string())
