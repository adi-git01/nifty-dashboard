"""Layer A: warranted value. At each date, learn what the market pays for fundamentals from OTHER companies (last 4 quarters, no outcomes)."""
from lib import *
from sklearn.linear_model import Ridge
p=load(); pos=lambda s:s.clip(lower=0)
f=lambda c:p["t_"+c].fillna(p[c]); eq,sa,op,co,np_=p.equity,f("sales"),f("op"),f("core"),f("np")
K=(pos(eq)+np.where(p.fin==1,0,.4*pos(sa))+3*pos(np_)).where(lambda z:z>0); p["K"]=K
Z=pd.DataFrame(dict(eq=eq/K,sa=sa/K,op=op/K,co=co/K,npk=np_/K,cfo=p.cfo/K,fcf=p.fcf3/K,bor=p.borrowings/K,inv=p.investments/K,norm=p.roe_av*eq/K,marn=(p.mar_avg*sa-p.dep.fillna(0)-p.interest.fillna(0))/K,own=(p.eps*p.sh/p.np).clip(.3,1.3),lnK=np.log(K)),index=p.index).clip(-20,20)
Q=["sg1","sg3","sg5","opg3","eqg3","mar","mar_avg","mar_sd","mar_pos","roe_t","roe_sd","roe_av","roce","roce_avg","cfo_np","cfo_op","lev","accr","ag","cwip_fa","fa_turn","wc","icov","payout","tg_np","tg_op","tg_sales","qg_op","qg_sales","dmar","acc","fin","n_fy"]
X=pd.concat([Z,p[Q]],axis=1); y=np.log(p.mcap/K); 
ind=p.industry.fillna(p.sector); num=X.fillna(X.groupby(p.date).transform("median")).fillna(0); num=num.groupby(p.date).transform(lambda s:((s.rank(pct=True)-.5)*3.46)); dates=sorted(p.date.unique())
def job(i,k):
    w=(p.date.isin(dates[max(0,i-3):i+1])&y.notna()).values; te=(p.date==dates[i]).values&(p.g5==k).values&y.notna().values; tr=w&(p.g5!=k).values
    dm=y[tr].groupby(p.date[tr]).median(); yt=y[tr]-p.date[tr].map(dm); md=dm.iloc[-1]
    # peers: industry average residual of other companies, shrunk
    m=lgb.LGBMRegressor(n_estimators=260,learning_rate=.04,num_leaves=15,min_child_samples=30,subsample=.7,subsample_freq=1,colsample_bytree=.5,reg_lambda=5,objective="huber",alpha=1.0,n_jobs=1,verbose=-1).fit(X[tr],yt)
    r=Ridge(alpha=50).fit(num[tr],yt); a=.65*m.predict(X[te])+.35*r.predict(num[te]); b=.65*m.predict(X[tr])+.35*r.predict(num[tr])
    res=(yt-b*1.0); g=res.groupby(ind[tr]).agg(["mean","count"]); adj=(g["mean"]*g["count"]/(g["count"]+12)); a=a+ind[te].map(adj).fillna(0).values
    return pd.DataFrame(dict(i=p.index[te],w=a+md))
if __name__=="__main__":
    o=pd.concat(Parallel(4)(delayed(job)(i,k) for i in range(len(dates)) for k in range(5))).set_index("i").w
    p["wln"]=o; p["gap"]=(p.wln-y).clip(-2.5,2.5)          # >0: the market pays less than for similar businesses
    p["gap"]-=p.groupby("date").gap.transform("median"); p=p.sort_values(["ticker","date"]); g=p.groupby("ticker").gap; p["gap_own"]=p.gap-g.transform(lambda s:s.shift(1).rolling(8,min_periods=3).mean()); p["gap_lag"]=g.shift(4); p=p.sort_index()
    p[["ticker","date","gap","gap_own","gap_lag","wln","K"]].to_parquet(S+"warrant.parquet"); yy=y-y.groupby(p.date).transform("median"); print("explains",round(1-((p.gap)**2).mean()/(yy.var()),3),"of the spread in valuations; typical gap",round(miss(p.gap),1),"%")
    d=p[(p.date+pd.DateOffset(years=1)<=CUT)&(p.fold>=3)]
    for h in(.5,1,2,3):
        z=p[(p.date+pd.DateOffset(months=H[h])<=CUT)&(p.fold>=3)]; ic=lambda c:z[z["y_%s"%h].notna()].groupby("date").apply(lambda g:g[c].corr(g["y_%s"%h],method="spearman"))
        print(h,{c:(round(ic(c).mean(),3),f"{(ic(c)>0).sum()}/{ic(c).notna().sum()}") for c in("gap","gap_own","ep","bp","m12_1","rs_63","vol")})
