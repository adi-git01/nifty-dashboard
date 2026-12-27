from lib import *
pd.set_option('display.width',220,'display.max_columns',99,'display.max_rows',200)
d=load()
# realised-multiple persistence (diagnostic only): later price / later ACTUAL earnings
q=d[(d.e_h>0)&(d.e0>0)&(d.kind=='P/E')].copy(); q['a']=np.log(q.price/q.e0/q.m_base); q['b']=np.log(q.p_h/q.e_h/q.m_base)
for h in H:
    g=q[q.h==h]
    if len(g)<100: print(h,'too few actual earnings',len(g)); continue
    D=pd.get_dummies(g.date).astype(float).values; D=D[:,D.sum(0)>0]; print('realised PE persistence',h,len(g),round(lad(np.c_[g.a,D],g.b.values)[0],3),{str(k.date()):round(lad(np.c_[s.a,np.ones(len(s))],s.b.values)[0],2) for k,s in g.groupby('date') if len(s)>50})
# within-date rank correlation of as-of features with later return
d['up_eng']=np.log(d.fv_base/d.price); d['up_tm']=np.log(d.fv_now/d.price); d['size']=np.log(d.mcap); d['lturn']=np.log(d.turn/d.mcap); d['kshare']=d.K/d.price
d['own_gap']=np.where(d.own>0,np.log(d.own/d.spot),np.nan); d['peer_gap']=np.log(d.peer/d.spot); d['ownpeer']=np.log(d.own/d.peer); d['ey']=1/d.m0; d['lm0']=np.log(d.m0); d['lmb']=np.log(d.m_base); d['clean']=(d.v3=='CLEAN_STAGE2')*1.; d['hard']=(d.v3=='HARD_EXIT')*1.; d['one']=np.log(d.ttm_eps/d.lev0)
F='up_eng up_tm prem eg own_gap peer_gap ownpeer lm0 lmb size lturn kshare g_base roce_med opm_rng s_cagr np_worst np_neg yrs u hurdle pm pu pb clean hard one'.split()
R=[]
for h in H:
    for dt,g in d[d.h==h].groupby('date'):
        for f in F:
            s=g[[f,'r']].astype(float).dropna(); R.append((f,h,str(dt.date()),spearmanr(s[f],s.r)[0] if s[f].nunique()>1 else np.nan))
R=pd.DataFrame(R,columns=['f','h','dt','ic']); p=R.pivot(index='f',columns=['h','dt'],values='ic'); 
m=R.groupby(['f','h']).ic.mean().unstack().round(3); print(p.round(2).loc[F].to_string()); print(m.loc[F])
