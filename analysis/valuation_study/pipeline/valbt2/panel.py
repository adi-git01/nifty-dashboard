"""Named panel, picked by rule: in every size x business-type cell take the most-traded name; as-of dates rotate through the regimes. No outcome is used."""
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()): from analyse import *
S=M[M.h==3].copy(); dates=[pd.Timestamp(x) for x in ("2018-09-01","2020-03-31","2021-09-01","2022-09-01","2019-09-01","2020-09-01","2017-09-01","2023-09-01")]
caps=["Large","Mid","Small","Micro"]; types=["Steady compounder","Cyclical / erratic","Commodity","Lender","Asset-heavy","Ordinary"]; out=[]; used=set(); k=0
for c in caps:
    for t in types:
        for j in range(len(dates)):
            d=dates[(k+j)%len(dates)]; g=S[(S.cap==c)&(S.type==t)&(S.date==d)&~S.ticker.isin(used)]
            if len(g): r=g.sort_values("turn",ascending=False).iloc[0]; out.append(r.pid); used.add(r.ticker); k+=1; break
def panel():
    rows=[]
    for p in out:
        g=M[M.pid==p].set_index("h"); r=g.loc[3]; z=lambda h,c: g.at[h,c] if h in g.index else "-"
        rows.append(dict(stock=r.ticker,cap=r.cap,type=r.type,asof=r.date.strftime("%b %Y"),price=r.price,rating=r.raw,**{f"{h}y":f"{g.at[h,'p_h']:.0f} vs {g.at[h,'fv_bear']:.0f}/{g.at[h,'fv_base']:.0f}/{g.at[h,'fv_bull']:.0f} {z(h,'zone')}" for h in (1,3) if h in g.index},biz3=f"{f(r.bg):+.0f}% (plan {f(np.log(r.lv_base/r.lev0)) if r.lev0>0 and r.lv_base>0 else np.nan:+.0f}%) {r.bzone}",px3=f"{f(r.r):+.0f}%"))
    return pd.DataFrame(rows)
if __name__=="__main__": print(panel().to_string())
