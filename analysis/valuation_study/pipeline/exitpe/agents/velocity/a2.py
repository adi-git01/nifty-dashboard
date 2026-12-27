from lib import *
v,e=load(); F=[f"{m}_{d}" for m in MET for d in DEF]+["runrate","margin_yoy","pm"]
print("engine velocity coverage",e[e.h==1].groupby("date").core_yoy.agg(["size","count"]).T.to_string())
for lab,y in(("ln(mstar/m0)","t0"),("ln(mstar/m_base)","tb"),("price change","r"),("engine's own EPS growth forecast ln(E_base/E0)","egf")):
    print("--",lab); print(pd.DataFrame({f:{f"h{h} {'exCov' if x else ''}":fmt(bydate(e[(e.h==h)&(~e.date.isin(COV) if x else True)],f,y)) for h in(.5,1,2) for x in(0,1)} for f in F}).T.to_string())
print("\nby date, h=1"); print(pd.DataFrame({(f,y):bydate(e[e.h==1],f,y) for f in("eps_yoy","core_yoy","core_accel","sales_yoy","sales_accel","core_sue","eps_ttm_g","core_ttm_g") for y in("t0","tb","r")}).round(2).T.to_string())
