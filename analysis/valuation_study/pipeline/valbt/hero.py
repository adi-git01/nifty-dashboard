import re,json,sys
s=open("/tmp/valstudy/valbt/run.py").read()
s=s.split('if __name__=="__main__":')[0]
s=s.replace('rows=[]; fails={}','return ctx,px,pd,V,dt,al'); exec(compile(s,"r","exec"))
for a in sys.argv[1:]:
    dt_,mode=a.split(":"); ctx,px,_,V_,dt,al=one((dt_,mode)); t="HEROMOTOCO.NS"
    r=V.value_stock(t,ctx,price=float(px[t]),n=1500,knobs=False,as_of=dt); m=r["multiple"]
    print("\n###",a,{k:(round(v,2) if isinstance(v,float) else v) for k,v in m.items() if k not in("peer_names",)}); print("peers",str(m.get("peer_names"))[:600]); print("v3",{k:v for k,v in r["v3_cycle"].items()}); print("notes",[str(n)[:260] for n in (r.get("notes") or []) if re.search("mult|HARD|SOFT|peer|anchor|PE|cap",str(n))][:12])
    print("growth",r["scenario_inputs"].get("growth"))
