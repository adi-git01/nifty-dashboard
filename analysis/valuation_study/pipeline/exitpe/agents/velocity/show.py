import re,sys
sec=None;D={};S=[]
for l in open("p4.txt"):
    if l.startswith("=="): sec=l.strip("= \n"); S.append(sec); D[sec]={}
    else:
        p=l.split()
        if len(p)>=16 and p[0]!="n" and p[1]!="NaN": D[sec][p[0]]=dict(zip("n dates b lo hi mae0 dmae dmed better xs0 dxs xsb r0 r1 rkb".split(),p[1:]))
for s in S:
    print("\n==",s); print(" "*14,"n dates b[lo,hi] mae0 dmae better | xs0 dxs xsbetter | rank0 rank1 better")
    for f,x in D[s].items():
        if any(k in f for k in("npos","accel2","ebitda","qoq")): continue
        print(f"{f:14s} {float(x['n']):.0f} {float(x['dates']):.0f} {x['b']}[{x['lo']},{x['hi']}] {x['mae0']} {x['dmae']} {x['better']} | {x['xs0']} {x['dxs']} {x['xsb']} | {x['r0']} {x['r1']} {x['rkb']}")
