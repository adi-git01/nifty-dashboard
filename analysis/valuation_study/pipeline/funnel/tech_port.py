import pandas as pd, funnel as F
ok, base = F.ok, (lambda q: F.ok(q.v3b_pct >= 80) & F.ind_ok(q))
V = {
 "Base (V3B+industry+throttle)": base,
 "Base minus FAR OVERHANG": lambda q: base(q) & (q.supply != "FAR OVERHANG"),
 "Base minus VETO": lambda q: base(q) & (q.fx_state != "VETO"),
 "Base minus VETO & FAR OVERHANG": lambda q: base(q) & (q.supply != "FAR OVERHANG") & (q.fx_state != "VETO"),
 "Base + Gate-1": lambda q: base(q) & ok(q.gate1 == True),
 "Base + BUY NOW (hard gate)": lambda q: base(q) & ok(q.fx_action == "BUY NOW"),
 "Base + CLEAN AIR only": lambda q: base(q) & ok(q.supply == "CLEAN AIR"),
}
rows = []
for N in (10, 20):
    for k, e in V.items():
        eq, tr, _ = F.sim(e, F.X_trend, N=N, throttle=True)
        for pn, (a, b) in F.PER.items():
            rows.append(dict(N=N, variant=k, period=pn, **F.perf(eq, a, b)))
        print(N, k, flush=True)
R = pd.DataFrame(rows); R.to_csv("out/tech_port.csv", index=False)
pd.set_option("display.width", 250)
for m in ("alpha_ew", "sharpe", "maxdd"):
    print("\n", m); print(R.pivot_table(index=["variant", "N"], columns="period", values=m)[list(F.PER)].round(2).to_string())
