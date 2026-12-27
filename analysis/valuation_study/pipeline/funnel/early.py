import pandas as pd, funnel as F
ok = F.ok
for d in F.BY.values():
    d["blend"] = (d.v3b_pct.fillna(0) + d.rs3_pct.fillna(0)) / 2
nf = lambda q: F.ind_ok(q) & (q.supply != "FAR OVERHANG")
X_early = lambda r: (pd.isna(r.rs3_pct) or r.rs3_pct < 40) or r.simba_stage == 4 or not r.above200
V = {
 "Funnel (V3B top20, rank V3B)": (lambda q: ok(q.v3b_pct >= 80) & nf(q), F.X_trend, "v3b_pct"),
 "Early lane (RS3 top20 + >50&200DMA, rank RS3)": (lambda q: ok(q.rs3_pct >= 80) & ok(q.above50) & ok(q.above200) & nf(q), X_early, "rs3_pct"),
 "Blend (V3B or RS3 top20, rank avg)": (lambda q: (ok(q.v3b_pct >= 80) | (ok(q.rs3_pct >= 80) & ok(q.above50) & ok(q.above200))) & nf(q), F.X_trend, "blend"),
}
rows = []
for k, (e, x, rk) in V.items():
    eq, tr, _ = F.sim(e, x, N=20, rank=rk, throttle=True)
    for pn, (a, b) in F.PER.items():
        rows.append(dict(variant=k, period=pn, **F.perf(eq, a, b), trades=len(tr)))
R = pd.DataFrame(rows); pd.set_option("display.width", 250)
for m in ("cagr", "alpha_ew", "sharpe", "maxdd"):
    print("\n", m); print(R.pivot(index="variant", columns="period", values=m)[list(F.PER)].round(2).to_string())
print(R[R.period == "ALL 2018-26"][["variant", "trades"]])
