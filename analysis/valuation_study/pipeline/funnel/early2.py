import pandas as pd, funnel as F
ok = F.ok
nf = lambda q: F.ind_ok(q) & (q.supply != "FAR OVERHANG")
X_early = lambda r: (pd.isna(r.rs3_pct) or r.rs3_pct < 40) or r.simba_stage == 4 or not r.above200
V = {
 "Funnel (V3B)": (lambda q: ok(q.v3b_pct >= 80) & nf(q), F.X_trend, "v3b_pct"),
 "Early lane": (lambda q: ok(q.rs3_pct >= 80) & ok(q.above50) & ok(q.above200) & nf(q), X_early, "rs3_pct"),
 "Early lane + industry rank top 30%": (lambda q: ok(q.rs3_pct >= 80) & ok(q.above50) & ok(q.above200) & nf(q) & ok(q.ind_rank_pct >= 70), X_early, "rs3_pct"),
 "Funnel + industry rank top 30%": (lambda q: ok(q.v3b_pct >= 80) & nf(q) & ok(q.ind_rank_pct >= 70), F.X_trend, "v3b_pct"),
}
rows = []
for k, (e, x, rk) in V.items():
    eq, tr, _ = F.sim(e, x, N=20, rank=rk, throttle=True)
    for pn, (a, b) in F.PER.items():
        rows.append(dict(variant=k, period=pn, **F.perf(eq, a, b)))
R = pd.DataFrame(rows); pd.set_option("display.width", 250)
for m in ("alpha_ew", "sharpe", "maxdd"):
    print("\n", m); print(R.pivot(index="variant", columns="period", values=m)[list(F.PER)].round(2).to_string())
