import pandas as pd, funnel as F
V = F.VARIANTS
V["A+F V3B + throttle"] = (V["A  V3B top-ranked, exit V3B<50"][0], V["A  V3B top-ranked, exit V3B<50"][1], dict(throttle=True))
V["A+X V3B entry, trend exit"] = (V["A  V3B top-ranked, exit V3B<50"][0], F.X_trend, {})
V["A+X+F"] = (V["A  V3B top-ranked, exit V3B<50"][0], F.X_trend, dict(throttle=True))
V["C+F+ind-not-HE V3B any stage"] = (lambda q: F.ok(q.v3b_pct >= 80) & F.ind_ok(q), F.X_trend, dict(throttle=True))
keys = ["A  V3B top-ranked, exit V3B<50", "A+F V3B + throttle", "A+X V3B entry, trend exit", "A+X+F",
        "C  B + industry not HARD_EXIT", "F  C + market throttle", "C+F+ind-not-HE V3B any stage", "D  C + BUY NOW timing"]
rows = []
for N in (10, 20, 30):
    for k in keys:
        e, x, kw = V[k]
        eq, tr, _ = F.sim(e, x, N=N, **kw)
        for pn, (a, b) in F.PER.items():
            rows.append(dict(N=N, variant=k, period=pn, **F.perf(eq, a, b)))
        print(N, k, flush=True)
R = pd.DataFrame(rows); R.to_csv(f"{F.O}/robust.csv", index=False)
pd.set_option("display.width", 250)
for m in ("alpha_ew", "sharpe", "maxdd"):
    print("\n", m); print(R.pivot_table(index=["variant", "N"], columns="period", values=m)[list(F.PER)].round(2).to_string())
