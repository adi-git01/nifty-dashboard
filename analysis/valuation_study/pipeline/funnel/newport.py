import numpy as np, pandas as pd, funnel as F
N = pd.read_parquet("data/weekly_newfeat.parquet")
N = N[N.liquid]
# design-only selection (2018-21 IC |>=0.06|), sign from design half
SIG = {"resid_mom": 1, "eff_ratio": 1, "dist3y": 1, "clv50": 1, "selloff_res": 1, "turn_growth": 1, "ind_rel3m": 1,
       "days_since_hi": -1, "beta": -1, "d_roce": -1, "d_opm2": -1}
PRICE = ["resid_mom", "eff_ratio", "dist3y", "clv50", "days_since_hi"]  # robust core (held in both halves)
g = N.groupby("date")
for c, s in SIG.items():
    N[c + "_p"] = g[c].rank(pct=True) * 100 if s > 0 else (1 - g[c].rank(pct=True)) * 100 + 0
N["newcomp"] = N[[c + "_p" for c in SIG]].mean(axis=1, skipna=True)
N["corecomp"] = N[[c + "_p" for c in PRICE]].mean(axis=1, skipna=True)
N["newcomp_pct"] = N.groupby("date").newcomp.rank(pct=True) * 100
N["core_pct"] = N.groupby("date").corecomp.rank(pct=True) * 100
N["cc_pct"] = N.groupby("date").cash_conv.rank(pct=True) * 100
F.W = F.W.merge(N[["ticker", "date", "newcomp_pct", "core_pct", "cc_pct", "eff_ratio"]], on=["ticker", "date"], how="left")
F.W["blend"] = (F.W.v3b_pct + F.W.core_pct) / 2
F.BY = {d: x.set_index("ticker") for d, x in F.W.groupby("date")}
ok = F.ok
nf = lambda q: F.ind_ok(q) & (q.supply != "FAR OVERHANG")
Xc = lambda col: (lambda r: (pd.isna(getattr(r, col)) or getattr(r, col) < 50) or r.simba_stage == 4 or not r.above200)
V = {
 "1 Funnel (V3B rank)": (lambda q: ok(q.v3b_pct >= 80) & nf(q), F.X_trend, "v3b_pct"),
 "2 Funnel, ranked by new core score": (lambda q: ok(q.v3b_pct >= 80) & nf(q), F.X_trend, "core_pct"),
 "3 New core score alone (top20)": (lambda q: ok(q.core_pct >= 80) & nf(q), Xc("core_pct"), "core_pct"),
 "4 New 11-factor score alone (top20)": (lambda q: ok(q.newcomp_pct >= 80) & nf(q), Xc("newcomp_pct"), "newcomp_pct"),
 "5 V3B + core blend (top20)": (lambda q: ok(q.blend >= 80) & nf(q), Xc("blend"), "blend"),
 "6 Funnel + cash conversion top 60%": (lambda q: ok(q.v3b_pct >= 80) & nf(q) & ok(q.cc_pct >= 40), F.X_trend, "v3b_pct"),
 "7 Funnel + trend efficiency > 0.15": (lambda q: ok(q.v3b_pct >= 80) & nf(q) & ok(q.eff_ratio > 0.15), F.X_trend, "v3b_pct"),
}
rows = []
for k, (e, x, rk) in V.items():
    for n in (10, 20):
        eq, tr, _ = F.sim(e, x, N=n, rank=rk, throttle=True)
        for pn, (a, b) in F.PER.items():
            rows.append(dict(variant=k, N=n, period=pn, **F.perf(eq, a, b)))
    print(k, flush=True)
R = pd.DataFrame(rows); R.to_csv("out/newport.csv", index=False); pd.set_option("display.width", 250)
for m in ("alpha_ew", "sharpe", "maxdd"):
    print("\n", m); print(R.pivot_table(index=["variant", "N"], columns="period", values=m)[list(F.PER)].round(2).to_string())
