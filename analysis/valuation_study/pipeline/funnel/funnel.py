"""Q2: portfolio-level funnel. Each Friday: qualifiers pass the funnel layers, top-ranked fill free slots (max N, equal
weight of current equity), held names exit on rule breaks, fills at next open, 0.25% per side, cash earns 6%/yr.
Walk-forward: design 2018-2021, validation 2022-2023, holdout 2024-2026.
"""
import numpy as np
import pandas as pd

D = "/tmp/valstudy/funnel/data"
O = "/tmp/valstudy/funnel/out"
COST, CASH = 0.0025, 0.06 / 52

W = pd.read_parquet(f"{D}/weekly_enriched.parquet")
P = pd.read_parquet(f"{D}/prices_10y.parquet", columns=["date", "Open", "Close", "ticker"])
P["date"] = pd.to_datetime(P.date).astype("datetime64[ns]")
W = W.sort_values(["ticker", "date"])
nx = []
for t, g in W.groupby("ticker", sort=False):
    p = P[P.ticker == t].sort_values("date")
    m = pd.merge_asof(g[["date"]].reset_index(), p[["date", "Open"]].rename(columns={"date": "pd"}),
                      left_on="date", right_on="pd", direction="forward", allow_exact_matches=False)
    nx.append(m.set_index("index").Open)
W["nopen"] = pd.concat(nx)
W = W[(W.date >= "2017-12-29") & W.nopen.notna()]
DATES = sorted(W.date.unique())
BY = {d: g.set_index("ticker") for d, g in W.groupby("date")}
bm = P[P.ticker == "^CRSLDX"].set_index("date").Close
bmw = bm.reindex(pd.DatetimeIndex(DATES), method="ffill")
# survivorship-matched baseline: equal-weight all liquid names in the same (today's) universe, rebalanced weekly
_w = W[["ticker", "date", "close", "liquid"]].copy()
_w["nxt"] = _w.groupby("ticker").close.shift(-1)
_r = _w[_w.liquid].assign(r=lambda x: (x.nxt / x.close - 1).clip(-0.5, 1.0)).groupby("date").r.mean()
eww = (1 + _r.reindex(pd.DatetimeIndex(DATES)).fillna(0)).cumprod().shift(1).fillna(1.0)


def sim(entry, exitf, N=15, rank="v3b_pct", throttle=False, trail=None):
    eq_cash, pos = 1.0, {}  # pos: t -> dict(val, last, peak, stop)
    curve, trades, turn = [], [], 0.0
    for i, d in enumerate(DATES):
        X = BY[d]
        # mark to market at this Friday close
        for t, p in pos.items():
            if t in X.index:
                c = X.at[t, "close"]
                p["val"] *= c / p["last"]
                p["last"] = c
                p["peak"] = max(p["peak"], c)
        eq_cash *= 1 + CASH
        equity = eq_cash + sum(p["val"] for p in pos.values())
        curve.append(equity)
        if i == len(DATES) - 1:
            break
        # exits
        for t in list(pos):
            if t not in X.index:
                continue
            r = X.loc[t]
            p = pos[t]
            hit = exitf(r) or r.close < p["stop"] or (trail and r.close < (1 - trail) * p["peak"])
            if hit and pd.notna(r.nopen):
                v = p["val"] * r.nopen / r.close * (1 - COST)
                trades.append((t, p["d"], d, (v / p["cost"] - 1) * 100))
                eq_cash += v
                turn += v
                del pos[t]
        # entries
        slots = N
        if throttle and pd.notna(X.mkt_exp.iloc[0]):
            slots = int(round(N * float(X.mkt_exp.iloc[0])))
        free = slots - len(pos)
        if free > 0:
            q = X[X.liquid & ~X.index.isin(list(pos))]
            q = q[entry(q)].sort_values(rank, ascending=False).head(free)
            size = equity / N
            for t, r in q.iterrows():
                if eq_cash < size * 0.5:
                    break
                amt = min(size, eq_cash)
                eq_cash -= amt
                turn += amt
                px = r.nopen * (1 + COST)
                stop = r.fx_stop if pd.notna(r.fx_stop) and r.fx_stop < r.close else 0
                pos[t] = dict(val=amt * r.close / px, last=r.close, peak=r.close, stop=stop, d=d, cost=amt)
    eq = pd.Series(curve, index=pd.DatetimeIndex(DATES))
    return eq, pd.DataFrame(trades, columns=["ticker", "entry", "exit", "ret"]), turn


def perf(eq, a, b):
    e = eq[(eq.index >= a) & (eq.index <= b)]
    bb = bmw[(bmw.index >= a) & (bmw.index <= b)]
    yrs = (e.index[-1] - e.index[0]).days / 365.25
    cagr = (e.iloc[-1] / e.iloc[0]) ** (1 / yrs) - 1
    bc = (bb.iloc[-1] / bb.iloc[0]) ** (1 / yrs) - 1
    ee = eww[(eww.index >= a) & (eww.index <= b)]
    ec = (ee.iloc[-1] / ee.iloc[0]) ** (1 / yrs) - 1
    r = e.pct_change().dropna()
    return dict(cagr=cagr * 100, n500=bc * 100, alpha=(cagr - bc) * 100, ew_univ=ec * 100, alpha_ew=(cagr - ec) * 100,
                sharpe=r.mean() / r.std() * np.sqrt(52), maxdd=((e / e.cummax()) - 1).min() * 100)


PER = {"ALL 2018-26": ("2018-01-01", "2026-12-31"), "DESIGN 18-21": ("2018-01-01", "2021-12-31"),
       "VALID 22-23": ("2022-01-01", "2023-12-31"), "HOLDOUT 24-26": ("2024-01-01", "2026-12-31")}

ok = lambda c: c.fillna(False).astype(bool)
stage2 = lambda q: ok(q.simba_stage == 2) & ok(q.above200)
ind_ok = lambda q: q.ind_state.fillna("OTHER") != "HARD_EXIT"
X_base = lambda r: (r.v3b_pct < 50) if pd.notna(r.v3b_pct) else True
X_trend = lambda r: X_base(r) or r.simba_stage == 4 or (not r.above200)
X_ind = lambda r: X_trend(r) or r.ind_state == "HARD_EXIT"
X_loose = lambda r: (r.v3b_pct < 30 if pd.notna(r.v3b_pct) else True) or r.simba_stage == 4

VARIANTS = {
    "A  V3B top-ranked, exit V3B<50": (lambda q: ok(q.v3b_pct >= 80), X_base, {}),
    "B  A + Stage-2 entry/exit": (lambda q: ok(q.v3b_pct >= 80) & stage2(q), X_trend, {}),
    "C  B + industry not HARD_EXIT": (lambda q: ok(q.v3b_pct >= 80) & stage2(q) & ind_ok(q), X_trend, {}),
    "C2 C + industry exit": (lambda q: ok(q.v3b_pct >= 80) & stage2(q) & ind_ok(q), X_ind, {}),
    "D  C + BUY NOW timing": (lambda q: ok(q.v3b_pct >= 80) & stage2(q) & ind_ok(q) & ok(q.fx_action == "BUY NOW"), X_trend, {}),
    "E  C + PIT earnings gate": (lambda q: ok(q.v3b_pct >= 80) & stage2(q) & ind_ok(q) & ok(q.ei_pass == True), X_trend, {}),
    "F  C + market throttle": (lambda q: ok(q.v3b_pct >= 80) & stage2(q) & ind_ok(q), X_trend, dict(throttle=True)),
    "G  C + 25% trailing stop": (lambda q: ok(q.v3b_pct >= 80) & stage2(q) & ind_ok(q), X_trend, dict(trail=0.25)),
    "H  C, loose exit (V3B<30 or Stage4)": (lambda q: ok(q.v3b_pct >= 80) & stage2(q) & ind_ok(q), X_loose, {}),
    "I  C + Ghoomega>=5": (lambda q: ok(q.v3b_pct >= 80) & stage2(q) & ind_ok(q) & ok(q.g_n >= 5), X_trend, {}),
    "J  RS6 top20% + Stage2 (no V3B)": (lambda q: ok(q.rs6_pct >= 80) & stage2(q), lambda r: (r.rs6_pct < 50 if pd.notna(r.rs6_pct) else True) or r.simba_stage == 4 or not r.above200, dict(rank="rs6_pct")),
    "K  Stage2 + BUY NOW only (no RS)": (lambda q: stage2(q) & ok(q.fx_action == "BUY NOW"), lambda r: r.simba_stage == 4 or not r.above200, dict(rank="rs6_pct")),
}

if __name__ == "__main__":
    import sys
    only = sys.argv[1:] or list(VARIANTS)
    rows, curves = [], {}
    for k in VARIANTS:
        if not any(k.startswith(o) for o in only):
            continue
        e, x, kw = VARIANTS[k]
        eq, tr, turn = sim(e, x, **kw)
        curves[k] = eq
        yrs = (eq.index[-1] - eq.index[0]).days / 365.25
        for pn, (a, b) in PER.items():
            rows.append(dict(variant=k, period=pn, **perf(eq, a, b), trades=len(tr), hit=(tr.ret > 0).mean() * 100,
                             avg_win=tr.ret[tr.ret > 0].mean(), avg_loss=tr.ret[tr.ret <= 0].mean(),
                             turnover=turn / yrs / eq.mean()))
        tr.to_csv(f"{O}/funnel_trades_{k.split()[0]}.csv", index=False)
        print("done", k, flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(f"{O}/funnel_results.csv", index=False)
    pd.DataFrame(curves).to_csv(f"{O}/funnel_curves.csv")
    pd.set_option("display.width", 250)
    print("EW-universe CAGR", {p: round(v, 1) for p, v in R[R.variant == R.variant.iloc[0]].set_index("period").ew_univ.items()})
    for m in ("cagr", "alpha_ew", "sharpe", "maxdd"):
        print(f"\n{m}")
        print(R.pivot(index="variant", columns="period", values=m)[list(PER)].round(2).to_string())
    print(R[R.period == "ALL 2018-26"][["variant", "trades", "hit", "avg_win", "avg_loss", "turnover"]].round(1).to_string(index=False))
