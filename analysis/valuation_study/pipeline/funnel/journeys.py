"""Q1b: stock-level entry/exit journeys vs buy & hold, for every stock and for named winners / losers / cyclicals.

Signals are evaluated on each Friday close; trades fill at the next session's open; 0.25% cost per side.
Out of the market = cash at 0%. A stock's test window = its first liquid week .. last week in the panel.
"""
import sys
import numpy as np
import pandas as pd

D = "/tmp/valstudy/funnel/data"
O = "/tmp/valstudy/funnel/out"
COST = 0.0025

W = pd.read_parquet(f"{D}/weekly_enriched.parquet")
P = pd.read_parquet(f"{D}/prices_10y.parquet", columns=["date", "Open", "Close", "ticker"])
P["date"] = pd.to_datetime(P.date).astype("datetime64[ns]")
W = W.sort_values(["ticker", "date"])
# next-session open after each signal date
nx = []
for t, g in W.groupby("ticker", sort=False):
    p = P[P.ticker == t].sort_values("date")
    m = pd.merge_asof(g[["date"]].reset_index(), p[["date", "Open"]].rename(columns={"date": "pd"}),
                      left_on="date", right_on="pd", direction="forward", allow_exact_matches=False)
    nx.append(m.set_index("index").Open)
W["nopen"] = pd.concat(nx)
W = W[W.nopen.notna()]

ok_ind = lambda r: r.ind_state not in ("HARD_EXIT",)

# ------------------------------------------------------------------ strategies: (entry fn, exit fn) on a row (+entry state)
def S(**kw):
    return kw

STRATS = {
    "BH": None,
    "T1 Trend: Stage2 in / Stage4 out": S(
        e=lambda r: r.simba_stage == 2 and r.above50 and r.above200,
        x=lambda r, st: r.simba_stage == 4),
    "T2 200-DMA: above&rising in / close<200DMA out": S(
        e=lambda r: r.above200 and r.ma200_up and r.above50,
        x=lambda r, st: not r.above200),
    "T3 RS: RS6 top20%+>200DMA in / RS6<50% or <200DMA out": S(
        e=lambda r: r.rs6_pct >= 80 and r.above200,
        x=lambda r, st: (r.rs6_pct < 50) or (not r.above200)),
    "T4 V3B: V3B top20%+Stage2 in / V3B<50% or Stage4 out": S(
        e=lambda r: r.v3b_pct >= 80 and r.simba_stage == 2,
        x=lambda r, st: (r.v3b_pct < 50) or r.simba_stage == 4),
    "T5 Forensics: BUY NOW in / close<stop or Stage4 out": S(
        e=lambda r: r.fx_action == "BUY NOW",
        x=lambda r, st: (r.close < st["stop"]) or r.simba_stage == 4),
    "T6 Industry: not HARD_EXIT + Stage2 in / HARD_EXIT or Stage4 out": S(
        e=lambda r: r.ind_state in ("START", "CLEAN_S2", "OTHER") and r.simba_stage == 2,
        x=lambda r, st: r.ind_state == "HARD_EXIT" or r.simba_stage == 4),
    "T7 Combo: RS6 top30%+Stage2+BUY NOW in / RS6<40% or <200DMA or stop out": S(
        e=lambda r: r.rs6_pct >= 70 and r.simba_stage == 2 and r.fx_action == "BUY NOW",
        x=lambda r, st: (r.rs6_pct < 40) or (not r.above200) or (r.close < st["stop"])),
    "T8 Trail: Stage2+RS6 top30% in / 25% trailing stop or Stage4 out": S(
        e=lambda r: r.simba_stage == 2 and r.rs6_pct >= 70,
        x=lambda r, st: (r.close < 0.75 * st["peak"]) or r.simba_stage == 4),
}


def run(g, spec):
    """g: one ticker's weekly rows (liquid window). Returns (total_ret, maxdd, time_in, n_trades, trades)."""
    if spec is None:
        p0, p1 = g.nopen.iloc[0], g.close.iloc[-1]
        eq = g.close / p0
        dd = (eq / eq.cummax() - 1).min()
        return p1 / p0 * (1 - COST) ** 2 - 1, dd, 1.0, 1, []
    eq, pos, st, trades, inw = 1.0, False, {}, [], 0
    curve = []
    rows = list(g.itertuples(index=False))
    for i, r in enumerate(rows):
        if pos:
            inw += 1
            st["peak"] = max(st["peak"], r.close)
            mark = eq * r.close / st["px"]
            curve.append(mark)
            if i < len(rows) - 1 and spec["x"](r, st):
                ret = r.nopen / st["px"] * (1 - COST) - 1
                eq *= 1 + ret
                trades.append((st["d"], r.date, ret * 100))
                pos = False
        else:
            curve.append(eq)
            e = False
            try:
                e = bool(spec["e"](r))
            except Exception:
                e = False
            if e and i < len(rows) - 1 and r.liquid:
                stop = r.fx_stop if pd.notna(r.fx_stop) and r.fx_stop < r.close else r.close * 0.8
                st = dict(px=r.nopen * (1 + COST), d=r.date, stop=stop, peak=r.close)
                pos = True
    if pos:
        r = rows[-1]
        ret = r.close / st["px"] * (1 - COST) - 1
        eq *= 1 + ret
        trades.append((st["d"], r.date, ret * 100))
    c = pd.Series(curve) if curve else pd.Series([1.0])
    dd = (c / c.cummax() - 1).min()
    return eq - 1, dd, inw / len(rows), len(trades), trades


def journeys(tickers=None):
    out, tr = [], []
    for t, g in W.groupby("ticker", sort=False):
        if tickers is not None and t.replace(".NS", "") not in tickers:
            continue
        li = g[g.liquid]
        if len(li) < 104:
            continue
        g = g[g.date >= li.date.iloc[0]]
        yrs = (g.date.iloc[-1] - g.date.iloc[0]).days / 365.25
        for k, spec in STRATS.items():
            ret, dd, tin, n, trades = run(g, spec)
            out.append(dict(ticker=t.replace(".NS", ""), strat=k, ret=ret * 100, cagr=((1 + ret) ** (1 / yrs) - 1) * 100,
                            maxdd=dd * 100, time_in=tin * 100, trades=n, yrs=yrs))
            if tickers is not None and spec is not None:
                tr += [dict(ticker=t.replace(".NS", ""), strat=k, entry=a, exit=b, ret=x) for a, b, x in trades]
    return pd.DataFrame(out), pd.DataFrame(tr)


if __name__ == "__main__":
    R, _ = journeys()
    R.to_parquet(f"{O}/journeys_all.parquet", index=False)
    bh = R[R.strat == "BH"].set_index("ticker")
    q = pd.qcut(bh.cagr, 5, labels=["Q1 worst", "Q2", "Q3", "Q4", "Q5 best"])
    R["bh_q"] = R.ticker.map(q)
    R["bh_cagr"] = R.ticker.map(bh.cagr)
    R["bh_dd"] = R.ticker.map(bh.maxdd)
    R["beat"] = R.cagr > R.bh_cagr
    R["calmar"] = R.cagr / R.maxdd.abs().clip(lower=5)
    R["bh_calmar"] = R.bh_cagr / R.bh_dd.abs().clip(lower=5)
    pd.set_option("display.width", 250)
    print(f"{R.ticker.nunique()} stocks")
    s = R.groupby("strat").agg(med_cagr=("cagr", "median"), mean_cagr=("cagr", "mean"), med_dd=("maxdd", "median"),
                               time_in=("time_in", "median"), trades=("trades", "median"),
                               beat_bh=("beat", "mean"), better_calmar=("calmar", lambda s: (s > R.loc[s.index, "bh_calmar"]).mean()))
    print(s.round(2).to_string())
    print("\nShare of stocks where the timing rule beat buy&hold CAGR, by buy&hold quintile:")
    print(R[R.strat != "BH"].pivot_table(index="strat", columns="bh_q", values="beat", aggfunc="mean").mul(100).round(0).to_string())
    print("\nMedian CAGR by buy&hold quintile:")
    print(R.pivot_table(index="strat", columns="bh_q", values="cagr", aggfunc="median").round(1).to_string())
    print("\nMedian max drawdown by buy&hold quintile:")
    print(R.pivot_table(index="strat", columns="bh_q", values="maxdd", aggfunc="median").round(0).to_string())
