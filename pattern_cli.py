"""
Stock pattern analysis — markdown report for one ticker.

  python pattern_cli.py SAREGAMA
  python pattern_cli.py MANORAMA --k 10
  python pattern_cli.py TDPOWERSYS --asof 2024-06-04      # point-in-time replay
  python pattern_cli.py TDPOWERSYS --since 2021-01-01     # analogs only from current business regime
  python pattern_cli.py SAREGAMA --out reports/saregama_patterns.md

Sections: current state, active situation flags (universe odds for the stock's cap
bucket + the stock's own record), nearest chart-history analogs and how they fared,
how today differs from each analog, and recent fundamentals.
Used by the Antigravity workflow (.agent/workflows/stock-pattern-analysis.md) and the
Claude Code skill (.claude/skills/stock-pattern-analysis/SKILL.md).
"""
import argparse
import sys
import numpy as np
import pandas as pd

from utils import pattern_engine as PE


def pct(x, d=1):
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:+.{d}f}%"


def prob(x):
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:.0f}%"


def render(res: dict) -> str:
    if "error" in res:
        return f"**Error:** {res['error']}"
    d, today = res["d"], res["d"].iloc[-1]
    L = []
    L.append(f"# Pattern analysis — {res['ticker']} (as of {res['asof'].date()})\n")
    mc = res["mcap_cr"]
    L.append(f"Market cap: {'₹{:,.0f} cr'.format(mc) if np.isfinite(mc) else 'unknown'} → bucket **{res['bucket']}**. "
             f"History: {d.index[0].date()} → {d.index[-1].date()} ({len(d):,} sessions).\n")

    L.append("## Current state")
    L.append(f"Close **₹{today['close']:,.2f}** · 50-DMA ₹{today['ma50']:,.2f} · 200-DMA ₹{today['ma200']:,.2f} · "
             f"52-week high ₹{today['high252']:,.2f}\n")
    L.append("| Feature | Value |\n|---|---|")
    for f in PE.ANALOG_FEATURES:
        if f in today:
            L.append(f"| {PE.FEATURE_LABELS[f]} | {PE.fmt_feature(f, today[f])} |")
    if np.isfinite(today.get("deliv20", np.nan)):
        L.append(f"| delivery % (20d avg, NSE bhavcopy) | {PE.fmt_feature('deliv20', today['deliv20'])} |")
        L.append(f"| average ticket size vs its 1y norm | {PE.fmt_feature('ticket_rel', today['ticket_rel'])} |")
    else:
        L.append("| delivery data | not loaded (run `python -m utils.bhavcopy`) |")
    L.append("")

    L.append("## Active situation flags")
    if not res["flags"]:
        L.append("No library situation is active on the latest bar.\n")
    for fl in res["flags"]:
        L.append(f"### 🚩 {fl['name']}  _({fl['group']})_")
        L.append(f"{fl['desc']}\n")
        L.append("| | n | Median 3m return | Up after 3m | ≥15% drawdown in 3m | "
                 + " | ".join(PE.EXTRA_LABELS[x] for x in fl["extras"]) + " | Years beating base |")
        L.append("|---|---|---|---|---|" + "---|" * len(fl["extras"]) + "---|")
        u = fl.get("universe")
        if u:
            L.append(f"| Universe — {u['bucket']} | {int(u['n']):,} | {pct(u['med_fwd63'])} (base {pct(u['base_fwd63'])}) | "
                     f"{prob(u['hit63'])} | {prob(u['p_dd15_63'])} | "
                     + " | ".join(prob(u.get(x)) for x in fl["extras"]) + f" | {u['years_beat_base']} |")
        o = fl.get("own")
        if o:
            L.append(f"| This stock's own history | {o['n']} | {pct(o['med_fwd63'])} | {prob(o['hit63'])} | "
                     f"{prob(o['p_dd15_63'])} | " + " | ".join(prob(o.get(x)) for x in fl["extras"]) + " | — |")
        L.append("")
        if o and u and np.isfinite(o["med_fwd63"]) and o["med_fwd63"] - u["med_fwd63"] > 0.10:
            L.append("> ⚠️ This stock's own record is far better than the universe. That often just reflects a big past "
                     "re-rating (any dip during a 5–10× run looks great in hindsight), so weight the universe odds "
                     "at least as much.\n")
        if fl.get("own") and fl["own"]["n"]:
            ev = fl["own_events"].sort_values("date").tail(6)
            L.append("Recent own occurrences: " + "; ".join(
                f"{r.date.date()} → 3m {pct(r.fwd63, 0)} (worst {pct(r.mae63, 0)})" for r in ev.itertuples()) + "\n")

    L.append("## Chart-history analogs (most similar past states of this stock)")
    an, s = res["analogs"], res["summary"]
    if an.empty:
        L.append("Not enough history for analogs.\n")
    else:
        L.append(f"Across **{s['n']} analogs**: median 1m {pct(s['med_fwd21'])}, 3m **{pct(s['med_fwd63'])}**, "
                 f"6m {pct(s['med_fwd126'])}; up after 3m in {prob(s['hit63'])}; median worst dip in 3m "
                 f"{pct(s['med_mae63'])} (worst {pct(s['worst_mae63'])}). For comparison, an average 3-month window for this stock"
                 f"{' since ' + str(res['since']) if res.get('since') else ''}: "
                 f"median {pct(s['stock_base_fwd63'])}, up {prob(s['stock_base_hit63'])}.\n")
        L.append("| Analog date | Match | 1m | 3m | 6m | Worst dip 3m | Best rise 3m | How today differs |")
        L.append("|---|---|---|---|---|---|---|---|")
        for r in an.itertuples():
            L.append(f"| {r.date.date()} | {r.similarity:.0f} | {pct(r.fwd21, 0)} | {pct(r.fwd63, 0)} | {pct(r.fwd126, 0)} | "
                     f"{pct(r.mae63, 0)} | {pct(r.mfe63, 0)} | {r.key_differences} |")
        L.append("\n_Match = 100/(1+distance) over z-scored trend, momentum, drawdown, volume, volatility, RS and Nifty-regime "
                 "features. Analogs are spaced ≥21 sessions apart and exclude the last 63 sessions._\n")

    L.append("## Fundamentals (recent only)")
    fu = PE.fundamentals_snapshot(res["ticker"])
    snap = fu.get("snapshot")
    if snap:
        L.append(f"P/E {snap.get('pe', float('nan')):.1f}, ROE {pct(snap.get('roe'))}, revenue growth {pct(snap.get('revenueGrowth'))}, "
                 f"earnings growth {pct(snap.get('earningsGrowth'))}, D/E {snap.get('debtToEquity', float('nan')):.0f} "
                 f"(cache updated {snap.get('fund_last_updated')}).")
    q = fu.get("quarters")
    if q is not None and len(q):
        L.append("\n| Quarter | " + " | ".join(q.columns) + " |\n|---|" + "---|" * len(q.columns))
        for dt, r in q.tail(6).iterrows():
            L.append(f"| {dt.date()} | " + " | ".join("—" if pd.isna(v) else f"₹{v:,.0f} cr" for v in r) + " |")
    if not snap and (q is None or not len(q)):
        L.append("No fundamentals available from the local cache or yfinance for this ticker.")
    L.append("\n_Point-in-time fundamentals are only available for roughly the last 6 quarters, so older analogs are "
             "compared on price, volume and market regime only. Delivery % and delivered quantity come from NSE "
             "bhavcopy (2020 onward; analogs before 2020 are matched without them). Per-stock FII/DII holdings are "
             "not in the data._")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ticker")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--asof", default=None)
    ap.add_argument("--since", default=None,
                    help="only use analogs on/after this date (e.g. after a business re-rating)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    md = render(PE.analyze_ticker(a.ticker, k=a.k, asof=a.asof, since=a.since))
    if a.out:
        import os
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as fh:
            fh.write(md)
        print(f"wrote {a.out}")
    else:
        sys.stdout.write(md + "\n")


if __name__ == "__main__":
    main()
