"""Journey card: run the stats-backed funnel rules on ONE stock and print every entry/exit with the tool states at each."""
import sys
import pandas as pd
import journeys as J

FUNNEL = dict(
    e=lambda r: (r.v3b_pct or 0) >= 80 and r.simba_stage == 2 and bool(r.above200) and r.ind_state != "HARD_EXIT",
    x=lambda r, st: (pd.isna(r.v3b_pct) or r.v3b_pct < 50) or r.simba_stage == 4 or (not r.above200) or r.close < st["stop"],
)


def why_exit(r, st):
    w = []
    if pd.isna(r.v3b_pct) or r.v3b_pct < 50: w.append(f"V3B rank fell to {r.v3b_pct:.0f}")
    if r.simba_stage == 4: w.append("Stage 4")
    if not r.above200: w.append("below 200-DMA")
    if r.close < st["stop"]: w.append(f"stop {st['stop']:.0f} hit")
    return ", ".join(w)


def card(sym):
    g = J.W[J.W.ticker == sym + ".NS"]
    li = g[g.liquid]
    g = g[g.date >= li.date.iloc[0]]
    rows = list(g.itertuples(index=False))
    pos, st, eq, out = False, {}, 1.0, []
    for i, r in enumerate(rows[:-1]):
        if pos:
            st["peak"] = max(st["peak"], r.close)
            if FUNNEL["x"](r, st):
                ret = r.nopen / st["px"] * (1 - J.COST) - 1
                eq *= 1 + ret
                out.append(f"  EXIT  {r.date:%Y-%m-%d} @ {r.nopen:8.1f}  {ret*100:+6.1f}%  ({why_exit(r, st)}; peak was {(st['peak']/st['px']-1)*100:+.0f}%)")
                pos = False
        elif FUNNEL["e"](r) and r.liquid:
            stop = r.fx_stop if pd.notna(r.fx_stop) and r.fx_stop < r.close else r.close * 0.8
            st = dict(px=r.nopen * (1 + J.COST), stop=stop, peak=r.close)
            pos = True
            out.append(f"  ENTRY {r.date:%Y-%m-%d} @ {r.nopen:8.1f}  industry={r.ind_state}/{r.sub_ind}  V3B={r.v3b_pct:.0f} RS6={r.rs6_pct:.0f} "
                       f"action={r.fx_action} pullback={r.signature} supply={r.supply} G={r.g_n}/7 earnings={'pass' if r.ei_pass == True else 'no'}")
    if pos:
        r = rows[-1]
        ret = r.close / st["px"] * (1 - J.COST) - 1
        eq *= 1 + ret
        out.append(f"  OPEN  since entry {ret*100:+6.1f}% (last close {r.close:.1f})")
    bh = rows[-1].close / rows[0].nopen - 1
    yrs = (rows[-1].date - rows[0].date).days / 365.25
    print(f"\n### {sym}  {rows[0].date:%Y-%m} .. {rows[-1].date:%Y-%m}   funnel {((eq)**(1/yrs)-1)*100:+.1f}%/yr  vs buy&hold {((1+bh)**(1/yrs)-1)*100:+.1f}%/yr")
    print("\n".join(out))


if __name__ == "__main__":
    for s in sys.argv[1:]:
        card(s)
