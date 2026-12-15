"""
Stock pattern analysis — markdown report for one ticker (100% deterministic Python).

  python pattern_cli.py SAREGAMA
  python pattern_cli.py MANORAMA --k 10
  python pattern_cli.py TDPOWERSYS --asof 2024-06-04      # point-in-time replay
  python pattern_cli.py TDPOWERSYS --since 2021-01-01     # analogs only from current business regime
  python pattern_cli.py SAREGAMA --out reports/saregama_patterns.md
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

from utils import pattern_engine as PE


def pct(x, d=1):
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:+.{d}f}%"


def pct_raw(x, d=1):
    return "—" if x is None or not np.isfinite(x) else f"{x:+.{d}f}%"


def prob(x):
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:.0f}%"


def render(res: dict) -> str:
    if "error" in res:
        return f"**Error:** {res['error']}"
    d, today = res["d"], res["d"].iloc[-1]
    sec = res.get("sector_info") or {}
    pit = res.get("today_pit") or {}
    peers = res.get("peer_twins") or {}
    eg = sec.get("exit_guide") or {}
    L = []
    L.append(f"# Pattern Analysis — {res['ticker']} (as of {res['asof'].date()})\n")
    mc = res["mcap_cr"]
    L.append(
        f"- **Market cap:** {'₹{:,.0f} cr'.format(mc) if np.isfinite(mc) else 'unknown'} ({res['bucket']}) · "
        f"**Sub-industry:** {sec.get('sub_industry', 'Unknown')} (`{sec.get('v3_state', 'Unknown')}`)\n"
        f"- **History:** {d.index[0].date()} → {d.index[-1].date()} ({len(d):,} sessions)\n"
        f"- **Discretionary Exit Watch:** {eg.get('archetype', '—')} → **{eg.get('rule', '—')}** "
        f"(below 100-DMA: {int(today.get('consec_below_100', 0) or 0)}d; below 200-DMA: {int(today.get('consec_below_200', 0) or 0)}d)\n"
    )

    L.append("## Current state (Chart + Flows + PIT Earnings)")
    L.append(
        f"Close **₹{today['close']:,.2f}** · 50-DMA ₹{today['ma50']:,.2f} ({pct(today['d50'])}) · "
        f"100-DMA ₹{today['ma100']:,.2f} ({pct(today['d100'])}) · "
        f"200-DMA ₹{today['ma200']:,.2f} ({pct(today['d200'])}) · "
        f"52W High ₹{today['high252']:,.2f} ({pct(today['dd'])})\n"
    )
    dlv_now = f"{today['deliv_pct']:.1f}%" if pd.notna(today.get("deliv_pct")) else "—"
    fii_now = f"{pit['fii_dii_pct']:.1f}%" if pd.notna(pit.get("fii_dii_pct")) else "—"
    opm_now = f"{pit['pit_opm']:.1f}%" if pd.notna(pit.get("pit_opm")) else "—"
    roce_now = f"{pit['pit_roce']:.1f}%" if pd.notna(pit.get("pit_roce")) else "—"
    L.append(
        f"- **Flows:** Delivery % = {dlv_now} · FII+DII = {fii_now} "
        f"(QoQ Δ: {pct_raw(pit.get('fii_dii_chg_q'), 2)}) · Retail Holders QoQ Δ: {pct_raw(pit.get('holders_chg_q_pct'), 1)}\n"
        f"- **PIT Earnings ({pit.get('pit_source', 'none')}):** Sales YoY {pct_raw(pit.get('pit_sales_yoy'), 0)} · "
        f"PAT YoY {pct_raw(pit.get('pit_pat_yoy'), 0)} · OPM {opm_now} · ROCE {roce_now}\n"
    )

    sr = res.get("sr_info") or {}
    if sr:
        L.append("## Horizontal Support & Resistance Shelves (Zero Lookahead)")
        if sr.get("respect_badge"):
            L.append(f"- **S/R Respect Grade:** **{sr['respect_badge']}** — _{sr.get('respect_note', '')}_")
        sup = sr.get("nearest_support")
        res_s = sr.get("nearest_resistance")
        if sup:
            L.append(
                f"- **Nearest Support Floor:** **₹{sup['level']:,.2f}** (zone ₹{sup['zone_low']:,.1f}–₹{sup['zone_high']:,.1f}, "
                f"{sup['dist_pct']:+.1f}% from close, {sup['touches']} touches, {sup['label']})  \n"
                f"  Touches: {', '.join(sup['touch_dates'][-4:])}"
            )
        else:
            L.append("- **Nearest Support Floor:** None confirmed within 2.5Y lookback.")
        if res_s:
            L.append(
                f"- **Nearest Overhead Ceiling:** **₹{res_s['level']:,.2f}** (zone ₹{res_s['zone_low']:,.1f}–₹{res_s['zone_high']:,.1f}, "
                f"{res_s['dist_pct']:+.1f}% overhead, {res_s['touches']} touches, {res_s['label']})  \n"
                f"  Touches: {', '.join(res_s['touch_dates'][-4:])}"
            )
        else:
            L.append("- **Nearest Overhead Ceiling:** None overhead (blue-sky zone).")
        sc = sr.get("respect_scorecard") or {}
        sa, sb, ra = sc.get("support_above_200d") or {}, sc.get("support_below_200d") or {}, sc.get("resistance_all") or {}
        _p0 = lambda v: "—" if v is None or not np.isfinite(v) else f"{float(v):.0f}%"
        if sa.get("n"):
            L.append(f"- **Stock's S/R Respect (Floor ABOVE 200-DMA, n={sa['n']}):** Held ≥21d **{_p0(sa.get('held_21d_pct'))}**, 3m median **{pct_raw(sa.get('med_3m_pct'))}**, up {_p0(sa.get('up_3m_pct'))}")
        if sb.get("n"):
            L.append(f"- **Stock's S/R Respect (Floor BELOW 200-DMA, n={sb['n']}):** Held ≥21d **{_p0(sb.get('held_21d_pct'))}**, 3m median **{pct_raw(sb.get('med_3m_pct'))}**, up {_p0(sb.get('up_3m_pct'))}")
        if ra.get("n"):
            L.append(f"- **Stock's S/R Respect (Ceiling tests, n={ra['n']}):** Broke out **{_p0(ra.get('broke_out_21d_pct'))}** vs. rejected **{_p0(ra.get('rejected_21d_pct'))}**, 3m median {pct_raw(ra.get('med_3m_pct'))}")
        L.append("")

    L.append("## Active situation flags")
    if not res["flags"]:
        L.append("No library situation is active on the latest bar.\n")
    for fl in res["flags"]:
        L.append(f"### 🚩 {fl['name']}  _({fl['group']})_")
        L.append(f"{fl['desc']}")
        if fl.get("note"):
            L.append(f"_Note:_ {fl['note']}\n")
        L.append(
            "| | n | Median 3m | Up 3m | ≥15% DD 3m | "
            + " | ".join(PE.EXTRA_LABELS[x] for x in fl["extras"] if x in PE.EXTRA_LABELS)
            + " | Years beating base |"
        )
        L.append("|---|---|---|---|---|" + "---|" * len(fl["extras"]) + "---|")
        u = fl.get("universe")
        if u:
            L.append(
                f"| Universe — {u['bucket']} | {int(u['n']):,} | {pct(u['med_fwd63'])} (base {pct(u['base_fwd63'])}) | "
                f"{prob(u['hit63'])} | {prob(u['p_dd15_63'])} | "
                + " | ".join(prob(u.get(x)) for x in fl["extras"])
                + f" | {u['years_beat_base']} |"
            )
        o = fl.get("own")
        if o:
            L.append(
                f"| This stock's own history | {o['n']} | {pct(o['med_fwd63'])} | {prob(o['hit63'])} | "
                f"{prob(o['p_dd15_63'])} | " + " | ".join(prob(o.get(x)) for x in fl["extras"]) + " | — |"
            )
        L.append("")

    L.append("## 1. This stock's own past (Own-Stock Twins)")
    an, s = res["analogs"], res["summary"]
    if an.empty:
        L.append("No close matches in this stock's own history (≥60 similarity in the same 200-DMA trend & Nifty bull/bear regime) — rely on Peer Stocks below.\n")
    else:
        L.append(
            f"Across **{s['n']} past matches**: median 1m {pct(s['med_fwd21'])}, 3m **{pct(s['med_fwd63'])}**, "
            f"6m {pct(s['med_fwd126'])}; up after 3m in {prob(s['hit63'])}; median worst dip {pct(s['med_mae63'])} "
            f"(worst {pct(s['worst_mae63'])}). Stock's own unconditional 3m norm"
            f"{' since ' + str(res['since']) if res.get('since') else ''}: {pct(s['stock_base_fwd63'])}.\n"
        )
        L.append("| Analog date | Match | Deliv % | PIT PAT YoY | FII+DII % | 1m | 3m | 6m | Worst dip 3m | Key differences |")
        L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
        for r in an.itertuples():
            dlv = f"{r.deliv_pct:.0f}%" if pd.notna(getattr(r, "deliv_pct", np.nan)) else "—"
            fii = f"{r.fii_dii_pct:.1f}%" if pd.notna(getattr(r, "fii_dii_pct", np.nan)) else "—"
            L.append(
                f"| {r.date.date()} | {r.similarity:.0f} | {dlv} | {pct_raw(getattr(r, 'pit_pat_yoy', np.nan), 0)} | {fii} | "
                f"{pct(r.fwd21, 0)} | {pct(r.fwd63, 0)} | {pct(r.fwd126, 0)} | {pct(r.mae63, 0)} | {r.key_differences} |"
            )
        L.append("")

    p_win = f" · {peers['peer_window']}" if peers.get("peer_window") else ""
    L.append(f"## 2. Peer stocks in the same setup ({peers.get('pool', 'NSE')}{p_win})")
    if not peers.get("n_twins"):
        L.append("No peer stock twins available.\n")
    else:
        L.append(
            f"Across **{peers['n_twins']} peer stocks** in the same chart setup: "
            f"3m median **{pct(peers.get('med_fwd63'))}**, 6m median {pct(peers.get('med_fwd126'))}, "
            f"up after 3m **{prob(peers.get('hit63'))}**, big winners (≥+15%) {prob(peers.get('big_win_gt15'))}, "
            f"**failed (≤-10%): {prob(peers.get('fail_lt_neg10'))}**.\n"
        )
        L.append("| Peer | Date | Match | vs 50D | Deliv % | PIT PAT YoY | 3m after | 6m after | Worst dip 3m |")
        L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for ex in peers.get("examples", []):
            dlv = f"{ex['deliv_pct']:.0f}%" if pd.notna(ex.get("deliv_pct")) else "—"
            L.append(
                f"| {ex['symbol']} | {ex['date']} | {ex['similarity']:.0f} | {pct(ex['d50'])} | {dlv} | "
                f"{pct_raw(ex.get('pit_pat_yoy'), 0)} | {pct(ex['fwd63'], 0)} | {pct(ex.get('fwd126'), 0)} | {pct(ex.get('mae63'), 0)} |"
            )
        L.append("")

    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ticker")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--asof", default=None)
    ap.add_argument("--since", default=None, help="only use own-stock matches on/after this date")
    ap.add_argument("--no-peers", action="store_true", help="skip cross-sectional peer search")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    md = render(PE.analyze_ticker(a.ticker, k=a.k, asof=a.asof, since=a.since, include_peers=not a.no_peers))
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as fh:
            fh.write(md)
        print(f"wrote {a.out}")
    else:
        sys.stdout.write(md + "\n")


if __name__ == "__main__":
    main()
