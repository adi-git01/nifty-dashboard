"""
Multi-Cap, Multi-Industry PIT Time-March Validation for Valuation v6.1 (`rich` Half Give-Back)
==============================================================================================
Time-marches 16 diverse NSE stocks across Large/Mid/Small caps and Compounders, Margin Expanders,
Cyclicals, Defence/Capex, and BFSI on strictly PIT annual snapshots (`Sep 2021..Sep 2025`),
comparing:
  1. v6.1 Rich Half Give-Back (no 20x cap, downturn-gated auto-cyclical)
  2. Old v6.0 Hard Peak-Cap (1.15x sector_med cap on cyclical peak)
  3. Historical Anchor Only (old v5 style mean-reversion)
  4. Price Unchanged (zero-parameter random walk null)

Also prints a live Before (old v6.0) vs After (new v6.1) comparison on key names.
Run: python research/time_march_v6_validation.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils import valuation as V

OUT_MD = os.path.join(ROOT, "research", "time_march_v61_results.md")

BASKET = [
    ("MANORAMA", "Margin Expander"),
    ("POWERINDIA", "Margin Expander"),
    ("DIVISLAB", "Compounder"),
    ("HEROMOTOCO", "Compounder"),
    ("KPRMILL", "Compounder"),
    ("SANSERA", "Auto/Capex"),
    ("CRAFTSMAN", "Auto/Capex"),
    ("LAURUSLABS", "Pharma Turnaround"),
    ("BEL", "Defence"),
    ("HAL", "Defence"),
    ("BALRAMCHIN", "Cyclical"),
    ("TATASTEEL", "Cyclical"),
    ("HINDALCO", "Cyclical"),
    ("BAJFINANCE", "BFSI"),
    ("ICICIBANK", "BFSI"),
    ("SBIN", "BFSI"),
]

DATES = ["2021-09-30", "2022-09-30", "2023-09-30", "2024-09-30", "2025-09-30"]


def _px_at(mp: pd.DataFrame, tk: str, dt: pd.Timestamp) -> float:
    if tk not in mp.columns:
        return np.nan
    s = mp[tk].dropna()
    s = s[s.index <= dt]
    if s.empty or (dt - s.index[-1]).days > 45:
        return np.nan
    return float(s.iloc[-1])


def main():
    base_ctx = V.load_context(root=ROOT)
    mp = base_ctx.monthly
    rows = []

    for dt_s in DATES:
        dt = pd.Timestamp(dt_s)
        dt1 = dt + pd.DateOffset(years=1)
        pit_ctx = V.build_pit_context(base_ctx, as_of=dt_s)
        for sym, arch in BASKET:
            tk = f"{sym}.NS"
            p0 = _px_at(mp, tk, dt)
            p1 = _px_at(mp, tk, dt1)
            if not (np.isfinite(p0) and np.isfinite(p1) and p0 > 0 and p1 > 0):
                continue
            res = V.value_stock(sym, pit_ctx, price=p0, n=2000, knobs=False, as_of=dt_s)
            if res.get("status") != "OK":
                continue
            d = res["dist"]
            m = res["multiple"]
            fv_v61 = float(d["P50"])
            # Simulate Historical Anchor (v5 style) on identical earnings path
            bm = float(m["base"])
            ha = float(m.get("historical_anchor", bm))
            fv_hist = fv_v61 * (ha / bm) if (np.isfinite(ha) and ha > 0 and bm > 0) else fv_v61
            # Simulate old v6.0 hard 1.15x sector_med cap if cyclical_peak_guard fired
            sec_m = float(m.get("sector_median", np.nan))
            if m.get("cyclical_peak_guard") and np.isfinite(sec_m) and sec_m > 0 and bm > 1.15 * sec_m:
                fv_cap = fv_v61 * ((1.15 * sec_m) / bm)
            else:
                fv_cap = fv_v61

            rows.append({
                "date": dt_s,
                "sym": sym,
                "arch": arch,
                "identity": res["identity"],
                "p0": p0,
                "p1": p1,
                "p10": float(d["P10"]),
                "p50_v61": fv_v61,
                "p90": float(d["P90"]),
                "in_80": bool(float(d["P10"]) <= p1 <= float(d["P90"])),
                "err_rw": abs(np.log(p1 / p0)),
                "err_v61": abs(np.log(p1 / max(fv_v61, 1.0))),
                "err_cap": abs(np.log(p1 / max(fv_cap, 1.0))),
                "err_hist": abs(np.log(p1 / max(fv_hist, 1.0))),
                "bias_v61": np.log(p1 / max(fv_v61, 1.0)),
                "bias_hist": np.log(p1 / max(fv_hist, 1.0)),
                "spot_m": float(m.get("spot", np.nan)),
                "base_m": bm,
                "gb_m": float(m.get("giveback_mult", 1.0)),
            })

    df = pd.DataFrame(rows)
    pct_err = lambda s: (np.exp(float(s.median())) - 1.0) * 100.0
    p95_err = lambda s: (np.exp(float(np.percentile(s, 95))) - 1.0) * 100.0

    lines = [
        "# Valuation v6.1 Multi-Cap, Multi-Industry PIT Time-March Validation",
        "",
        f"- **Basket:** {len(BASKET)} diverse NSE stocks (Large/Mid/Small; Compounders, Margin Expanders, Cyclicals, Defence, Auto/Capex, BFSI).",
        f"- **PIT Observations:** **{len(df)}** annual 1Y blind forecasts across `Sep 2021..Sep 2025` (realized 1Y prices through `Dec 2026`).",
        "",
        "## 1. Overall 1Y PIT Accuracy (All 16 Stocks)",
        "| Variant | Median 1Y Miss | P95 Tail Blowup | Median Bias | 80% Band Hit Rate |",
        "|---|---:|---:|---:|---:|",
        f"| **v6.1 Rich Half Give-Back (no 20× cap)** | **{pct_err(df['err_v61']):.1f}%** | **{p95_err(df['err_v61']):.1f}%** | {(np.exp(df['bias_v61'].median())-1)*100:+.1f}% | **{df['in_80'].mean()*100:.1f}%** |",
        f"| Old v6.0 Hard Peak-Cap (`1.15× sector_med`) | {pct_err(df['err_cap']):.1f}% | {p95_err(df['err_cap']):.1f}% | — | — |",
        f"| Historical Anchor Only (old v5 style) | {pct_err(df['err_hist']):.1f}% | {p95_err(df['err_hist']):.1f}% | {(np.exp(df['bias_hist'].median())-1)*100:+.1f}% | — |",
        f"| Price Unchanged (Zero-Param Null) | {pct_err(df['err_rw']):.1f}% | {p95_err(df['err_rw']):.1f}% | — | — |",
        "",
        "## 2. By Archetype (1Y Median Miss %)",
        "| Archetype | N | v6.1 Rich | Old Hard Cap | Hist Anchor (v5) | Price Unchanged | 80% Band Hit |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arch, g in df.groupby("arch"):
        lines.append(
            f"| {arch} | {len(g)} | **{pct_err(g['err_v61']):.1f}%** | {pct_err(g['err_cap']):.1f}% | "
            f"{pct_err(g['err_hist']):.1f}% | {pct_err(g['err_rw']):.1f}% | {g['in_80'].mean()*100:.0f}% |"
        )

    # Live check on key stocks
    snap_old = pd.read_csv(os.path.join(ROOT, "data", "valuation_snapshot.csv")).set_index("ticker")
    live_names = ["MANORAMA", "POWERINDIA", "GVT&D", "BALRAMCHIN", "TATASTEEL", "HEROMOTOCO", "BAJFINANCE"]
    lines += [
        "",
        "## 3. Live Before (v6.0 Hard 20× Cap) vs After (v6.1 Rich Half Give-Back)",
        "| Stock | CMP ₹ | Old v6.0 Track / P50 / Base Mult | New v6.1 Track / P50 / Base Mult | New 80% Band (P10–P90) |",
        "|---|---:|---|---|---|",
    ]
    for sym in live_names:
        if sym not in snap_old.index:
            continue
        r0 = snap_old.loc[sym]
        px = float(r0["price"])
        res_new = V.value_stock(sym, base_ctx, price=px, n=2000, knobs=False)
        if res_new.get("status") != "OK":
            continue
        dn, mn = res_new["dist"], res_new["multiple"]
        lines.append(
            f"| `{sym}` | ₹{px:,.0f} | `{r0['identity']}` · ₹{float(r0['p50']):,.0f} · {float(r0['base_mult']):.1f}× | "
            f"**`{res_new['identity']}` · ₹{dn['P50']:,.0f} · {mn['base']:.1f}×** *(spot {mn['spot']:.1f}×)* | "
            f"₹{dn['P10']:,.0f} – ₹{dn['P90']:,.0f} (P{dn['cmp_pct']:.0f}) |"
        )

    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
