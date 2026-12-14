"""
Build compact 2018-2024 split-adjusted peer archive (`data/nse/peer_archive_2018_2024.parquet`)
for `utils/pattern_engine.find_peer_twins()` so Peer Stocks span 8+ years (bull + bear cycles)
instead of only the recent ~2-year `data/nse/prices_*.parquet` window.

Usage:
  python scripts/build_peer_archive.py --bundle <path/to/pit_bundle_2015_2024.pkl>
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils import pattern_engine as PE

OUT_PATH = os.path.join(ROOT, "data", "nse", "peer_archive_2018_2024.parquet")


def build_archive(bundle_path: str, out_path: str = OUT_PATH) -> pd.DataFrame:
    with open(bundle_path, "rb") as fh:
        b = pickle.load(fh)
    p = b["panel"] if "panel" in b else b
    dates = pd.to_datetime(p["dates"]).normalize()
    syms = [str(s).upper() for s in p["symbols"]]
    sym_idx = {s: i for i, s in enumerate(syms)}

    start_mask = dates >= pd.Timestamp("2018-01-01")
    d_sub = dates[start_mask]
    H = p["H"][start_mask]
    L = p["L"][start_mask]
    C = p["C"][start_mask]
    TURN = p["TURN"][start_mask]

    # Load live split-adjusted NSE prices (2024-11 -> present) so we scale-align archive to live splits
    nse = PE._load_local_nse_prices(root=ROOT, max_months=36)
    nse_min_dt = pd.to_datetime(nse["date"]).min() if not nse.empty else pd.Timestamp("2024-12-01")
    nse_by_sym = {s: g.set_index("date").sort_index() for s, g in nse.groupby("symbol", sort=False)} if not nse.empty else {}

    # Restrict to Nifty-1000 / Clean56 mapped liquid equities to keep archive compact & clean
    smap = PE._load_sub_industry_map(root=ROOT)
    keep_syms = sorted(set(sym_idx.keys()) & (set(smap.keys()) | set(nse_by_sym.keys())))

    parts = []
    for sym in keep_syms:
        j = sym_idx[sym]
        c_j = C[:, j].astype(np.float64)
        valid = np.isfinite(c_j) & (c_j > 0)
        if valid.sum() < 120:
            continue
        turn_j = TURN[:, j].astype(np.float64)
        # Skip ultra-illiquid stocks (median turnover < Rs 0.5 Cr/day across history)
        med_t = np.nanmedian(turn_j[valid]) if np.isfinite(turn_j[valid]).any() else 0.0
        if not np.isfinite(med_t) or med_t < 0.5:
            continue

        h_j = H[:, j].astype(np.float64)
        l_j = L[:, j].astype(np.float64)
        v_j = np.where(c_j > 0, np.maximum(turn_j, 0.0) * 1e7 / c_j, 0.0)

        g_old = pd.DataFrame(
            {"high": h_j, "low": l_j, "close": c_j, "volume": v_j},
            index=d_sub,
        ).loc[valid]

        # Scale-align to live split-adjusted NSE on overlap dates
        g_new = nse_by_sym.get(sym)
        cut_dt = nse_min_dt
        if g_new is not None and not g_new.empty:
            cut_dt = g_new.index.min()
            ov = g_old.index.intersection(g_new.index)
            if len(ov) >= 3:
                ratios = (
                    pd.to_numeric(g_new.loc[ov, "close"], errors="coerce") / g_old.loc[ov, "close"]
                ).replace([np.inf, -np.inf], np.nan).dropna()
                if len(ratios):
                    fac = float(ratios.median())
                    if np.isfinite(fac) and fac > 0 and abs(fac - 1.0) > 0.02:
                        for col in ("high", "low", "close"):
                            g_old[col] = g_old[col] * fac
                        g_old["volume"] = g_old["volume"] / fac

        g_old = g_old[g_old.index < cut_dt]
        if len(g_old) < 60:
            continue
        # Drop any symbol with an unadjusted >45% 1-day split glitch inside archive
        if (g_old["close"].pct_change() <= -0.45).any():
            continue

        g_old = g_old.reset_index().rename(columns={"index": "date"})
        g_old["symbol"] = sym
        parts.append(g_old[["symbol", "date", "high", "low", "close", "volume"]])

    out = pd.concat(parts, ignore_index=True)
    out["symbol"] = out["symbol"].astype("category")
    out["date"] = pd.to_datetime(out["date"]).dt.normalize()
    for col in ("high", "low", "close", "volume"):
        out[col] = out[col].astype(np.float32)
    out = out.sort_values(["symbol", "date"]).reset_index(drop=True)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    out.to_parquet(out_path, index=False, compression="zstd")
    mb = os.path.getsize(out_path) / (1024 * 1024)
    print(
        f"[peer_archive] Wrote {out_path} ({mb:.2f} MB) | "
        f"{out['symbol'].nunique()} stocks | {len(out):,} rows | "
        f"{out['date'].min().date()} -> {out['date'].max().date()}"
    )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--bundle",
        default=r"C:\Users\adity\.gemini\antigravity\scratch\nifty-dashboard-py\research\workflow_v3\backtests\cache\pit_bundle_2015_2024.pkl",
    )
    ap.add_argument("--out", default=OUT_PATH)
    args = ap.parse_args()
    build_archive(args.bundle, args.out)


if __name__ == "__main__":
    main()
