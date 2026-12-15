"""
Build the statistical Situation Library used by the 🧬 Pattern Lab tab (all 21 situations).

For every situation in utils/pattern_engine.SITUATIONS, measures how liquid Nifty-1000
stocks fared afterwards, split by market-cap bucket, and compares with the base rate
(all liquid stock-days in the same bucket and year).

Outputs (small, committed):
  data/pattern_library_stats.csv   situation x bucket statistics (all 21 situations)
  data/pattern_flags_latest.csv    situations active on the latest bar, per stock

Usage:
  python build_pattern_library.py                     # uses local NSE prices or research cache
  python build_pattern_library.py --bundle <pkl>      # stitch 2018-2024 PIT bundle + 2025-present local NSE
  python build_pattern_library.py --fetch             # download 8y of prices via yfinance
"""
from __future__ import annotations

import argparse
import os
import pickle

import numpy as np
import pandas as pd

from utils import pattern_engine as PE

ROOT = os.path.dirname(os.path.abspath(__file__))
RESEARCH_PX = os.path.join(ROOT, "research", "winner_capture_study", "data_cache", "prices_long.parquet")
RESEARCH_NIFTY = os.path.join(ROOT, "research", "winner_capture_study", "data_cache", "nifty.parquet")
UNIVERSE = os.path.join(ROOT, "data", "nifty1000_list.csv")


def _load_from_bundle_plus_nse(bundle_path: str, uni_tickers: list[str]):
    """Stitch split-adjusted 2018-2024 PIT bundle with split-adjusted 2024-present local NSE prices."""
    with open(bundle_path, "rb") as fh:
        b = pickle.load(fh)
    p = b["panel"] if "panel" in b else b
    dates = pd.to_datetime(p["dates"]).normalize()
    syms = [str(s).upper() for s in p["symbols"]]
    sym_idx = {s: i for i, s in enumerate(syms)}
    start_mask = dates >= pd.Timestamp("2018-01-01")
    d_sub = dates[start_mask]
    O = p["O"][start_mask]
    H = p["H"][start_mask]
    L = p["L"][start_mask]
    C = p["C"][start_mask]
    TURN = p["TURN"][start_mask]

    nse = PE._load_local_nse_prices(root=ROOT, max_months=36)
    nse_by_sym = {s: g.set_index("date").sort_index() for s, g in nse.groupby("symbol", sort=False)} if not nse.empty else {}

    # Nifty 50 stitched
    n_b = pd.Series(p["nifty50"][start_mask], index=d_sub, dtype=float).dropna()
    n_live = PE.fetch_nifty("5y", root=ROOT)
    if not n_live.empty:
        n_extra = n_live[n_live.index > n_b.index.max()]
        nifty = pd.concat([n_b, n_extra]).sort_index()
        nifty = nifty[~nifty.index.duplicated(keep="last")]
    else:
        nifty = n_b

    frames = []
    for tk in uni_tickers:
        sym = PE.bare_sym(tk)
        g_old = pd.DataFrame()
        if sym in sym_idx:
            j = sym_idx[sym]
            c_j = C[:, j].astype(float)
            valid = np.isfinite(c_j) & (c_j > 0)
            if valid.sum() >= 60:
                vol_j = np.where(c_j > 0, TURN[:, j].astype(float) * 1e7 / c_j, 0.0)
                g_old = pd.DataFrame(
                    {"open": O[:, j], "high": H[:, j], "low": L[:, j], "close": c_j, "volume": vol_j},
                    index=d_sub,
                ).loc[valid]
        g_new = nse_by_sym.get(sym, pd.DataFrame())
        if not g_new.empty:
            g_new = g_new[["open", "high", "low", "close", "volume"]].copy()
        if not g_old.empty and not g_new.empty:
            # Scale-align old bundle to split-adjusted new NSE on overlap dates
            ov = g_old.index.intersection(g_new.index)
            if len(ov) >= 3:
                ratios = (g_new.loc[ov, "close"] / g_old.loc[ov, "close"]).replace([np.inf, -np.inf], np.nan).dropna()
                if len(ratios):
                    fac = float(ratios.median())
                    if np.isfinite(fac) and fac > 0 and abs(fac - 1.0) > 0.02:
                        for col in ("open", "high", "low", "close"):
                            g_old[col] = g_old[col] * fac
                        g_old["volume"] = g_old["volume"] / fac
            g_old = g_old[g_old.index < g_new.index.min()]
            g = pd.concat([g_old, g_new]).sort_index()
        elif not g_new.empty:
            g = g_new
        elif not g_old.empty:
            g = g_old
        else:
            continue
        # Drop any symbol with an unadjusted >45% single-day split drop
        if (g["close"].pct_change() <= -0.45).any():
            continue
        g = g.reset_index().rename(columns={"index": "date"})
        g["ticker"] = tk
        frames.append(g)

    px = pd.concat(frames, ignore_index=True)
    return px, nifty


def load_prices(fetch: bool, bundle: str | None, uni_tickers: list[str]):
    if bundle and os.path.exists(bundle):
        return _load_from_bundle_plus_nse(bundle, uni_tickers)
    if not fetch and os.path.exists(RESEARCH_PX):
        px = pd.read_parquet(RESEARCH_PX)
        px["date"] = pd.to_datetime(px["date"])
        nifty = pd.read_parquet(RESEARCH_NIFTY)
        nifty = nifty.set_index(pd.to_datetime(nifty["date"]))["nifty_close"].astype(float)
        return px, nifty
    import yfinance as yf
    frames = []
    for i in range(0, len(uni_tickers), 60):
        b = uni_tickers[i:i + 60]
        raw = yf.download(b, period="8y", auto_adjust=True, group_by="ticker", threads=True, progress=False)
        for t in b:
            if t not in raw.columns.get_level_values(0):
                continue
            g = raw[t].dropna(subset=["Close"]).reset_index()
            g.columns = [c.lower() for c in g.columns]
            g["ticker"] = t
            frames.append(g)
    px = pd.concat(frames, ignore_index=True)
    return px, PE.fetch_nifty("8y")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--bundle", default=None, help="Path to pit_bundle_2015_2024.pkl for instant 8Y rebuild")
    args = ap.parse_args()

    uni = pd.read_csv(UNIVERSE)
    uni_tickers = uni["Ticker"].dropna().unique().tolist()
    px, nifty = load_prices(args.fetch, args.bundle, uni_tickers)

    f = pd.read_csv(PE.FUND_CACHE, usecols=["ticker", "marketCap"])
    caps = dict(zip(f["ticker"], f["marketCap"] / 1e7))
    sector = dict(zip(uni["Ticker"], uni.get("Sub_Industry", pd.Series(dtype=str))))
    latest_date = pd.to_datetime(px["date"]).max()

    ev_rows, base_rows, flag_rows = [], [], []
    for tk, g in px.groupby("ticker", sort=False):
        g = g.set_index("date").sort_index()
        if len(g) < 300:
            continue
        d = PE.add_features(g[["open", "high", "low", "close", "volume"]], nifty)
        b = PE.cap_bucket(caps.get(tk, np.nan))
        liquid = d["turnover_cr"] >= PE.MIN_TURNOVER_CR
        base = d.loc[liquid & d["fwd63"].notna(), ["fwd63"]].copy()
        base["year"] = base.index.year
        base["bucket"] = b
        base_rows.append(base)
        for s in PE.SITUATIONS:
            e = PE.situation_events(d, s)
            if not e.any():
                continue
            cols = ["fwd21", "fwd63", "fwd126", "mae63", "mfe63"] + [x for x in s["extras"] if x in d.columns]
            ev = d.loc[e.values, cols].copy()
            ev["sit_id"], ev["ticker"], ev["bucket"] = s["id"], tk, b
            ev["year"] = ev.index.year
            ev_rows.append(ev)
        if d.index[-1] == latest_date and d["turnover_cr"].iloc[-1] >= PE.MIN_TURNOVER_CR:
            for sid in PE.active_situations(d):
                r = d.iloc[-1]
                flag_rows.append(dict(
                    ticker=tk, sub_industry=sector.get(tk), bucket=b,
                    mcap_cr=round(caps.get(tk, np.nan), 0), sit_id=sid,
                    situation=PE.SIT_BY_ID[sid]["name"], close=round(r["close"], 2),
                    d50=round(r["d50"] * 100, 1), d200=round(r["d200"] * 100, 1),
                    ret63=round(r["ret63"] * 100, 1), date=latest_date.date(),
                ))

    ev = pd.concat(ev_rows)
    base = pd.concat(base_rows)
    print(f"[library] events={len(ev):,}  base stock-days={len(base):,}  latest={latest_date.date()}")

    stats = []
    for bucket in ["All"] + [n for _, n in PE.CAP_BUCKETS]:
        evb = ev if bucket == "All" else ev[ev["bucket"] == bucket]
        bb = base if bucket == "All" else base[base["bucket"] == bucket]
        if bb.empty:
            continue
        base_med = bb["fwd63"].median()
        base_year = bb.groupby("year")["fwd63"].median()
        for s in PE.SITUATIONS:
            e = evb[evb["sit_id"] == s["id"]]
            row = dict(
                sit_id=s["id"], group=s["group"], situation=s["name"], bucket=bucket,
                **PE.summarize_events(e, s["extras"]),
            )
            if row["n"] == 0:
                continue
            e63 = e.dropna(subset=["fwd63"])
            row["n_stocks"] = e63["ticker"].nunique()
            row["base_fwd63"] = base_med
            row["excess63"] = row["med_fwd63"] - base_med
            yr = e63.groupby("year")["fwd63"].agg(["median", "size"])
            yr = yr[yr["size"] >= 10]
            beat = (yr["median"] > base_year.reindex(yr.index)).sum()
            row["years_beat_base"] = f"{int(beat)}/{len(yr)}"
            row["first_year"], row["last_year"] = int(e63["year"].min()), int(e63["year"].max())
            stats.append(row)
    st_df = pd.DataFrame(stats)
    num = st_df.select_dtypes("number").columns
    st_df[num] = st_df[num].round(4)
    st_df.to_csv(PE.LIB_STATS, index=False)
    pd.DataFrame(flag_rows).to_csv(PE.LIB_FLAGS, index=False)
    print(f"[library] wrote {PE.LIB_STATS} ({len(st_df)} rows, {st_df['sit_id'].nunique()} situations) and {PE.LIB_FLAGS} ({len(flag_rows)} flags)")


if __name__ == "__main__":
    main()
