"""
Build the statistical Situation Library used by the 🧬 Pattern Lab tab.

For every situation in utils/pattern_engine.SITUATIONS, measures how liquid Nifty-1000
stocks fared afterwards, split by market-cap bucket, and compares with the base rate
(all liquid stock-days in the same bucket and year).

Outputs (small, committed):
  data/pattern_library_stats.csv   situation x bucket statistics
  data/pattern_flags_latest.csv    situations active on the latest bar, per stock

Usage:
  python build_pattern_library.py                     # uses research price cache if present
  python build_pattern_library.py --fetch             # download 8y of prices via yfinance
"""
import argparse
import os
import numpy as np
import pandas as pd

from utils import pattern_engine as PE

ROOT = os.path.dirname(os.path.abspath(__file__))
RESEARCH_PX = os.path.join(ROOT, "research", "winner_capture_study", "data_cache", "prices_long.parquet")
RESEARCH_NIFTY = os.path.join(ROOT, "research", "winner_capture_study", "data_cache", "nifty.parquet")
UNIVERSE = os.path.join(ROOT, "data", "nifty1000_list.csv")


def load_prices(fetch: bool):
    if not fetch and os.path.exists(RESEARCH_PX):
        px = pd.read_parquet(RESEARCH_PX)
        px["date"] = pd.to_datetime(px["date"])
        nifty = pd.read_parquet(RESEARCH_NIFTY)
        nifty = nifty.set_index(pd.to_datetime(nifty["date"]))["nifty_close"].astype(float)
        return px, nifty
    import yfinance as yf
    tickers = pd.read_csv(UNIVERSE)["Ticker"].dropna().unique().tolist()
    frames = []
    for i in range(0, len(tickers), 60):
        b = tickers[i:i + 60]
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
    args = ap.parse_args()

    px, nifty = load_prices(args.fetch)
    f = pd.read_csv(PE.FUND_CACHE, usecols=["ticker", "marketCap"])
    caps = dict(zip(f["ticker"], f["marketCap"] / 1e7))
    uni = pd.read_csv(UNIVERSE)
    sector = dict(zip(uni["Ticker"], uni.get("Sub_Industry", pd.Series(dtype=str))))
    latest_date = px["date"].max()

    # NSE bhavcopy delivery panel (optional; build with: python -m utils.bhavcopy)
    from utils import bhavcopy as BC
    bh = BC.load_all()
    bh_by_sym = {s: g.set_index("date") for s, g in bh.groupby("symbol")} if not bh.empty else {}
    print(f"[library] bhavcopy symbols={len(bh_by_sym):,}" + ("" if bh_by_sym else " (none — delivery situations skipped)"))

    ev_rows, base_rows, flag_rows = [], [], []
    for tk, g in px.groupby("ticker", sort=False):
        g = g.set_index("date").sort_index()
        if len(g) < 300:
            continue
        d = PE.add_features(g[["open", "high", "low", "close", "volume"]], nifty,
                            bh_by_sym.get(tk.replace(".NS", "")))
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
            cols = ["fwd21", "fwd63", "fwd126", "mae63", "mfe63"] + s["extras"]
            ev = d.loc[e.values, cols].copy()
            ev["sit_id"], ev["ticker"], ev["bucket"] = s["id"], tk, b
            ev["year"] = ev.index.year
            ev_rows.append(ev)
        if d.index[-1] == latest_date and d["turnover_cr"].iloc[-1] >= PE.MIN_TURNOVER_CR:
            for sid in PE.active_situations(d):
                r = d.iloc[-1]
                flag_rows.append(dict(ticker=tk, sub_industry=sector.get(tk), bucket=b,
                                      mcap_cr=round(caps.get(tk, np.nan), 0), sit_id=sid,
                                      situation=PE.SIT_BY_ID[sid]["name"], close=round(r["close"], 2),
                                      d50=round(r["d50"] * 100, 1), d200=round(r["d200"] * 100, 1),
                                      ret63=round(r["ret63"] * 100, 1), date=latest_date.date()))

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
            row = dict(sit_id=s["id"], group=s["group"], situation=s["name"], bucket=bucket,
                       **PE.summarize_events(e, s["extras"]))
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
    st = pd.DataFrame(stats)
    num = st.select_dtypes("number").columns
    st[num] = st[num].round(4)
    st.to_csv(PE.LIB_STATS, index=False)
    pd.DataFrame(flag_rows).to_csv(PE.LIB_FLAGS, index=False)
    print(f"[library] wrote {PE.LIB_STATS} ({len(st)} rows) and {PE.LIB_FLAGS} ({len(flag_rows)} flags)")
    show = st[st["bucket"].isin(["All", "Mid (₹30k–1L cr)"])][
        ["situation", "bucket", "n", "med_fwd63", "base_fwd63", "hit63", "p_dd15_63",
         "x_reclaim50_20", "x_lose200_63", "years_beat_base"]]
    pd.set_option("display.width", 250)
    print(show.to_string(index=False))


if __name__ == "__main__":
    main()
