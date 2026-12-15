"""
NSE full bhavcopy (sec_bhavdata_full) — delivery, trade-count and turnover data that
yfinance doesn't have. Archive is available from Jan 2020.

Cache: data/bhavcopy/bhav_<YEAR>.parquet (gitignored), one row per symbol-day for
EQ/BE/BZ/SM/ST series, plus data/bhavcopy/_checked.txt listing dates already tried
(holidays return 404 and are remembered so they aren't re-fetched).

  python -m utils.bhavcopy --since 2020-01-01      # backfill / incremental update
"""
from __future__ import annotations

import io
import os
import time
import argparse
import concurrent.futures as cf
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE_DIR = os.path.join(ROOT, "data", "bhavcopy")
CHECKED = os.path.join(CACHE_DIR, "_checked.txt")
URL = "https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{d}.csv"
HEADERS = {"User-Agent": "Mozilla/5.0", "Accept": "text/csv,*/*"}
SERIES = {"EQ", "BE", "BZ", "SM", "ST"}
ARCHIVE_START = pd.Timestamp("2020-01-01")


def fetch_day(day: pd.Timestamp, retries=3) -> pd.DataFrame | None:
    """One trading day. Returns None for holidays (404) and empty frame on persistent errors."""
    import requests
    url = URL.format(d=day.strftime("%d%m%Y"))
    for a in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=30)
            if r.status_code == 404:
                return None
            if r.status_code == 200 and r.content:
                df = pd.read_csv(io.BytesIO(r.content), skipinitialspace=True)
                df.columns = [c.strip() for c in df.columns]
                df["SERIES"] = df["SERIES"].astype(str).str.strip()
                df = df[df["SERIES"].isin(SERIES)]
                out = pd.DataFrame({
                    "symbol": df["SYMBOL"].astype(str).str.strip(),
                    "series": df["SERIES"],
                    "date": day.normalize(),
                    "close": pd.to_numeric(df["CLOSE_PRICE"], errors="coerce"),
                    "avg_price": pd.to_numeric(df["AVG_PRICE"], errors="coerce"),
                    "qty": pd.to_numeric(df["TTL_TRD_QNTY"], errors="coerce"),
                    "turnover_lacs": pd.to_numeric(df["TURNOVER_LACS"], errors="coerce"),
                    "trades": pd.to_numeric(df["NO_OF_TRADES"], errors="coerce"),
                    "deliv_qty": pd.to_numeric(df["DELIV_QTY"], errors="coerce"),
                    "deliv_per": pd.to_numeric(df["DELIV_PER"], errors="coerce"),
                })
                return out
        except Exception:
            pass
        time.sleep(1.5 * (a + 1))
    return pd.DataFrame()


def _checked() -> set:
    if not os.path.exists(CHECKED):
        return set()
    with open(CHECKED) as fh:
        return {l.strip() for l in fh if l.strip()}


def update_cache(since="2020-01-01", until=None, workers=4, verbose=True) -> int:
    """Fetch every missing business day in [since, until]. Returns number of new trading days."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    since = max(pd.Timestamp(since), ARCHIVE_START)
    until = pd.Timestamp(until) if until else pd.Timestamp.today().normalize()
    done = _checked()
    days = [d for d in pd.bdate_range(since, until) if d.strftime("%Y-%m-%d") not in done]
    if not days:
        return 0
    if verbose:
        print(f"[bhavcopy] fetching {len(days)} business days {days[0].date()} → {days[-1].date()}")
    new, ok_dates, frames = 0, [], []
    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        for day, res in zip(days, ex.map(fetch_day, days)):
            if res is None:                       # holiday
                ok_dates.append(day)
            elif not res.empty:
                frames.append(res)
                ok_dates.append(day)
                new += 1
            # empty frame = transient failure: not marked, retried next run
    if frames:
        add = pd.concat(frames, ignore_index=True)
        for yr, g in add.groupby(add["date"].dt.year):
            path = os.path.join(CACHE_DIR, f"bhav_{yr}.parquet")
            if os.path.exists(path):
                g = pd.concat([pd.read_parquet(path), g], ignore_index=True)
            g = g.drop_duplicates(["symbol", "series", "date"], keep="last").sort_values(["symbol", "date"])
            g.to_parquet(path, index=False)
    with open(CHECKED, "a") as fh:
        fh.writelines(d.strftime("%Y-%m-%d") + "\n" for d in ok_dates)
    if verbose:
        print(f"[bhavcopy] added {new} trading days ({len(days) - len(ok_dates)} failed, will retry next run)")
    return new


def available() -> bool:
    return os.path.isdir(CACHE_DIR) and any(f.startswith("bhav_") for f in os.listdir(CACHE_DIR))


def load_symbol(symbol: str) -> pd.DataFrame:
    """Daily delivery panel for one NSE symbol (no .NS suffix), DatetimeIndex. Empty if no cache."""
    if not available():
        return pd.DataFrame()
    sym = symbol.upper().replace(".NS", "")
    frames = []
    for f in sorted(os.listdir(CACHE_DIR)):
        if f.startswith("bhav_") and f.endswith(".parquet"):
            frames.append(pd.read_parquet(os.path.join(CACHE_DIR, f), filters=[("symbol", "==", sym)]))
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    if df.empty:
        return df
    # prefer EQ when a symbol trades in several series the same day
    df["_p"] = (df["series"] != "EQ").astype(int)
    df = df.sort_values(["date", "_p"]).drop_duplicates("date").drop(columns="_p")
    return df.set_index("date").sort_index()


def load_all(columns=("symbol", "date", "deliv_per", "deliv_qty", "qty", "trades", "turnover_lacs")) -> pd.DataFrame:
    """All symbols (EQ preferred) — used by the library builder."""
    if not available():
        return pd.DataFrame()
    frames = [pd.read_parquet(os.path.join(CACHE_DIR, f), columns=list(columns) + ["series"])
              for f in sorted(os.listdir(CACHE_DIR)) if f.startswith("bhav_") and f.endswith(".parquet")]
    df = pd.concat(frames, ignore_index=True)
    df["_p"] = (df["series"] != "EQ").astype(int)
    df = df.sort_values(["symbol", "date", "_p"]).drop_duplicates(["symbol", "date"]).drop(columns=["_p", "series"])
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", default="2020-01-01")
    ap.add_argument("--until", default=None)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    update_cache(a.since, a.until, a.workers)
