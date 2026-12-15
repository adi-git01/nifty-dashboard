"""
Phase 0 — Fetch & cache adjusted daily OHLCV for the full universe + cycle seeds.
Resumable: writes one parquet per batch, then consolidates. Re-runs skip cached batches.
Output: data_cache/prices_long.parquet  [date,ticker,open,high,low,close,volume]
        data_cache/coverage_manifest.csv [ticker,rows,first,last,ok]
"""
import os, sys, time, glob
import pandas as pd
import yfinance as yf
import config as C

BATCH = 60
BATCH_DIR = os.path.join(C.DATA_CACHE, "batches")
os.makedirs(BATCH_DIR, exist_ok=True)


def universe():
    u = pd.read_csv(C.UNIVERSE_CSV)
    tickers = u["Ticker"].dropna().astype(str).str.strip().tolist()
    seeds = sorted({t for lst in C.CYCLE_SEEDS.values() for t in lst})
    allt = sorted(set(tickers) | set(seeds))
    return allt, u


def fetch_batch(tickers, idx):
    out = os.path.join(BATCH_DIR, f"batch_{idx:03d}.parquet")
    if os.path.exists(out):
        return out
    df = yf.download(tickers, start=C.START_DATE, end=C.END_DATE, interval="1d",
                     auto_adjust=True, progress=False, threads=True, group_by="ticker")
    rows = []
    for t in tickers:
        try:
            sub = df[t] if isinstance(df.columns, pd.MultiIndex) else df
        except KeyError:
            continue
        sub = sub.dropna(how="all")
        if sub is None or sub.empty:
            continue
        s = sub.reset_index()[["Date", "Open", "High", "Low", "Close", "Volume"]].copy()
        s.columns = ["date", "open", "high", "low", "close", "volume"]
        s["ticker"] = t
        rows.append(s)
    if rows:
        pd.concat(rows, ignore_index=True).to_parquet(out, index=False)
    else:
        pd.DataFrame(columns=["date","open","high","low","close","volume","ticker"]).to_parquet(out, index=False)
    return out


def main():
    tickers, _ = universe()
    print(f"[fetch] universe = {len(tickers)} tickers; window {C.START_DATE}..{C.END_DATE}", flush=True)
    batches = [tickers[i:i+BATCH] for i in range(0, len(tickers), BATCH)]
    for i, b in enumerate(batches):
        t0 = time.time()
        fetch_batch(b, i)
        print(f"[fetch] batch {i+1}/{len(batches)} ({len(b)} tk) done in {time.time()-t0:.0f}s", flush=True)
        time.sleep(0.5)

    # consolidate
    parts = [pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(BATCH_DIR, "batch_*.parquet")))]
    allp = pd.concat(parts, ignore_index=True)
    allp["date"] = pd.to_datetime(allp["date"])
    allp = allp.dropna(subset=["close"]).sort_values(["ticker", "date"]).reset_index(drop=True)
    allp.to_parquet(os.path.join(C.DATA_CACHE, "prices_long.parquet"), index=False)

    man = (allp.groupby("ticker")
           .agg(rows=("date", "size"), first=("date", "min"), last=("date", "max"))
           .reset_index())
    man["ok"] = man["rows"] >= 250
    man.to_csv(os.path.join(C.DATA_CACHE, "coverage_manifest.csv"), index=False)
    print(f"[fetch] DONE. tickers_with_data={man['ticker'].nunique()} rows={len(allp)} "
          f"ok(>=250d)={int(man['ok'].sum())}", flush=True)


if __name__ == "__main__":
    main()
