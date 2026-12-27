"""Download 10y daily OHLCV (Yahoo, split/div-adjusted) for the dashboard's Nifty-1000 list + Nifty 500 index."""
import sys, os, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/user/nifty-dashboard"); os.chdir("/home/user/nifty-dashboard")
import pandas as pd
from utils.nifty1000_list import TICKERS_1000
from utils.yf_safe import safe_download
OUT = "/tmp/valstudy/funnel/data"
ticks = sorted(set(TICKERS_1000)) + ["^CRSLDX", "^NSEI"]
frames = []
for i in range(0, len(ticks), 40):
    ch = ticks[i:i+40]
    for attempt in range(3):
        try:
            d = safe_download(ch, period="1mo", interval="1d", group_by="ticker", threads=False, auto_adjust=True, min_coverage=0.0)
            break
        except Exception as e:
            print("retry", i, e, flush=True); time.sleep(10)
    else:
        continue
    for t in ch:
        try:
            x = (d[t] if len(ch) > 1 else d)[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
        except Exception:
            continue
        if len(x) < 5: continue
        x = x.copy(); x.index = pd.to_datetime(x.index).tz_localize(None); x["ticker"] = t
        frames.append(x.reset_index().rename(columns={"index": "date", "Date": "date"}))
    print(f"{min(i+40, len(ticks))}/{len(ticks)} got {len(frames)}", flush=True)
    time.sleep(1)
P = pd.concat(frames, ignore_index=True)
P.to_parquet(f"{OUT}/prices_recent.parquet", index=False)
print("done", P.ticker.nunique(), len(P), P.date.min(), P.date.max())
