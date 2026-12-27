"""Split-only (not dividend-adjusted) daily close + volume from Yahoo, 2012 onward."""
import sys, os, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/user/nifty-dashboard"); os.chdir("/home/user/nifty-dashboard")
import pandas as pd
from utils.yf_safe import safe_download
OUT = "/tmp/valstudy/valbt/data"
F = pd.read_csv("data/fundamentals_cache.csv")
A = pd.read_csv("data/fundamentals_annual.csv", usecols=["ticker"]).ticker.unique()
E = pd.read_csv("data/fundamentals_annual_extra.csv", usecols=["ticker"]).ticker.unique()
E2 = pd.read_csv("data/fundamentals_ext_annual.csv", usecols=["ticker"]).ticker.unique()
ticks = sorted(set(A) | set(E) | set(E2)) + ["^CRSLDX", "^NSEI", "^NSEMDCP50"]
print(len(ticks), flush=True)
frames = []
for i in range(0, len(ticks), 40):
    ch = ticks[i:i+40]
    for attempt in range(3):
        try:
            d = safe_download(ch, start="2012-01-01", interval="1d", group_by="ticker", threads=False, auto_adjust=False, min_coverage=0.0)
            break
        except Exception as e:
            print("retry", i, e, flush=True); time.sleep(10)
    else:
        continue
    for t in ch:
        try: x = d[t][["Close", "Adj Close", "Volume"]].dropna(subset=["Close"])
        except Exception: continue
        if len(x) < 120: continue
        x = x.copy(); x.columns = ["close", "adj", "volume"]; x.index = pd.to_datetime(x.index).tz_localize(None); x["ticker"] = t
        x.index.name = "date"; frames.append(x.reset_index())
    print(f"{min(i+40, len(ticks))}/{len(ticks)} got {len(frames)}", flush=True); time.sleep(0.5)
P = pd.concat(frames, ignore_index=True); P.to_parquet(f"{OUT}/px.parquet", index=False)
print("done", P.ticker.nunique(), len(P), P.date.min(), P.date.max())
