import os, json
import pandas as pd
import numpy as np

import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parent) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parent))
from _paths import STORE  # noqa: E402
from _paths import REPO  # noqa: E402
clock = pd.read_csv(os.path.join(STORE, "all_sub_industries_cycle_clock_2026_12_02.csv"))
print("Clock rows:", len(clock), "cols:", list(clock.columns))

macro = pd.read_parquet(os.path.join(STORE, "pit_macro_daily_2016_2026.parquet"))
print("\nMacro shape:", macro.shape, "cols:", list(macro.columns))
for c in macro.columns:
    if c == "date":
        continue
    s = macro.dropna(subset=[c])
    if len(s):
        print(f"  {c:25s}: first={str(s['date'].min())[:10]} last={str(s['date'].max())[:10]} last_val={s[c].iloc[-1]}")
    else:
        print(f"  {c:25s}: ALL NULL")

fa = pd.read_csv(os.path.join(REPO, "fundamentals_annual.csv"))
fq = pd.read_csv(os.path.join(REPO, "fundamentals_quarterly.csv"))
fa_e = pd.read_csv(os.path.join(REPO, "fundamentals_ext_annual.csv"))
fq_e = pd.read_csv(os.path.join(REPO, "fundamentals_ext_quarterly.csv"))
print("\nFA cols:", list(fa.columns), "rows:", len(fa))
print("FQ cols:", list(fq.columns), "rows:", len(fq))
val = pd.read_csv(os.path.join(REPO, "valuation_snapshot.csv"))
fc = pd.read_csv(os.path.join(REPO, "fundamentals_cache.csv"))
bs = pd.read_csv(os.path.join(REPO, "business_scores.csv"))
brk = pd.read_csv(os.path.join(REPO, "breakout_log.csv"))
rsd = pd.read_csv(os.path.join(REPO, "rs_divergence_log.csv"))
ias = pd.read_csv(os.path.join(REPO, "ias_signal_log.csv"))
es = pd.read_csv(os.path.join(REPO, "earnings_shock_log.csv"))

fa_t = set(fa["ticker"]).union(set(fa_e["ticker"]))
fq_t = set(fq["ticker"]).union(set(fq_e["ticker"]))
val_t = set(val["ticker"])
fc_t = set(fc["ticker"])
bs_t = set(bs["ticker"])

dt_col_a = [c for c in fa.columns if "date" in c or "period" in c][0]
dt_col_q = [c for c in fq.columns if "date" in c or "period" in c][0]
print(f"\nUnique tickers: FA={len(fa_t)}, FQ={len(fq_t)}, VAL={len(val_t)}, FC={len(fc_t)}, BS={len(bs_t)}")
print(f"FA max {dt_col_a}:", fa[dt_col_a].max(), f"| FQ max {dt_col_q}:", fq[dt_col_q].max())
print("BRK cols:", list(brk.columns), "rows:", len(brk))
print("RSD cols:", list(rsd.columns), "rows:", len(rsd))
print("IAS cols:", list(ias.columns), "rows:", len(ias))
print("ES  cols:", list(es.columns), "rows:", len(es))
print("BS  cols:", list(bs.columns), "rows:", len(bs))
print("VAL cols:", list(val.columns), "rows:", len(val))
print("FC  cols:", list(fc.columns)[:25])

# Load pit_prices latest date & liquid constituents
px = pd.read_parquet(os.path.join(STORE, "pit_prices_2016_2026.parquet"), columns=["date", "raw_symbol", "entity_id", "adj_tr_close", "turn_cr", "med_turn_20d_cr", "deliv_pct", "is_t2t"])
max_dt = px["date"].max()
print("\nPIT prices max date:", max_dt, "| unique raw_symbol:", px["raw_symbol"].nunique(), "| entity_id:", px["entity_id"].nunique())
last_day = px[px["date"] == max_dt].copy()
# normalize ticker matching (FA/FQ use raw_symbol or raw_symbol + '.NS'?)
print("Sample FA tickers:", sorted(list(fa_t))[:10])
print("Sample raw_symbol:", sorted(list(last_day["raw_symbol"].unique()))[:10])

# strip .NS if present
def norm_t(s):
    return str(s).replace(".NS", "").replace(".BO", "").strip().upper()

fa_n = {norm_t(x) for x in fa_t}
fq_n = {norm_t(x) for x in fq_t}
val_n = {norm_t(x) for x in val_t}
fc_n = {norm_t(x) for x in fc_t}
bs_n = {norm_t(x) for x in bs_t}

liq_df = last_day[last_day["med_turn_20d_cr"] >= 2.0].copy()
liq_df["sym"] = liq_df["raw_symbol"].map(norm_t)
liq_syms = set(liq_df["sym"])
print(f"Liquid symbols (>=2 Cr 20d med on {str(max_dt)[:10]}): {len(liq_syms)}")
print(f"  In FA : {len(liq_syms & fa_n)} ({len(liq_syms & fa_n)/len(liq_syms)*100:.1f}%)")
print(f"  In FQ : {len(liq_syms & fq_n)} ({len(liq_syms & fq_n)/len(liq_syms)*100:.1f}%)")
print(f"  In VAL: {len(liq_syms & val_n)} ({len(liq_syms & val_n)/len(liq_syms)*100:.1f}%)")
print(f"  In FC : {len(liq_syms & fc_n)} ({len(liq_syms & fc_n)/len(liq_syms)*100:.1f}%)")
print(f"  In BS : {len(liq_syms & bs_n)} ({len(liq_syms & bs_n)/len(liq_syms)*100:.1f}%)")
liq_map = liq_df.set_index("sym")["med_turn_20d_cr"].to_dict()
missing_fq = sorted([(round(float(liq_map[s]), 2), s) for s in (liq_syms - fq_n)], reverse=True)
print(f"Missing from FQ ({len(missing_fq)} total), top 30 by turnover:", missing_fq[:30])

# Check exact mapping of all 63 buckets
meta = pd.read_parquet(os.path.join(STORE, "pit_industry_asof_2016_2026.parquet"))
print("\npit_industry_asof cols:", list(meta.columns), "rows:", len(meta))
print("BRK max date:", brk["breakout_date"].max(), "| RSD cols:", list(rsd.columns))
print("RSD max date:", rsd[rsd.columns[0]].max() if len(rsd) else None)
print("IAS max date:", ias["signal_date"].max(), "| ES max date:", es["signal_date"].max())

try:
    import yfinance as yf
    print("\nyfinance available:", yf.__version__)
except Exception as e:
    print("\nyfinance NOT available:", e)

try:
    import requests, bs4
    print("requests & bs4 available")
except Exception as e:
    print("requests/bs4:", e)
