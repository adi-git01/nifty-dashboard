"""Fetch external macro, commodity, and global sector cycle proxies via Yahoo Finance
to close Pillar 5 Macro Supply-Demand Modifier gaps cleanly (no anti-bot / CAPTCHA bypass)."""
import os
import json
import pandas as pd
import numpy as np
import yfinance as yf

import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parent) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parent))
from _paths import STORE  # noqa: E402
from _paths import REPO  # noqa: E402
# Also inspect monthly_prices.csv schema for Pillar 2 PB_Z6Y
mp_path = os.path.join(REPO, "monthly_prices.csv")
if os.path.exists(mp_path):
    mp = pd.read_csv(mp_path, nrows=5)
    print("monthly_prices.csv cols:", list(mp.columns)[:12], "total cols:", len(mp.columns))
    print(mp.iloc[:2, :6])

TICKERS = {
    "yf_steel_etf": "SLX",        # Global Steel / Ferrous proxy
    "yf_hrc_steel": "HRC=F",      # US HRC Steel Futures
    "yf_silver_fut": "SI=F",      # Silver Futures (HINDZINC / VEDL profit driver)
    "yf_alum_fut": "ALI=F",       # Aluminum Futures
    "yf_corn_fut": "ZC=F",        # Dairy/Poultry Feed cost proxy (Corn)
    "yf_soymeal_fut": "ZM=F",     # Dairy/Poultry Feed cost proxy (Soybean Meal)
    "yf_milk_fut": "DC=F",        # Global Dairy Class III Milk proxy
    "yf_us_biotech": "XBI",       # US Biotech funding (Indian CDMO/API cycle lead)
    "yf_us_software": "IGV",      # US Enterprise Software spend (Indian IT cycle lead)
    "yf_global_def": "ITA",       # Global Aerospace & Defense cycle
    "yf_global_chem": "XLB",      # Global Materials/Chemicals proxy
    "yf_china_fxi": "FXI",        # China Macro / Dumping / Stimulus proxy
    "yf_us_vix": "^VIX",          # Global Risk Appetite
    "yf_india_vix": "^INDIAVIX",  # India VIX
    "yf_shipping": "BDRY",        # Dry Bulk / Shipping Freight proxy
    "yf_semis_sox": "SOXX",       # Global Electronics / EMS / Semis cycle
}

frames = {}
summary = {}
for col, tk in TICKERS.items():
    try:
        df = yf.download(tk, start="2018-01-01", progress=False, auto_adjust=True, threads=False)
        if df is not None and len(df) > 20:
            if isinstance(df.columns, pd.MultiIndex):
                s = df["Close"].iloc[:, 0]
            else:
                s = df["Close"]
            s = s.dropna()
            s.index = pd.to_datetime(s.index).tz_localize(None)
            frames[col] = s
            last_dt = str(s.index.max())[:10]
            last_v = float(s.iloc[-1])
            ret_63 = float((s.iloc[-1] / s.iloc[max(0, len(s)-64)] - 1.0) * 100.0) if len(s) > 64 else np.nan
            ret_252 = float((s.iloc[-1] / s.iloc[max(0, len(s)-253)] - 1.0) * 100.0) if len(s) > 253 else np.nan
            pct_5y = float((s.tail(1260) <= last_v).mean() * 100.0)
            summary[col] = {
                "ticker": tk, "n_obs": int(len(s)), "last_date": last_dt,
                "last_val": round(last_v, 3), "ret_63d_pct": round(ret_63, 2),
                "ret_252d_pct": round(ret_252, 2), "pct_rank_5y": round(pct_5y, 1)
            }
            print(f"  OK  {col:18s} ({tk:9s}): n={len(s):4d} last={last_dt} val={last_v:9.2f} 63d={ret_63:+6.1f}% 252d={ret_252:+6.1f}% p5y={pct_5y:5.1f}%")
        else:
            print(f"  EMPTY {col} ({tk})")
    except Exception as e:
        print(f"  ERR {col} ({tk}): {e}")

if frames:
    out_df = pd.DataFrame(frames).sort_index()
    out_df.index.name = "date"
    out_path = os.path.join(STORE, "yf_macro_enrichment.parquet")
    out_df.to_parquet(out_path)
    with open(os.path.join(STORE, "yf_macro_enrichment_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved {out_path}: shape={out_df.shape}")
