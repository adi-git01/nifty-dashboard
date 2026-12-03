"""Step 3 (Option B Phase 0): Build Strictly Publication-Lagged Exogenous Macro & NSE Indices Parquet.

Outputs under C:\\Users\\adity\\.gemini\\antigravity\\brain\\40c6abb7-9cd2-4dc5-b585-90209394eacd\\scratch\\sub_industry_pit_store\\:
  - pit_indices_2016_2026.parquet
  - pit_macro_daily_2016_2026.parquet

Zero look-ahead rules enforced:
  - Yahoo global daily market feeds (INR=X, BZ=F, HG=F, GC=F, NG=F, DX-Y.NYB, ^TNX): shifted +1 NSE session (`effective_date` = next NSE trade_date > obs_date).
  - FRED monthly India 10Y G-Sec / Short Rate / Global Commodity benchmarks: +31 calendar day publication lag.
  - FRED monthly India CPI: +20 calendar day MOSPI release lag (explicitly NaN beyond stale limit).
  - FRED monthly India IIP: +45 calendar day MOSPI release lag (ends 2023-01-01; NaN thereafter — no stale ffill!).
"""
from __future__ import annotations

import glob
import io
import os
from typing import Dict, List

import numpy as np
import pandas as pd
import requests
import yfinance as yf

NSE11_ROOT = r"C:\Users\adity\.gemini\antigravity\brain\40c6abb7-9cd2-4dc5-b585-90209394eacd\scratch\multi_regime_10y\nse_11y"
REPO_ROOT = r"C:\Users\adity\.gemini\antigravity\brain\40c6abb7-9cd2-4dc5-b585-90209394eacd\scratch\repo_live"
PIT_DIR = r"C:\Users\adity\.gemini\antigravity\brain\40c6abb7-9cd2-4dc5-b585-90209394eacd\scratch\sub_industry_pit_store"


def build_indices() -> pd.DatetimeIndex:
    print("[1/4] Stitching NSE official indices (2016-2026)...")
    files: List[str] = []
    for f in sorted(glob.glob(os.path.join(NSE11_ROOT, "data/nse/indices/*.parquet"))):
        bn = os.path.basename(f)
        if "2016_01.parquet" <= bn <= "2026_10.parquet":
            files.append(f)
    for f in sorted(glob.glob(os.path.join(REPO_ROOT, "data/nse/indices/*.parquet"))):
        if os.path.basename(f) >= "2026_11.parquet":
            files.append(f)
    files += sorted(glob.glob(os.path.join(REPO_ROOT, "data/nse/indices/d/*.parquet")))

    ix = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    ix["date"] = pd.to_datetime(ix["date"]).dt.normalize()
    ix = ix.sort_values(["index", "date"]).drop_duplicates(["index", "date"], keep="last").reset_index(drop=True)
    ix["close"] = pd.to_numeric(ix["close"], errors="coerce")
    ix["dy"] = pd.to_numeric(ix["dy"], errors="coerce").fillna(0.0)
    ix["pr_ret"] = ix.groupby("index")["close"].pct_change()
    ix["est_tri_ret"] = ix["pr_ret"] + (ix["dy"] / 100.0 / 252.0)

    out_ix = os.path.join(PIT_DIR, "pit_indices_2016_2026.parquet")
    ix.to_parquet(out_ix, index=False)
    print(f"  Wrote {out_ix}: {len(ix):,} rows, {ix['index'].nunique()} indices")

    cal = pd.DatetimeIndex(sorted(ix[ix["index"] == "Nifty 50"]["date"].unique())).as_unit("ns")
    return cal


def fetch_fred_series(series_id: str, col_name: str, lag_days: int, max_stale_days: int) -> pd.DataFrame:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    r = requests.get(url, timeout=20)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    df.columns = ["obs_date", col_name]
    df["obs_date"] = pd.to_datetime(df["obs_date"], errors="coerce").dt.normalize().astype("datetime64[ns]")
    df[col_name] = pd.to_numeric(df[col_name], errors="coerce")
    df = df.dropna(subset=["obs_date", col_name]).sort_values("obs_date")
    df["effective_date"] = (df["obs_date"] + pd.Timedelta(days=lag_days)).astype("datetime64[ns]")
    df = df[df["effective_date"] >= "2015-01-01"].reset_index(drop=True)
    return df[["obs_date", "effective_date", col_name]]


def fetch_yf_daily(ticker: str, col_name: str) -> pd.DataFrame:
    h = yf.Ticker(ticker).history(start="2015-10-01", end="2026-12-03", auto_adjust=False)
    h = h.reset_index()
    dcol = "Date" if "Date" in h.columns else h.columns[0]
    h["obs_date"] = pd.to_datetime(h[dcol]).dt.tz_localize(None).dt.normalize().astype("datetime64[ns]")
    h[col_name] = pd.to_numeric(h["Close"], errors="coerce")
    h = h.dropna(subset=["obs_date", col_name]).sort_values("obs_date").drop_duplicates("obs_date", keep="last")
    # Strict +1 calendar day -> merge_asof on NSE session strictly after obs_date (>= obs_date + 1d)
    h["effective_date"] = (h["obs_date"] + pd.Timedelta(days=1)).astype("datetime64[ns]")
    return h[["obs_date", "effective_date", col_name]].reset_index(drop=True)


def main() -> None:
    cal = build_indices()
    macro = pd.DataFrame({"date": cal}).sort_values("date")
    macro["date"] = pd.to_datetime(macro["date"]).astype("datetime64[ns]")

    print("[2/4] Downloading Yahoo global FX/commodity/bond closes (+1d causal shift)...")
    yf_specs = [
        ("INR=X", "fx_inr_usd"),
        ("BZ=F", "cmd_brent_usd"),
        ("HG=F", "cmd_copper_fut"),
        ("GC=F", "cmd_gold_usd"),
        ("NG=F", "cmd_natgas_usd"),
        ("DX-Y.NYB", "macro_dxy"),
        ("^TNX", "us_10y_yield"),
    ]
    lag_audit: List[Dict[str, str]] = []
    for tk, cname in yf_specs:
        sub = fetch_yf_daily(tk, cname)
        sub = sub.rename(columns={"effective_date": f"{cname}_eff"})
        macro = pd.merge_asof(
            macro,
            sub[[f"{cname}_eff", cname]],
            left_on="date",
            right_on=f"{cname}_eff",
            direction="backward",
            tolerance=pd.Timedelta(days=10),
        )
        lag_audit.append({"series": cname, "source": f"yfinance:{tk}", "lag": "+1 cal day", "min_obs": str(sub["obs_date"].min())[:10], "max_obs": str(sub["obs_date"].max())[:10]})

    print("[3/4] Downloading FRED India & Global monthly macro series (strict +20d/+31d/+45d lags)...")
    fred_specs = [
        ("INDIRLTLT01STM", "india_10y_gsec", 31, 90),
        ("IRSTCI01INM156N", "india_short_rate", 31, 90),
        ("PCOPPUSDM", "fred_copper_usd", 31, 90),
        ("PALUMUSDM", "fred_alum_usd", 31, 90),
        ("PIORECRUSDM", "fred_iron_ore_usd", 31, 90),
        ("INDPROINDMISMEI", "india_iip", 45, 75),
        ("INDCPIALLMINMEI", "india_cpi", 20, 75),
    ]
    for sid, cname, lag_d, max_stale in fred_specs:
        sub = fetch_fred_series(sid, cname, lag_d, max_stale)
        sub = sub.rename(columns={"effective_date": f"{cname}_eff"})
        macro = pd.merge_asof(
            macro,
            sub[[f"{cname}_eff", cname]],
            left_on="date",
            right_on=f"{cname}_eff",
            direction="backward",
            tolerance=pd.Timedelta(days=max_stale),
        )
        lag_audit.append({"series": cname, "source": f"FRED:{sid}", "lag": f"+{lag_d}d (tol {max_stale}d)", "min_obs": str(sub["obs_date"].min())[:10], "max_obs": str(sub["obs_date"].max())[:10]})

    macro["india_term_spread"] = macro["india_10y_gsec"] - macro["india_short_rate"]

    # Merge local market_context.csv FII/DII & Nifty valuation strictly on trade date >= date (available EOD)
    mc_parts = [
        pd.read_csv(os.path.join(NSE11_ROOT, "data/nse/market_context.csv")),
        pd.read_csv(os.path.join(REPO_ROOT, "data/nse/market_context.csv")),
    ]
    mc = pd.concat(mc_parts, ignore_index=True)
    mc["date"] = pd.to_datetime(mc["date"], errors="coerce").dt.normalize().astype("datetime64[ns]")
    mc = mc.dropna(subset=["date"]).sort_values("date").drop_duplicates("date", keep="last")
    # Lag market_context by +1 NSE session so day-t open/close strategies only read t-1 close EOD numbers
    mc_eff = mc[["date", "nifty_pe", "nifty_pb", "nifty_dy", "midcap_pe", "smallcap_pe", "fii_net", "dii_net", "fii_idx_long_pct"]].copy()
    mc_eff["mc_eff"] = (mc_eff["date"] + pd.Timedelta(days=1)).astype("datetime64[ns]")
    macro = pd.merge_asof(
        macro,
        mc_eff.drop(columns=["date"]),
        left_on="date",
        right_on="mc_eff",
        direction="backward",
        tolerance=pd.Timedelta(days=7),
    )

    out_m = os.path.join(PIT_DIR, "pit_macro_daily_2016_2026.parquet")
    macro.to_parquet(out_m, index=False)
    print(f"[4/4] Wrote {out_m}: {len(macro):,} sessions x {macro.shape[1]} cols")
    for row in lag_audit:
        print(f"  {row['series']:20s} | {row['source']:20s} | {row['lag']:16s} | {row['min_obs']}..{row['max_obs']}")


if __name__ == "__main__":
    main()
