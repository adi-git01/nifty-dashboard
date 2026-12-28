"""
Back-to-Back Institutional Volume Scanner (`utils/b2b_volume.py`)
=================================================================
Pure-Python scanner (zero Streamlit) implementing Report 12
(`analysis/valuation_study/reports/12_back_to_back_volume.md`):

  Qualifying day:
    - Volume >= 2.0x prior 50-day average volume
    - Close > prior Close (up day)
    - CLV = (Close - Low) / (High - Low) >= 0.50 (closes in upper half)

  Empirical Context Buckets (Report 12):
    - `✅ Qualified B2B`       : 2-4 consecutive days, >200-DMA, within 10% of 52W high,
                                 run gain <25%, avg vol <=20x (2d: +2.1% 10/10 yrs; 3d: +3.3% 9/10 yrs)
                                 Sweet spot highlighted: 4-8x avg volume!
    - `🟡 Mid-Base B2B (>200D)`: 2-4 consecutive days, >200-DMA, run <25%, avg vol <=20x,
                                 10-30% below 52W high
    - `⚠️ Stretched / Speculative`: run gain >= 25% (-3.9%, 1/10) OR avg vol > 20x (-2.9%, 2/10)
    - `❌ Downtrend Relief (<200D)`: <200-DMA (-5.3%, 1/10) OR >30% off 52W high
    - `⚠️ 1-Day Spike Only (0/10 yrs)`: lone spike without follow-through (-0.9%, 0/10 yrs)
"""
from __future__ import annotations

import glob
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from utils.dma50_hugger import _chdir

_SCAN_CACHE: Dict[Tuple[Any, ...], pd.DataFrame] = {}

BUCKET_OPTIONS = (
    "All (2–4d runs)",
    "✅ Qualified B2B",
    "🟡 Mid-Base B2B (>200D)",
    "⚠️ Stretched / Speculative",
    "❌ Downtrend Relief (<200D)",
    "⚠️ 1-Day Spike Only (0/10 yrs)",
)


def _norm_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    col_map = {c: str(c).strip().capitalize() for c in df.columns}
    out = df.rename(columns=col_map).copy()
    if not {"Close", "Volume"} <= set(out.columns):
        return pd.DataFrame()
    out["Close"] = pd.to_numeric(out["Close"], errors="coerce")
    out["Volume"] = pd.to_numeric(out["Volume"], errors="coerce").fillna(0.0)
    for k in ("High", "Low"):
        if k in out.columns:
            out[k] = pd.to_numeric(out[k], errors="coerce").fillna(out["Close"])
        else:
            out[k] = out["Close"]
    out = out.dropna(subset=["Close"])
    out = out[out["Close"] > 0]
    out = out[~out.index.duplicated(keep="last")]
    return out.sort_index()


def classify_b2b_bars(
    ohlcv: pd.DataFrame,
    *,
    lookback_bars: int = 5,
    vol_mult_thresh: float = 2.0,
    min_clv: float = 0.50,
) -> Optional[Dict[str, Any]]:
    """Detect the most recent maximal consecutive qualifying volume up-day run ending inside `lookback_bars`."""
    df = _norm_ohlcv(ohlcv)
    if len(df) < 210:
        return None

    c = df["Close"]
    h = df["High"]
    l = df["Low"]
    v = df["Volume"]

    vol_50 = v.shift(1).rolling(50).mean()
    vol_ratio = (v / vol_50.replace(0.0, np.nan)).fillna(0.0)
    rng = (h - l).replace(0.0, np.nan)
    clv = ((c - l) / rng).clip(0.0, 1.0).fillna(0.5)
    is_up = c > c.shift(1)
    qual = (vol_ratio >= float(vol_mult_thresh)) & is_up & (clv >= float(min_clv))

    q_arr = qual.values
    n = len(q_arr)
    lb = max(1, int(lookback_bars))
    min_end = max(0, n - lb)

    # Scan all maximal contiguous qualifying runs ending inside [min_end, n - 1].
    # Prefer the most recent multi-day (run_len >= 2) run so a later 1-day follow-through bar
    # after a 1-day pause never overwrites a real 2-4d B2B run.
    runs: List[Tuple[int, int]] = []
    i = n - 1
    while i >= min_end:
        if q_arr[i]:
            e_i = i
            s_i = e_i
            while s_i > 0 and q_arr[s_i - 1]:
                s_i -= 1
            runs.append((s_i, e_i))
            i = s_i - 1
        else:
            i -= 1
    if not runs:
        return None
    multi_runs = [rn for rn in runs if (rn[1] - rn[0] + 1) >= 2]
    start_idx, end_idx = multi_runs[0] if multi_runs else runs[0]

    run_len = int(end_idx - start_idx + 1)
    sessions_ago = int(n - 1 - end_idx)
    prev_px = float(c.iloc[start_idx - 1]) if start_idx > 0 else float(c.iloc[start_idx])
    end_px = float(c.iloc[end_idx])
    run_gain_pct = (end_px / prev_px - 1.0) * 100.0 if prev_px > 0 else 0.0

    run_vr = vol_ratio.iloc[start_idx:end_idx + 1]
    run_clv = clv.iloc[start_idx:end_idx + 1]
    avg_vol_mult = float(run_vr.mean())
    max_vol_mult = float(run_vr.max())
    avg_clv = float(run_clv.mean())

    px = float(c.iloc[-1])
    ma50 = float(c.rolling(50).mean().iloc[-1])
    ma200 = float(c.rolling(200).mean().iloc[-1])
    d50 = (px / ma50 - 1.0) * 100.0 if (np.isfinite(ma50) and ma50 > 0) else np.nan
    d200 = (px / ma200 - 1.0) * 100.0 if (np.isfinite(ma200) and ma200 > 0) else np.nan
    hi_52w = float(c.iloc[-min(252, len(c)):].max())
    d52wh = (px / hi_52w - 1.0) * 100.0 if hi_52w > 0 else np.nan
    above_200 = bool(np.isfinite(ma200) and px > ma200)
    avg_turn_cr = float((c * v).iloc[-20:].mean() / 1e7) if len(c) >= 20 else np.nan

    sweet_spot = False
    if run_len == 1:
        bucket = "⚠️ 1-Day Spike Only (0/10 yrs)"
        tier_rank = 1
    elif (not above_200) or (np.isfinite(d52wh) and d52wh < -30.0):
        bucket = "❌ Downtrend Relief (<200D)"
        tier_rank = 0
    elif run_gain_pct >= 25.0 or avg_vol_mult > 20.0:
        bucket = "⚠️ Stretched / Speculative"
        tier_rank = 2
    elif np.isfinite(d52wh) and d52wh >= -10.0:
        bucket = "✅ Qualified B2B"
        sweet_spot = bool(4.0 <= avg_vol_mult <= 8.0)
        tier_rank = 5 if sweet_spot else 4
    else:
        bucket = "🟡 Mid-Base B2B (>200D)"
        tier_rank = 3

    len_bonus = 12.0 if run_len == 3 else (9.0 if run_len == 2 else (7.0 if run_len >= 4 else 0.0))
    recency_bonus = max(0.0, 5.0 - sessions_ago) * 1.5
    rank_score = round(tier_rank * 20.0 + len_bonus + recency_bonus + min(avg_clv * 10.0, 10.0), 1)

    return {
        "bucket": bucket,
        "sweet_spot": sweet_spot,
        "run_len": run_len,
        "run_start_date": str(c.index[start_idx])[:10],
        "run_end_date": str(c.index[end_idx])[:10],
        "sessions_ago": sessions_ago,
        "run_gain_pct": round(run_gain_pct, 1),
        "avg_vol_mult": round(avg_vol_mult, 2),
        "max_vol_mult": round(max_vol_mult, 2),
        "avg_clv": round(avg_clv, 2),
        "px": round(px, 2),
        "last_date": str(c.index[-1])[:10],
        "d50": round(d50, 1) if np.isfinite(d50) else None,
        "d200": round(d200, 1) if np.isfinite(d200) else None,
        "d52wh": round(d52wh, 1) if np.isfinite(d52wh) else None,
        "above_200": above_200,
        "avg_turn_cr": round(avg_turn_cr, 1) if np.isfinite(avg_turn_cr) else None,
        "rank_score": rank_score,
        "_start_idx": start_idx,
        "_end_idx": end_idx,
    }


def _max_nse_mtime(root: str) -> float:
    d = os.path.join(root, "data", "nse")
    if not os.path.isdir(d):
        return 0.0
    files = (
        glob.glob(os.path.join(d, "*.parquet"))
        + glob.glob(os.path.join(d, "*.csv"))
        + glob.glob(os.path.join(d, "prices", "*.parquet"))
        + glob.glob(os.path.join(d, "prices", "d", "*.parquet"))
    )
    return max((os.path.getmtime(f) for f in files), default=0.0)


def scan_b2b_volume(
    *,
    root: str = ".",
    qualified_only: bool = True,
    include_single_day: bool = False,
    lookback_bars: int = 5,
    min_turn_cr: float = 5.0,
    min_price: float = 50.0,
    my_tickers: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Scan the liquid NSE universe for Back-to-Back Institutional Volume bursts (Report 12)."""
    from utils import agent_tools as at
    from utils import nse_prices as npx
    from utils import simba

    df_u, as_of = at._enriched_universe(root=root)
    if df_u.empty:
        return pd.DataFrame()

    ckey = (
        os.path.abspath(root),
        as_of,
        round(_max_nse_mtime(root), 0),
        int(lookback_bars),
        round(float(min_turn_cr), 1),
        round(float(min_price), 1),
    )
    full = _SCAN_CACHE.get(ckey)

    if full is None:
        liq = df_u[
            (df_u["_med_turn_cr"].fillna(0) >= float(min_turn_cr))
            & (df_u["_px"].fillna(0) >= float(min_price))
            & (~df_u["_hard_blocked"].fillna(False))
        ].copy()
        rows: List[Dict[str, Any]] = []
        if not liq.empty:
            tickers = liq["ticker"].tolist()
            end_ts = pd.Timestamp.today().normalize() + pd.Timedelta(days=1)
            start_ts = end_ts - pd.Timedelta(days=400)
            with _chdir(root):
                hmap = npx.history(tickers, start=start_ts, end=end_ts)
            idx_u = liq.set_index("ticker", drop=False)
            for tk, hdf in hmap.items():
                if hdf is None or hdf.empty:
                    continue
                hit = classify_b2b_bars(hdf, lookback_bars=lookback_bars)
                if not hit:
                    continue
                hit.pop("_start_idx", None)
                hit.pop("_end_idx", None)
                r = idx_u.loc[tk]
                if isinstance(r, pd.DataFrame):
                    r = r.iloc[-1]
                sym = str(r["_sym"]).upper().strip()
                sf = simba.simba_flags_row(r) if pd.notna(r.get("simba_stage")) else {}
                rows.append({
                    **hit,
                    "sym": sym,
                    "ticker": str(tk),
                    "name": str(r.get("name") or sym),
                    "industry": str(r.get("_industry") or ""),
                    "v3_state": str(r.get("_v3_state") or ""),
                    "fx_state": str(r.get("fx_state") or ""),
                    "fx_supply": str(r.get("fx_supply") or ""),
                    "turn_cr": round(float(r["_med_turn_cr"]), 1) if pd.notna(r.get("_med_turn_cr")) else hit["avg_turn_cr"],
                    "sales_yoy": round(float(r["_sales_yoy"]), 1) if pd.notna(r.get("_sales_yoy")) else None,
                    "pat_yoy": round(float(r["_pat_yoy"]), 1) if pd.notna(r.get("_pat_yoy")) else None,
                    "ei_grade": str(r.get("_ei_grade") or ""),
                    "simba_tags": " · ".join(sf.get("simba_tags") or []),
                    "val_rating": str(r.get("_val_rating") or ""),
                })
        full = pd.DataFrame(rows)
        if not full.empty:
            full = full.sort_values(["rank_score", "avg_vol_mult"], ascending=[False, False]).reset_index(drop=True)
        if len(_SCAN_CACHE) >= 8:
            _SCAN_CACHE.pop(next(iter(_SCAN_CACHE)), None)
        _SCAN_CACHE[ckey] = full

    if full.empty:
        return full

    out = full.copy()
    if qualified_only:
        out = out[out["bucket"] == "✅ Qualified B2B"]
    elif not include_single_day:
        out = out[out["run_len"] >= 2]

    my_set = {str(x).strip().upper().removesuffix(".NS").removesuffix(".BO") for x in (my_tickers or []) if x}
    if not out.empty:
        out["Symbol"] = out["sym"].map(lambda s: f"⭐ {s}" if s in my_set else s)
    return out.sort_values(["rank_score", "avg_vol_mult"], ascending=[False, False]).reset_index(drop=True)


def build_b2b_figure(symbol: str, *, root: str = ".", lookback_bars: int = 5):
    """Build 2-row Plotly figure (last 9M): Price + 50/200-DMA + B2B highlight | Volume vs 2x 50d avg."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    from utils import nse_prices as npx

    sym = str(symbol or "").strip().upper().removesuffix(".NS").removesuffix(".BO")
    tk = f"{sym}.NS"
    end_ts = pd.Timestamp.today().normalize() + pd.Timedelta(days=1)
    start_ts = end_ts - pd.Timedelta(days=620)
    with _chdir(root):
        hmap = npx.history([tk], start=start_ts, end=end_ts)
    hdf = _norm_ohlcv(hmap.get(tk))
    if hdf.empty:
        return None

    hit = classify_b2b_bars(hdf, lookback_bars=lookback_bars)
    c = hdf["Close"]
    v = hdf["Volume"]
    m50 = c.rolling(50).mean()
    m200 = c.rolling(200).mean()
    v50_2x = v.shift(1).rolling(50).mean() * 2.0

    sl = c.index[-min(190, len(c)):]
    colors = ["rgba(148,163,184,0.45)"] * len(sl)
    if hit:
        s_dt = c.index[hit["_start_idx"]]
        e_dt = c.index[hit["_end_idx"]]
        bar_col = "#16a34a" if hit["bucket"] == "✅ Qualified B2B" else ("#f59e0b" if "Mid-Base" in hit["bucket"] else "#ef4444")
        for i, dt in enumerate(sl):
            if s_dt <= dt <= e_dt:
                colors[i] = bar_col

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06, row_heights=[0.66, 0.34])
    fig.add_trace(go.Scatter(x=sl, y=c.loc[sl], name="Price", line=dict(color="#4f46e5", width=2.0)), row=1, col=1)
    fig.add_trace(go.Scatter(x=sl, y=m50.loc[sl], name="50 DMA", line=dict(color="#f59e0b", width=1.6)), row=1, col=1)
    fig.add_trace(go.Scatter(x=sl, y=m200.loc[sl], name="200 DMA", line=dict(color="#0d9488", width=1.6)), row=1, col=1)
    fig.add_trace(go.Bar(x=sl, y=v.loc[sl], name="Volume", marker_color=colors), row=2, col=1)
    fig.add_trace(go.Scatter(x=sl, y=v50_2x.loc[sl], name="2× 50d Avg Vol", line=dict(color="#ef4444", width=1.3, dash="dash")), row=2, col=1)

    if hit:
        s_dt = c.index[hit["_start_idx"]]
        e_dt = c.index[hit["_end_idx"]]
        x0 = s_dt - pd.Timedelta(hours=12) if s_dt == e_dt else s_dt
        x1 = e_dt + pd.Timedelta(hours=12) if s_dt == e_dt else e_dt
        fig.add_vrect(
            x0=x0, x1=x1,
            fillcolor="rgba(22,163,74,0.14)" if hit["bucket"] == "✅ Qualified B2B" else "rgba(245,158,11,0.14)",
            line=dict(color="rgba(22,163,74,0.65)", width=1.2),
            annotation_text=f"{hit['run_len']}d B2B ({hit['avg_vol_mult']:.1f}×)",
            annotation_position="top left",
            row=1, col=1,
        )

    title_sfx = f" — {hit['bucket']} ({hit['run_len']}d, {hit['avg_vol_mult']:.1f}×)" if hit else ""
    fig.update_layout(
        title=f"{sym} — Back-to-Back Volume Burst{title_sfx}",
        height=440,
        margin=dict(l=20, r=20, t=44, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        yaxis=dict(title="Price (₹)"),
        yaxis2=dict(title="Volume"),
        hovermode="x unified",
    )
    return fig
