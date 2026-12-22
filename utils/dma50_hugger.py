"""
50-DMA Base Hugger Scanner (`utils/dma50_hugger.py`)
=====================================================
Pure-Python scanner (zero Streamlit) identifying Stage-2 consolidation bases
that hug the 50-DMA above a rising 200-DMA — including optional brief 200-DMA
shakeouts & reclaims:

  Pattern Types:
    - `💎 Shakeout + Reclaim` : undercut 200-DMA inside last `box_window` sessions,
                                reclaimed both 200-DMA & 50-DMA.
    - `🚀 Launch Edge`        : dipped below 50-DMA inside last 25 sessions,
                                now reclaiming / launching just above 50-DMA.
    - `🌀 Coiling on 50D`     : tight sideways base pressing right along 50-DMA.

Uses corporate-action-adjusted daily bars via `utils/nse_prices.py`, joined with
V3-Cycle sector state, SIMBA v2 flags, PIT earnings, Forensics, and Valuation v5.
"""
from __future__ import annotations

from contextlib import contextmanager
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


PATTERN_OPTIONS = (
    "All",
    "💎 Shakeout + Reclaim",
    "🚀 Launch Edge",
    "🌀 Coiling on 50D",
)

_RESULT_CACHE: Dict[Tuple[Any, ...], pd.DataFrame] = {}


@contextmanager
def _chdir(path: str):
    """Temporarily switch cwd so `utils/nse_prices` resolves `data/nse/` under `root`."""
    prev = os.getcwd()
    if path and os.path.abspath(path) != os.path.abspath(prev):
        os.chdir(path)
        try:
            yield
        finally:
            os.chdir(prev)
    else:
        yield


def classify_hugger_bars(
    close: pd.Series,
    volume: Optional[pd.Series] = None,
    *,
    box_window: int = 65,
    min_hug_pct: float = 50.0,
    max_box_rng: float = 32.0,
    min_slope_200: float = 2.0,
    min_ret_1y: float = 10.0,
    hug_band_pct: float = 5.0,
) -> Optional[Dict[str, Any]]:
    """Classify one stock's adjusted Close (+ optional Volume) series as a 50-DMA Base Hugger."""
    c = pd.to_numeric(close, errors="coerce").dropna()
    if len(c) < 220:
        return None
    v = (
        pd.to_numeric(volume, errors="coerce").reindex(c.index).fillna(0.0)
        if volume is not None
        else pd.Series(0.0, index=c.index)
    )
    ma50 = c.rolling(50).mean()
    ma200 = c.rolling(200).mean()
    if pd.isna(ma200.iloc[-1]) or pd.isna(ma200.iloc[-60]) or ma200.iloc[-60] <= 0:
        return None

    px = float(c.iloc[-1])
    m50 = float(ma50.iloc[-1])
    m200 = float(ma200.iloc[-1])
    if px <= 0 or m50 <= 0 or m200 <= 0:
        return None

    d50 = (px / m50 - 1.0) * 100.0
    d200 = (px / m200 - 1.0) * 100.0
    spread_50_200 = (m50 / m200 - 1.0) * 100.0
    slope_200_60d = (m200 / float(ma200.iloc[-60]) - 1.0) * 100.0

    # Structural rising 200-DMA + compressed Stage-2 MA stack
    if slope_200_60d < min_slope_200 or spread_50_200 < -1.0 or spread_50_200 > 14.0:
        return None
    if not (-5.5 <= d50 <= 7.5) or not (-2.0 <= d200 <= 22.0):
        return None

    win_n = max(40, int(box_window))
    win_c = c.iloc[-win_n:]
    win_m50 = ma50.iloc[-win_n:]
    win_m200 = ma200.iloc[-win_n:]
    dist50_win = ((win_c / win_m50 - 1.0) * 100.0).dropna()
    if len(dist50_win) < min(55, win_n - 10):
        return None

    hug_pct = float((dist50_win.abs() <= hug_band_pct).mean() * 100.0)
    crosses_50 = int(((dist50_win.shift(1) * dist50_win) < 0).sum())
    box_lo = float(win_c.min())
    box_hi = float(win_c.max())
    box_range = (box_hi / box_lo - 1.0) * 100.0 if box_lo > 0 else 999.0
    pct_above_200 = float((win_c > win_m200).mean() * 100.0)
    undercut_200 = bool((win_c < win_m200).any() and (px > m200))
    min_vs_200 = float(((win_c / win_m200 - 1.0) * 100.0).min())

    ret_1y = (px / float(c.iloc[-240]) - 1.0) * 100.0 if len(c) >= 240 else (px / float(c.iloc[0]) - 1.0) * 100.0
    hi_52w = float(c.iloc[-250:].max()) if len(c) >= 250 else float(c.max())
    d_52wh = (px / hi_52w - 1.0) * 100.0 if hi_52w > 0 else np.nan
    ret_5d = (px / float(c.iloc[-6]) - 1.0) * 100.0 if len(c) >= 6 else 0.0

    v20 = float(v.iloc[-20:].mean())
    v60_prev = float(v.iloc[-80:-20].mean()) if len(v) >= 80 else np.nan
    vol_ratio = (v20 / v60_prev) if (np.isfinite(v60_prev) and v60_prev > 0) else np.nan

    if hug_pct < min_hug_pct or pct_above_200 < 65.0 or box_range > max_box_rng or ret_1y < min_ret_1y:
        return None
    if not (-22.0 <= d_52wh <= 0.5):
        return None

    was_below_50 = bool((dist50_win.iloc[-25:-1] < -0.5).any())
    reclaiming = bool(px >= m50 and was_below_50)

    if undercut_200 and reclaiming:
        pat_type = "💎 Shakeout + Reclaim"
    elif reclaiming and d50 <= 6.5:
        pat_type = "🚀 Launch Edge"
    else:
        pat_type = "🌀 Coiling on 50D"

    sim_score = (
        min(hug_pct, 90.0) * 0.45
        + min(crosses_50, 12) * 2.0
        + min(max(slope_200_60d, 0.0), 15.0) * 1.4
        + (10.0 if undercut_200 and min_vs_200 >= -8.0 else 4.0 if pct_above_200 >= 90.0 else 0.0)
        + (8.0 if reclaiming else 0.0)
        + (6.0 if np.isfinite(vol_ratio) and vol_ratio <= 0.90 else 0.0)
        - max(box_range - 20.0, 0.0) * 0.8
    )

    return {
        "pattern": pat_type,
        "sim_score": round(sim_score, 1),
        "px": round(px, 2),
        "last_date": str(c.index[-1])[:10],
        "d50": round(d50, 1),
        "d200": round(d200, 1),
        "d52wh": round(d_52wh, 1),
        "ret_1y": round(ret_1y, 1),
        "ret_5d": round(ret_5d, 1),
        "spread_50_200": round(spread_50_200, 1),
        "slope_200_60d": round(slope_200_60d, 1),
        "hug_5_pct": round(hug_pct, 0),
        "crosses_50": crosses_50,
        "box_rng": round(box_range, 1),
        "box_low": round(box_lo, 2),
        "box_high": round(box_hi, 2),
        "undercut_200": undercut_200,
        "min_vs_200": round(min_vs_200, 1),
        "vol_ratio": round(vol_ratio, 2) if np.isfinite(vol_ratio) else None,
        "reclaiming": reclaiming,
    }


def scan_dma50_huggers(
    *,
    root: str = ".",
    min_turn_cr: float = 5.0,
    min_price: float = 50.0,
    min_hug_pct: float = 50.0,
    max_box_rng: float = 32.0,
    min_slope_200: float = 2.0,
    min_ret_1y: float = 10.0,
    clean_only: bool = False,
    pattern_filter: str = "All",
    box_window: int = 65,
    my_tickers: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Scan the full liquid NSE universe for 50-DMA Base Huggers (cached by master date & params)."""
    from utils import agent_tools as at
    from utils import nse_prices as npx
    from utils import simba

    df_u, as_of = at._enriched_universe(root=root)
    if df_u.empty:
        return pd.DataFrame()

    # Cache the full unfiltered scan per (root, as_of, min_turn_cr, min_price) for instant UI filtering
    ckey = (os.path.abspath(root), as_of, round(float(min_turn_cr), 1), round(float(min_price), 1), int(box_window))
    full = _RESULT_CACHE.get(ckey)

    if full is None:
        # Loose pre-filter (covers all UI slider ranges up to widest setting)
        liq = df_u[
            (df_u["_med_turn_cr"].fillna(0) >= float(min_turn_cr))
            & (df_u["_px"].fillna(0) >= float(min_price))
            & df_u["_d200"].notna() & (df_u["_d200"] > 0)
            & df_u["_d50"].notna() & (df_u["_d50"] > 0)
            & df_u["_dist_50dma"].between(-6.5, 8.5)
            & df_u["_dist_200dma"].between(-3.0, 24.0)
            & df_u["_dist_52wh"].between(-24.0, 1.0)
            & (df_u["_d50"] >= df_u["_d200"] * 0.98)
            & (~df_u["_hard_blocked"].fillna(False))
        ].copy()

        rows: List[Dict[str, Any]] = []
        if not liq.empty:
            tickers = liq["ticker"].tolist()
            end_ts = pd.Timestamp.today().normalize() + pd.Timedelta(days=1)
            start_ts = end_ts - pd.Timedelta(days=430)
            with _chdir(root):
                hmap = npx.history(tickers, start=start_ts, end=end_ts)
            idx_u = liq.set_index("ticker", drop=False)
            for tk, hdf in hmap.items():
                if hdf is None or hdf.empty:
                    continue
                hit = classify_hugger_bars(
                    hdf["Close"],
                    hdf["Volume"] if "Volume" in hdf else None,
                    box_window=box_window,
                    min_hug_pct=35.0,       # loose base cache; apply user's slider below
                    max_box_rng=40.0,
                    min_slope_200=1.0,
                    min_ret_1y=5.0,
                )
                if not hit:
                    continue
                r = idx_u.loc[tk]
                if isinstance(r, pd.DataFrame):
                    r = r.iloc[-1]
                sf = simba.simba_flags_row(r) if pd.notna(r.get("simba_stage")) else {}
                sym = str(r["_sym"])
                rows.append({
                    **hit,
                    "sym": sym,
                    "ticker": str(tk),
                    "name": str(r.get("name") or sym),
                    "industry": str(r.get("_industry") or ""),
                    "v3_state": str(r.get("_v3_state") or ""),
                    "turn_cr": round(float(r["_med_turn_cr"]), 1) if pd.notna(r.get("_med_turn_cr")) else None,
                    "rs_3m": round(float(r["rs_3m"]), 1) if pd.notna(r.get("rs_3m")) else None,
                    "sales_yoy": round(float(r["_sales_yoy"]), 1) if pd.notna(r.get("_sales_yoy")) else None,
                    "pat_yoy": round(float(r["_pat_yoy"]), 1) if pd.notna(r.get("_pat_yoy")) else None,
                    "roce": round(float(r["_roce"]), 1) if pd.notna(r.get("_roce")) else None,
                    "ei_grade": str(r.get("_ei_grade") or ""),
                    "fx_state": str(r.get("fx_state") or ""),
                    "fx_entry": round(float(r["fx_entry"]), 2) if pd.notna(r.get("fx_entry")) else None,
                    "fx_stop": round(float(r["fx_stop"]), 2) if pd.notna(r.get("fx_stop")) else None,
                    "simba_g_core": bool(sf.get("simba_g_core")),
                    "simba_mtf": sf.get("simba_mtf"),
                    "simba_caution_v2": sf.get("simba_caution_v2"),
                    "simba_tags": " · ".join(sf.get("simba_tags") or []),
                    "val_rating": str(r.get("_val_rating") or ""),
                })
        full = pd.DataFrame(rows)
        if not full.empty:
            full = full.sort_values("sim_score", ascending=False).reset_index(drop=True)
        # Bound cache size
        if len(_RESULT_CACHE) >= 8:
            _RESULT_CACHE.pop(next(iter(_RESULT_CACHE)), None)
        _RESULT_CACHE[ckey] = full

    if full.empty:
        return full

    out = full[
        (full["hug_5_pct"] >= float(min_hug_pct))
        & (full["box_rng"] <= float(max_box_rng))
        & (full["slope_200_60d"] >= float(min_slope_200))
        & (full["ret_1y"] >= float(min_ret_1y))
    ].copy()
    if clean_only:
        out = out[out["v3_state"].isin(["CLEAN_STAGE2", "START_v3"])]
    if pattern_filter and pattern_filter != "All":
        out = out[out["pattern"] == pattern_filter]

    my_set = {str(x).replace(".NS", "").replace(".BO", "").upper().strip() for x in (my_tickers or []) if x}
    if not out.empty:
        out["Symbol"] = out["sym"].map(lambda s: f"⭐ {s}" if s in my_set else s)
    return out.sort_values("sim_score", ascending=False).reset_index(drop=True)


def build_hugger_figure(symbol: str, *, root: str = ".", box_window: int = 65):
    """Build an interactive Plotly chart (Price + 50-DMA + 200-DMA + Volume + shaded base box)."""
    import plotly.graph_objects as go
    from utils import nse_prices as npx

    sym = str(symbol or "").replace(".NS", "").replace(".BO", "").upper().strip()
    tk = f"{sym}.NS"
    end_ts = pd.Timestamp.today().normalize() + pd.Timedelta(days=1)
    start_ts = end_ts - pd.Timedelta(days=520)
    with _chdir(root):
        hmap = npx.history([tk], start=start_ts, end=end_ts)
    hdf = hmap.get(tk)
    if hdf is None or hdf.empty:
        return None

    c = pd.to_numeric(hdf["Close"], errors="coerce").dropna()
    v = pd.to_numeric(hdf["Volume"], errors="coerce").reindex(c.index).fillna(0.0) if "Volume" in hdf else pd.Series(0.0, index=c.index)
    m50 = c.rolling(50).mean()
    m200 = c.rolling(200).mean()
    sl = c.index[-220:]
    cx, vs, x50, x200 = c.loc[sl], v.loc[sl], m50.loc[sl], m200.loc[sl]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=sl, y=vs, name="Volume", marker_color="rgba(148,163,184,0.32)",
        yaxis="y2", hovertemplate="Vol: %{y:,.0f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(x=sl, y=cx, name="Price", line=dict(color="#4f46e5", width=2.0)))
    fig.add_trace(go.Scatter(x=sl, y=x50, name="50 DMA", line=dict(color="#f59e0b", width=1.8)))
    fig.add_trace(go.Scatter(x=sl, y=x200, name="200 DMA", line=dict(color="#0d9488", width=1.8)))

    box_start = sl[-min(int(box_window), len(sl))]
    fig.add_vrect(
        x0=box_start, x1=sl[-1], fillcolor="rgba(239,68,68,0.08)",
        line=dict(color="rgba(239,68,68,0.45)", width=1.2, dash="dash"),
        annotation_text=f"{box_window}d Base Box", annotation_position="top left",
    )
    fig.update_layout(
        title=f"{sym} — Price vs 50-DMA & 200-DMA ({str(sl[-1])[:10]})",
        height=390,
        margin=dict(l=20, r=20, t=44, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        yaxis=dict(title="Price (₹)"),
        yaxis2=dict(overlaying="y", side="right", showgrid=False, showticklabels=False, range=[0, max(float(vs.max()) * 4.5, 1.0)]),
        hovermode="x unified",
    )
    return fig
