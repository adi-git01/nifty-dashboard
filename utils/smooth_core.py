"""
Smooth-Leader Core Score Scanner (`utils/smooth_core.py`)
=========================================================
Pure-Python scanner (zero Streamlit) implementing the OOS-validated Report 11
second engine (`analysis/valuation_study/reports/11_new_parameters.md`):

  5 Price Signals (held across BOTH 2018-21 and 2022-26; Sharpe 1.35, MaxDD -25%):
    1. Trend Efficiency   : signed 6M net move / sum(|daily pct moves|)   (+9.1%)
    2. Residual Momentum  : 6M return - beta_6m * Nifty 6M return           (+9.6%)
    3. Dist from 3Y High  : close / max(close, 3Y) - 1                      (+4.0%, 0.73x crash)
    4. 50-Day CLV         : 50d mean (Close - Low) / (High - Low)           (+2.9%, 0.65x crash)
    5. Days Since 52W High: sessions since 252d peak (fewer = fresher)      (-4.7% stale penalty)

  Fundamental Quality Filter:
    - 3Y Cash Conversion (`CFO / PAT`) from `data/fundamentals_annual.csv`  (+4.9%)

  Risk Hygiene:
    - Flags `FAR OVERHANG` supply (`fx_supply`) and `HARD_EXIT` sectors (`v3_state`).
"""
from __future__ import annotations

import glob
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from utils.dma50_hugger import _chdir

_SCAN_CACHE: Dict[Tuple[Any, ...], pd.DataFrame] = {}
_CFO_CACHE: Dict[Tuple[str, float], Dict[str, float]] = {}


def _norm_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    col_map = {c: str(c).strip().capitalize() for c in df.columns}
    out = df.rename(columns=col_map).copy()
    if "Close" not in out.columns:
        return pd.DataFrame()
    out["Close"] = pd.to_numeric(out["Close"], errors="coerce")
    for k in ("High", "Low", "Volume"):
        if k in out.columns:
            out[k] = pd.to_numeric(out[k], errors="coerce")
        else:
            out[k] = out["Close"] if k in ("High", "Low") else 0.0
    out = out.dropna(subset=["Close"])
    out = out[out["Close"] > 0]
    out = out[~out.index.duplicated(keep="last")]
    return out.sort_index()


def compute_smooth_core_metrics(
    ohlcv: pd.DataFrame,
    nifty_close: Optional[pd.Series] = None,
) -> Optional[Dict[str, Any]]:
    """Compute Report 11 Smooth-Leader Core raw metrics for one OHLCV DataFrame."""
    df = _norm_ohlcv(ohlcv)
    if len(df) < 150:
        return None

    c = df["Close"]
    h = df["High"].fillna(c)
    l = df["Low"].fillna(c)
    v = df["Volume"].fillna(0.0)

    px = float(c.iloc[-1])
    if not np.isfinite(px) or px <= 0:
        return None

    n_6m = min(126, len(c) - 1)
    c_6m = c.iloc[-(n_6m + 1):]
    ret_6m = (float(c_6m.iloc[-1]) / float(c_6m.iloc[0]) - 1.0) * 100.0

    daily_ret = c_6m.pct_change().dropna()
    sum_abs = float(daily_ret.abs().sum())
    net_log = float(np.log(float(c_6m.iloc[-1]) / float(c_6m.iloc[0])))
    trend_eff = float(np.clip(net_log / sum_abs, -1.0, 1.0)) if sum_abs > 1e-8 else 0.0

    # Residual momentum vs Nifty 50 (beta-adjusted 6M return)
    resid_mom = ret_6m
    beta_6m = np.nan
    if nifty_close is not None and len(nifty_close) >= 60:
        nc = pd.to_numeric(nifty_close, errors="coerce").dropna().sort_index()
        si = pd.to_datetime(c_6m.index, errors="coerce")
        if getattr(si, "tz", None) is not None:
            si = si.tz_localize(None)
        si = si.normalize()
        ni = pd.to_datetime(nc.index, errors="coerce")
        if getattr(ni, "tz", None) is not None:
            ni = ni.tz_localize(None)
        ni = ni.normalize()
        s_ser = pd.Series(c_6m.values, index=si)
        s_ser = s_ser[~s_ser.index.isna() & ~s_ser.index.duplicated(keep="last")]
        n_ser = pd.Series(nc.values, index=ni)
        n_ser = n_ser[~n_ser.index.isna() & ~n_ser.index.duplicated(keep="last")]
        joined = pd.concat([s_ser.rename("s"), n_ser.rename("m")], axis=1).dropna()
        if len(joined) >= 60:
            rj = joined.pct_change().dropna()
            vm = float(rj["m"].var())
            if vm > 1e-10:
                beta_6m = float(np.clip(rj["s"].cov(rj["m"]) / vm, -0.5, 3.0))
                mkt_6m = (float(joined["m"].iloc[-1]) / float(joined["m"].iloc[0]) - 1.0) * 100.0
                stk_6m = (float(joined["s"].iloc[-1]) / float(joined["s"].iloc[0]) - 1.0) * 100.0
                resid_mom = stk_6m - beta_6m * mkt_6m

    # Distance from 3-Year High (up to 756 trading sessions)
    c_3y = c.iloc[-min(756, len(c)):]
    hi_3y = float(c_3y.max())
    dist_3yh_pct = (px / hi_3y - 1.0) * 100.0 if hi_3y > 0 else np.nan

    # 50-Day Close Location Value (Close - Low) / (High - Low)
    rng = (h - l).replace(0.0, np.nan)
    clv_series = ((c - l) / rng).clip(0.0, 1.0).fillna(0.5)
    clv_50d = float(clv_series.iloc[-min(50, len(clv_series)):].mean())

    # Days since 52-Week High (252 sessions; tie-break to most recent high)
    c_1y = c.iloc[-min(252, len(c)):].values
    days_since_52wh = int(np.argmax(c_1y[::-1]))
    hi_52w = float(c_1y[len(c_1y) - 1 - days_since_52wh])
    d52wh = (px / hi_52w - 1.0) * 100.0 if hi_52w > 0 else np.nan

    ma50 = float(c.rolling(50).mean().iloc[-1])
    ma200 = float(c.rolling(200).mean().iloc[-1]) if len(c) >= 200 else np.nan
    d50 = (px / ma50 - 1.0) * 100.0 if (np.isfinite(ma50) and ma50 > 0) else np.nan
    d200 = (px / ma200 - 1.0) * 100.0 if (np.isfinite(ma200) and ma200 > 0) else np.nan
    avg_turn_cr = float((c * v).iloc[-20:].mean() / 1e7) if len(c) >= 20 else np.nan

    return {
        "px": round(px, 2),
        "last_date": str(c.index[-1])[:10],
        "ret_6m": round(ret_6m, 1),
        "trend_eff": round(trend_eff, 3),
        "resid_mom": round(resid_mom, 1),
        "beta_6m": round(beta_6m, 2) if np.isfinite(beta_6m) else None,
        "dist_3yh_pct": round(dist_3yh_pct, 1) if np.isfinite(dist_3yh_pct) else None,
        "hi_3y": round(hi_3y, 2) if np.isfinite(hi_3y) else None,
        "clv_50d": round(clv_50d, 3),
        "days_since_52wh": days_since_52wh,
        "d52wh": round(d52wh, 1) if np.isfinite(d52wh) else None,
        "d50": round(d50, 1) if np.isfinite(d50) else None,
        "d200": round(d200, 1) if np.isfinite(d200) else None,
        "avg_turn_cr": round(avg_turn_cr, 1) if np.isfinite(avg_turn_cr) else None,
    }


def _load_cfo_pat_map(root: str = ".") -> Dict[str, float]:
    """Compute 3-year sum(CFO) / sum(PAT) cash conversion per ticker from annual fundamentals (core + extended)."""
    from utils import fund_paths

    paths = [
        fund_paths.resolve("data/fundamentals_annual.csv", root=root),
        os.path.join(os.path.abspath(root), "data", "fundamentals_annual_extra.csv"),
        os.path.join(os.path.abspath(root), "data", "fundamentals_ext_annual.csv"),
    ]
    existing = [p for p in paths if os.path.exists(p)]
    if not existing:
        return {}
    mtime = max(os.path.getmtime(p) for p in existing)
    ck = (os.path.abspath(root), mtime)
    if ck in _CFO_CACHE:
        return _CFO_CACHE[ck]

    out: Dict[str, float] = {}
    # Load extended files first so core fundamentals_annual.csv takes precedence
    for p in reversed(existing):
        try:
            df = pd.read_csv(p, usecols=["ticker", "field", "period", "value"])
            df = df[df["field"].isin(["cfo", "np"])].copy()
            df["value"] = pd.to_numeric(df["value"], errors="coerce")
            df["period"] = pd.to_datetime(df["period"], errors="coerce")
            df = df.dropna(subset=["period", "value"]).sort_values("period")
            piv = df.pivot_table(index=["ticker", "period"], columns="field", values="value", aggfunc="last").dropna()
            for tk, g in piv.groupby(level=0):
                tail = g.iloc[-3:]
                if len(tail) >= 2 and "cfo" in tail.columns and "np" in tail.columns:
                    np_sum = float(tail["np"].sum())
                    if np_sum > 0:
                        sym = str(tk).strip().upper()
                        if sym.endswith(".NS") or sym.endswith(".BO"):
                            sym = sym[:-3]
                        out[sym] = round(float(np.clip(tail["cfo"].sum() / np_sum, -1.0, 3.0)), 2)
        except Exception:
            continue

    if len(_CFO_CACHE) >= 4:
        _CFO_CACHE.clear()
    _CFO_CACHE[ck] = out
    return out


def _load_nifty_close(root: str = ".") -> Optional[pd.Series]:
    try:
        from utils import pattern_engine as pe
        with _chdir(root):
            raw = pe.fetch_nifty("max")
        if isinstance(raw, pd.DataFrame) and "Close" in raw.columns:
            return pd.to_numeric(raw["Close"], errors="coerce").dropna()
        if isinstance(raw, pd.Series):
            return pd.to_numeric(raw, errors="coerce").dropna()
    except Exception:
        pass
    try:
        p = os.path.join(root, "data", "nse", "NIFTY.csv")
        if os.path.exists(p):
            ndf = pd.read_csv(p, index_col=0, parse_dates=True)
            col = "Close" if "Close" in ndf.columns else ("close" if "close" in ndf.columns else None)
            if col:
                return pd.to_numeric(ndf[col], errors="coerce").dropna()
    except Exception:
        pass
    return None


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


def scan_smooth_core(
    *,
    root: str = ".",
    clean_only: bool = True,
    skip_far_overhang: bool = True,
    min_turn_cr: float = 5.0,
    min_price: float = 50.0,
    min_cfo_pat: Optional[float] = None,
    my_tickers: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Scan the liquid NSE universe and rank stocks by the Report 11 Smooth-Leader Core Score (0-100).
    Ranks cross-sectionally across all liquid scanned stocks BEFORE applying Clean/Overhang filters.
    """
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
            start_ts = end_ts - pd.Timedelta(days=1220)
            nifty = _load_nifty_close(root=root)
            cfo_map = _load_cfo_pat_map(root=root)
            with _chdir(root):
                hmap = npx.history(tickers, start=start_ts, end=end_ts)
            idx_u = liq.set_index("ticker", drop=False)
            for tk, hdf in hmap.items():
                if hdf is None or hdf.empty:
                    continue
                hit = compute_smooth_core_metrics(hdf, nifty_close=nifty)
                if not hit:
                    continue
                r = idx_u.loc[tk]
                if isinstance(r, pd.DataFrame):
                    r = r.iloc[-1]
                sym = str(r["_sym"]).upper().strip()
                sf = simba.simba_flags_row(r) if pd.notna(r.get("simba_stage")) else {}
                fx_sup = str(r.get("fx_supply") or "")
                v3_st = str(r.get("_v3_state") or "")
                far_oh = "FAR" in fx_sup.upper()
                cfo_pat = cfo_map.get(sym)
                skip_reasons = []
                if v3_st == "HARD_EXIT":
                    skip_reasons.append("HARD_EXIT")
                if far_oh:
                    skip_reasons.append("FAR OVERHANG")
                rows.append({
                    **hit,
                    "sym": sym,
                    "ticker": str(tk),
                    "name": str(r.get("name") or sym),
                    "industry": str(r.get("_industry") or ""),
                    "v3_state": v3_st,
                    "fx_state": str(r.get("fx_state") or ""),
                    "fx_action": str(r.get("fx_action") or ""),
                    "fx_supply": fx_sup,
                    "far_overhang": far_oh,
                    "skip_reason": " · ".join(skip_reasons),
                    "cfo_pat": cfo_pat,
                    "turn_cr": round(float(r["_med_turn_cr"]), 1) if pd.notna(r.get("_med_turn_cr")) else hit["avg_turn_cr"],
                    "sales_yoy": round(float(r["_sales_yoy"]), 1) if pd.notna(r.get("_sales_yoy")) else None,
                    "pat_yoy": round(float(r["_pat_yoy"]), 1) if pd.notna(r.get("_pat_yoy")) else None,
                    "roce": round(float(r["_roce"]), 1) if pd.notna(r.get("_roce")) else None,
                    "ei_grade": str(r.get("_ei_grade") or ""),
                    "simba_tags": " · ".join(sf.get("simba_tags") or []),
                    "val_rating": str(r.get("_val_rating") or ""),
                })
        full = pd.DataFrame(rows)
        if not full.empty:
            p_te = full["trend_eff"].rank(pct=True) * 100.0
            p_rm = full["resid_mom"].rank(pct=True) * 100.0
            p_3y = full["dist_3yh_pct"].rank(pct=True) * 100.0
            p_clv = full["clv_50d"].rank(pct=True) * 100.0
            p_fresh = (-full["days_since_52wh"]).rank(pct=True) * 100.0
            full["core_score"] = (
                (p_te + p_rm + p_3y + p_clv + p_fresh) / 5.0
            ).round(1)
            full = full.sort_values("core_score", ascending=False).reset_index(drop=True)
        if len(_SCAN_CACHE) >= 8:
            _SCAN_CACHE.pop(next(iter(_SCAN_CACHE)), None)
        _SCAN_CACHE[ckey] = full

    if full.empty:
        return full

    out = full.copy()
    if clean_only:
        out = out[out["v3_state"].isin(["CLEAN_STAGE2", "START_v3"])]
    if skip_far_overhang:
        out = out[~out["far_overhang"].fillna(False)]
    if min_cfo_pat is not None:
        out = out[out["cfo_pat"].notna() & (out["cfo_pat"] >= float(min_cfo_pat))]

    my_set = {str(x).strip().upper().removesuffix(".NS").removesuffix(".BO") for x in (my_tickers or []) if x}
    if not out.empty:
        out["Symbol"] = out["sym"].map(lambda s: f"⭐ {s}" if s in my_set else s)
    return out.sort_values("core_score", ascending=False).reset_index(drop=True)


def build_smooth_core_figure(symbol: str, *, root: str = "."):
    """Build 2-row Plotly figure: 18M Price + 50/200-DMA + 3Y High | Volume + 50d CLV."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    from utils import nse_prices as npx

    sym = str(symbol or "").strip().upper().removesuffix(".NS").removesuffix(".BO")
    tk = f"{sym}.NS"
    end_ts = pd.Timestamp.today().normalize() + pd.Timedelta(days=1)
    start_ts = end_ts - pd.Timedelta(days=1220)
    with _chdir(root):
        hmap = npx.history([tk], start=start_ts, end=end_ts)
    hdf = _norm_ohlcv(hmap.get(tk))
    if hdf.empty:
        return None

    c = hdf["Close"]
    h = hdf["High"].fillna(c)
    l = hdf["Low"].fillna(c)
    v = hdf["Volume"].fillna(0.0)
    m50 = c.rolling(50).mean()
    m200 = c.rolling(200).mean()
    rng = (h - l).replace(0.0, np.nan)
    clv50 = ((c - l) / rng).clip(0.0, 1.0).fillna(0.5).rolling(50).mean()
    hi_3y = float(c.iloc[-min(756, len(c)):].max())

    sl = c.index[-min(378, len(c)):]
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06,
        row_heights=[0.70, 0.30],
        specs=[[{"secondary_y": False}], [{"secondary_y": True}]],
    )
    fig.add_trace(go.Scatter(x=sl, y=c.loc[sl], name="Price", line=dict(color="#4f46e5", width=2.0)), row=1, col=1)
    fig.add_trace(go.Scatter(x=sl, y=m50.loc[sl], name="50 DMA", line=dict(color="#f59e0b", width=1.6)), row=1, col=1)
    fig.add_trace(go.Scatter(x=sl, y=m200.loc[sl], name="200 DMA", line=dict(color="#0d9488", width=1.6)), row=1, col=1)
    fig.add_hline(y=hi_3y, line=dict(color="#16a34a", dash="dot", width=1.3),
                  annotation_text=f"3Y High ₹{hi_3y:,.0f}", annotation_position="top left", row=1, col=1)

    fig.add_trace(go.Bar(x=sl, y=v.loc[sl], name="Volume", marker_color="rgba(148,163,184,0.45)"), row=2, col=1, secondary_y=False)
    fig.add_trace(go.Scatter(x=sl, y=clv50.loc[sl], name="50d CLV", line=dict(color="#0ea5e9", width=1.8)), row=2, col=1, secondary_y=True)

    fig.update_yaxes(title_text="Price (₹)", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1, secondary_y=False)
    fig.update_yaxes(title_text="CLV", range=[0.0, 1.0], showgrid=False, row=2, col=1, secondary_y=True)
    fig.update_layout(
        title=f"{sym} — Smooth-Leader Core View (18M + 3Y High & 50d CLV · {str(sl[-1])[:10]})",
        height=440,
        margin=dict(l=20, r=40, t=44, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
    )
    return fig
