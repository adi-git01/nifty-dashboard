"""
Canonical Technical Analysis Core (`utils/ta_core.py`).
=======================================================
Single source of truth for all quantitative technical indicators across the
Nifty Dashboard (zero Streamlit dependency, strictly causal on EOD bars):

  1. Canonical Wilder RMA / RSI(14) / ATR(14) / ADX(14) + ADX Trend Lifecycle
  2. Regime-Adaptive RSI (Stage-2 Bull 40-50 Support / 60-80 Power vs Stage-4 Bear 52-65 Ceiling)
     + Cardwell Hidden Bullish Divergence
  3. Multi-Scale Volatility Coil (Tight Spring Coil VolComp_20_63 + TTM Squeeze + Pivot Pinch)
  4. Indian NSE Delivery Microstructure (Circuit-safe CLV, DelivVolX, Own-Norm DelivRel,
     Intraday-Churn Filter, Silent Accumulation)
  5. RS Line Leading Price (`RS_Lead`) + Smoothed RS Velocity & 2nd Derivative
  6. Unified Dual-Layer S/R Map (Delivery-Weighted Turnover Shelves BOTH above & below close
     fused with 2.5Y Swing-Pivot Memory & Causal S/R Respect Grade)
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# 1. Canonical Wilder RMA, RSI, ATR, ADX + ADX Lifecycle
# ---------------------------------------------------------------------------
def rma(s: pd.Series, n: int = 14) -> pd.Series:
    """SMA-seeded Wilder moving average (matches TradingView ta.rma exactly)."""
    arr = pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)
    out = np.full(len(arr), np.nan, dtype=float)
    if len(arr) < n:
        return pd.Series(out, index=s.index)
    # Find first window of n finite values
    valid = np.isfinite(arr)
    start = -1
    run = 0
    for i in range(len(arr)):
        run = run + 1 if valid[i] else 0
        if run == n:
            start = i
            break
    if start < 0:
        return pd.Series(out, index=s.index)
    out[start] = float(np.mean(arr[start - n + 1 : start + 1]))
    alpha = 1.0 / n
    for i in range(start + 1, len(arr)):
        if valid[i]:
            out[i] = out[i - 1] * (1.0 - alpha) + arr[i] * alpha
        else:
            out[i] = out[i - 1]
    return pd.Series(out, index=s.index)


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    """Canonical SMA-seeded Wilder RSI(14) with safe zero-down handling."""
    c = pd.to_numeric(close, errors="coerce")
    d = c.diff()
    up = rma(d.clip(lower=0.0), n)
    dn = rma((-d).clip(lower=0.0), n)
    out = pd.Series(np.nan, index=c.index, dtype=float)
    both_zero = (up == 0) & (dn == 0)
    dn_zero = (dn == 0) & (up > 0)
    normal = dn > 0
    out[normal] = 100.0 - 100.0 / (1.0 + up[normal] / dn[normal])
    out[dn_zero] = 100.0
    out[both_zero] = 50.0
    return out


def atr(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> pd.Series:
    """Canonical Wilder ATR(n)."""
    h = pd.to_numeric(high, errors="coerce")
    l = pd.to_numeric(low, errors="coerce")
    c = pd.to_numeric(close, errors="coerce")
    pc = c.shift(1)
    tr = pd.concat([(h - l).abs(), (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return rma(tr, n)


def adx_lifecycle(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14, volcomp: float = np.nan) -> dict:
    """Wilder ADX(14) + +DI/-DI + 5-day slope -> Trend Lifecycle state."""
    h = pd.to_numeric(high, errors="coerce")
    l = pd.to_numeric(low, errors="coerce")
    c = pd.to_numeric(close, errors="coerce")
    if len(c) < 2 * n + 5:
        return dict(adx=np.nan, plus_di=np.nan, minus_di=np.nan, slope_5=np.nan,
                    state="INSUFFICIENT", label="Not enough bars")
    up_move = h.diff()
    dn_move = -l.diff()
    pdm = pd.Series(np.where((up_move > dn_move) & (up_move > 0), up_move, 0.0), index=c.index)
    mdm = pd.Series(np.where((dn_move > up_move) & (dn_move > 0), dn_move, 0.0), index=c.index)
    atr_s = atr(h, l, c, n).replace(0.0, np.nan)
    pdi = 100.0 * rma(pdm, n) / atr_s
    mdi = 100.0 * rma(mdm, n) / atr_s
    dx = 100.0 * (pdi - mdi).abs() / (pdi + mdi).replace(0.0, np.nan)
    adx_s = rma(dx, n)

    cur = float(adx_s.iloc[-1]) if pd.notna(adx_s.iloc[-1]) else np.nan
    pdi_v = float(pdi.iloc[-1]) if pd.notna(pdi.iloc[-1]) else np.nan
    mdi_v = float(mdi.iloc[-1]) if pd.notna(mdi.iloc[-1]) else np.nan
    slope_5 = float(cur - adx_s.iloc[-6]) if (np.isfinite(cur) and len(adx_s) >= 6 and pd.notna(adx_s.iloc[-6])) else np.nan
    min_20 = float(adx_s.iloc[-20:].min()) if len(adx_s) >= 20 else cur
    max_20 = float(adx_s.iloc[-20:].max()) if len(adx_s) >= 20 else cur

    if not np.isfinite(cur):
        state, label = "RANGE", "Range-bound"
    elif cur < 18.0 and (np.isfinite(volcomp) and volcomp <= 0.85):
        state, label = "COIL_SLEEPING", "Quiet Coil (ADX <18)"
    elif min_20 < 19.0 and 16.0 <= cur <= 29.0 and np.isfinite(slope_5) and slope_5 >= 2.5 and pdi_v > mdi_v:
        state, label = "TREND_BIRTH", f"🚀 Trend Birth (ADX {cur:.0f}, {slope_5:+.1f})"
    elif max_20 >= 38.0 and np.isfinite(slope_5) and slope_5 <= -2.5:
        state, label = "TREND_EXHAUSTION", f"⚠️ Trend Cooling (ADX {cur:.0f}, {slope_5:+.1f})"
    elif cur >= 23.0 and (not np.isfinite(slope_5) or slope_5 >= -1.0) and pdi_v > mdi_v:
        state, label = "TREND_MATURE", f"🟢 Healthy Trend (ADX {cur:.0f})"
    elif cur >= 23.0 and mdi_v > pdi_v:
        state, label = "DOWNTREND_ACTIVE", f"🔴 Active Downtrend (ADX {cur:.0f})"
    else:
        state, label = "RANGE", f"⚪ Sideways / Base (ADX {cur:.0f})"

    return dict(adx=round(cur, 1) if np.isfinite(cur) else np.nan,
                plus_di=round(pdi_v, 1) if np.isfinite(pdi_v) else np.nan,
                minus_di=round(mdi_v, 1) if np.isfinite(mdi_v) else np.nan,
                slope_5=round(slope_5, 1) if np.isfinite(slope_5) else np.nan,
                state=state, label=label)


# ---------------------------------------------------------------------------
# 2. Regime-Adaptive RSI (Cardwell / Constance Brown) + Hidden Bull Divergence
# ---------------------------------------------------------------------------
def classify_rsi_regime(
    rsi_val: float,
    close: float,
    ma50: float,
    ma100: float,
    ma200: float,
    d50_pct: float = np.nan,
    d200_pct: float = np.nan,
) -> dict:
    """Interpret RSI(14) based on the stock's structural trend regime."""
    if not np.isfinite(rsi_val):
        return dict(regime="UNKNOWN", zone="UNKNOWN", badge="⚪ RSI n/a",
                    plain="Not enough bars for RSI.", band_lo=40, band_hi=50)
    bull_regime = bool(
        np.isfinite(close) and np.isfinite(ma200) and close >= ma200 * 0.985
        and (not np.isfinite(ma50) or ma50 >= ma200 * 0.97)
    )
    if bull_regime:
        if rsi_val >= 82.0 and ((np.isfinite(d50_pct) and d50_pct >= 22.0) or (np.isfinite(d200_pct) and d200_pct >= 50.0)):
            return dict(regime="BULL", zone="BLOWOFF_STRETCH",
                        badge=f"🚨 RSI {rsi_val:.0f} · Blow-Off Stretch",
                        plain="Very stretched above moving averages — trim / tighten trail, do not chase.",
                        band_lo=40, band_hi=50)
        if 60.0 <= rsi_val <= 82.0:
            return dict(regime="BULL", zone="BULL_POWER_60_80",
                        badge=f"🔵 RSI {rsi_val:.0f} · Power Momentum",
                        plain="Strong institutional uptrend — normal for leaders (NOT a sell signal).",
                        band_lo=40, band_hi=50)
        if 38.0 <= rsi_val <= 52.0 and (not np.isfinite(ma100) or close >= ma100 * 0.97):
            return dict(regime="BULL", zone="BULL_PULLBACK_40_50",
                        badge=f"🟢 RSI {rsi_val:.0f} · Bull Dip Sweet Spot",
                        plain="Healthy Stage-2 pullback into institutional support zone (40–50).",
                        band_lo=40, band_hi=50)
        if rsi_val < 38.0:
            return dict(regime="BULL", zone="REGIME_SHIFT_WARN",
                        badge=f"⚠️ RSI {rsi_val:.0f} · Bull Floor Crack",
                        plain="Momentum broke below normal bull floor (40) — watch for deeper correction.",
                        band_lo=40, band_hi=50)
        return dict(regime="BULL", zone="BULL_NEUTRAL",
                    badge=f"⚪ RSI {rsi_val:.0f} · Bull Neutral",
                    plain="Mid-range momentum inside an uptrend.",
                    band_lo=40, band_hi=50)
    else:
        if rsi_val >= 65.0:
            return dict(regime="BEAR", zone="STAGE1_RANGE_SHIFT",
                        badge=f"🌅 RSI {rsi_val:.0f} · Bear Range Broken",
                        plain="First push above 65 — early turnaround signal (watch for Stage-2 reclaim).",
                        band_lo=52, band_hi=65)
        if 52.0 <= rsi_val < 65.0:
            return dict(regime="BEAR", zone="BEAR_CEILING_55_65",
                        badge=f"🔴 RSI {rsi_val:.0f} · Bear-Rally Ceiling",
                        plain="Dead-cat bounces typically stall here (52–65) — avoid chasing.",
                        band_lo=52, band_hi=65)
        if rsi_val <= 30.0:
            return dict(regime="BEAR", zone="BEAR_WASHOUT",
                        badge=f"⚪ RSI {rsi_val:.0f} · Oversold Washout",
                        plain="Deeply oversold in downtrend — wait for reclaim, no falling knives.",
                        band_lo=52, band_hi=65)
        return dict(regime="BEAR", zone="BEAR_WEAK",
                    badge=f"🔴 RSI {rsi_val:.0f} · Weak Downtrend",
                    plain="Below 200-DMA with weak momentum.",
                    band_lo=52, band_hi=65)


def detect_hidden_bull_div(low: pd.Series, close: pd.Series, rsi_s: pd.Series, ma200: pd.Series) -> bool:
    """Causal Cardwell Hidden Bullish Divergence in Stage-2: Higher Price Low + Lower RSI Low in 38-54."""
    if len(close) < 60:
        return False
    c_now = float(close.iloc[-1])
    m200 = float(ma200.iloc[-1]) if pd.notna(ma200.iloc[-1]) else np.nan
    if not (np.isfinite(m200) and c_now > m200):
        return False
    # Look at last 55 bars for two local swing lows (causal 3-bar pivot)
    sub_l = low.iloc[-55:].to_numpy(dtype=float)
    sub_r = rsi_s.iloc[-55:].to_numpy(dtype=float)
    sub_c = close.iloc[-55:].to_numpy(dtype=float)
    pivs = []
    for i in range(3, len(sub_l) - 2):
        if sub_l[i] == np.nanmin(sub_l[i - 3 : i + 3]) and np.isfinite(sub_r[i]):
            pivs.append((i, sub_l[i], sub_r[i]))
    if len(pivs) < 2:
        return False
    i2, l2, r2 = pivs[-1]
    # Most recent pivot must be within last 10 sessions and turning up now
    if (len(sub_l) - 1 - i2) > 10 or not (36.0 <= r2 <= 54.0):
        return False
    if sub_c[-1] <= sub_c[-2] and sub_r[-1] <= sub_r[-2]:
        return False
    for i1, l1, r1 in reversed(pivs[:-1]):
        if 8 <= (i2 - i1) <= 45:
            if l2 >= l1 * 1.01 and r2 <= r1 - 3.0:
                return True
    return False


# ---------------------------------------------------------------------------
# 3. Multi-Scale Volatility Compression (Tight Spring Coil + TTM Squeeze + Pivot Pinch)
# ---------------------------------------------------------------------------
def volatility_coil(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series) -> dict:
    """Compute VolComp_20_63 (Tight Spring Coil), BBP_252, TTM Squeeze, and Pivot Pinch."""
    h = pd.to_numeric(high, errors="coerce")
    l = pd.to_numeric(low, errors="coerce")
    c = pd.to_numeric(close, errors="coerce")
    v = pd.to_numeric(volume, errors="coerce")
    if len(c) < 70:
        return dict(volcomp=np.nan, tight_coil=False, bbp=np.nan, ttm_squeeze=False,
                    squeeze_bars=0, pivot_pinch=False, label="—")
    dr = (h - l) / c.replace(0.0, np.nan)
    vc = float(dr.iloc[-20:].mean() / max(dr.iloc[-63:].mean(), 1e-9))
    tight_coil = bool(np.isfinite(vc) and vc <= 0.85)

    # Bollinger Band Width percentile (252d) + TTM Squeeze (BB(20,2) inside KC(20, 1.5*ATR))
    ma20 = c.rolling(20).mean()
    sd20 = c.rolling(20).std()
    bbw = (4.0 * sd20 / ma20.replace(0.0, np.nan)).dropna()
    bbp = float((bbw.iloc[-252:] <= bbw.iloc[-1]).mean() * 100.0) if len(bbw) >= 20 else np.nan
    atr20 = atr(h, l, c, 20)
    sq_series = (2.0 * sd20 < 1.5 * atr20).fillna(False)
    sq_bars = 0
    for val in reversed(sq_series.to_numpy()):
        if val:
            sq_bars += 1
        else:
            break
    ttm_sq = bool(sq_bars >= 3)

    # Micro Pivot Pinch (conditioned on drying volume)
    atr5 = atr(h, l, c, 5)
    atr_ratio = float(atr5.iloc[-1] / max(atr20.iloc[-1], 1e-9)) if pd.notna(atr5.iloc[-1]) and pd.notna(atr20.iloc[-1]) else np.nan
    tr_last7 = (h - l).iloc[-7:]
    nr7 = bool(len(tr_last7) == 7 and tr_last7.iloc[-1] <= tr_last7.min() * 1.001)
    ib_5d = int(((h.iloc[-5:] <= h.shift(1).iloc[-5:]) & (l.iloc[-5:] >= l.shift(1).iloc[-5:])).sum())
    vol_dry = bool(v.iloc[-10:].mean() <= 0.85 * max(v.iloc[-51:-1].median(), 1.0))
    pivot_pinch = bool(vol_dry and ((np.isfinite(atr_ratio) and atr_ratio <= 0.72) or nr7 or ib_5d >= 2))

    if tight_coil and pivot_pinch:
        label = f"🌀 Tight Coil + Pivot Pinch ({vc:.2f})"
    elif tight_coil:
        label = f"🌀 Tight Spring Coil ({vc:.2f})"
    elif ttm_sq:
        label = f"🗜️ TTM Squeeze ({sq_bars}d)"
    elif pivot_pinch:
        label = "🎯 Micro Pivot Pinch"
    else:
        label = f"Normal Swings ({vc:.2f})"

    return dict(
        volcomp=round(vc, 2) if np.isfinite(vc) else np.nan,
        tight_coil=tight_coil,
        bbp=round(bbp, 1) if np.isfinite(bbp) else np.nan,
        ttm_squeeze=ttm_sq,
        squeeze_bars=sq_bars,
        pivot_pinch=pivot_pinch,
        label=label,
    )


# ---------------------------------------------------------------------------
# 4. Indian NSE Delivery Conviction & Microstructure
# ---------------------------------------------------------------------------
def circuit_safe_clv(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    """Close Location Value in [0, 1]; upper-circuit locked bars (H == L, up) return 1.0 (never 0.0!)."""
    h = pd.to_numeric(high, errors="coerce")
    l = pd.to_numeric(low, errors="coerce")
    c = pd.to_numeric(close, errors="coerce")
    rng = h - l
    raw = (c - l) / rng.replace(0.0, np.nan)
    valid = h.notna() & l.notna() & c.notna()
    up_or_flat = c >= c.shift(1).fillna(c)
    locked = valid & (rng == 0)
    out = raw.where(~locked, np.where(up_or_flat, 1.0, 0.0))
    return out.clip(0.0, 1.0)


def delivery_conviction(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
    deliv_pct: Optional[pd.Series] = None,
    volcomp: float = np.nan,
) -> dict:
    """
    Quantify NSE institutional delivery conviction:
      - vol_x: today's volume / prior 50d median (excludes today!)
      - deliv_rel: today's deliv_pct / prior 20d own median (normalizes HDFC 62% vs midcap 28%)
      - deliv_vol_x: today's delivered shares / prior 50d median delivered shares
      - intraday_churn: high raw volume (>=2x) with weak delivery (<25% & <0.7x own norm)
      - silent_accum: 5d elevated delivery (>=1.25x norm) + strong closes (>=0.60 CLV) inside tight coil
    """
    v = pd.to_numeric(volume, errors="coerce")
    clv_s = circuit_safe_clv(high, low, close)
    clv_now = float(clv_s.iloc[-1]) if len(clv_s) else np.nan
    med50 = float(v.iloc[-51:-1].median()) if len(v) >= 51 else float(v.iloc[:-1].median()) if len(v) > 1 else np.nan
    vol_x = float(v.iloc[-1] / med50) if (np.isfinite(med50) and med50 > 0) else np.nan

    logv = np.log1p(v.clip(lower=0.0))
    lv_mu = float(logv.iloc[-51:-1].mean()) if len(logv) >= 51 else np.nan
    lv_sd = float(logv.iloc[-51:-1].std()) if len(logv) >= 51 else np.nan
    z_logv = float((logv.iloc[-1] - lv_mu) / lv_sd) if (np.isfinite(lv_sd) and lv_sd > 1e-6) else np.nan

    dp_now, dp_med20, deliv_rel, deliv_vol_x, inst_score = np.nan, np.nan, np.nan, np.nan, np.nan
    intraday_churn = False
    silent_accum = False
    if deliv_pct is not None and len(deliv_pct):
        dp = pd.to_numeric(deliv_pct, errors="coerce")
        if dp.notna().sum() >= 5:
            if pd.notna(dp.iloc[-1]):
                dp_now = float(dp.iloc[-1])
            elif dp.iloc[-4:].notna().any():
                # Live intraday session before NSE EOD Bhavcopy publishes: use latest EOD delivery %
                dp_now = float(dp.iloc[-4:].dropna().iloc[-1])
            else:
                dp_now = np.nan
            dp_med20 = float(dp.iloc[-21:-1].dropna().median()) if len(dp) >= 21 and dp.iloc[-21:-1].notna().any() else float(dp.dropna().median())
            if np.isfinite(dp_now) and np.isfinite(dp_med20) and dp_med20 > 0:
                deliv_rel = float(dp_now / dp_med20)
            dq = v * (dp / 100.0)
            dq_med50 = float(dq.iloc[-51:-1].dropna().median()) if len(dq) >= 51 and dq.iloc[-51:-1].notna().any() else np.nan
            if pd.notna(dq.iloc[-1]) and np.isfinite(dq_med50) and dq_med50 > 0:
                deliv_vol_x = float(dq.iloc[-1] / dq_med50)
            if np.isfinite(z_logv) and np.isfinite(clv_now):
                inst_score = float(z_logv * (2.0 * clv_now - 1.0) * np.clip(deliv_rel if np.isfinite(deliv_rel) else 1.0, 0.2, 2.0))
            if np.isfinite(vol_x) and vol_x >= 2.0 and pd.notna(dp.iloc[-1]) and np.isfinite(dp_now) and dp_now < 25.0 and np.isfinite(deliv_rel) and deliv_rel < 0.70:
                intraday_churn = True
            # 5-day Silent Accumulation
            if len(dp) >= 25 and dp.iloc[-5:].notna().sum() >= 4 and np.isfinite(dp_med20) and dp_med20 > 0:
                rel5 = float(dp.iloc[-5:].mean() / dp_med20)
                clv5 = float(clv_s.iloc[-5:].mean())
                if rel5 >= 1.22 and clv5 >= 0.58 and (not np.isfinite(volcomp) or volcomp <= 0.90):
                    silent_accum = True

    return dict(
        clv=round(clv_now, 2) if np.isfinite(clv_now) else np.nan,
        vol_x=round(vol_x, 2) if np.isfinite(vol_x) else np.nan,
        deliv_pct=round(dp_now, 1) if np.isfinite(dp_now) else np.nan,
        deliv_med20=round(dp_med20, 1) if np.isfinite(dp_med20) else np.nan,
        deliv_rel=round(deliv_rel, 2) if np.isfinite(deliv_rel) else np.nan,
        deliv_vol_x=round(deliv_vol_x, 2) if np.isfinite(deliv_vol_x) else np.nan,
        inst_bar_score=round(inst_score, 2) if np.isfinite(inst_score) else np.nan,
        intraday_churn=intraday_churn,
        silent_accum=silent_accum,
    )


# ---------------------------------------------------------------------------
# 5. RS Line Leading Price (`RS_Lead`) + Smoothed RS 2nd Derivative
# ---------------------------------------------------------------------------
def rs_lead_and_accel(close: pd.Series, bench_close: Optional[pd.Series], ma100: Optional[pd.Series] = None) -> dict:
    """Compute 6M RS new high leading price (`RS_Lead`) and smoothed RS velocity/acceleration."""
    if bench_close is None or len(bench_close) < 60 or len(close) < 130:
        return dict(rs_126_nh=False, rs_lead=False, rs_vel=np.nan, rs_accel=np.nan, state="UNKNOWN", label="—")
    c = pd.to_numeric(close, errors="coerce")
    b = pd.to_numeric(bench_close, errors="coerce").reindex(c.index).ffill()
    valid = (c > 0) & (b > 0)
    if valid.sum() < 130:
        return dict(rs_126_nh=False, rs_lead=False, rs_vel=np.nan, rs_accel=np.nan, state="UNKNOWN", label="—")
    r = np.log(c[valid] / b[valid])
    rs_126_nh = bool(r.iloc[-1] >= r.iloc[-126:].max() - 1e-9)
    hi252 = float(c.iloc[-252:].max())
    dist_52w = (float(c.iloc[-1]) / hi252 - 1.0) * 100.0 if hi252 > 0 else np.nan
    above_100 = bool(ma100 is None or (len(ma100) and pd.notna(ma100.iloc[-1]) and c.iloc[-1] > ma100.iloc[-1]))
    rs_lead = bool(rs_126_nh and np.isfinite(dist_52w) and (-18.0 <= dist_52w <= -2.0) and above_100)

    v_rs = r.ewm(span=10, adjust=False).mean() - r.ewm(span=30, adjust=False).mean()
    vel = float(v_rs.iloc[-1] * 100.0)
    acc = float((v_rs.iloc[-1] - v_rs.iloc[-11]) * 100.0) if len(v_rs) >= 11 else np.nan
    if vel > 0 and np.isfinite(acc) and acc > 0.25:
        state, label = "IGNITING", "🚀 RS Igniting"
    elif vel > 0 and (not np.isfinite(acc) or acc >= -0.25):
        state, label = "CRUISING", "🟢 RS Leading"
    elif vel > 0:
        state, label = "DECELERATING", "🟡 RS Fading"
    else:
        state, label = "LAGGING", "🔴 RS Lagging"
    if rs_lead:
        label = "⭐ RS Leading Price (6M RS High)"
    return dict(
        rs_126_nh=rs_126_nh,
        rs_lead=rs_lead,
        rs_vel=round(vel, 2),
        rs_accel=round(acc, 2) if np.isfinite(acc) else np.nan,
        state=state,
        label=label,
    )


# ---------------------------------------------------------------------------
# 6. Unified Dual-Layer S/R Map (Delivery-Weighted Turnover Shelves BOTH Ways + 2.5Y Swing Pivots)
# ---------------------------------------------------------------------------
def delivery_weighted_shelves(
    close: pd.Series,
    volume: pd.Series,
    deliv_pct: Optional[pd.Series] = None,
    lookback: int = 252,
    min_age: int = 21,
) -> dict:
    """
    Compute 3% log-price turnover shelves weighted by NSE Delivery % BOTH above close
    (Trapped Overhead Supply) AND below close (Institutional Demand Floors).
    """
    c = pd.to_numeric(close, errors="coerce").dropna()
    v = pd.to_numeric(volume, errors="coerce").reindex(c.index).fillna(0.0)
    if len(c) < 60:
        return dict(overhead=[], demand=[])
    c_arr = c.iloc[-lookback:].to_numpy(dtype=float)
    v_arr = v.iloc[-lookback:].to_numpy(dtype=float)
    if deliv_pct is not None and len(deliv_pct):
        dp = pd.to_numeric(deliv_pct, errors="coerce").reindex(c.index).iloc[-lookback:].to_numpy(dtype=float)
        w_deliv = np.where(np.isfinite(dp), np.clip(dp / 50.0, 0.25, 2.0), 1.0)
    else:
        w_deliv = np.ones(len(c_arr), dtype=float)
    turn = c_arr * v_arr * w_deliv
    tot = float(turn.sum())
    if tot <= 0:
        return dict(overhead=[], demand=[])

    step = np.log(1.03)
    bins = np.floor(np.log(np.maximum(c_arr, 1e-6)) / step).astype(int)
    b0, b1 = int(bins.min()), int(bins.max())
    n_bins = b1 - b0 + 1
    bt = np.bincount(bins - b0, weights=turn, minlength=n_bins)
    last_bar = np.full(n_bins, -1, dtype=int)
    for idx_i, b in enumerate(bins - b0):
        last_bar[b] = idx_i
    avg_bin = float(bt[bt > 0].mean()) if (bt > 0).any() else 0.0
    hot = bt >= 2.0 * avg_bin
    cur_px = float(c_arr[-1])
    n_len = len(c_arr)

    overhead, demand = [], []
    j = 0
    while j < n_bins:
        if not hot[j]:
            j += 1
            continue
        k = j
        while k + 1 < n_bins and hot[k + 1]:
            k += 1
        lo = float(np.exp((b0 + j) * step))
        hi = float(np.exp((b0 + k + 1) * step))
        sh_pct = float(bt[j : k + 1].sum() / tot * 100.0)
        age = int((n_len - 1) - int(last_bar[j : k + 1].max()))
        zone = dict(low=round(lo, 2), high=round(hi, 2), mid=round(0.5 * (lo + hi), 2),
                    share_pct=round(sh_pct, 1), age=age)
        if lo > cur_px and age >= min_age:
            zone["dist_pct"] = round((lo / cur_px - 1.0) * 100.0, 1)
            overhead.append(zone)
        elif hi < cur_px:
            zone["dist_pct"] = round((cur_px / hi - 1.0) * 100.0, 1)
            demand.append(zone)
        j = k + 1

    overhead.sort(key=lambda z: z["low"])
    demand.sort(key=lambda z: -z["high"])
    return dict(overhead=overhead[:3], demand=demand[:3])


def unified_sr_map(df: pd.DataFrame, sr_precomputed: Optional[dict] = None) -> dict:
    """
    Fuse Delivery-Weighted Turnover Shelves (above & below) with pattern_engine's
    2.5-Year Swing-Pivot Price Memory & S/R Respect Grade.
    Accepts either Title-case (`Close`, `Volume`) or lowercase (`close`, `volume`) OHLCV frames.
    """
    from utils import pattern_engine as PE
    if sr_precomputed is not None:
        sr = sr_precomputed
    elif df is not None and len(df) >= 60:
        d_low = df.rename(columns={c: c.lower() for c in df.columns if c.lower() in ("open", "high", "low", "close", "volume")})
        if "at_sup_shelf" not in d_low.columns:
            d_low = PE.add_features(d_low)
        sr = PE.sr_analysis(d_low)
    else:
        sr = {}
    if df is None or df.empty:
        sr_out = sr_precomputed if sr_precomputed is not None else {}
        return dict(sr_pivot=sr_out, turnover_overhead=[], turnover_demand=[], demand_confluence=False, supply_confluence=False)
    c_col = "Close" if "Close" in df.columns else "close"
    v_col = "Volume" if "Volume" in df.columns else "volume"
    dp = df["deliv_pct"] if (df is not None and "deliv_pct" in df.columns) else None
    shelves = delivery_weighted_shelves(df[c_col], df[v_col], dp) if (df is not None and len(df) >= 60) else dict(overhead=[], demand=[])

    # Detect confluence between Swing-Pivot zones and Delivery-Weighted Shelves (within 2.5%)
    ns = sr.get("nearest_support")
    nr = sr.get("nearest_resistance")
    demand_conf = False
    if ns and shelves["demand"]:
        for dz in shelves["demand"]:
            if dz["low"] <= ns["zone_high"] * 1.025 and dz["high"] >= ns["zone_low"] * 0.975:
                demand_conf = True
                break
    supply_conf = False
    if nr and shelves["overhead"]:
        for oz in shelves["overhead"]:
            if oz["low"] <= nr["zone_high"] * 1.025 and oz["high"] >= nr["zone_low"] * 0.975:
                supply_conf = True
                break

    return dict(
        sr_pivot=sr,
        turnover_overhead=shelves["overhead"],
        turnover_demand=shelves["demand"],
        demand_confluence=demand_conf,
        supply_confluence=supply_conf,
        respect_tier=sr.get("respect_tier", "INSUFFICIENT"),
        respect_rate=sr.get("respect_rate"),
        respect_badge=sr.get("respect_badge", "⚪ S/R Respect n/a"),
    )
