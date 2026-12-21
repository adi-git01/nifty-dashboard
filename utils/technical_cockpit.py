"""
Unified Institutional Single-Stock Technical Cockpit (`utils/technical_cockpit.py`).
====================================================================================
Pure-Python engine (zero Streamlit) shared by:
  - `🔬 Technical Cockpit` (utils/technicals_view.py)
  - `📋 Stock Report` Tab 2 (utils/stock_report_view.py)
  - MCP `get_technical_cockpit` (utils/agent_tools.py & dashboard_mcp.py)

Reconciles Forensics v6, 4-Month Story-of-the-Tape, Pattern Engine S/R Respect & 9Y Peers,
ta_core (Regime RSI, ADX Lifecycle, Tight Spring Coil, Delivery Conviction, RS Lead,
Unified Dual-Layer S/R), and Valuation v5 into ONE deterministic Verdict Card,
ONE 4-Level Stop Hierarchy, and ONE Position Sizer.
"""
from __future__ import annotations

import os
from typing import Optional

import numpy as np
import pandas as pd

from utils import forensics as FX
from utils import pattern_engine as PE
from utils import stock_timeline as ST
from utils import ta_core as TA


def _load_val_row(sym: str, root: str = ".") -> dict:
    path = os.path.join(root, "data", "valuation_snapshot.csv")
    if not os.path.exists(path):
        return {}
    try:
        df = pd.read_csv(path)
        sub = df[df["ticker"].astype(str).str.upper() == sym.upper()]
        if sub.empty:
            return {}
        r = sub.iloc[-1].to_dict()
        return {k: (None if pd.isna(v) else v) for k, v in r.items()}
    except Exception:
        return {}


def build_cockpit(
    ticker: str,
    *,
    lookback_days: int = 120,
    asof: Optional[str] = None,
    held_price: Optional[float] = None,
    held_date: Optional[str] = None,
    capital: float = 1_000_000.0,
    risk_pct: float = 1.0,
    max_pos: int = 15,
    root: str = ".",
) -> dict:
    """Build the complete reconciled Single-Stock Technical Cockpit payload."""
    story = ST.build_stock_timeline(ticker, lookback_days=lookback_days, asof=asof, root=root)
    if "error" in story:
        return {"error": story["error"], "symbol": ticker}

    sym = story["symbol"]
    # Load OHLCV + Delivery % cleanly for Forensics & ta_core (strictly <= asof)
    raw = PE.fetch_history(sym, root=root)
    if raw is None or raw.empty:
        return {"error": f"No price history for {sym}", "symbol": sym}
    if asof:
        raw = raw[raw.index <= pd.Timestamp(asof)]
    # Normalize columns for Forensics & ta_core
    df = pd.DataFrame(index=raw.index)
    for dst, src in (("Open", "open"), ("High", "high"), ("Low", "low"), ("Close", "close"), ("Volume", "volume")):
        col = src if src in raw.columns else dst
        df[dst] = pd.to_numeric(raw[col], errors="coerce")
    if "deliv_pct" in raw.columns:
        df["deliv_pct"] = pd.to_numeric(raw["deliv_pct"], errors="coerce")
    df = df.dropna(subset=["Close"])

    # Benchmark Nifty 50 for RS Lead & Acceleration
    bench_df = PE.fetch_nifty("max", root=root)
    bench = bench_df["close"] if (isinstance(bench_df, pd.DataFrame) and "close" in bench_df.columns) else bench_df
    if bench is not None and asof:
        bench = bench[bench.index <= pd.Timestamp(asof)]

    # Core indicators via ta_core (canonical single source of truth)
    close = df["Close"]
    px = float(close.iloc[-1])
    ma20 = close.rolling(20).mean()
    ma50 = close.rolling(50).mean()
    ma100 = close.rolling(100).mean()
    ma200 = close.rolling(200).mean()
    v_ma20 = float(ma20.iloc[-1]) if pd.notna(ma20.iloc[-1]) else np.nan
    v_ma50 = float(ma50.iloc[-1]) if pd.notna(ma50.iloc[-1]) else np.nan
    v_ma100 = float(ma100.iloc[-1]) if pd.notna(ma100.iloc[-1]) else np.nan
    v_ma200 = float(ma200.iloc[-1]) if pd.notna(ma200.iloc[-1]) else np.nan
    d50_pct = (px / v_ma50 - 1.0) * 100.0 if np.isfinite(v_ma50) and v_ma50 > 0 else np.nan
    d200_pct = (px / v_ma200 - 1.0) * 100.0 if np.isfinite(v_ma200) and v_ma200 > 0 else np.nan

    atr_s = TA.atr(df["High"], df["Low"], df["Close"], 14)
    atr_v = float(atr_s.iloc[-1]) if pd.notna(atr_s.iloc[-1]) else px * 0.025
    rsi_s = TA.rsi(df["Close"], 14)
    rsi_v = float(rsi_s.iloc[-1]) if pd.notna(rsi_s.iloc[-1]) else np.nan
    rsi_info = TA.classify_rsi_regime(rsi_v, px, v_ma50, v_ma100, v_ma200, d50_pct, d200_pct)
    hidden_bull_div = TA.detect_hidden_bull_div(df["Low"], df["Close"], rsi_s, ma200)

    coil_info = TA.volatility_coil(df["High"], df["Low"], df["Close"], df["Volume"])
    adx_info = TA.adx_lifecycle(df["High"], df["Low"], df["Close"], 14, volcomp=coil_info.get("volcomp", np.nan))
    deliv_info = TA.delivery_conviction(
        df["High"], df["Low"], df["Close"], df["Volume"],
        df["deliv_pct"] if "deliv_pct" in df.columns else None,
        volcomp=coil_info.get("volcomp", np.nan),
    )
    rs_info = TA.rs_lead_and_accel(df["Close"], bench, ma100)

    # Forensics v6 plan (anchored volume, trapped-supply shelves, retention)
    fx_plan = FX.plan(df[["Open", "High", "Low", "Close", "Volume"]], held_price=held_price, held_date=held_date)
    # Unified Dual-Layer S/R (Delivery-Weighted Turnover Shelves above & below + 2.5Y Swing Pivots)
    _story_sr = story.get("latest_sr") or (story.get("latest") or {}).get("sr_info") or story.get("sr_info")
    sr_map = TA.unified_sr_map(df, sr_precomputed=_story_sr)
    sr_piv = sr_map.get("sr_pivot") or {}

    # Valuation v5 snapshot (live only; omitted during blind historical replay to prevent lookahead)
    val_row = {} if asof else _load_val_row(sym, root=root)

    # ---- Unified 4-Level Execution Hierarchy (Eliminates all 5 conflicting stops!) ----
    sup = sr_piv.get("nearest_support")
    ce = sr_piv.get("nearest_resistance")
    respect_tier = sr_piv.get("respect_tier", "INSUFFICIENT")

    # 1. Breakout / Entry Trigger
    fx_r = fx_plan.get("r") or {}
    fx_shelf_top = fx_r.get("shelf_top") if fx_r.get("shelf_top") is not None else fx_plan.get("shelf_top")
    ce_hi = (ce["zone_high"] * 1.005) if ce else np.nan
    hi20 = float(df["High"].tail(20).max()) * 1.005
    cand_bo = [x for x in (fx_shelf_top, ce_hi) if x is not None and np.isfinite(x) and x > px]
    breakout_trigger = round(min(cand_bo) if cand_bo else max(hi20, px * 1.005), 2)

    # 2. Calm Pullback Zone
    if sup and sup["level"] < px:
        pullback_lo = round(sup["zone_low"], 2)
        pullback_hi = round(sup["zone_high"], 2)
        pullback_label = f"₹{pullback_lo:,.1f}–₹{pullback_hi:,.1f} (Floor · {sup['touches']}×)"
    elif np.isfinite(v_ma50) and v_ma50 < px:
        pullback_lo = round(v_ma50 * 0.99, 2)
        pullback_hi = round(v_ma50 * 1.015, 2)
        pullback_label = f"₹{pullback_lo:,.1f}–₹{pullback_hi:,.1f} (50-DMA)"
    else:
        pullback_lo, pullback_hi = round(px * 0.95, 2), round(px * 0.98, 2)
        pullback_label = "Wait for Stage-2 base reclaim"

    # 3. Unified Swing Stop (Respect-Adaptive + >= 1.5x ATR Zero-Collision Guard)
    fx_stop = fx_r.get("stop") if fx_r.get("stop") is not None else fx_plan.get("stop")
    floor_stop = (sup["zone_low"] * 0.985) if (sup and sup["zone_low"] < px) else np.nan
    lo10_stop = float(df["Low"].tail(10).min()) * 0.99
    if respect_tier == "HIGH" and np.isfinite(floor_stop):
        raw_stop = max([x for x in (fx_stop, floor_stop) if x is not None and np.isfinite(x) and x < px] or [lo10_stop])
    elif respect_tier == "LOW":
        # Whippy stock: widen to avoid intraday shakeouts
        cands = [x for x in (fx_stop, (v_ma50 - 0.8 * atr_v) if np.isfinite(v_ma50) else np.nan, lo10_stop) if x is not None and np.isfinite(x) and x < px]
        raw_stop = min(cands) if cands else px * 0.92
    else:
        cands = [x for x in (fx_stop, floor_stop, lo10_stop) if x is not None and np.isfinite(x) and x < px]
        raw_stop = max(cands) if cands else px * 0.93

    # Enforce >= 1.5x ATR minimum stop distance (zero-collision guard) & <= 14% max tactical risk
    max_stop_by_atr = px - 1.5 * atr_v
    swing_stop = min(raw_stop, max_stop_by_atr)
    if swing_stop <= 0 or (px - swing_stop) / px > 0.14:
        swing_stop = px * 0.91
    swing_stop = round(float(swing_stop), 2)
    stop_risk_pct = round((px - swing_stop) / px * 100.0, 1)
    stop_atr_mult = round((px - swing_stop) / max(atr_v, 1e-6), 1)

    # 4. Disaster-Only GTT & Sector-Adaptive Core Exit Watch
    disaster_gtt = round(float(min(px * 0.88, v_ma200 * 0.99) if (np.isfinite(v_ma200) and v_ma200 < px) else px * 0.88), 2)
    if disaster_gtt > swing_stop:
        disaster_gtt = round(swing_stop * 0.95, 2)

    # ---- Inline Position Sizer ----
    entry_ref = px
    risk_per_sh = max(entry_ref - swing_stop, 0.01)
    risk_budget = float(capital) * (float(risk_pct) / 100.0)
    slot_cap = float(capital) / max(int(max_pos), 1)
    raw_sh_risk = int(risk_budget / risk_per_sh)
    raw_sh_slot = int(slot_cap / max(entry_ref, 0.01))
    half_size = bool(stop_risk_pct > 10.0 or deliv_info.get("intraday_churn"))
    shares = min(raw_sh_risk, raw_sh_slot)
    sized_by = "Stop Risk" if raw_sh_risk <= raw_sh_slot else f"Slot Cap (1/{max_pos})"
    if half_size:
        shares = max(shares // 2, 0)
        sized_by = "½ Size (Risk >10% / Intraday Churn)"
    sizing = dict(
        capital=float(capital),
        risk_pct=float(risk_pct),
        max_pos=int(max_pos),
        shares=int(shares),
        order_value=round(shares * entry_ref, 0),
        risk_rs=round(shares * risk_per_sh, 0),
        half_size=half_size,
        sized_by=sized_by,
    )

    # ---- Single Unified Decision Verdict + Conflict Resolver ----
    fx_act = str(fx_plan.get("action") or "WATCH")
    st_verdict = str((story.get("action_plan") or {}).get("posture") or "")
    lat_reg = story.get("latest_regime") or {}
    sec_state = str(lat_reg.get("sec_state") or "Unknown")
    sec_b50 = lat_reg.get("sec_b50_pct")
    eg = story.get("exit_guide") or {}
    arch = str(eg.get("archetype") or "Compounder")
    is_cyc = "cycl" in arch.lower()
    req_days = 5 if is_cyc else 3
    ref_ma_s = ma100 if is_cyc else ma200
    below_arr = (df["Close"] < ref_ma_s).fillna(False).values
    streak = 0
    for b_v in reversed(below_arr):
        if b_v:
            streak += 1
        else:
            break
    ew_triggered = bool(streak >= req_days)
    ew_rule = eg.get("rule") or ("5 consecutive closes < 100-DMA" if is_cyc else "3 consecutive closes < 200-DMA")
    ew_label = f"{arch}: {streak}d below {'100' if is_cyc else '200'}-DMA (trigger ≥{req_days}d)"
    exit_watch = {
        "archetype": arch,
        "rule": ew_rule,
        "streak": int(streak),
        "req_days": int(req_days),
        "triggered": ew_triggered,
        "label": ew_label,
        "status_line": f"{'🔴 TRIGGERED' if ew_triggered else '🟢 Intact'} — {ew_label}",
    }
    climax_warn = bool(rsi_info["zone"] == "BLOWOFF_STRETCH" or "CLIMAX" in st_verdict.upper())
    ep_surge = "EPISODIC PIVOT" in st_verdict.upper()
    stage2 = bool(np.isfinite(v_ma200) and px > v_ma200 and np.isfinite(v_ma50) and v_ma50 >= v_ma200 * 0.98)

    if exit_watch.get("triggered") or (not stage2 and np.isfinite(d200_pct) and d200_pct < -5.0):
        headline = "🔴 EXIT WATCH / AVOID — Trend Broken"
        if_no = f"Stay in cash. Wait for reclaim above 50-DMA (₹{v_ma50:,.1f}) and healthy sector breadth." if np.isfinite(v_ma50) else "Stay in cash."
        if_hold = f"Execute exit discipline: {exit_watch.get('label', 'Broken trend')}. Do NOT average down."
    elif climax_warn:
        headline = "🚨 CLIMAX WARNING — Trim Strength / Tighten Trail"
        _d200_s = f" (+{d200_pct:.0f}% vs 200D)" if np.isfinite(d200_pct) else ""
        if_no = f"Do NOT chase stretched price{_d200_s}. Wait for multi-week base reset."
        if_hold = f"Trim 25–33% into strength and tighten trailing stop to ₹{swing_stop:,.1f} (-{stop_risk_pct:.1f}%)."
    elif ep_surge:
        headline = "🚀 EPISODIC PIVOT SURGE — Confirm 1–2D / Hold Core"
        if_no = f"Wait 1–2 calm sessions to confirm it holds above ₹{swing_stop:,.1f}; buy breakout > ₹{breakout_trigger:,.1f}."
        if_hold = f"HOLD core! Fresh-base surge — do NOT panic-sell into volatility. Stop ₹{swing_stop:,.1f}."
    elif deliv_info.get("intraday_churn") and fx_act == "BUY NOW":
        headline = "⏳ WAIT — High-Vol Intraday Churn (Verify Delivery)"
        if_no = f"Raw volume spiked ({deliv_info['vol_x']:.1f}×) but Delivery % was only {deliv_info['deliv_pct']:.0f}%. Wait 1–2 days for real institutional follow-through > ₹{breakout_trigger:,.1f}."
        if_hold = f"Hold core with stop at ₹{swing_stop:,.1f}; watch for delivery confirmation."
    elif fx_act == "BUY NOW" and sec_state != "HARD_EXIT":
        headline = "🟢 BUY NOW — Clean Stage-2 Institutional Breakout"
        if_no = f"Buy starter now (~₹{px:,.1f}) with Swing Stop ₹{swing_stop:,.1f} (-{stop_risk_pct:.1f}%, {stop_atr_mult:.1f}× ATR)."
        if_hold = f"HOLD or pyramid on strength; trail with Swing Stop ₹{swing_stop:,.1f} & Core Exit {exit_watch.get('rule', '200-DMA')}."
    elif stage2 and rsi_info["zone"] == "BULL_PULLBACK_40_50" and sec_state != "HARD_EXIT":
        headline = f"🎯 BUY PULLBACK ({pullback_label}) — Bull Dip Sweet Spot"
        if_no = f"Buy calm dip in {pullback_label} or 50-DMA reclaim; Swing Stop ₹{swing_stop:,.1f} (-{stop_risk_pct:.1f}%)."
        if_hold = f"HOLD core through healthy pause; add only on strong reclaim above ₹{breakout_trigger:,.1f}."
    elif fx_act == "BUY ON TRIGGER" or (stage2 and (coil_info["tight_coil"] or rs_info["rs_lead"])):
        headline = f"⏳ BUY ON BREAKOUT > ₹{breakout_trigger:,.1f}"
        if_no = f"Set Breakout Alert > ₹{breakout_trigger:,.1f} on ≥1.5× vol & ≥45% delivery. Swing Stop ₹{swing_stop:,.1f}."
        if_hold = f"HOLD core while above ₹{swing_stop:,.1f}; add tranche on confirmed close > ₹{breakout_trigger:,.1f}."
    elif stage2 and np.isfinite(d50_pct) and d50_pct >= 15.0:
        headline = "✅ HOLD CORE · DO NOT CHASE (Extended)"
        if_no = f"Extended +{d50_pct:.1f}% above 50-DMA. Wait for pullback to {pullback_label}."
        if_hold = f"Ride the trend! Trail core via {exit_watch.get('rule', '3d < 200-DMA')} and Swing Stop ₹{swing_stop:,.1f}."
    else:
        headline = "🟡 WATCHLIST — Wait for Clean Setup"
        if_no = f"Wait for decisive close > ₹{breakout_trigger:,.1f} or high-respect floor bounce ({pullback_label})."
        if_hold = f"Hold only while above Swing Stop ₹{swing_stop:,.1f}; monitor sector ({sec_state})."

    # Conflict Resolver (Chart vs Valuation v5 / Sector)
    conflicts: list[str] = []
    val_rat = str(val_row.get("rating") or "")
    val_pct = val_row.get("cmp_pct")
    val_traps = str(val_row.get("trap_flags") or "")
    if val_rat and ("SELL" in val_rat or "REDUCE" in val_rat) and ("BUY" in headline or "HOLD CORE" in headline):
        conflicts.append(f"⚠️ **Rich Valuation ({val_rat}, P{val_pct:.0f}) vs Strong Chart:** Treat as Momentum Trade only — honor Swing Stop ₹{swing_stop:,.1f}, never average down." if val_pct is not None else f"⚠️ **Rich Valuation ({val_rat}) vs Strong Chart:** Momentum rules only.")
    if val_traps and "BUY" in headline:
        conflicts.append(f"⚠️ **Valuation Trap Guardrail ({val_traps.replace(';', ', ')}):** Cap starter size to ½ until earnings/sector trap clears.")
    if sec_state == "HARD_EXIT" and stage2:
        conflicts.append(f"⚠️ **Sector in HARD_EXIT while Stock Holds Up:** Leader fighting a broken sector — keep stops tight (₹{swing_stop:,.1f}) and cap starter at ½ size.")
    # Targeted empirical VETO breakdown / exhaustion warnings (Dec-2026 148k-checkpoint audit)
    fx_st_u = str(fx_r.get("state") or "").upper()
    vc_now = coil_info.get("volcomp")
    stage4_now = bool(np.isfinite(v_ma200) and px < v_ma200 and np.isfinite(v_ma50) and v_ma50 < v_ma200)
    rs_63_pp = None
    if bench is not None and len(df) >= 64 and len(bench) >= 64:
        b_al = pd.to_numeric(bench, errors="coerce").reindex(df.index).ffill()
        c_p63 = df["Close"].iloc[-64]
        b_p63 = b_al.iloc[-64]
        if np.isfinite(c_p63) and c_p63 > 0 and np.isfinite(b_p63) and b_p63 > 0 and np.isfinite(b_al.iloc[-1]):
            rs_63_pp = float(((px / c_p63 - 1.0) - (b_al.iloc[-1] / b_p63 - 1.0)) * 100.0)
    if fx_st_u == "VETO" and stage4_now and vc_now is not None and np.isfinite(vc_now) and vc_now <= 0.75:
        conflicts.append(
            f"🚨 **Lethal Breakdown Warning (Stage-4 + Tight Coil {vc_now:.2f} ≤ 0.75 + Active VETO):** "
            f"Quiet bear flag breaking below anchor low — historically **−2.84 pp 4M** with **11.3% crash rate** (2019–26 study). Avoid / exit."
        )
    if fx_st_u == "VETO" and rs_63_pp is not None and rs_63_pp > 25.0:
        conflicts.append(
            f"⚠️ **Exhaustion Crack Warning (Super RS +{rs_63_pp:.1f} pp 3M + Active VETO):** "
            f"Parabolic leader breaking anchor low — historically **−3.19 pp 3M** with **13.2% crash rate** (2019–26 study). Tighten stop / trim strength."
        )
    # Dec-2026 GO quality badges: highlight proven A+ GO vs mute dead-cat GO (fails Gate-1)
    _fx_g1 = bool(fx_r.get("gate1", False))
    _fx_days = fx_r.get("days")
    _fx_volx = fx_r.get("anchor_volx")
    _fx_sig = str(fx_r.get("signature") or "").upper()
    _fx_shk = bool(fx_r.get("shakeout", False))
    if (
        fx_st_u == "GO"
        and _fx_g1
        and sec_state == "CLEAN_STAGE2"
        and _fx_days is not None and _fx_days >= 20
        and _fx_volx is not None and 3.0 <= float(_fx_volx) <= 8.0
        and rs_63_pp is not None and 5.0 <= rs_63_pp <= 25.0
    ):
        _boost = []
        if _fx_sig == "ABSORPTION":
            _boost.append("ABSORPTION")
        if _fx_shk:
            _boost.append("Shakeout")
        _b_txt = f" + {' & '.join(_boost)} bonus" if _boost else ""
        conflicts.append(
            f"🏆 **A+ Proven GO{_b_txt}:** Gate-1 + CLEAN_STAGE2 + proven anchor ({int(_fx_days)}d old, {float(_fx_volx):.1f}× vol) + RS +{rs_63_pp:.1f} pp — historically **+3.02 to +3.28 pp 4M / +4.75 pp 6M** (~60% win, 4.4–5.3% crash)."
        )
    elif fx_st_u == "GO" and not _fx_g1:
        conflicts.append(
            "⚪ **GO (No Gate-1 — Do Not Treat as Breakout):** Anchor held, but stock fails Gate-1 (50D / 200D / 15% of 52WH) — historically **−1.38 pp 4M** (**−1.97 pp** in Stage-4)."
        )
    if hidden_bull_div:
        conflicts.append("✨ **Hidden Bullish Divergence Detected:** Higher price low + lower RSI low in Stage-2 Bull Dip zone (trend continuation setup).")
    if deliv_info.get("silent_accum"):
        conflicts.append("🏦 **Silent Institutional Accumulation:** 5-day elevated delivery % + strong closes inside a tight coil.")

    return {
        "symbol": sym,
        "asof": story.get("as_of"),
        "is_blind": bool(story.get("blind_replay", False)),
        "sector": story.get("sub_industry") or lat_reg.get("sub_industry"),
        "sec_state": sec_state,
        "sec_b50": sec_b50,
        "exit_watch": exit_watch,
        "close": round(px, 2),
        "ma20": round(v_ma20, 2) if np.isfinite(v_ma20) else None,
        "ma50": round(v_ma50, 2) if np.isfinite(v_ma50) else None,
        "ma100": round(v_ma100, 2) if np.isfinite(v_ma100) else None,
        "ma200": round(v_ma200, 2) if np.isfinite(v_ma200) else None,
        "d50_pct": round(d50_pct, 1) if np.isfinite(d50_pct) else None,
        "d200_pct": round(d200_pct, 1) if np.isfinite(d200_pct) else None,
        "atr": round(atr_v, 2),
        "stage2": stage2,
        "verdict": {
            "headline": headline,
            "if_not_holding": if_no,
            "if_holding": if_hold,
            "conflicts": conflicts,
        },
        "ladder": {
            "breakout_trigger": breakout_trigger,
            "pullback_lo": pullback_lo,
            "pullback_hi": pullback_hi,
            "pullback_label": pullback_label,
            "swing_stop": swing_stop,
            "stop_risk_pct": stop_risk_pct,
            "stop_atr_mult": stop_atr_mult,
            "disaster_gtt": disaster_gtt,
            "core_exit_rule": exit_watch.get("rule", "3d < 200-DMA"),
            "core_exit_label": exit_watch.get("label", ""),
            "core_exit_triggered": bool(exit_watch.get("triggered", False)),
            "archetype": arch,
        },
        "sizing": sizing,
        "rsi": rsi_info,
        "hidden_bull_div": hidden_bull_div,
        "adx": adx_info,
        "coil": coil_info,
        "delivery": deliv_info,
        "rs": rs_info,
        "sr_map": sr_map,
        "forensics": fx_plan,
        "valuation": val_row,
        "story": story,
        "df_ohlcv": df,
        "rsi_series": rsi_s,
    }
