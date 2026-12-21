"""
4-Month Story-of-the-Tape & Action Playbook Engine (`utils/stock_timeline.py`).

100% deterministic Python (zero LLM required) — replicates the exact multi-tool institutional
workflow used in our Jan 23 -> May 10 NRB Bearings study for ANY NSE stock (live or strictly
blind `--asof YYYY-MM-DD` replay):

  1. Phase-by-Phase Evolution (5 checkpoints across the last 3-6 months):
     Market Weather (Nifty + % >200D) + Sub-Industry V3-Cycle State (b50/b200/3M) +
     Price vs 50/100/200-DMA + S/R Shelves & Respect Grade + Own Past vs 9Y Industry Peers.
  2. Big Institutional Volume & Forensics Anchor Bars (>= 1.8x 50d avg):
     Distinguishes Bull Anchors, Fresh-Base Episodic Pivot Surges (<+25% over 200D — NRB May 8 rule!),
     Late-Stage Parabolic Climax Squats (>=+50% over 200D), and Bear Liquidation bars.
  3. Last 12-Session Microstructure Tape:
     O/H/L/C, % chg, distance to 50/100/200-DMA, Vol x, CLV, real NSE Delivery %, Tight Coil ratio, 3M RS.
  4. Strict PIT Quarterly & Annual Earnings + FII/DII/Retail Flow Trajectory.
  5. Deterministic Plain-English Action Plan:
     Posture Verdict, exact ₹ entry/retest/stop/Disaster-GTT/exit-watch levels, and 3 "I'm Wrong If..." rules.
"""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from utils import pattern_engine as PE

ROOT = PE.ROOT


@lru_cache(maxsize=1)
def _cached_price_and_turn_matrices_by_sig(sig: Tuple[str, int, float]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Cached wide date x symbol close & daily turnover (Cr) matrices (float32, >=160-bar syms, mtime-aware)."""
    root = sig[0]
    nse = PE._load_local_nse_prices(root=root, max_months=36)
    if nse.empty:
        return pd.DataFrame(), pd.DataFrame()
    # Drop short-lived symbols (<160 bars) before pivoting — cuts width & RAM in half without changing 200D breadth
    cnts = nse["symbol"].value_counts()
    keep_syms = cnts[cnts >= 160].index
    sub = nse[nse["symbol"].isin(keep_syms)]
    piv_c = sub.pivot_table(index="date", columns="symbol", values="close", aggfunc="last").sort_index().astype(np.float32)
    if "volume" in sub.columns:
        nse_t = sub[["date", "symbol"]].copy()
        nse_t["turn_cr"] = (pd.to_numeric(sub["close"], errors="coerce") * pd.to_numeric(sub["volume"], errors="coerce") / 1e7).astype(np.float32)
        piv_t = nse_t.pivot_table(index="date", columns="symbol", values="turn_cr", aggfunc="last").reindex(
            index=piv_c.index, columns=piv_c.columns
        ).astype(np.float32)
    else:
        piv_t = pd.DataFrame(index=piv_c.index, columns=piv_c.columns, dtype=np.float32)
    import gc as _gc
    del nse, sub
    _gc.collect()
    return piv_c, piv_t


def _cached_price_and_turn_matrices(root: str = ROOT) -> Tuple[pd.DataFrame, pd.DataFrame]:
    return _cached_price_and_turn_matrices_by_sig(PE._nse_data_sig(root))


def _cached_close_matrix(root: str = ROOT) -> pd.DataFrame:
    return _cached_price_and_turn_matrices(root)[0]


def _causal_regime_at(dt: pd.Timestamp, sub_industry: str, nifty: pd.Series, root: str = ROOT) -> Dict[str, Any]:
    """Strictly causal Market & Sub-Industry V3-Cycle weather as of `dt` (zero lookahead)."""
    n_sub = nifty.loc[:dt].dropna()
    if len(n_sub) >= 200:
        n_c = float(n_sub.iloc[-1])
        n_50 = float(n_sub.rolling(50).mean().iloc[-1])
        n_200 = float(n_sub.rolling(200).mean().iloc[-1])
        n_d50 = round((n_c / n_50 - 1.0) * 100.0, 1)
        n_d200 = round((n_c / n_200 - 1.0) * 100.0, 1)
    else:
        n_c = n_d50 = n_d200 = np.nan

    all_px, all_turn = _cached_price_and_turn_matrices(root)
    mkt_b200 = sec_b50 = sec_b200 = sec_ret3m = np.nan
    sec_state = "Unknown"
    if not all_px.empty:
        ap = all_px.loc[:dt]
        at = all_turn.loc[:dt] if not all_turn.empty else pd.DataFrame()
        med_t20 = at.tail(20).median(axis=0) if len(at) >= 5 else pd.Series(np.nan, index=ap.columns)
        has_turn = bool(med_t20.notna().any())
        if len(ap) >= 200:
            ma200_a = ap.rolling(200, min_periods=160).mean().iloc[-1]
            c_a = ap.iloc[-1]
            valid_a = c_a.notna() & (c_a > 0) & ma200_a.notna() & (ma200_a > 0)
            # Match Dual-MaxAlpha institutional breadth filter (>= Rs 5 Cr/d, Close >= Rs 20)
            if has_turn:
                liq_a = valid_a & (med_t20 >= 5.0) & (c_a >= 20.0)
                if int(liq_a.sum()) >= 50:
                    valid_a = liq_a
            denom = int(valid_a.sum())
            if denom >= 50:
                mkt_b200 = round(float((c_a[valid_a] > ma200_a[valid_a]).mean() * 100.0), 1)
        smap = PE._load_sub_industry_map(root)
        sec_syms = [s for s, ind in smap.items() if ind.lower() == str(sub_industry).lower() and s in ap.columns]
        if len(sec_syms) >= 3 and len(ap) >= 200:
            # Match V3-Cycle liquid constituent filter (>= Rs 2 Cr/d) with graceful fallback for thin sectors
            if has_turn:
                sec_liq = [s for s in sec_syms if pd.notna(med_t20.get(s)) and float(med_t20.get(s)) >= 2.0]
                if len(sec_liq) >= 3:
                    sec_syms = sec_liq
            sp = ap[sec_syms]
            ma50_s = sp.rolling(50, min_periods=40).mean().iloc[-1]
            ma200_s = sp.rolling(200, min_periods=160).mean().iloc[-1]
            c_s = sp.iloc[-1]
            v50 = c_s.notna() & (c_s > 0) & ma50_s.notna() & (ma50_s > 0)
            v200 = c_s.notna() & (c_s > 0) & ma200_s.notna() & (ma200_s > 0)
            d50_cnt = int(v50.sum())
            d200_cnt = int(v200.sum())
            if d50_cnt >= 3 and d200_cnt >= 3:
                sec_b50 = round(float((c_s[v50] > ma50_s[v50]).mean() * 100.0), 1)
                sec_b200 = round(float((c_s[v200] > ma200_s[v200]).mean() * 100.0), 1)
                sp_clean = sp.where(sp > 0)
                ew_s = sp_clean.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).clip(-0.5, 0.5).mean(axis=1).fillna(0.0).add(1.0).cumprod()
                s_above200 = bool(ew_s.iloc[-1] > ew_s.rolling(200, min_periods=160).mean().iloc[-1])
                if len(ew_s) > 64 and ew_s.iloc[-64] > 0:
                    sec_ret3m = round(float((ew_s.iloc[-1] / ew_s.iloc[-64] - 1.0) * 100.0), 1)
                if s_above200 and sec_b50 >= 50.0 and sec_b200 >= 50.0:
                    sec_state = "CLEAN_STAGE2"
                elif s_above200 or sec_b200 >= 45.0:
                    sec_state = "SOFT_TRIM_50%"
                else:
                    sec_state = "HARD_EXIT"

    # On live latest date (no asof), prefer canonical V3-Cycle pulse if available
    return {
        "nifty": round(n_c, 0) if np.isfinite(n_c) else None,
        "nifty_d50_pct": n_d50 if np.isfinite(n_d50) else None,
        "nifty_d200_pct": n_d200 if np.isfinite(n_d200) else None,
        "mkt_b200_pct": mkt_b200 if np.isfinite(mkt_b200) else None,
        "sec_state": sec_state,
        "sec_b50_pct": sec_b50 if np.isfinite(sec_b50) else None,
        "sec_b200_pct": sec_b200 if np.isfinite(sec_b200) else None,
        "sec_ret3m_pct": sec_ret3m if np.isfinite(sec_ret3m) else None,
    }


def _classify_volume_bar(chg_pct: float, vol_x: float, clv: float, d200_pct: float, deliv_pct: float) -> Tuple[str, str]:
    """Classify big institutional volume bars (>= 1.8x 50d avg) encoding our NRB May 8 base-vs-parabolic rule."""
    if not np.isfinite(clv):
        clv = 1.0 if chg_pct > 0 else (0.0 if chg_pct < 0 else 0.5)
    # Align parabolic climax squat threshold with pattern_engine.add_features (vol_x >= 2.0, d200 >= 50%, clv <= 0.45)
    if d200_pct >= 50.0 and vol_x >= 2.0 and clv <= 0.45:
        return "🚨 PARABOLIC CLIMAX SQUAT", "Late-stage stretched blow-off (>=+50% over 200D) — high distribution/pullback risk; trim or tighten stop!"
    if chg_pct > 0 and clv >= 0.60:
        if np.isfinite(deliv_pct) and deliv_pct >= 50.0:
            return "🟢 BULL ANCHOR (High Delivery)", "Strong institutional accumulation closing near day's high."
        return "🟢 BULL ANCHOR", "Decisive upward demand bar closing in top 40% of range."
    if vol_x >= 3.0 and chg_pct > 0 and clv <= 0.45:
        if d200_pct <= 25.0:
            return "🚀 EPISODIC PIVOT / BASE SURGE", "Huge volume fresh out of a base (<+25% over 200D) with intraday pullback — watch next 2 sessions: if it holds today's close and delivery rebounds, it's an institutional hand-off, NOT a top!"
        return "🟡 HIGH-VOL SQUAT / CHURN", "Heavy intraday profit-taking/supply overhead — wait 2–3 sessions to confirm absorption."
    if chg_pct <= -2.0 and clv <= 0.40:
        return "🔴 BEAR / SHAKEOUT BAR", "Heavy institutional selling or panic flush closing near day's low."
    return "🟡 CHURN / TWO-WAY", "Elevated volume with indecisive mid-range close."


def _ceiling_name(ce: Optional[Dict[str, Any]]) -> str:
    """Plain name for the overhead level: a single prior 52W peak or an N-touch shelf."""
    if ce and ce.get("prior_peak"):
        return "prior 52-week peak at"
    return f"{ce['touches'] if ce else 2}x wall at"


def _phase_action_label(t: pd.Series, reg: Dict[str, Any], sr: Dict[str, Any], peers: Dict[str, Any], eg: Dict[str, str]) -> str:
    """Short plain-English action tag for each historical phase row."""
    b100 = int(t.get("consec_below_100", 0) or 0)
    b200 = int(t.get("consec_below_200", 0) or 0)
    exit_hit = (eg["dma"] == "100-DMA" and b100 >= 5) or (eg["dma"] == "200-DMA" and b200 >= 3)
    sec_st = reg.get("sec_state", "Unknown")
    above_50 = bool(pd.notna(t["d50"]) and t["d50"] >= 0)
    above_200 = bool(pd.notna(t["d200"]) and t["d200"] >= 0)
    p3m = peers.get("med_fwd63", np.nan)
    if bool(t.get("climax_squat", False)):
        return "🚨 CLIMAX WARN · Trim / Don't chase"
    if exit_hit or (sec_st == "HARD_EXIT" and not above_200):
        if np.isfinite(p3m) and p3m >= 0.06:
            return "👀 WASHOUT WATCH · Don't catch knife; wait for reclaim"
        return "🛑 AVOID / CASH · Broken trend"
    if sr.get("at_resistance_now"):
        return "⏳ AT CEILING · Wait for high-delivery breakout"
    if above_50 and above_200 and sec_st == "CLEAN_STAGE2":
        if t["d50"] >= 0.20:
            return "✅ HOLD CORE · Extended; buy dips only"
        return "🟢 LEADER SETUP · Buy breakout / pullback"
    if sr.get("at_support_now") and above_200:
        return "🎯 FLOOR TEST · Watch bounce confirmation"
    if not above_50 and above_200:
        return "🟡 PULLBACK · Wait for 50-DMA reclaim"
    return "🟡 WATCHLIST · Wait for clean trend"


def _synthesize_action_plan(
    d: pd.DataFrame,
    latest_reg: Dict[str, Any],
    sr: Dict[str, Any],
    peers: Dict[str, Any],
    own_sum: Dict[str, Any],
    pit: Dict[str, Any],
    eg: Dict[str, str],
    big_bars: List[Dict[str, Any]],
    tape_12: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Build deterministic plain-English Action Posture, exact ₹ levels, and 3 'I'm Wrong If...' rules."""
    t = d.iloc[-1]
    px = float(t["close"])
    ma50 = float(t["ma50"]) if pd.notna(t["ma50"]) else np.nan
    ma100 = float(t["ma100"]) if pd.notna(t["ma100"]) else np.nan
    ma200 = float(t["ma200"]) if pd.notna(t["ma200"]) else np.nan
    d50_pct = float(t["d50"]) * 100.0 if pd.notna(t["d50"]) else 0.0
    d200_pct = float(t["d200"]) * 100.0 if pd.notna(t["d200"]) else 0.0
    b100 = int(t.get("consec_below_100", 0) or 0)
    b200 = int(t.get("consec_below_200", 0) or 0)
    is_cyc = eg["dma"] == "100-DMA"
    exit_fired = (is_cyc and b100 >= 5) or ((not is_cyc) and b200 >= 3)
    climax = bool(t.get("climax_squat", False))

    sup = sr.get("nearest_support")
    ce = sr.get("nearest_resistance")
    sec_st = latest_reg.get("sec_state", "Unknown")
    p_3m = peers.get("med_fwd63", np.nan) * 100.0 if peers.get("n_twins") and pd.notna(peers.get("med_fwd63")) else np.nan
    p_hit = peers.get("hit63", np.nan) * 100.0 if peers.get("n_twins") and pd.notna(peers.get("hit63")) else np.nan

    # Check if latest 1-3 bars had an Episodic Pivot / High-Vol Squat or High-Delivery Breakout
    last_bar = tape_12[-1] if tape_12 else {}
    recent_20d_low = float(d["low"].tail(20).min())
    recent_10d_low = float(d["low"].tail(10).min())
    _recent_5_dates = {pd.Timestamp(ts).strftime("%Y-%m-%d") for ts in d.index[-5:]}
    recent_ep_surge = any(
        b["tag"].startswith("🚀 EPISODIC PIVOT") and str(b["date"]) in _recent_5_dates
        for b in big_bars
    )
    recent_hi_deliv_bo = (
        (last_bar.get("chg_pct") or 0) >= 1.5
        and (last_bar.get("vol_x") or 0) >= 1.5
        and (last_bar.get("deliv_pct") or 0) >= 50.0
        and d50_pct > 0 and d50_pct < 18.0
    )

    # Key ₹ levels (enforce strict ordering invariants: disaster_gtt <= swing_stop < px < breakout_lvl)
    swing_stop = round(max(recent_10d_low * 0.99, (sup["zone_low"] * 0.985) if sup else 0.0), 2)
    if swing_stop >= px * 0.98 or swing_stop <= 0:
        swing_stop = round(px * 0.93, 2)
    disaster_gtt = round(min(px * 0.88, ma200 * 0.99) if (np.isfinite(ma200) and ma200 < px) else px * 0.88, 2)
    if disaster_gtt > swing_stop:
        disaster_gtt = round(swing_stop * 0.95, 2)
    raw_bo = round(ce["zone_high"] * 1.005, 2) if ce else round(float(d["high"].tail(20).max()) * 1.005, 2)
    breakout_lvl = round(max(raw_bo, px * 1.005), 2)
    retest_zone = (
        f"₹{sup['zone_low']:,.1f}–₹{sup['level']:,.1f}"
        if sup else f"₹{ma50:,.1f} (50-DMA)" if np.isfinite(ma50) else "—"
    )
    ma50_s = f"₹{ma50:,.1f}" if np.isfinite(ma50) else "50-DMA"
    ma100_s = f"₹{ma100:,.1f}" if np.isfinite(ma100) else "100-DMA"
    ma200_s = f"₹{ma200:,.1f}" if np.isfinite(ma200) else "200-DMA"

    # Determine Posture Verdict + Plain-English Rationale
    if climax:
        posture = "🚨 CLIMAX WARNING — DO NOT CHASE (TRIM / TIGHTEN STOP)"
        action_new = f"Do NOT buy fresh here (+{d200_pct:.0f}% over 200-DMA). Wait for a multi-week base or pullback toward 50-DMA (₹{ma50:,.1f})."
        action_hold = f"Trim 25%–33% into strength and trail remaining core tightly (swing stop ₹{swing_stop:,.1f})."
    elif exit_fired:
        posture = f"🔴 AVOID / EXIT WATCH TRIGGERED ({b100}d < 100D · {b200}d < 200D)"
        action_new = f"Stay in cash. Only re-evaluate after a decisive reclaim above ₹{ma50:,.1f} (50-DMA) and ₹{ma200:,.1f} (200-DMA)."
        action_hold = f"Your {eg['archetype']} exit rule ({eg['rule']}) has triggered. Exit or trim sharply; do NOT average down."
    elif sec_st == "HARD_EXIT" and d50_pct < 0:
        posture = "🔴 AVOID — BROKEN SECTOR (HARD_EXIT) + BELOW 50-DMA"
        action_new = f"Sector is in HARD_EXIT and stock is under 50-DMA. Wait for sector recovery and reclaim > ₹{ma50:,.1f}."
        action_hold = f"Do not add. Respect {eg['rule']} strictly."
    elif recent_ep_surge:
        posture = "🚀 EPISODIC PIVOT SURGE — HOLD CORE · WAIT 1–2 DAYS FOR FRESH ENTRY"
        action_new = (
            f"Do NOT chase blind on Day +1 after a huge intraday range. Enter if it holds above ₹{px:,.1f} "
            f"for 1–2 sessions with Delivery rebounding >35–40%, OR closes cleanly above ₹{breakout_lvl:,.1f}."
        )
        action_hold = (
            f"Do NOT panic-sell a fresh base surge (<+25% over 200D, Climax=False)! Hold core while above "
            f"₹{sup['level'] if sup else swing_stop:,.1f}; raise protective stop to ₹{swing_stop:,.1f}."
        )
    elif recent_hi_deliv_bo and sec_st in ("CLEAN_STAGE2", "START_v3", "Unknown"):
        posture = "🟢 BUY BREAKOUT / BUILD STARTER (HIGH-DELIVERY IGNITION)"
        action_new = f"Buy 50%–75% starter around ₹{px:,.1f} (high-delivery institutional breakout). Swing stop ₹{swing_stop:,.1f}; Disaster GTT ₹{disaster_gtt:,.1f}."
        action_hold = f"Hold and consider adding on clean follow-through; protect core with {eg['rule']}."
    elif sr.get("at_resistance_now") and d200_pct > 0:
        posture = "⏳ PRIORITY WATCHLIST — AT OVERHEAD CEILING (SET BREAKOUT ALERT)"
        action_new = (
            f"Do NOT pre-buy right under the {_ceiling_name(ce)} ₹{ce['level'] if ce else breakout_lvl:,.1f}. "
            f"Set an Order Card / Alert for a close > ₹{breakout_lvl:,.1f} on ≥1.5× volume & high Delivery %."
        )
        action_hold = f"Hold calmly while above ₹{ma50:,.1f} (50-DMA); add only on confirmed breakout > ₹{breakout_lvl:,.1f}."
    elif d50_pct > 0 and d200_pct > 0 and sec_st == "CLEAN_STAGE2":
        if d50_pct >= 18.0:
            posture = "🟢 STRONG LEADER — HOLD CORE · WAIT FOR PULLBACK TO ADD"
            action_new = f"Trend is strong (+{d50_pct:.1f}% over 50-DMA). Avoid chasing; look for a calm pullback toward {retest_zone}."
        else:
            posture = "🟢 CONSTRUCTIVE UPTREND — BUY BREAKOUT OR SUPPORT RETEST"
            action_new = f"Starter entry on close > ₹{breakout_lvl:,.1f} (≥1.5× vol) OR calm retest of {retest_zone} holding on dry volume."
        action_hold = f"Hold calmly. Trail core on {eg['rule']} (Disaster-Only GTT at ₹{disaster_gtt:,.1f})."
    elif d50_pct < 0 and d200_pct > 0:
        posture = "🟡 PULLBACK IN UPTREND — WAIT FOR 50-DMA RECLAIM"
        action_new = f"Wait for a daily close back above ₹{ma50:,.1f} (50-DMA) on rising volume/delivery, OR a confirmed bounce at {retest_zone}."
        action_hold = f"Hold core while above 200-DMA (₹{ma200:,.1f}); do NOT add until it reclaims 50-DMA (₹{ma50:,.1f})."
    else:
        posture = "🟡 WATCHLIST / MIXED STRUCTURE — WAIT FOR CONFIRMATION"
        action_new = f"Wait for clean Stage-2 reclaim above ₹{max(ma50, ma200) if (np.isfinite(ma50) and np.isfinite(ma200)) else px:,.1f} with improving sector breadth."
        action_hold = f"Keep size modest and enforce {eg['rule']} strictly."

    # 3 Falsifiable "I'm Wrong If..." rules
    wrong_if = []
    if is_cyc:
        wrong_if.append(f"Closes below **{ma100_s} (100-DMA) for 5 consecutive sessions** (Cyclical Exit Watch triggered).")
    else:
        wrong_if.append(f"Closes below **{ma200_s} (200-DMA) for 3 consecutive sessions** (Compounder Exit Watch triggered).")
    if sup:
        wrong_if.append(
            f"Breaks decisively below its **{sup['touches']}-touch ₹{sup['level']:,.1f} floor** "
            f"(daily close < ₹{sup['zone_low'] * 0.97:,.1f}) on heavy volume."
        )
    else:
        wrong_if.append(f"Breaks below recent swing low **₹{recent_20d_low:,.1f}** on above-average volume.")
    pat_now = pit.get("pit_pat_yoy")
    opm_now = pit.get("pit_opm")
    if pd.notna(pat_now) and pd.notna(opm_now):
        wrong_if.append(
            f"Next quarterly results show **PAT YoY turning negative** or **OPM slipping below {max(opm_now - 2.0, 5.0):.0f}%**, "
            f"or `{latest_reg.get('sub_industry', 'its sector')}` drops into `HARD_EXIT`."
        )
    else:
        wrong_if.append("Next quarterly results disappoint or the stock's sub-industry flips into `HARD_EXIT` while FII+DII sell.")

    return {
        "posture": posture,
        "if_not_holding": action_new,
        "if_holding": action_hold,
        "levels": {
            "close": round(px, 2),
            "ma50": round(ma50, 2) if np.isfinite(ma50) else None,
            "ma100": round(ma100, 2) if np.isfinite(ma100) else None,
            "ma200": round(ma200, 2) if np.isfinite(ma200) else None,
            "nearest_floor": sup["level"] if sup else None,
            "nearest_ceiling": ce["level"] if ce else None,
            "breakout_trigger": breakout_lvl,
            "retest_zone": retest_zone,
            "swing_stop": swing_stop,
            "disaster_gtt": disaster_gtt,
            "exit_watch_rule": eg["rule"],
        },
        "peer_3m_pct": round(p_3m, 1) if np.isfinite(p_3m) else None,
        "peer_hit_pct": round(p_hit, 0) if np.isfinite(p_hit) else None,
        "wrong_if": wrong_if,
    }


def _mask_future_outcomes(d_ck: pd.DataFrame) -> pd.DataFrame:
    """Zero-lookahead mask for historical checkpoint slice `d_ck`: clears forward outcome columns
    whose future window extends past the last bar of `d_ck`."""
    out = d_ck.copy()
    n = len(out)
    for col, horizon in (
        ("fwd21", 21), ("x_reclaim50_20", 20), ("x_gapfill_20", 20),
        ("x_dd10_21", 21), ("x_hold_sup_21", 21), ("x_break_res_21", 21),
        ("fwd63", 63), ("mae63", 63), ("mfe63", 63), ("x_lose200_63", 63), ("x_break200_63", 63),
        ("fwd126", 126),
    ):
        if col in out.columns and n > 0:
            cut = min(horizon, n)
            out.iloc[-cut:, out.columns.get_loc(col)] = np.nan
    return out


def build_stock_timeline(
    ticker: str,
    lookback_days: int = 110,
    asof: Optional[str] = None,
    root: str = ROOT,
) -> Dict[str, Any]:
    """Build the complete 4-Month Story-of-the-Tape & Action Playbook for ANY NSE stock (live or blind `asof`)."""
    raw_tk = str(ticker).strip().upper()
    sym = PE.bare_sym(raw_tk)
    # Preserve .BO suffix for BSE-only tickers when fetching price history
    raw = PE.fetch_history(raw_tk if raw_tk.endswith(".BO") else sym, root=root)
    if asof is not None:
        cutoff = pd.Timestamp(asof).normalize()
        raw = raw.loc[:cutoff]
    if raw.empty or len(raw) < 220:
        return {"error": f"Not enough price history for {sym} ({len(raw)} bars)."}

    nifty_all = PE.fetch_nifty("max", root=root)
    asof_dt = raw.index[-1]
    nifty = nifty_all.loc[:asof_dt]
    d = PE.add_features(raw, nifty)

    sec = PE.sector_cycle_info(sym, root=root)
    sub_ind = sec.get("sub_industry", "Unknown")
    eg = sec.get("exit_guide") or PE.exit_archetype_for_industry(sub_ind)
    mc = PE.market_cap_cr(sym, root=root)
    bkt = PE.cap_bucket(mc)

    start_dt = asof_dt - pd.Timedelta(days=int(lookback_days))
    win = d.loc[start_dt:asof_dt].copy()
    if len(win) < 15:
        win = d.tail(60).copy()
    win["chg_pct"] = d["close"].pct_change().reindex(win.index) * 100.0
    raw_clv = (win["close"] - win["low"]) / (win["high"] - win["low"]).replace(0, np.nan)
    flat_w = (win["high"] == win["low"]) & win["chg_pct"].notna()
    win["clv"] = raw_clv.where(~(flat_w & (win["chg_pct"] > 0)), 1.0).where(~(flat_w & (win["chg_pct"] < 0)), 0.0)
    win["turn_cr"] = win["close"] * win["volume"] / 1e7

    # 1. Pick 5 clean checkpoints across the lookback window (start, 25%, 50%, 75%, latest)
    n_w = len(win)
    ck_indices = sorted(set([0, n_w // 4, n_w // 2, (3 * n_w) // 4, n_w - 1]))
    ck_dates = [win.index[i] for i in ck_indices]

    phases = []
    latest_res = None
    latest_reg = None
    for i_ck, ck_dt in enumerate(ck_dates):
        ck_str = ck_dt.strftime("%Y-%m-%d")
        # Strictly causal slice for each phase checkpoint (mask future fwd/mae/x outcomes past ck_dt!)
        d_ck = _mask_future_outcomes(d.loc[:ck_dt]) if i_ck < len(ck_dates) - 1 else d.loc[:ck_dt]
        t_ck = d_ck.iloc[-1]
        reg = _causal_regime_at(ck_dt, sub_ind, nifty, root=root)
        # On live latest date (no asof), override sector state with canonical pulse if available
        if asof is None and i_ck == len(ck_dates) - 1 and sec.get("v3_state") not in (None, "", "Unknown"):
            reg["sec_state"] = sec["v3_state"]
            if sec.get("b50") is not None:
                reg["sec_b50_pct"] = sec["b50"]
            if sec.get("b200") is not None:
                reg["sec_b200_pct"] = sec["b200"]
        reg["sub_industry"] = sub_ind

        sr_ck = PE.sr_analysis(d_ck)
        # Run full Own-Past + 9Y Peers strictly as of `ck_dt`
        an_ck, _, _ = PE.find_analogs(d_ck, k=8, ticker=sym, root=root)
        sum_ck = PE.analog_summary(an_ck, d_ck)
        peers_ck = PE.find_peer_twins(sym, t_ck, sub_ind, nifty=nifty, k=25, asof=ck_str, root=root)
        pit_ck = PE.pit_fundamentals_at(sym, ck_dt, root=root)
        fls_ck = [f["name"] for f in PE.current_flags(d_ck, bkt, root=root)]

        sup_ck = sr_ck.get("nearest_support")
        ce_ck = sr_ck.get("nearest_resistance")
        phases.append({
            "date": ck_str,
            "close": round(float(t_ck["close"]), 2),
            "d50_pct": round(float(t_ck["d50"]) * 100.0, 1) if pd.notna(t_ck["d50"]) else None,
            "d100_pct": round(float(t_ck["d100"]) * 100.0, 1) if pd.notna(t_ck["d100"]) else None,
            "d200_pct": round(float(t_ck["d200"]) * 100.0, 1) if pd.notna(t_ck["d200"]) else None,
            "nifty_d200_pct": reg["nifty_d200_pct"],
            "mkt_b200_pct": reg["mkt_b200_pct"],
            "sec_state": reg["sec_state"],
            "sec_b50_pct": reg["sec_b50_pct"],
            "sec_ret3m_pct": reg["sec_ret3m_pct"],
            "sr_respect": sr_ck.get("respect_badge"),
            "floor": f"₹{sup_ck['level']:,.1f} ({sup_ck['touches']}x, {sup_ck['dist_pct']:+.1f}%)" if sup_ck else "None",
            "ceiling": (
                f"₹{ce_ck['level']:,.1f} (prior peak, {ce_ck['dist_pct']:+.1f}%)" if ce_ck and ce_ck.get("prior_peak")
                else f"₹{ce_ck['level']:,.1f} ({ce_ck['touches']}x, {ce_ck['dist_pct']:+.1f}%)" if ce_ck else "Blue Sky"
            ),
            "flags": fls_ck,
            "pit_pat_yoy": round(float(pit_ck["pit_pat_yoy"]), 1) if pd.notna(pit_ck.get("pit_pat_yoy")) else None,
            "pit_sales_yoy": round(float(pit_ck["pit_sales_yoy"]), 1) if pd.notna(pit_ck.get("pit_sales_yoy")) else None,
            "own_n": int(sum_ck.get("n", 0)) if sum_ck else 0,
            "own_3m_pct": round(float(sum_ck["med_fwd63"]) * 100.0, 1) if (sum_ck and pd.notna(sum_ck.get("med_fwd63"))) else None,
            "peer_pool": peers_ck.get("pool"),
            "peer_window": peers_ck.get("peer_window"),
            "peer_n": int(peers_ck.get("n_twins", 0)),
            "peer_3m_pct": round(float(peers_ck["med_fwd63"]) * 100.0, 1) if (peers_ck.get("n_twins") and pd.notna(peers_ck.get("med_fwd63"))) else None,
            "peer_hit_pct": round(float(peers_ck["hit63"]) * 100.0, 0) if (peers_ck.get("n_twins") and pd.notna(peers_ck.get("hit63"))) else None,
            "action_read": _phase_action_label(t_ck, reg, sr_ck, peers_ck, eg),
        })
        if i_ck == len(ck_dates) - 1:
            latest_res = {
                "sr_info": sr_ck,
                "summary": sum_ck,
                "peer_twins": peers_ck,
                "today_pit": pit_ck,
                "flags": PE.current_flags(d_ck, bkt, root=root),
                "analogs": an_ck,
            }
            latest_reg = reg

    # 2. Big Institutional Volume & Forensics Anchor Bars (>= 1.8x 50d avg) across lookback window
    big_df = win[win["vol_x"] >= 1.8]
    big_bars = []
    for dt_b, r in big_df.iterrows():
        chg = float(r["chg_pct"]) if pd.notna(r["chg_pct"]) else 0.0
        vx = float(r["vol_x"]) if pd.notna(r["vol_x"]) else 0.0
        clv = float(r["clv"]) if pd.notna(r["clv"]) else 0.5
        d200p = float(r["d200"]) * 100.0 if pd.notna(r["d200"]) else 0.0
        dlv = float(r["deliv_pct"]) if pd.notna(r.get("deliv_pct")) else np.nan
        tag, note = _classify_volume_bar(chg, vx, clv, d200p, dlv)
        big_bars.append({
            "date": dt_b.strftime("%Y-%m-%d"),
            "close": round(float(r["close"]), 2),
            "chg_pct": round(chg, 1),
            "vol_x": round(vx, 1),
            "turnover_cr": round(float(r["turn_cr"]), 1) if pd.notna(r["turn_cr"]) else None,
            "clv": round(clv, 2),
            "deliv_pct": round(dlv, 1) if np.isfinite(dlv) else None,
            "d200_pct": round(d200p, 1),
            "tag": tag,
            "note": note,
        })

    # 3. Last 12-Session Microstructure Tape
    tape_12 = []
    for dt_t, r in win.tail(12).iterrows():
        tape_12.append({
            "date": dt_t.strftime("%Y-%m-%d"),
            "open": round(float(r["open"]), 2),
            "high": round(float(r["high"]), 2),
            "low": round(float(r["low"]), 2),
            "close": round(float(r["close"]), 2),
            "chg_pct": round(float(r["chg_pct"]), 1) if pd.notna(r["chg_pct"]) else None,
            "d50_pct": round(float(r["d50"]) * 100.0, 1) if pd.notna(r["d50"]) else None,
            "d200_pct": round(float(r["d200"]) * 100.0, 1) if pd.notna(r["d200"]) else None,
            "vol_x": round(float(r["vol_x"]), 2) if pd.notna(r["vol_x"]) else None,
            "clv": round(float(r["clv"]), 2) if pd.notna(r["clv"]) else None,
            "deliv_pct": round(float(r["deliv_pct"]), 0) if pd.notna(r.get("deliv_pct")) else None,
            "coil": round(float(r["volcomp"]), 2) if pd.notna(r.get("volcomp")) else None,
            "rs3m_pct": round(float(r["rs63"]) * 100.0, 1) if pd.notna(r.get("rs63")) else None,
        })

    # 4. Strict PIT Quarterly Trajectory (known <= asof_dt)
    qtr_rows = []
    qtr_tbl = PE._load_qtr_pit_table(root)
    if not qtr_tbl.empty:
        sq = qtr_tbl[(qtr_tbl["sym"] == sym) & (qtr_tbl["avail_date"] <= asof_dt)].sort_values("period").tail(5)
        for _, r in sq.iterrows():
            qtr_rows.append({
                "period": str(r["period"])[:10],
                "known_from": str(r["avail_date"])[:10],
                "sales_cr": round(float(r["sales"]), 1) if pd.notna(r.get("sales")) else None,
                "sales_yoy_pct": round(float(r["q_sales_yoy"]), 1) if pd.notna(r.get("q_sales_yoy")) else None,
                "pat_cr": round(float(r["np"]), 1) if pd.notna(r.get("np")) else None,
                "pat_yoy_pct": round(float(r["q_pat_yoy"]), 1) if pd.notna(r.get("q_pat_yoy")) else None,
                "opm_pct": round(float(r["opm"]), 1) if pd.notna(r.get("opm")) else None,
                "promoters_pct": round(float(r["promoters"]), 2) if pd.notna(r.get("promoters")) else None,
                "fii_dii_pct": round(float(r["fii_dii"]), 2) if pd.notna(r.get("fii_dii")) else None,
                "fii_dii_chg_q": round(float(r["fii_dii_chg_q"]), 2) if pd.notna(r.get("fii_dii_chg_q")) else None,
                "holders_chg_pct": round(float(r["holders_chg_q_pct"]), 1) if pd.notna(r.get("holders_chg_q_pct")) else None,
            })

    # 5. Synthesized Action Plan
    plan = _synthesize_action_plan(
        d, latest_reg, latest_res["sr_info"], latest_res["peer_twins"],
        latest_res["summary"], latest_res["today_pit"], eg, big_bars, tape_12,
    )

    return {
        "symbol": sym,
        "ticker": PE.to_yf(sym),
        "as_of": asof_dt.strftime("%Y-%m-%d"),
        "window_start": win.index[0].strftime("%Y-%m-%d"),
        "lookback_days": int(lookback_days),
        "blind_replay": bool(asof is not None),
        "cap_bucket": bkt,
        "mcap_cr": round(float(mc), 0) if np.isfinite(mc) else None,
        "sub_industry": sub_ind,
        "exit_guide": eg,
        "window_summary": {
            "start_close": round(float(win["close"].iloc[0]), 2),
            "period_low": round(float(win["low"].min()), 2),
            "period_low_date": win["low"].idxmin().strftime("%Y-%m-%d"),
            "period_high": round(float(win["high"].max()), 2),
            "period_high_date": win["high"].idxmax().strftime("%Y-%m-%d"),
            "end_close": round(float(win["close"].iloc[-1]), 2),
            "period_return_pct": round((float(win["close"].iloc[-1]) / float(win["close"].iloc[0]) - 1.0) * 100.0, 1),
        },
        "latest_regime": latest_reg,
        "latest_sr": latest_res["sr_info"],
        "latest_pit": latest_res["today_pit"],
        "latest_own": latest_res["summary"],
        "latest_peers": {
            "pool": latest_res["peer_twins"].get("pool"),
            "peer_window": latest_res["peer_twins"].get("peer_window"),
            "n_twins": latest_res["peer_twins"].get("n_twins", 0),
            "med_3m_pct": round(float(latest_res["peer_twins"]["med_fwd63"]) * 100.0, 1) if (latest_res["peer_twins"].get("n_twins") and pd.notna(latest_res["peer_twins"].get("med_fwd63"))) else None,
            "hit_3m_pct": round(float(latest_res["peer_twins"]["hit63"]) * 100.0, 0) if (latest_res["peer_twins"].get("n_twins") and pd.notna(latest_res["peer_twins"].get("hit63"))) else None,
            "fail_lt_neg10_pct": round(float(latest_res["peer_twins"]["fail_lt_neg10"]) * 100.0, 0) if (latest_res["peer_twins"].get("n_twins") and pd.notna(latest_res["peer_twins"].get("fail_lt_neg10"))) else None,
        },
        "phases": phases,
        "big_volume_bars": big_bars,
        "last_12_sessions": tape_12,
        "pit_quarters": qtr_rows,
        "action_plan": plan,
    }


def render_markdown(tl: Dict[str, Any]) -> str:
    """Render a crisp plain-English Markdown brief of the 4-Month Story & Action Playbook."""
    if "error" in tl:
        return f"**Error:** {tl['error']}"
    ws = tl["window_summary"]
    ap = tl["action_plan"]
    lv = ap["levels"]
    sr = tl["latest_sr"]
    eg = tl["exit_guide"]
    L = [
        f"# 🎞️ Stock Story & Action Playbook — {tl['symbol']} ({tl['window_start']} → {tl['as_of']})",
        f"- **Profile:** {tl['cap_bucket']} · **{tl['sub_industry']}** (`{tl['latest_regime']['sec_state']}`) · "
        f"**Exit Watch:** {eg['archetype']} (`{eg['rule']}`)",
        f"- **Window Move:** ₹{ws['start_close']:,.2f} → ₹{ws['end_close']:,.2f} (**{ws['period_return_pct']:+.1f}%**) · "
        f"Low ₹{ws['period_low']:,.2f} ({ws['period_low_date']}) · High ₹{ws['period_high']:,.2f} ({ws['period_high_date']})",
        f"- **S/R Respect Grade:** **{sr.get('respect_badge', '—')}** — _{sr.get('respect_note', '')}_",
        "",
        f"## 🎯 Current Action Posture: {ap['posture']}",
        f"- **If NOT holding:** {ap['if_not_holding']}",
        f"- **If HOLDING:** {ap['if_holding']}",
        f"- **Key ₹ Levels:** Close **₹{lv['close']:,.2f}** · 50D ₹{lv['ma50'] or 0:,.1f} · 100D ₹{lv['ma100'] or 0:,.1f} · 200D ₹{lv['ma200'] or 0:,.1f} · "
        f"Breakout > **₹{lv['breakout_trigger']:,.1f}** · Retest {lv['retest_zone']} · Swing Stop **₹{lv['swing_stop']:,.1f}** · Disaster GTT **₹{lv['disaster_gtt']:,.1f}**",
        "- **I'm Wrong If…**",
    ]
    for i, w in enumerate(ap["wrong_if"], 1):
        L.append(f"  {i}. {w}")

    L += [
        "",
        "## 1. Phase-by-Phase Evolution (Market + Sector + S/R + 9Y Peers)",
        "| Date | Close | vs 50D / 200D | Sector State (b50) | Floor / Ceiling | Own vs. 9Y Peers (3M) | Phase Action |",
        "|---|---:|---|---|---|---|---|",
    ]
    for p in tl["phases"]:
        own_s = f"{p['own_3m_pct']:+.1f}% (n={p['own_n']})" if p["own_3m_pct"] is not None else f"— (n={p['own_n']})"
        pr_s = f"{p['peer_3m_pct']:+.1f}% ({p['peer_hit_pct']:.0f}% up)" if p["peer_3m_pct"] is not None else "—"
        b50_s = f"{p['sec_b50_pct']:.0f}%" if p["sec_b50_pct"] is not None else "—"
        d50_s = f"{p['d50_pct']:+.1f}%" if p.get("d50_pct") is not None else "—"
        d200_s = f"{p['d200_pct']:+.1f}%" if p.get("d200_pct") is not None else "—"
        L.append(
            f"| {p['date']} | ₹{p['close']:,.2f} | {d50_s} / {d200_s} | "
            f"`{p['sec_state']}` ({b50_s}) | F: {p['floor']} · C: {p['ceiling']} | Own {own_s} · Peers {pr_s} | {p['action_read']} |"
        )

    L += ["", "## 2. Big Institutional Volume & Forensics Bars (≥ 1.8× Normal Volume)"]
    if not tl["big_volume_bars"]:
        L.append("No high-volume (≥1.8×) institutional bars in this window.")
    else:
        L += ["| Date | Close (% Chg) | Vol × (Turnover) | CLV | Delivery % | vs 200D | Classification |", "|---|---:|---:|---:|---:|---:|---|"]
        for b in tl["big_volume_bars"]:
            dlv = f"{b['deliv_pct']:.0f}%" if b["deliv_pct"] is not None else "—"
            L.append(
                f"| {b['date']} | ₹{b['close']:,.2f} ({b['chg_pct']:+.1f}%) | {b['vol_x']:.1f}× (₹{b['turnover_cr'] or 0:,.1f} Cr) | "
                f"{b['clv']:.2f} | {dlv} | {b['d200_pct']:+.1f}% | **{b['tag']}** |"
            )

    L += ["", "## 3. Last 12-Session Microstructure Tape (Dry-Ups, Breakouts & Delivery %)"]
    L += ["| Date | Close (% Chg) | vs 50D / 200D | Vol × | CLV | Delivery % | Coil | 3M RS |", "|---|---:|---|---:|---:|---:|---:|---:|"]
    for r in tl["last_12_sessions"]:
        dlv = f"{r['deliv_pct']:.0f}%" if r["deliv_pct"] is not None else "—"
        rs_s = f"{r['rs3m_pct']:+.1f}%" if r["rs3m_pct"] is not None else "—"
        coil_s = f"{r['coil']:.2f}" if r["coil"] is not None else "—"
        L.append(
            f"| {r['date']} | ₹{r['close']:,.2f} ({r['chg_pct'] or 0:+.1f}%) | {r['d50_pct'] or 0:+.1f}% / {r['d200_pct'] or 0:+.1f}% | "
            f"{r['vol_x'] or 0:.2f}× | {r['clv'] or 0:.2f} | {dlv} | {coil_s} | {rs_s} |"
        )

    if tl["pit_quarters"]:
        L += ["", "## 4. Strict PIT Quarterly Earnings & Institutional Flows"]
        L += ["| Quarter (Known From) | Sales YoY | PAT YoY | OPM % | Promoters | FII+DII (QoQ Δ) | Retail Holders Δ |", "|---|---:|---:|---:|---:|---:|---:|"]
        for q in tl["pit_quarters"]:
            sy = f"{q['sales_yoy_pct']:+.1f}%" if q["sales_yoy_pct"] is not None else "—"
            py = f"{q['pat_yoy_pct']:+.1f}%" if q["pat_yoy_pct"] is not None else "—"
            opm = f"{q['opm_pct']:.1f}%" if q["opm_pct"] is not None else "—"
            pr = f"{q['promoters_pct']:.1f}%" if q["promoters_pct"] is not None else "—"
            fd = f"{q['fii_dii_pct']:.1f}% ({q['fii_dii_chg_q']:+.2f}pp)" if (q["fii_dii_pct"] is not None and q["fii_dii_chg_q"] is not None) else "—"
            hd = f"{q['holders_chg_pct']:+.1f}%" if q["holders_chg_pct"] is not None else "—"
            L.append(f"| {q['period']} ({q['known_from']}) | {sy} | {py} | {opm} | {pr} | {fd} | {hd} |")

    return "\n".join(L)
