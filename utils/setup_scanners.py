"""
Unified 5-Bucket Zero-Overlap Setup Scanners (`utils/setup_scanners.py`).
=========================================================================
Pure-Python engine (zero Streamlit) joining precomputed EOD tables (<150ms):
  - `df_screen` (Forensics v6 + live prices + MAs + RSI)
  - `data/winner_radar_latest.csv` (VolComp Tight Coil, Ignition Thrust, Dormant Leader, Delivery %, PIT PAT/FII+DII, Climax)
  - `data/pattern_flags_latest.csv` (50D/100D/200D Pullback & Exit-Watch situations)
  - `data/sub_industry_cycle_pulse.csv` (V3-Cycle Sector Weather)
  - `data/valuation_snapshot.csv` (Valuation v5 Rating + Expectations Gap)

Produces 5 clean, mutually-exclusive actionable buckets with one identical 10-column zero-jargon schema:
  1. fresh_breakouts   — 🚀 Fresh High-Delivery Breakouts
  2. tight_coils       — 🌀 Tight Spring Coils (Pre-Breakout)
  3. stage2_pullbacks  — 🎯 Stage-2 Floor & 50-DMA Pullbacks
  4. sleeping_leaders  — 🌅 Sleeping-Sector #1 Leaders
  5. warnings_exits    — 🚨 Climax & Exit Watch Warnings (supports My Book & Watchlist filter)
"""
from __future__ import annotations

import os
from typing import Iterable, Optional

import numpy as np
import pandas as pd


BUCKET_META = [
    ("fresh_breakouts", "🚀 Fresh High-Delivery Breakouts",
     "Stage-2 breakouts backed by real volume & institutional delivery in healthy sectors — ready for starter entries."),
    ("tight_coils", "🌀 Tight Spring Coils (Pre-Breakout)",
     "Daily swings quietly compressing near highs (VolComp ≤ 0.85 / Squeeze) — set Breakout Alerts before ignition."),
    ("stage2_pullbacks", "🎯 Stage-2 Floor & 50-DMA Pullbacks",
     "Healthy uptrends pulling back quietly into 50-DMA / floor support with Bull-Dip RSI (38–54)."),
    ("sleeping_leaders", "🌅 Sleeping-Sector #1 Leaders",
     "#1/#2 strongest stocks waking up inside out-of-favour sectors (early cycle rotation radar)."),
    ("warnings_exits", "🚨 Climax & Exit Watch Warnings",
     "Parabolic stretch / squat warnings, broken breakout anchors (VETO), or Cyclical/Compounder exit triggers."),
]


def _sec_badge(state: str, b50: float) -> str:
    st = str(state or "").upper()
    b_s = f" ({b50:.0f}% >50D)" if np.isfinite(b50) else ""
    if st == "CLEAN_STAGE2":
        return f"🟢 Strong{b_s}"
    if st == "SOFT_TRIM_50%":
        return f"🟡 Cooling{b_s}"
    if st == "HARD_EXIT":
        return f"🔴 Broken{b_s}"
    return f"⚪ Neutral{b_s}"


def _rsi_badge(rsi: float, d200: float) -> str:
    if not np.isfinite(rsi):
        return "—"
    bull = bool(np.isfinite(d200) and d200 >= -1.5)
    if bull:
        if rsi >= 82:
            return f"🚨 {rsi:.0f} Stretched"
        if rsi >= 60:
            return f"🔵 {rsi:.0f} Power"
        if 38 <= rsi <= 54:
            return f"🟢 {rsi:.0f} Bull Dip"
        if rsi < 38:
            return f"⚠️ {rsi:.0f} Crack"
        return f"⚪ {rsi:.0f}"
    else:
        if rsi >= 65:
            return f"🌅 {rsi:.0f} Shift"
        if rsi >= 52:
            return f"🔴 {rsi:.0f} Bear Cap"
        return f"⚪ {rsi:.0f} Weak"


def _fmt_vol_deliv(vx: float, dp: float) -> str:
    parts = []
    if np.isfinite(vx) and vx > 0:
        parts.append(f"{vx:.1f}×")
    if np.isfinite(dp) and dp > 0:
        parts.append(f"{dp:.0f}% Deliv")
    return " · ".join(parts) if parts else "—"


def _fmt_funda(pat_yoy: float, fii_dii: float, qtr_ei: bool, crowd: bool) -> str:
    parts = []
    if np.isfinite(pat_yoy):
        parts.append(f"PAT {pat_yoy:+.0f}%")
    if np.isfinite(fii_dii) and abs(fii_dii) >= 0.1:
        parts.append(f"Inst {fii_dii:+.1f}pp")
    if qtr_ei:
        parts.append("⭐EI")
    if crowd:
        parts.append("⚠️Crowd")
    return " · ".join(parts) if parts else "—"


def _clean_val(rat: str, gap: float) -> str:
    r = str(rat or "").strip()
    if not r or r == "nan":
        return "—"
    short = (r.replace("STRONG SELL/AVOID", "🔴 Strong Sell")
              .replace("SELL/AVOID", "🔴 Sell")
              .replace("STRONG BUY", "🟢 Strong Buy")
              .replace("EARLY TURNAROUND · WAIT STAGE-2", "🌅 Turnaround")
              .replace(" · INDICATIVE", ""))
    if short.startswith("HOLD (Trap:"):
        short = "⚠️ Hold (Trap)"
    elif short.startswith("BUY"):
        short = "🟢 Buy"
    elif short.startswith("ACCUMULATE"):
        short = "🟩 Accum"
    elif short.startswith("HOLD"):
        short = "⚪ Hold"
    elif short.startswith("REDUCE"):
        short = "🟧 Reduce"
    elif short.startswith("UNRATED"):
        short = "—"
    if np.isfinite(gap):
        return f"{short} ({gap:+.0f}pp)"
    return short


def build_setup_buckets(
    df_screen: Optional[pd.DataFrame] = None,
    *,
    root: str = ".",
    my_tickers: Optional[Iterable[str]] = None,
    warnings_only_mine: bool = False,
) -> dict[str, pd.DataFrame]:
    """Build all 5 mutually-exclusive setup buckets (<150ms from local precomputed data)."""
    wr_path = os.path.join(root, "data", "winner_radar_latest.csv")
    pf_path = os.path.join(root, "data", "pattern_flags_latest.csv")
    val_path = os.path.join(root, "data", "valuation_snapshot.csv")
    pulse_path = os.path.join(root, "data", "sub_industry_cycle_pulse.csv")

    wr = pd.read_csv(wr_path) if os.path.exists(wr_path) else pd.DataFrame()
    pf = pd.read_csv(pf_path) if os.path.exists(pf_path) else pd.DataFrame()
    val = pd.read_csv(val_path) if os.path.exists(val_path) else pd.DataFrame()
    pulse = pd.read_csv(pulse_path) if os.path.exists(pulse_path) else pd.DataFrame()

    # Build unified per-symbol frame starting from winner_radar (1,235 liquid stocks) + df_screen
    if not wr.empty:
        base = wr.copy()
        base["sym"] = base["symbol"].astype(str).str.replace(".NS", "", regex=False).str.upper()
    elif df_screen is not None and not df_screen.empty:
        base = pd.DataFrame({"sym": df_screen["ticker"].astype(str).str.replace(".NS", "", regex=False).str.upper()})
    else:
        return {k: pd.DataFrame() for k, _, _ in BUCKET_META}

    base = base.drop_duplicates(subset=["sym"], keep="first").set_index("sym")

    # Join Forensics & live price/RSI fields from df_screen
    if df_screen is not None and not df_screen.empty:
        sc = df_screen.copy()
        sc["sym"] = sc["ticker"].astype(str).str.replace(".NS", "", regex=False).str.upper()
        sc = sc.drop_duplicates(subset=["sym"], keep="last").set_index("sym")
        fx_cols = [c for c in ("price", "currentPrice", "fx_action", "fx_state", "fx_entry", "fx_stop",
                               "fx_stop_pct", "fx_rsi", "fx_bbp", "fx_shakeout", "fx_signature",
                               "fx_supply", "fx_shelf_top", "dist_50dma", "dist_200dma", "sector_granular")
                   if c in sc.columns]
        base = base.join(sc[fx_cols], how="outer", rsuffix="_scr")

    # Join pattern_flags sit_ids per symbol
    pf_map: dict[str, set[str]] = {}
    if not pf.empty and "ticker" in pf.columns and "sit_id" in pf.columns:
        for t_, s_ in zip(pf["ticker"].astype(str).str.replace(".NS", "", regex=False).str.upper(), pf["sit_id"].astype(str)):
            pf_map.setdefault(t_, set()).add(s_)

    # Join Valuation v5 snapshot
    if not val.empty and "ticker" in val.columns:
        v_sub = val[val["status"] == "OK"].copy()
        v_sub["sym"] = v_sub["ticker"].astype(str).str.upper()
        v_sub = v_sub.drop_duplicates(subset=["sym"], keep="last").set_index("sym")
        v_cols = [c for c in ("rating", "expectations_gap_pp", "trap_flags", "p50") if c in v_sub.columns]
        base = base.join(v_sub[v_cols], how="left", rsuffix="_val")

    # Fill V3-Cycle sector state if missing
    pulse_map = {}
    if not pulse.empty and "industry" in pulse.columns:
        for r in pulse.to_dict("records"):
            pulse_map[str(r["industry"])] = (str(r.get("v3_state", "")), float(r["b50"]) if pd.notna(r.get("b50")) else np.nan)

    my_set = {str(x).replace(".NS", "").replace(".BO", "").upper().strip() for x in (my_tickers or []) if x}

    buckets: dict[str, list[dict]] = {k: [] for k, _, _ in BUCKET_META}

    for sym, r in base.iterrows():
        px = r.get("price")
        if pd.isna(px):
            px = r.get("currentPrice")
        if pd.isna(px):
            px = r.get("signal_price")
        if pd.isna(px) or float(px) <= 0:
            continue
        px = float(px)

        sub_ind = str(r.get("sub_industry") or r.get("sector_granular") or "")
        v3_st = str(r.get("v3_state") or "")
        b50 = float(r["sector_b50"]) if ("sector_b50" in r and pd.notna(r["sector_b50"])) else np.nan
        if (not v3_st or v3_st == "nan") and sub_ind in pulse_map:
            v3_st, b50 = pulse_map[sub_ind]

        d50 = float(r["dist_50dma"]) if ("dist_50dma" in r and pd.notna(r["dist_50dma"])) else (
              float(r["dist_50dma_scr"]) if ("dist_50dma_scr" in r and pd.notna(r["dist_50dma_scr"])) else np.nan)
        d100 = float(r["dist_100dma"]) if ("dist_100dma" in r and pd.notna(r["dist_100dma"])) else np.nan
        d200 = float(r["dist_200dma"]) if ("dist_200dma" in r and pd.notna(r["dist_200dma"])) else (
               float(r["dist_200dma_scr"]) if ("dist_200dma_scr" in r and pd.notna(r["dist_200dma_scr"])) else np.nan)
        d52 = float(r["dist_52wh"]) if ("dist_52wh" in r and pd.notna(r["dist_52wh"])) else np.nan

        fx_act = str(r.get("fx_action") or "")
        fx_st = str(r.get("fx_state") or "")
        fx_sig = str(r.get("fx_signature") or "")
        fx_shk = bool(r.get("fx_shakeout")) if pd.notna(r.get("fx_shakeout", np.nan)) else False
        fx_rsi = float(r["fx_rsi"]) if ("fx_rsi" in r and pd.notna(r["fx_rsi"])) else np.nan
        fx_bbp = float(r["fx_bbp"]) if ("fx_bbp" in r and pd.notna(r["fx_bbp"])) else np.nan
        fx_entry = float(r["fx_entry"]) if ("fx_entry" in r and pd.notna(r["fx_entry"])) else np.nan
        fx_stop = float(r["fx_stop"]) if ("fx_stop" in r and pd.notna(r["fx_stop"])) else np.nan
        fx_stop_pct = float(r["fx_stop_pct"]) if ("fx_stop_pct" in r and pd.notna(r["fx_stop_pct"])) else np.nan

        vol_comp = bool(r.get("vol_comp")) if pd.notna(r.get("vol_comp", np.nan)) else False
        vc_rat = float(r["vol_comp_ratio"]) if ("vol_comp_ratio" in r and pd.notna(r["vol_comp_ratio"])) else np.nan
        ignition = bool(r.get("ignition_thrust")) if pd.notna(r.get("ignition_thrust", np.nan)) else False
        rs_126h = bool(r.get("rs_126h")) if pd.notna(r.get("rs_126h", np.nan)) else False
        dormant = bool(r.get("dormant_leader")) if pd.notna(r.get("dormant_leader", np.nan)) else False
        climax = bool(r.get("climax_warn")) if pd.notna(r.get("climax_warn", np.nan)) else False
        qtr_ei = bool(r.get("qtr_ei_48d")) if pd.notna(r.get("qtr_ei_48d", np.nan)) else False
        opm_tr = bool(r.get("opm_trough")) if pd.notna(r.get("opm_trough", np.nan)) else False
        cwip_inf = bool(r.get("cwip_inflect")) if pd.notna(r.get("cwip_inflect", np.nan)) else False
        crowd = bool(r.get("retail_crowd_warn")) if pd.notna(r.get("retail_crowd_warn", np.nan)) else False
        deliv = float(r["deliv_pct"]) if ("deliv_pct" in r and pd.notna(r["deliv_pct"])) else np.nan
        vol_x = float(r["vol_x"]) if ("vol_x" in r and pd.notna(r["vol_x"])) else np.nan
        pat_yoy = float(r["pat_yoy"]) if ("pat_yoy" in r and pd.notna(r["pat_yoy"])) else np.nan
        fii_dii = float(r["fii_dii_chg_q"]) if ("fii_dii_chg_q" in r and pd.notna(r["fii_dii_chg_q"])) else np.nan
        wscore = int(r["winner_score"]) if ("winner_score" in r and pd.notna(r["winner_score"])) else 0
        sits = pf_map.get(sym, set())

        val_rat = str(r.get("rating") or "")
        exp_gap = float(r["expectations_gap_pp"]) if ("expectations_gap_pp" in r and pd.notna(r["expectations_gap_pp"])) else np.nan
        is_mine = sym in my_set

        def _row(sig_txt: str, rank_val: float) -> dict:
            trig_s = f"₹{fx_entry:,.1f}" if np.isfinite(fx_entry) and fx_entry > 0 else f"₹{px:,.1f}"
            stop_s = (f"₹{fx_stop:,.1f} (-{fx_stop_pct:.1f}%)" if (np.isfinite(fx_stop) and np.isfinite(fx_stop_pct))
                      else f"₹{px * 0.92:,.1f} (~-8%)")
            return {
                "_rank": rank_val,
                "Symbol": f"⭐ {sym}" if is_mine else sym,
                "_sym": sym,
                "Price ₹": round(px, 2),
                "Setup Signal": sig_txt,
                "Sector Weather": _sec_badge(v3_st, b50),
                "RSI Zone": _rsi_badge(fx_rsi, d200),
                "Vol & Deliv %": _fmt_vol_deliv(vol_x, deliv),
                "Entry / Trigger ₹": trig_s,
                "Swing Stop": stop_s,
                "PIT PAT & Flows": _fmt_funda(pat_yoy, fii_dii, qtr_ei, crowd),
                "Valuation v5": _clean_val(val_rat, exp_gap),
            }

        # --- Bucket 5: Climax & Exit Watch Warnings (independent so you NEVER miss risk!) ---
        warn_reasons = []
        if climax or "climax_parabolic" in sits:
            warn_reasons.append("🚨 Parabolic Climax")
        if "exit_5d_100d" in sits:
            warn_reasons.append("🔴 5d < 100-DMA Exit")
        if "exit_3d_200d" in sits:
            warn_reasons.append("🔴 3d < 200-DMA Exit")
        if fx_st == "VETO":
            warn_reasons.append("⛔ Anchor Broken (VETO)")
        if v3_st == "HARD_EXIT" and np.isfinite(d50) and d50 <= -4.0 and is_mine:
            warn_reasons.append("🔴 Broken Sector + <50D")
        if warn_reasons and (not warnings_only_mine or is_mine):
            buckets["warnings_exits"].append(_row(" · ".join(warn_reasons[:2]), (100 if is_mine else 0) + len(warn_reasons) * 10 + wscore))

        # --- Mutually Exclusive Actionable Buckets 1 -> 4 ---
        if climax or fx_st == "VETO":
            continue

        # 1. Fresh High-Delivery Breakouts
        hi_deliv_ok = (np.isfinite(deliv) and deliv >= 45.0) or (fx_act == "BUY NOW" and (not np.isfinite(deliv) or deliv >= 32.0))
        if (fx_act == "BUY NOW" or ignition) and np.isfinite(d200) and d200 > 0 and (not np.isfinite(d50) or d50 >= -1.5) and v3_st != "HARD_EXIT" and hi_deliv_ok:
            tags = []
            if fx_act == "BUY NOW":
                tags.append("🟢 Forensics BUY NOW")
            if ignition:
                tags.append("⚡ High-Deliv Ignition")
            if rs_126h:
                tags.append("RS 6M High")
            buckets["fresh_breakouts"].append(_row(" · ".join(tags), wscore * 10 + (deliv if np.isfinite(deliv) else 40) + (20 if fx_act == "BUY NOW" else 0)))
            continue

        # 2. Tight Spring Coils (Pre-Breakout)
        coil_ok = (vol_comp and (rs_126h or (np.isfinite(d52) and d52 >= -18.0)) and (not np.isfinite(d100) or d100 > -2.0))
        trig_coil = (fx_act == "BUY ON TRIGGER" and ((np.isfinite(fx_bbp) and fx_bbp <= 25.0) or fx_sig == "ABSORPTION" or vol_comp))
        if (coil_ok or trig_coil) and np.isfinite(d200) and d200 > 0 and v3_st != "HARD_EXIT":
            tags = []
            if vol_comp:
                tags.append(f"🌀 Tight Coil ({vc_rat:.2f})" if np.isfinite(vc_rat) else "🌀 Tight Coil")
            if fx_act == "BUY ON TRIGGER":
                tags.append("⏳ Trigger Ready")
            if rs_126h:
                tags.append("RS Lead")
            if fx_sig == "ABSORPTION":
                tags.append("⭐ Quiet Pullback")
            buckets["tight_coils"].append(_row(" · ".join(tags), wscore * 10 + (25 if rs_126h else 0) + (15 if qtr_ei else 0) - (vc_rat * 10 if np.isfinite(vc_rat) else 8)))
            continue

        # 3. Stage-2 Floor & 50-DMA Pullbacks
        pb_sits = sits & {"dip_50d_0_3", "dip_50d_3_6", "dip_50d_6_10", "quiet_pullback_50d", "test_100d", "floor_test"}
        bull_dip_rsi = bool(np.isfinite(fx_rsi) and 38.0 <= fx_rsi <= 54.0 and np.isfinite(d50) and -7.0 <= d50 <= 2.0)
        if np.isfinite(d200) and d200 > 0 and v3_st != "HARD_EXIT" and (pb_sits or fx_shk or bull_dip_rsi):
            tags = []
            if fx_shk:
                tags.append("🪤 Shakeout Reclaim")
            if bull_dip_rsi:
                tags.append(f"🟢 Bull Dip RSI {fx_rsi:.0f}")
            if "quiet_pullback_50d" in pb_sits:
                tags.append("Quiet 50D Pullback")
            elif pb_sits:
                tags.append(next(iter(pb_sits)).replace("_", " ").title())
            buckets["stage2_pullbacks"].append(_row(" · ".join(tags[:2]), wscore * 10 + (25 if fx_shk else 0) + (20 if bull_dip_rsi else 0) + (15 if qtr_ei else 0)))
            continue

        # 4. Sleeping-Sector #1 Leaders
        if dormant or ("reclaim_200" in sits and (qtr_ei or opm_tr or cwip_inf)):
            tags = []
            if dormant:
                tags.append("🌅 Sleeping-Sector #1")
            if "reclaim_200" in sits:
                tags.append("First 200D Reclaim")
            if qtr_ei or opm_tr or cwip_inf:
                tags.append("Funda Inflection")
            buckets["sleeping_leaders"].append(_row(" · ".join(tags[:2]), wscore * 10 + (20 if dormant else 0) + (15 if qtr_ei else 0)))

    out: dict[str, pd.DataFrame] = {}
    for k, _, _ in BUCKET_META:
        rows = buckets[k]
        if not rows:
            out[k] = pd.DataFrame()
        else:
            df_b = pd.DataFrame(rows).sort_values("_rank", ascending=False).reset_index(drop=True)
            out[k] = df_b
    return out
