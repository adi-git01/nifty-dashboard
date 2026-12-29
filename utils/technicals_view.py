"""
🔬 Technicals tab -- chart-prompt v6 structural forensics for every stock.

Reads the fx_* columns the daily engine writes (utils/forensics.snapshot) and
ranks them by the backtested edge of their cell (analysis/
forensics_gate_study.csv). A single-stock deep dive re-runs the same logic
on fresh 2-year bars and prints the v6 report.
"""
from __future__ import annotations

import os
import re

import numpy as np
import pandas as pd
import streamlit as st

STUDY = "analysis/forensics_gate_study.csv"
ACTIONS = ["BUY NOW", "BUY ON TRIGGER", "WAIT", "WATCH"]
SUPPLY_LABEL = {"CLEAN AIR": "🌤️ Clean air", "INSIDE shelf": "🧱 In a shelf", "NEAR OVERHANG": "⛔ Overhang near",
                "FAR OVERHANG": "☁️ Overhang far", "NOT COMPUTED": ""}
STATE_LABEL = {"GO": "🟢 GO", "WAIT (running)": "⏳ WAIT (<5d)", "WAIT (40-80%)": "⏳ WAIT (40-80%)",
               "FADE": "🟠 FADE", "VETO": "🔴 VETO", "RECLAIMED": "🔄 Reclaimed", "NO ANCHOR": "⚪ No anchor",
               "MIXED anchor": "🟤 Mixed anchor", "BEAR anchor": "🟤 Bear anchor"}

SIGNAL_HELP = ("Technicals × valuation. Technical + = forensics BUY NOW (trend + GO volume anchor, no near overhang); "
               "technical − = below both the 50- and 200-day averages. BUY = technical + and valuation BUY/ACCUMULATE/"
               "HOLD. SELL = technical − and valuation HOLD/REDUCE/SELL, or valuation SELL with neutral technicals. "
               "A 🟠 weak valuation counts one notch less and a 🔴 unreliable one is ignored. Everything else HOLD: an expensive valuation downgrades a technical BUY to HOLD (momentum winners "
               "usually look expensive) and a cheap stock in a broken trend stays HOLD (no falling knives). Only the "
               "technical side is backtested; the valuation side is untested so far.")

HELP = """**How to read this (2016-26 backtest, median vs the typical stock, 3m / 6m):**
- **Gate 1** (above MA50 & MA200, within 15% of the 52w high) is the core: **+1.4 / +2.5 pp**.
- **🟢 GO** (biggest volume day of 60 sessions, held >= 80% of closes for 5+ days): +1.7 / +3.4.
- **⭐ Absorption** (down days on <= 0.8x median volume): GO + absorption **+3.2 / +5.4**, 12/12 years
  -- the best cell; strongest in 2021-26.
- **🪤 Shakeout** (broke MA50 / anchor low intraday, closed high on light volume): +2.1 / +4.8.
- **⛔ Overhang near** (trapped volume shelf within 1.5 ATR above): lags 1-3 months -> *BUY ON TRIGGER* =
  wait for a close above the shelf top.
- **Distribution** is shown but is **not** a warning (it did as well as Gate 1). RSI > 70 is not a negative.
- **T1 (2R)** is a reference level only: exiting at 2R halved per-trade returns. Stops > 10% -> half size.
- Event-study medians, not a portfolio: preferring breakouts did not beat the engine's 6-month RS ranking.
  Use this for your own picks and timing. Full write-up: analysis/FORENSICS_VERDICT.md."""


@st.cache_data(ttl=3600)
def _edges() -> dict:
    if not os.path.exists(STUDY):
        return {}
    t = pd.read_csv(STUDY)
    return {r["case"]: (r.get("3mo vsTypical"), r.get("6mo vsTypical"), r.get("yrs 3mo>0")) for r in t.to_dict("records")}


def _as_bool(x) -> bool:
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return False
    return str(x).strip().lower() in ("true", "1", "yes")


def _cell(row) -> str:
    """Most specific backtested cell for this row."""
    if not _as_bool(row.get("fx_gate1")):
        return ""
    s, sup, sig = row.get("fx_state"), row.get("fx_supply"), row.get("fx_signature")
    if s == "GO":
        if sig == "ABSORPTION" and sup != "NEAR OVERHANG":
            return "BUY NOW + absorption"
        if _as_bool(row.get("fx_shakeout")):
            return "v6 GO + shakeout (v6-only probe)"
        return "BUY ON TRIGGER (GO + near overhang)" if sup == "NEAR OVERHANG" else "BUY NOW (GO, no near overhang)"
    return s if isinstance(s, str) else ""


def _history_mode(ticker: str, source: str | None = None) -> pd.DataFrame:
    from utils.yf_safe import safe_history
    from utils.fast_data_engine import _sanitize_price_bars
    h = safe_history(ticker, period="2y", source=source)
    if h is None or h.empty:
        return pd.DataFrame()
    h = h.copy()
    if getattr(h.index, "tz", None) is not None:
        h.index = h.index.tz_localize(None)
    h = _sanitize_price_bars(h)
    try:
        from utils import nse_prices
        is_nse = (source != "yahoo") and (str(ticker).endswith(".NS") or str(ticker).startswith("^")) and nse_prices.is_current()
        h.attrs["source"] = "NSE Bhavcopy daily" if is_nse else ("Yahoo Finance live" if source == "yahoo" else "Yahoo Finance daily")
    except Exception:
        pass
    return h


@st.cache_data(ttl=900, max_entries=12, show_spinner=False)
def _history(ticker: str) -> pd.DataFrame:
    return _history_mode(ticker, None)


@st.cache_data(ttl=900, max_entries=12, show_spinner=False)
def _history_live(ticker: str) -> pd.DataFrame:
    return _history_mode(ticker, "yahoo")


def _cockpit_my_nav(df: pd.DataFrame) -> float:
    try:
        from utils import positions as pos
        summary = pos.get_summary(df)
        nav = float(summary.get("current_value") or summary.get("total_invested") or 0)
        if nav >= 10_000:
            return round(nav, -2)
    except Exception:
        pass
    return 1_000_000.0


def _cockpit_my_tickers() -> list[str]:
    try:
        from utils import positions as pos
        return [
            str(p.get("ticker", "")).replace(".NS", "").replace(".BO", "").upper()
            for p in pos.get_all_positions()
            if p.get("status") in ("active", "watching") and p.get("ticker")
        ]
    except Exception:
        return []


def render_cockpit_inline(
    ticker: str,
    df: pd.DataFrame | None = None,
    *,
    months: int = 6,
    lookback_days: int = 120,
    asof: str | None = None,
    compact: bool = False,
    key_prefix: str = "ck",
    precomputed_ck: dict | None = None,
    show_mismatch: bool = True,
):
    """
    Reusable Single-Stock Technical Cockpit renderer (shared by Technical Cockpit Tab 1
    and Stock Report Tab 2 so Verdict, 3-Pane Chart, and 4-Level Stops match 100%).
    """
    from utils import forensics_chart as FC
    from utils import technical_cockpit as TC
    from utils import pattern_lab_ui as PLU
    from utils import positions as pos

    sym_clean = str(ticker).replace(".NS", "").replace(".BO", "").upper().strip()
    known = set(df["ticker"]) if (df is not None and not df.empty and "ticker" in df.columns) else set()
    mine = _holding(f"{sym_clean}.NS", known) or _holding(sym_clean, known)
    held_px = float(mine["entry_price"]) if (mine and mine.get("entry_price")) else None
    held_dt = str(mine["entry_date"])[:10] if (mine and mine.get("entry_date")) else None

    default_cap = _cockpit_my_nav(df) if df is not None else 1_000_000.0
    cap_val = float(st.session_state.get(f"{key_prefix}_cap", default_cap))
    risk_pct = float(st.session_state.get(f"{key_prefix}_rpct", 1.0))
    max_pos = int(st.session_state.get(f"{key_prefix}_mpos", 15))

    if precomputed_ck is not None:
        ck = precomputed_ck
    else:
        with st.spinner(f"Building Technical Cockpit for {sym_clean}…"):
            ck = TC.build_cockpit(
                sym_clean,
                lookback_days=lookback_days,
                asof=asof,
                held_price=held_px,
                held_date=held_dt,
                capital=cap_val,
                risk_pct=risk_pct,
                max_pos=max_pos,
            )
    if "error" in ck:
        st.error(ck["error"])
        return None

    v = ck["verdict"]
    lad = ck["ladder"]
    sz = ck["sizing"]
    story = ck["story"]
    reg = story.get("latest_regime") or {}
    sr_piv = (ck.get("sr_map") or {}).get("sr_pivot") or {}
    peers = story.get("latest_peers") or {}
    deliv = ck.get("delivery") or {}
    rsi_i = ck.get("rsi") or {}
    adx_i = ck.get("adx") or {}
    coil_i = ck.get("coil") or {}
    rs_i = ck.get("rs") or {}

    # ---- Zone 1: Single Unified Trade Decision Card ----
    hl = v["headline"]
    box_fn = (st.success if hl.startswith(("🟢", "✅")) else
              st.error if hl.startswith(("🔴", "🚨")) else
              st.info if hl.startswith(("🎯", "🚀")) else st.warning)
    held_tag = f" · 💼 Held @ ₹{held_px:,.1f} ({(ck['close']/held_px - 1)*100:+.1f}%)" if held_px else ""
    blind_tag = f" · 🕵️ BLIND REPLAY AS OF {ck['asof']}" if ck.get("is_blind") else ""
    box_fn(
        f"### {sym_clean} (₹{ck['close']:,.2f}){held_tag}{blind_tag}\n"
        f"**{hl}**\n\n"
        f"- **If NOT holding:** {v['if_not_holding']}\n"
        f"- **If HOLDING:** {v['if_holding']}"
    )
    for conf_msg in v.get("conflicts") or []:
        st.caption(conf_msg)

    # ---- 6 Zero-Jargon Context Tiles ----
    tcols = st.columns(6)
    sec_st = str(reg.get("sec_state") or "Unknown")
    sec_b50 = reg.get("sec_b50_pct")
    sec_lbl = ("🟢 Strong" if sec_st == "CLEAN_STAGE2" else "🟡 Cooling" if sec_st == "SOFT_TRIM_50%" else "🔴 Broken" if sec_st == "HARD_EXIT" else sec_st)
    tcols[0].metric("Sector Weather", sec_lbl, f"{reg.get('sub_industry', '')} · {sec_b50:.0f}% >50D" if sec_b50 is not None else reg.get("sub_industry", ""), delta_color="off")
    d50_s = f"{ck['d50_pct']:+.1f}% vs 50D" if ck.get("d50_pct") is not None else "n/a"
    d200_s = f"{ck['d200_pct']:+.1f}% vs 200D" if ck.get("d200_pct") is not None else "n/a"
    tcols[1].metric("Trend Stage", "✅ Stage-2" if ck["stage2"] else "⛔ Weak/Base", f"{d50_s} · {d200_s}", delta_color="off")
    sup = sr_piv.get("nearest_support")
    tcols[2].metric("Floor Reliability", sr_piv.get("respect_badge", "n/a").split(" (")[0],
                    f"Floor ₹{sup['level']:,.1f} ({sup['touches']}×)" if sup else "No nearby floor", delta_color="off")
    if peers.get("n_twins") and peers.get("med_3m_pct") is not None:
        tcols[3].metric("9Y Peer 3M Odds", f"{peers['med_3m_pct']:+.1f}% med",
                        f"{peers.get('hit_3m_pct', 0):.0f}% Up (n={peers['n_twins']})", delta_color="off")
    else:
        tcols[3].metric("9Y Peer 3M Odds", "—", "Small sample", delta_color="off")
    dp_s = f"{deliv['deliv_pct']:.0f}% Deliv" if deliv.get("deliv_pct") is not None and np.isfinite(deliv["deliv_pct"]) else "Deliv n/a"
    vx_s = f"{deliv['vol_x']:.1f}× vol" if deliv.get("vol_x") is not None and np.isfinite(deliv["vol_x"]) else ""
    tcols[4].metric("Volume & Coil", coil_i.get("label", "Normal").split(" (")[0], f"{vx_s} · {dp_s}", delta_color="off")
    tcols[5].metric("Momentum (RSI / RS)", rsi_i.get("badge", "—").split(" · ")[0],
                    f"{rsi_i.get('badge', '').split(' · ')[-1]} · {rs_i.get('state', '')}", delta_color="off")

    # ---- Compact 5-Metric Valuation v5 Snapshot Card (1-click jump to Full Monte Carlo Lab!) ----
    if not compact and not asof:
        vr = ck.get("valuation") or {}
        if vr.get("status") == "OK":
            from utils import valuation_radar as VR
            vc_hdr, vc_btn = st.columns([3.5, 1.5])
            vc_hdr.markdown("##### 💰 Valuation v5.0 Snapshot *(Damodaran ROIC + Capital-Cycle + Expectations)*")
            if vc_btn.button("💰 Open Full Valuation Deep Dive →", key=f"{key_prefix}_open_vallab_{sym_clean}", type="primary", use_container_width=True):
                st.session_state["val_lab_ticker"] = sym_clean
                st.session_state["tv_next_view"] = "💰 Valuation Lab"
                st.session_state["nav_page"] = "🔬 Technical & Valuation Cockpit"
                st.rerun()
            vm = st.columns(5)
            v_rat = str(vr.get("rating") or "—")
            v_q = f"{vr.get('q_icon', '')} {vr.get('q_grade', '')} · {vr.get('uncertainty', '')}".strip(" ·")
            vm[0].metric("Valuation Verdict", v_rat if len(v_rat) <= 24 else v_rat[:23] + "…", v_q, delta_color="off")
            p10, p50, p90 = vr.get("p10"), vr.get("p50"), vr.get("p90")
            if p50 is not None and np.isfinite(float(p50)):
                up50 = (float(p50) / ck["close"] - 1.0) * 100.0
                vm[1].metric("Fair Band (P50)", f"₹{float(p50):,.0f} ({up50:+.0f}%)",
                             f"Bear ₹{float(p10):,.0f} · Bull ₹{float(p90):,.0f}" if (p10 is not None and p90 is not None) else "", delta_color="off")
            else:
                vm[1].metric("Fair Band (P50)", "—", delta_color="off")
            imp_m, del_m, gap_m = vr.get("implied_metric"), vr.get("delivered_metric"), vr.get("expectations_gap_pp")
            if imp_m is not None and np.isfinite(float(imp_m)):
                vm[2].metric(f"Prices In ({vr.get('exp_metric_kind', '5Y g')})", f"{float(imp_m):.1f}%",
                             f"Delivered {float(del_m):.0f}% ({float(gap_m):+.0f}pp)" if (del_m is not None and gap_m is not None) else "", delta_color="off")
            else:
                vm[2].metric("Market Prices In", "—", delta_color="off")
            roic_v, wacc_v = vr.get("roic_op"), vr.get("wacc")
            if roic_v is not None and np.isfinite(float(roic_v)):
                vm[3].metric("Operating ROIC", f"{float(roic_v):.1f}%",
                             f"vs WACC {float(wacc_v):.1f}%" if (wacc_v is not None and np.isfinite(float(wacc_v))) else "", delta_color="off")
            else:
                vm[3].metric("Operating ROIC", "—", f"Track: {vr.get('identity', '')}", delta_color="off")
            trk_lbl = VR.TRACK_LABELS.get(str(vr.get("track") or ""), str(vr.get("track") or vr.get("identity") or "—"))
            traps_s = str(vr.get("trap_flags") or "").strip()
            rer_s = str(vr.get("rerate_flags") or "").strip()
            sub_pill = (f"🚨 Trap: {traps_s.split(';')[0].replace('_', ' ').title()}" if traps_s
                        else (f"✅ {rer_s.split(';')[0].replace('_', ' ').title()}" if rer_s else "✅ Zero Traps"))
            vm[4].metric("Track & Guardrail", trk_lbl, sub_pill, delta_color="off")
        else:
            _v1, _v2 = st.columns([3.5, 1.5])
            _v1.caption(f"💰 Valuation v5 snapshot: `{vr.get('status', 'Run live')}` — {vr.get('reason', 'click button to compute live Monte Carlo')}")
            if _v2.button("💰 Open Full Valuation Deep Dive →", key=f"{key_prefix}_open_vallab_{sym_clean}", use_container_width=True):
                st.session_state["val_lab_ticker"] = sym_clean
                st.session_state["tv_next_view"] = "💰 Valuation Lab"
                st.session_state["nav_page"] = "🔬 Technical & Valuation Cockpit"
                st.rerun()

    # ---- Unified 4-Level Execution Ladder + Inline Position Sizer ----
    if not compact:
        lc, sc = st.columns([1.25, 1.0])
        with lc:
            st.markdown("##### 🎯 Unified 4-Level Execution Ladder (Single Source of Truth)")
            lad_df = pd.DataFrame([
                {"Level": "🟢 Breakout Trigger", "Price ₹": f"₹{lad['breakout_trigger']:,.2f}",
                 "Distance / Rule": f"{(lad['breakout_trigger']/ck['close'] - 1)*100:+.1f}% above CMP · Close above wall"},
                {"Level": "🎯 Calm Pullback Zone", "Price ₹": lad["pullback_label"],
                 "Distance / Rule": "Stage-2 Bull-Dip RSI (40–50) entry zone"},
                {"Level": "🔴 Swing Stop (Tactical)", "Price ₹": f"₹{lad['swing_stop']:,.2f}",
                 "Distance / Rule": f"-{lad['stop_risk_pct']:.1f}% ({lad['stop_atr_mult']:.1f}× ATR · Respect-calibrated)"},
                {"Level": "🛡️ Disaster GTT & Core Exit", "Price ₹": f"₹{lad['disaster_gtt']:,.2f}",
                 "Distance / Rule": f"{lad['archetype']}: {lad['core_exit_rule']} ({lad['core_exit_label']})"},
            ])
            st.dataframe(lad_df, hide_index=True, use_container_width=True)
        with sc:
            st.markdown("##### 📐 Inline Position Sizer & Execution Actions")
            s1, s2, s3 = st.columns(3)
            s1.number_input("Capital ₹", min_value=50_000.0, value=cap_val, step=50_000.0, key=f"{key_prefix}_cap")
            s2.number_input("Risk %", min_value=0.25, max_value=3.0, value=risk_pct, step=0.25, key=f"{key_prefix}_rpct")
            s3.number_input("Max Slots", min_value=5, max_value=30, value=max_pos, step=1, key=f"{key_prefix}_mpos")
            st.info(
                f"**Buy Size:** `{sz['shares']:,} shares` (₹{sz['order_value']:,.0f}) · "
                f"**Risk at Swing Stop:** ₹{sz['risk_rs']:,.0f} · **Cap:** {sz['sized_by']}"
            )
            b1, b2, b3 = st.columns(3)
            if b1.button("🧾 Order Card", key=f"{key_prefix}_oc_{sym_clean}", use_container_width=True):
                st.session_state["prefill_order_card"] = {
                    "ticker": f"{sym_clean}.NS",
                    "trigger": lad["breakout_trigger"],
                    "stop": lad["swing_stop"],
                    "disaster_gtt": lad["disaster_gtt"],
                    "shares": sz["shares"],
                    "notes": f"Cockpit: {hl}",
                }
                st.session_state["nav_page"] = "📊 Return Tracker"
                st.rerun()
            if mine:
                if b2.button("📒 Sync Stop", key=f"{key_prefix}_sync_{sym_clean}", use_container_width=True):
                    pos.update_position(mine["ticker"], stop_loss=lad["swing_stop"])
                    st.session_state["book_ver"] = st.session_state.get("book_ver", 0) + 1
                    st.toast(f"Updated {sym_clean} stop in My Book -> ₹{lad['swing_stop']:,.2f}", icon="📒")
            else:
                if b2.button("⭐ Watchlist", key=f"{key_prefix}_wl_{sym_clean}", use_container_width=True):
                    try:
                        pos.add_position(f"{sym_clean}.NS", entry_price=ck["close"], stop_loss=lad["swing_stop"],
                                         target=round(ck["close"] * 1.25, 2), notes=f"Cockpit: {hl}", status="watching")
                        st.toast(f"Added {sym_clean} to Watchlist", icon="⭐")
                    except Exception:
                        st.toast(f"{sym_clean} already tracked", icon="ℹ️")
            if b3.button("📋 Stock Report", key=f"{key_prefix}_sr_{sym_clean}", use_container_width=True):
                st.session_state["report_ticker"] = f"{sym_clean}.NS"
                st.session_state["nav_page"] = "📋 Stock Report"
                st.rerun()

            # 1-Click Execution Ladder Alert Watch (disabled during Blind Replay so historical levels never arm live!)
            if not asof:
                try:
                    from utils import ladder_alerts as _la
                    _orig_tk_raw = str(ticker or "").strip().upper()
                    _la_tk = _orig_tk_raw if _orig_tk_raw.endswith((".NS", ".BO")) else f"{sym_clean}.NS"
                    _existing_la = next((a for a in _la.load_ladder_alerts() if a.get("symbol") == sym_clean), None)
                    _la_lbl = "🔔 Update Ladder Alert" if _existing_la else "🔔 Watch Ladder Alerts"
                    _la_help = (
                        "Saves Breakout Trigger, Pullback Zone (if active), Swing Stop, Disaster GTT & Core Exit rule "
                        "to Alert Watch. GitHub Actions EOD sends Telegram alerts whenever any level hits!"
                    )
                    if st.button(_la_lbl, key=f"{key_prefix}_la_{sym_clean}",
                                 type="secondary" if _existing_la else "primary",
                                 use_container_width=True, help=_la_help):
                        _rec = _la.add_or_update_ladder_alert(_la_tk, ck, notes=hl)
                        st.toast(f"Armed {sym_clean} ladder alert: {_la.format_armed_summary(_rec)}", icon="🔔")
                        st.rerun()
                    if _existing_la:
                        _nf = len(_existing_la.get("fired_levels") or {})
                        _f_tag = f" · 🚨 {_nf} hit" if _nf else " · 🟢 Armed"
                        st.caption(f"🔔 **Watching:** {_la.format_armed_summary(_existing_la)}{_f_tag}")
                except Exception as _la_e:
                    st.caption(f"Ladder alerts unavailable ({type(_la_e).__name__}).")
            else:
                st.caption("🕵️ Alert watch disabled during Blind Replay mode.")

    # ---- Zone 2: Interactive 3-Pane Institutional Master Chart ----
    ct1, ct2, ct3, ct4 = st.columns([1.2, 1.2, 1.2, 2.4])
    show_ma = ct1.checkbox("Show 20D/100D", value=True, key=f"{key_prefix}_ma_{sym_clean}")
    show_sup = ct2.checkbox("Show Trapped Supply", value=True, key=f"{key_prefix}_sup_{sym_clean}")
    show_sr = ct3.checkbox("Show S/R Floors", value=True, key=f"{key_prefix}_srfloor_{sym_clean}")
    ct4.caption(f"{adx_i.get('label', '')} · {rs_i.get('label', '')}")

    fig = FC.cockpit_chart(ck, months=months, show_ma_extra=show_ma, show_supply=show_sup, show_sr=show_sr)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False},
                    key=f"{key_prefix}_master_{sym_clean}")

    if compact:
        if st.button(f"🎛️ Open Full Technical & Valuation Cockpit for {sym_clean}", key=f"{key_prefix}_openfull_{sym_clean}"):
            st.session_state["cockpit_ticker"] = sym_clean
            st.session_state["tv_next_view"] = "🎛️ Single-Stock Cockpit"
            st.session_state["nav_page"] = "🔬 Technical & Valuation Cockpit"
            st.rerun()
        return ck

    # ---- Zone 2B: Business-Chart Mismatch & 6 Industry-Native Levers (Instant Layer 1 + 1-Click Concall AI) ----
    if show_mismatch and not asof:
        try:
            from utils import business_levers as _bl_ck, expert_council as _ec_ck
            qp = _bl_ck.build_cockpit_mismatch_fast(ck, df=df)
            st.markdown(f"#### ⚙️ Business-Chart Mismatch & 6 Levers — **{sym_clean}**")
            mm_fn = {"error": st.error, "warning": st.warning, "success": st.success}.get(qp.get("mismatch_tone"), st.info)
            mm_fn(f"**\"{qp['mismatch_tag']}\"**  \n\n{qp['mismatch_p1']}  \n\n{qp['mismatch_p2']}")

            # 1-Click Live Concall + Google Search 6-Lever Scorecard (produces exact 450-700w gold-standard brief!)
            prov_keys = ["opencode_go", "opencode", "gemini", "deepseek", "custom"]
            pref_prov, pref_model = _ec_ck.preferred_llm_default()
            def_prov = pref_prov if pref_prov in prov_keys else "opencode_go"
            ck_p_key = f"{key_prefix}_bl_prov"
            if ck_p_key not in st.session_state or st.session_state[ck_p_key] not in prov_keys:
                st.session_state[ck_p_key] = def_prov

            bc1, bc2, bc3 = st.columns([2.2, 1.2, 1.2])
            sel_prov = st.session_state[ck_p_key]
            pspec = _ec_ck.LLM_PROVIDERS[sel_prov]
            _def_ck_m = pref_model if sel_prov == pref_prov else pspec["default_model"]
            sel_model = st.session_state.get(f"{key_prefix}_bl_model_{sel_prov}") or _def_ck_m
            use_web_ck = bc2.checkbox("📄 BSE Concall + 🌐 Web", value=True, key=f"{key_prefix}_bl_web_{sym_clean}")
            _today_ck = _ec_ck._ist_today_str()
            _ck_task = f"business_levers_{'web' if use_web_ck else 'noweb'}"
            shared_ai_key = f"bl_ai_shared::{sym_clean}::{_today_ck}::{sel_prov}::{sel_model}::{bool(use_web_ck)}"
            # Check same-day disk cache populated by Stock Report or prior Cockpit run
            if shared_ai_key not in st.session_state:
                _disk_ck = _ec_ck.load_daily_llm_cache(_ck_task, sym_clean, sel_prov, sel_model, day=_today_ck)
                if _disk_ck:
                    st.session_state[shared_ai_key] = _disk_ck
            run_ck_bl = bc1.button(
                f"🔎 Generate Live 6-Lever Concall Mismatch ({pspec['label']} · {sel_model})",
                key=f"{key_prefix}_run_bl_{sym_clean}",
                type="primary",
                use_container_width=True,
                help="Downloads latest BSE Concall PDF + India News + Google Search and produces the exact 450–700 word Business-Chart Mismatch & 3-column 6-Lever Scorecard.",
            )
            with bc3.popover("⚙️ LLM Settings", use_container_width=True):
                sel_prov = st.selectbox("Provider", prov_keys, key=ck_p_key,
                                        format_func=lambda k: _ec_ck.LLM_PROVIDERS[k]["label"])
                pspec = _ec_ck.LLM_PROVIDERS[sel_prov]
                ck_live_k = f"sr_live_models_{sel_prov}"
                ck_auto = _ec_ck.get_live_models(sel_prov) if sel_prov in ("opencode_go", "opencode") else list(pspec["models"])
                ck_models = list(dict.fromkeys(list(st.session_state.get(ck_live_k) or []) + ck_auto + list(pspec["models"])))
                _ck_m_key = f"{key_prefix}_bl_model_{sel_prov}"
                _ck_m_def = pref_model if sel_prov == pref_prov else pspec["default_model"]
                if _ck_m_key not in st.session_state and _ck_m_def in ck_models:
                    st.session_state[_ck_m_key] = _ck_m_def
                sel_model = st.selectbox("Model", ck_models, key=_ck_m_key)
                ck_api_key = st.text_input("API Key (optional if in secrets)", type="password",
                                           key=f"{key_prefix}_bl_key_{sel_prov}").strip() or None
                if sel_prov in ("opencode_go", "opencode", "deepseek", "custom"):
                    if st.button("🔄 Fetch Live Models", key=f"{key_prefix}_bl_fetch_{sel_prov}", use_container_width=True):
                        try:
                            _lids = _ec_ck.get_live_models(sel_prov, api_key=ck_api_key, force_refresh=True)
                            if _lids:
                                st.session_state[ck_live_k] = _lids
                                st.toast(f"Loaded {len(_lids)} live models", icon="✅")
                                st.rerun()
                            else:
                                st.warning("Endpoint returned an empty model list.")
                        except Exception as _fe:
                            st.warning(f"Fetch failed: {_fe}")
            ck_api_key = st.session_state.get(f"{key_prefix}_bl_key_{sel_prov}", "").strip() or None
            # Re-compute exact cache key after popover selection
            _ck_task = f"business_levers_{'web' if use_web_ck else 'noweb'}"
            shared_ai_key = f"bl_ai_shared::{sym_clean}::{_today_ck}::{sel_prov}::{sel_model}::{bool(use_web_ck)}"
            if shared_ai_key not in st.session_state:
                _disk_ck = _ec_ck.load_daily_llm_cache(_ck_task, sym_clean, sel_prov, sel_model, day=_today_ck)
                if _disk_ck:
                    st.session_state[shared_ai_key] = _disk_ck

            if run_ck_bl:
                with st.spinner(f"Mining BSE concall & generating 6-Lever Business-Chart Mismatch for {sym_clean}…"):
                    try:
                        _ck_ai_res = _bl_ck.run_cockpit_mismatch_ai(
                            ck, df=df, provider=sel_prov, api_key=ck_api_key, model=sel_model,
                            enable_web_search=bool(use_web_ck),
                        )
                        st.session_state[shared_ai_key] = _ck_ai_res
                        _ec_ck.save_daily_llm_cache(_ck_task, sym_clean, sel_prov, sel_model, _ck_ai_res, day=_today_ck)
                    except Exception as exc:
                        st.error(f"Live 6-Lever Concall AI failed ({exc}). Click ⚙️ LLM Settings to check provider/key.")

            if shared_ai_key in st.session_state:
                ai_r = st.session_state[shared_ai_key]
                el_s = f" · {ai_r['elapsed_sec']}s" if ai_r.get("elapsed_sec") else ""
                with st.container(border=True):
                    st.caption(f"✨ **Live Grounded Business-Chart Mismatch & 6-Lever Brief** ({ai_r.get('provider')} · {ai_r.get('model')}{el_s})")
                    st.markdown(ai_r["markdown"])
                    srcs = ai_r.get("sources") or []
                    if srcs:
                        st.caption("**Primary Filings & Sources:** " + " · ".join(f"[{s['title']}]({s['url']})" for s in srcs[:6]))
                    st.download_button(
                        f"⬇️ Download {sym_clean} 6-Lever Mismatch (.md)",
                        ai_r["markdown"],
                        file_name=f"{sym_clean}_business_chart_mismatch.md",
                        mime="text/markdown",
                        key=f"{key_prefix}_bl_dl_{sym_clean}",
                    )
            else:
                with st.expander(f"📊 Instant 6-Lever Telemetry Scorecard (Layer 1 — Click button above for full BSE Concall & Volume Forensics)", expanded=True):
                    st.dataframe(pd.DataFrame(qp["levers_3col"]), hide_index=True, use_container_width=True)
        except Exception as _e_bl:
            st.caption(f"Business-Chart Mismatch card skipped ({type(_e_bl).__name__}).")

    # ---- Zone 3: 4-Month Story, 12-Session Tape, Own vs 9Y Peers, PIT Earnings & Valuation v5 ----
    st.markdown("#### 🎞️ 4-Month Story-of-the-Tape & Institutional Footprints")
    phases = story.get("phases") or []
    if phases:
        ph_df = pd.DataFrame([{
            "Date": p["date"],
            "Price ₹": f"₹{p['close']:,.1f}",
            "vs 50D / 200D": f"{p['d50_pct']:+.1f}% / {p['d200_pct']:+.1f}%" if (p.get("d50_pct") is not None and p.get("d200_pct") is not None) else "—",
            "Sector Weather": f"{p.get('sec_state', '—')} ({p['sec_b50_pct']:.0f}%)" if p.get("sec_b50_pct") is not None else p.get("sec_state", "—"),
            "Floor": p.get("floor") or "None",
            "Ceiling": p.get("ceiling") or "Blue Sky",
            "9Y Peers 3M": f"{p['peer_3m_pct']:+.1f}% ({p['peer_hit_pct']:.0f}% up)" if (p.get("peer_3m_pct") is not None and p.get("peer_hit_pct") is not None) else "—",
            "Phase Read": p.get("action_read", "—"),
        } for p in phases])
        st.dataframe(ph_df, hide_index=True, use_container_width=True)

    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown("**Big Institutional Volume Bars (≥1.8×)**")
        bb = story.get("big_volume_bars") or []
        if bb:
            bb_df = pd.DataFrame([{
                "Date": b["date"],
                "Price": f"₹{b['close']:,.1f}",
                "% Chg": f"{b['chg_pct']:+.1f}%",
                "Vol ×": f"{b['vol_x']:.1f}×",
                "Close": "Top" if (b.get("clv") or 0) >= 0.65 else ("Low" if (b.get("clv") or 0) <= 0.35 else "Mid"),
                "Deliv %": f"{b['deliv_pct']:.0f}%" if b.get("deliv_pct") is not None else "—",
                "Signal": b["tag"],
            } for b in bb[-10:]])
            st.dataframe(bb_df, hide_index=True, use_container_width=True)
        else:
            st.caption("No ≥1.8× volume bars in this window.")
    with c_right:
        st.markdown("**Last 12-Session Delivery & Coil Tape**")
        t12 = story.get("last_12_sessions") or []
        if t12:
            t12_df = pd.DataFrame([{
                "Date": r_["date"],
                "Price": f"₹{r_['close']:,.1f}",
                "% Chg": f"{r_['chg_pct']:+.1f}%" if r_.get("chg_pct") is not None else "—",
                "vs 50D": f"{r_['d50_pct']:+.1f}%" if r_.get("d50_pct") is not None else "—",
                "Vol ×": f"{r_['vol_x']:.1f}×" if r_.get("vol_x") is not None else "—",
                "Deliv %": f"{r_['deliv_pct']:.0f}%" if r_.get("deliv_pct") is not None else "—",
                "Close": "Top" if (r_.get("clv") or 0) >= 0.65 else ("Low" if (r_.get("clv") or 0) <= 0.35 else "Mid"),
                "Coil": f"🌀 Tight ({r_['coil']:.2f})" if (r_.get("coil") is not None and r_["coil"] <= 0.85) else (f"{r_['coil']:.2f}" if r_.get("coil") is not None else "—"),
            } for r_ in t12])
            st.dataframe(t12_df, hide_index=True, use_container_width=True)
        else:
            st.caption("No recent session tape available.")

    # Own Past vs 9Y Peer Stocks + PIT Earnings + "I'm Wrong If..."
    with st.expander("🧬 Historical Proof (Own Past vs. 9Y Peer Stocks) & PIT Quarterly Earnings", expanded=True):
        own_sum = story.get("latest_own") or {}
        p1, p2 = st.columns(2)
        with p1:
            st.markdown("**Own-Stock Past Matches**")
            if own_sum.get("n"):
                m3 = own_sum.get("med_fwd63")
                m6 = own_sum.get("med_fwd126")
                h3 = own_sum.get("hit63")
                st.write(
                    f"Matches: **{own_sum['n']}** · 3M Med: **{f'{m3*100:+.1f}%' if m3 is not None else '—'}** · "
                    f"6M Med: **{f'{m6*100:+.1f}%' if m6 is not None else '—'}** · "
                    f"Hit Rate: **{f'{h3*100:.0f}%' if h3 is not None else '—'}**"
                )
                if own_sum.get("hindsight_caveat"):
                    st.warning("⚠️ Own past is flattered by a multi-year re-rating — trust 9Y Peer Odds more.")
            elif phases and phases[-1].get("own_n"):
                _o3m = phases[-1].get("own_3m_pct")
                st.write(f"Matches: **{phases[-1]['own_n']}** · 3M Med: **{f'{_o3m:+.1f}%' if _o3m is not None else '—'}**")
            else:
                st.caption("No clean own-stock matches.")
        with p2:
            st.markdown("**9Y Peer Stocks in Same Setup**")
            if peers.get("n_twins"):
                pm3 = peers.get("med_3m_pct")
                ph3 = peers.get("hit_3m_pct")
                pf10 = peers.get("fail_lt_neg10_pct")
                st.write(
                    f"Peers ({peers.get('pool') or 'sector'}, {peers.get('peer_window') or '9Y'}): **{peers['n_twins']}** · "
                    f"3M Med: **{f'{pm3:+.1f}%' if pm3 is not None else '—'}** · "
                    f"Up: **{f'{ph3:.0f}%' if ph3 is not None else '—'}** · "
                    f"Fell >10%: **{f'{pf10:.0f}%' if pf10 is not None else '—'}**"
                )
            else:
                st.caption("No peer matches available.")
        q_hist = story.get("pit_quarters") or []
        if q_hist:
            st.markdown("**Last 5 PIT Quarters (Zero Lookahead)**")
            st.dataframe(pd.DataFrame(q_hist), hide_index=True, use_container_width=True)

    pb = story.get("action_plan") or {}
    wrong_if = pb.get("wrong_if") or []
    if wrong_if:
        st.markdown("##### 🛑 I'm Wrong If… (3 Clear Exit / Invalidation Rules)")
        for w_i, w_txt in enumerate(wrong_if[:3], 1):
            st.markdown(f"{w_i}. {w_txt}")

    # Download Playbook Markdown
    try:
        from utils import stock_timeline as ST
        md_txt = ST.render_markdown(story)
        dl1, dl2 = st.columns([2, 1.5])
        dl1.download_button(f"⬇️ Download {sym_clean} Full Playbook (.md)", data=md_txt,
                            file_name=f"{sym_clean}_cockpit_playbook.md", mime="text/markdown",
                            key=f"{key_prefix}_dl_{sym_clean}")
        if not asof and dl2.button(f"💰 Full Valuation Monte Carlo for {sym_clean} →", key=f"{key_prefix}_dl_val_{sym_clean}", use_container_width=True):
            st.session_state["val_lab_ticker"] = sym_clean
            st.session_state["tv_next_view"] = "💰 Valuation Lab"
            st.session_state["nav_page"] = "🔬 Technical & Valuation Cockpit"
            st.rerun()
    except Exception:
        pass
    return ck


def _render_cockpit_tab(df: pd.DataFrame):
    from utils.pattern_lab_ui import _ticker_search_box

    pre_sym = st.session_state.pop("cockpit_ticker", None)
    if pre_sym:
        st.session_state["ck_sym_search"] = str(pre_sym).replace(".NS", "").replace(".BO", "").upper()

    c1, c2, c3 = st.columns([2.2, 1.1, 1.3])
    sym = _ticker_search_box(c1, "NSE Stock (type symbol or company name)", key="ck_sym_search")
    with c2:
        win_opt = st.selectbox("Chart Window", ["4M Story", "6M", "9M", "1Y"], index=1, key="ck_win")
        win_map = {"4M Story": (4, 110), "6M": (6, 130), "9M": (9, 180), "1Y": (12, 240)}
        months, lb_days = win_map[win_opt]
    with c3:
        blind = st.checkbox("🕵️ Blind Replay as of…", value=False, key="ck_blind")
        asof_str = None
        if blind:
            dt_v = st.date_input("Replay Date", value=pd.Timestamp("2026-06-15").date(), key="ck_asof_dt")
            asof_str = dt_v.strftime("%Y-%m-%d")

    if not sym:
        st.info("👆 Pick any NSE stock above — or click any row inside **🤝 Techno-Funda Sweet Spot**, **🎯 Technical Setup Radar**, or **💎 Valuation Radar** — to load the unified Single-Stock Cockpit, 3-Pane Chart, 4-Month Story, Position Sizer & Valuation v5 Snapshot.")
        return

    render_cockpit_inline(sym, df=df, months=months, lookback_days=lb_days, asof=asof_str, compact=False, key_prefix="ck")


def _render_setup_radar_tab(df: pd.DataFrame):
    from utils import setup_scanners as SS

    my_tks = _cockpit_my_tickers()
    c_top1, c_top2 = st.columns([3, 1.5])
    c_top1.caption("5 mutually-exclusive actionable scanners — zero overlap across Breakouts, Tight Coils, Pullbacks & Sleeping Leaders. Click any row to open it directly in **🎛️ Single-Stock Cockpit**.")
    only_mine = c_top2.checkbox(
        f"📒 My Book & Watchlist Only for Warnings ({len(my_tks)})",
        value=bool(len(my_tks) > 0),
        key="sr_only_mine_warn",
    )

    buckets = SS.build_setup_buckets(df, my_tickers=my_tks, warnings_only_mine=only_mine)
    b_labels = [f"{title} ({len(buckets[k])})" for k, title, _ in SS.BUCKET_META] + [
        "🧲 50-DMA Base Huggers",
        "✨ Smooth-Leader Core",
        "📊 Back-to-Back Vol",
    ]
    sub_tabs = st.tabs(b_labels)
    disp_cols = ["Symbol", "Price ₹", "Setup Signal", "Sector Weather", "RSI Zone",
                 "Vol & Deliv %", "Entry / Trigger ₹", "Swing Stop", "PIT PAT & Flows", "Valuation v5"]

    for tab, (k, title, desc) in zip(sub_tabs[:-3], SS.BUCKET_META):
        with tab:
            st.caption(desc)
            dfb = buckets[k]
            if dfb.empty:
                st.info("No stocks currently match this bucket.")
                continue
            ev = st.dataframe(
                dfb[disp_cols],
                hide_index=True,
                width="stretch",
                height=min(480, 42 + 35 * len(dfb)),
                on_select="rerun",
                selection_mode="single-row",
                key=f"sr_tbl_{k}",
            )
            from utils.screener_chart import render_screener_chart, selected_row_indices
            sel_rows = selected_row_indices(ev, len(dfb))
            if sel_rows:
                picked_sym = str(dfb.iloc[sel_rows[0]]["_sym"])
                render_screener_chart(picked_sym, context_label=title, key=f"sr_ch_{k}_{picked_sym}")
                b_go1, b_go2, _ = st.columns([1.6, 1.8, 2.6])
                if b_go1.button(f"🎛️ Open {picked_sym} in Cockpit →", key=f"sr_go_{k}_{picked_sym}", type="primary", width="stretch"):
                    st.session_state["cockpit_ticker"] = picked_sym
                    st.session_state["tv_next_view"] = "🎛️ Single-Stock Cockpit"
                    st.rerun()
                if b_go2.button(f"💰 Open {picked_sym} in Valuation Lab →", key=f"sr_val_{k}_{picked_sym}", width="stretch"):
                    st.session_state["val_lab_ticker"] = picked_sym
                    st.session_state["tv_next_view"] = "💰 Valuation Lab"
                    st.rerun()
            else:
                st.caption("👆 Click any row checkbox above to preview its 18M Price / 50D / 200D / Volume & 50d CLV chart.")

    with sub_tabs[-3]:
        _render_dma50_hugger_subtab(my_tks)
    with sub_tabs[-2]:
        _render_smooth_core_subtab(my_tks)
    with sub_tabs[-1]:
        _render_b2b_volume_subtab(my_tks)


@st.cache_data(ttl=3600, show_spinner="Scanning corporate-action-adjusted daily bars for 50-DMA Base Huggers…")
def _cached_hugger_scan(min_turn_cr: float, min_price: float, box_window: int, _eod_stamp: str) -> pd.DataFrame:
    from utils import dma50_hugger as dh
    return dh.scan_dma50_huggers(
        root=".", min_turn_cr=min_turn_cr, min_price=min_price,
        min_hug_pct=35.0, max_box_rng=40.0, min_slope_200=1.0, min_ret_1y=5.0,
        box_window=box_window,
    )


@st.cache_data(ttl=1800, show_spinner=False)
def _cached_hugger_fig(sym: str, box_window: int, _eod_stamp: str):
    from utils import dma50_hugger as dh
    return dh.build_hugger_figure(sym, root=".", box_window=box_window)


def _render_dma50_hugger_subtab(my_tks: list) -> None:
    from utils import dma50_hugger as dh

    st.caption(
        "Finds **Stage-2 consolidation bases hugging the 50-DMA above a rising 200-DMA** "
        "(including optional brief 200-DMA shakeouts & reclaims). Click any row to preview its "
        "Price / 50D / 200D chart with the shaded base box, or jump straight into Cockpit / Valuation Lab."
    )
    f1, f2, f3, f4, f5 = st.columns([1.4, 1.4, 1.2, 1.2, 1.2])
    pat_sel = f1.selectbox("Pattern", list(dh.PATTERN_OPTIONS), index=0, key="hug_pat")
    clean_only = f2.toggle("Clean Sectors Only", value=True, key="hug_clean")
    min_hug = f3.slider("Min 50D Hug %", 35, 90, 50, 5, key="hug_min_pct")
    max_box = f4.slider("Max Box Range %", 10, 40, 32, 2, key="hug_max_box")
    min_turn = f5.number_input("Min Liq ₹ Cr/d", min_value=1.0, max_value=100.0, value=5.0, step=1.0, key="hug_turn")

    run_key = "hug_scan_enabled"
    if not st.session_state.get(run_key):
        if st.button("🧲 Run 50-DMA Base Hugger Scan (Live Adjusted Bars)", key="hug_run_btn", type="primary"):
            st.session_state[run_key] = True
            st.rerun()
        st.caption("Click once to load (cached for 1 hour so the other 5 Setup Radar tabs stay instant).")
        return

    from utils.screener_chart import eod_price_stamp, selected_row_indices
    _stamp = eod_price_stamp(".")
    base = _cached_hugger_scan(float(min_turn), 50.0, 65, _stamp)
    if base is None or base.empty:
        st.info("No stocks matched the base 50-DMA hugger criteria.")
        return

    out = base[
        (base["hug_5_pct"] >= float(min_hug))
        & (base["box_rng"] <= float(max_box))
        & (base["slope_200_60d"] >= 2.0)
        & (base["ret_1y"] >= 10.0)
    ].copy()
    if clean_only:
        out = out[out["v3_state"].isin(["CLEAN_STAGE2", "START_v3"])]
    if pat_sel != "All":
        out = out[out["pattern"] == pat_sel]

    my_set = {str(x).strip().upper().removesuffix(".NS").removesuffix(".BO") for x in (my_tks or []) if x}
    out["Symbol"] = out["sym"].map(lambda s: f"⭐ {s}" if s in my_set else s)
    out = out.sort_values("sim_score", ascending=False).reset_index(drop=True)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Matches", len(out))
    m2.metric("💎 Shakeout + Reclaim", int((out["pattern"] == "💎 Shakeout + Reclaim").sum()))
    m3.metric("🚀 Launch Edge", int((out["pattern"] == "🚀 Launch Edge").sum()))
    m4.metric("🌀 Coiling on 50D", int((out["pattern"] == "🌀 Coiling on 50D").sum()))

    if out.empty:
        st.info("No matches at these slider thresholds — try relaxing **Clean Sectors Only** or **Min 50D Hug %**.")
        return

    cols = [
        "Symbol", "pattern", "sim_score", "px", "d50", "d200", "spread_50_200",
        "slope_200_60d", "hug_5_pct", "crosses_50", "box_rng", "undercut_200",
        "vol_ratio", "industry", "v3_state", "fx_state", "simba_tags",
        "sales_yoy", "pat_yoy", "ei_grade", "val_rating",
    ]
    ev = st.dataframe(
        out[[c for c in cols if c in out.columns]],
        hide_index=True,
        width="stretch",
        height=min(480, 42 + 35 * len(out)),
        on_select="rerun",
        selection_mode="single-row",
        key="sr_tbl_huggers",
        column_config={
            "pattern": "Pattern",
            "sim_score": st.column_config.ProgressColumn("Match", min_value=0, max_value=100, format="%.0f"),
            "px": st.column_config.NumberColumn("Price ₹", format="₹%.1f"),
            "d50": st.column_config.NumberColumn("vs 50D", format="%+.1f%%"),
            "d200": st.column_config.NumberColumn("vs 200D", format="%+.1f%%"),
            "spread_50_200": st.column_config.NumberColumn("50D–200D", format="%+.1f%%"),
            "slope_200_60d": st.column_config.NumberColumn("200D 60d", format="%+.1f%%"),
            "hug_5_pct": st.column_config.NumberColumn("Hug ±5%", format="%.0f%%"),
            "crosses_50": "50D Cross",
            "box_rng": st.column_config.NumberColumn("Box %", format="%.1f%%"),
            "undercut_200": "u200?",
            "vol_ratio": st.column_config.NumberColumn("Vol20/60", format="%.2f×"),
            "industry": "Industry",
            "v3_state": "Sector",
            "fx_state": "Forensics",
            "simba_tags": "SIMBA v2",
            "sales_yoy": st.column_config.NumberColumn("Sales YoY", format="%+.1f%%"),
            "pat_yoy": st.column_config.NumberColumn("PAT YoY", format="%+.1f%%"),
            "ei_grade": "EI",
            "val_rating": "Val v5",
        },
    )
    sel_rows = selected_row_indices(ev, len(out))
    picked_sym = str(out.iloc[sel_rows[0]]["sym"]) if sel_rows else str(out.iloc[0]["sym"])
    fig = _cached_hugger_fig(picked_sym, 65, _stamp)
    if fig is not None:
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, key=f"hug_ch_{picked_sym}")
    b1, b2, _ = st.columns([1.6, 1.8, 2.6])
    if b1.button(f"🎛️ Open {picked_sym} in Cockpit →", key=f"hug_go_{picked_sym}", type="primary", width="stretch"):
        st.session_state["cockpit_ticker"] = picked_sym
        st.session_state["tv_next_view"] = "🎛️ Single-Stock Cockpit"
        st.rerun()
    if b2.button(f"💰 Open {picked_sym} in Valuation Lab →", key=f"hug_val_{picked_sym}", width="stretch"):
        st.session_state["val_lab_ticker"] = picked_sym
        st.session_state["tv_next_view"] = "💰 Valuation Lab"
        st.rerun()


@st.cache_data(ttl=3600, show_spinner="Scanning universe for Smooth-Leader Core Score (Report 11)…")
def _cached_smooth_core_scan(min_turn_cr: float, min_price: float, _eod_stamp: str) -> pd.DataFrame:
    from utils import smooth_core as sc
    return sc.scan_smooth_core(
        root=".", clean_only=False, skip_far_overhang=False,
        min_turn_cr=min_turn_cr, min_price=min_price,
    )


def _render_smooth_core_subtab(my_tks: list) -> None:
    from utils import smooth_core as sc

    st.caption(
        "**Report 11 OOS-Validated Second Engine** (`Sharpe 1.35`, `Max DD −25%` vs V3B `−30%`): "
        "ranks liquid NSE stocks across 5 signals that held in **both 2018–21 & 2022–26** — "
        "**Trend Efficiency** (+9.1%), **Residual Momentum** (+9.6%), **Dist from 3Y High** (0.73× crash), "
        "**50d CLV** (0.65× crash), and **Days Since 52WH** (freshness) — paired with **3Y CFO/PAT** cash conversion."
    )
    f1, f2, f3, f4 = st.columns([1.4, 1.4, 1.3, 1.2])
    clean_only = f1.toggle("Clean Sectors Only", value=True, key="sc_clean")
    skip_far = f2.toggle("Skip FAR OVERHANG", value=True, key="sc_skip_far")
    min_cfo = f3.number_input("Min CFO/PAT (0=all)", min_value=0.0, max_value=2.0, value=0.0, step=0.2, key="sc_cfo")
    min_turn = f4.number_input("Min Liq ₹ Cr/d", min_value=1.0, max_value=100.0, value=5.0, step=1.0, key="sc_turn")

    run_key = "sc_scan_enabled"
    if not st.session_state.get(run_key):
        if st.button("✨ Run Smooth-Leader Core Scan (3Y Adjusted Bars)", key="sc_run_btn", type="primary"):
            st.session_state[run_key] = True
            st.rerun()
        st.caption("Click once to load (cached for 1 hour so the rest of Setup Radar stays instant).")
        return

    from utils.screener_chart import eod_price_stamp, render_screener_chart, selected_row_indices
    base = _cached_smooth_core_scan(float(min_turn), 50.0, eod_price_stamp("."))
    if base is None or base.empty:
        st.info("No stocks available for Smooth-Leader Core scoring.")
        return

    out = base.copy()
    if clean_only:
        out = out[out["v3_state"].isin(["CLEAN_STAGE2", "START_v3"])]
    if skip_far:
        out = out[~out["far_overhang"].fillna(False)]
    if float(min_cfo) > 0:
        out = out[out["cfo_pat"].notna() & (out["cfo_pat"] >= float(min_cfo))]

    my_set = {str(x).strip().upper().removesuffix(".NS").removesuffix(".BO") for x in (my_tks or []) if x}
    out["Symbol"] = out["sym"].map(lambda s: f"⭐ {s}" if s in my_set else s)
    out = out.sort_values("core_score", ascending=False).reset_index(drop=True)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Ranked Stocks", len(out))
    m2.metric("Top Score ≥80", int((out["core_score"] >= 80).sum()))
    m3.metric("CFO/PAT ≥ 0.75", int((out["cfo_pat"].fillna(-1) >= 0.75).sum()))
    m4.metric("Median Trend Eff", f"{out['trend_eff'].median():.2f}" if len(out) else "—")

    if out.empty:
        st.info("No matches at these filters — try turning off **Clean Sectors Only** or lowering **Min CFO/PAT**.")
        return

    show = out.head(120)
    cols = [
        "Symbol", "core_score", "px", "ret_6m", "trend_eff", "resid_mom",
        "dist_3yh_pct", "clv_50d", "days_since_52wh", "cfo_pat",
        "industry", "v3_state", "fx_supply", "simba_tags", "ei_grade", "val_rating",
    ]
    ev = st.dataframe(
        show[[c for c in cols if c in show.columns]],
        hide_index=True,
        width="stretch",
        height=min(480, 42 + 35 * len(show)),
        on_select="rerun",
        selection_mode="single-row",
        key="sr_tbl_smooth_core",
        column_config={
            "core_score": st.column_config.ProgressColumn("Core Score", min_value=0, max_value=100, format="%.1f"),
            "px": st.column_config.NumberColumn("Price ₹", format="₹%.1f"),
            "ret_6m": st.column_config.NumberColumn("6M Ret", format="%+.1f%%"),
            "trend_eff": st.column_config.NumberColumn("Trend Eff", format="%.2f"),
            "resid_mom": st.column_config.NumberColumn("Resid Mom", format="%+.1f%%"),
            "dist_3yh_pct": st.column_config.NumberColumn("vs 3Y High", format="%+.1f%%"),
            "clv_50d": st.column_config.NumberColumn("50d CLV", format="%.2f"),
            "days_since_52wh": "Days >52WH",
            "cfo_pat": st.column_config.NumberColumn("CFO/PAT", format="%.2f×"),
            "industry": "Industry",
            "v3_state": "Sector",
            "fx_supply": "Supply",
            "simba_tags": "SIMBA v2",
            "ei_grade": "EI",
            "val_rating": "Val v6",
        },
    )
    sel_rows = selected_row_indices(ev, len(show))
    picked_sym = str(show.iloc[sel_rows[0]]["sym"]) if sel_rows else str(show.iloc[0]["sym"])
    render_screener_chart(picked_sym, context_label="Smooth-Leader Core View", key=f"sc_ch_{picked_sym}")
    b1, b2, _ = st.columns([1.6, 1.8, 2.6])
    if b1.button(f"🎛️ Open {picked_sym} in Cockpit →", key=f"sc_go_{picked_sym}", type="primary", width="stretch"):
        st.session_state["cockpit_ticker"] = picked_sym
        st.session_state["tv_next_view"] = "🎛️ Single-Stock Cockpit"
        st.rerun()
    if b2.button(f"💰 Open {picked_sym} in Valuation Lab →", key=f"sc_val_{picked_sym}", width="stretch"):
        st.session_state["val_lab_ticker"] = picked_sym
        st.session_state["tv_next_view"] = "💰 Valuation Lab"
        st.rerun()


@st.cache_data(ttl=3600, show_spinner="Scanning universe for Back-to-Back Institutional Volume (Report 12)…")
def _cached_b2b_scan(lookback_bars: int, min_turn_cr: float, min_price: float, _eod_stamp: str) -> pd.DataFrame:
    from utils import b2b_volume as b2b
    return b2b.scan_b2b_volume(
        root=".", qualified_only=False, include_single_day=True,
        lookback_bars=lookback_bars, min_turn_cr=min_turn_cr, min_price=min_price,
    )


@st.cache_data(ttl=1800, show_spinner=False)
def _cached_b2b_fig(sym: str, lookback_bars: int, _eod_stamp: str):
    from utils import b2b_volume as b2b
    return b2b.build_b2b_figure(sym, root=".", lookback_bars=lookback_bars)


def _render_b2b_volume_subtab(my_tks: list) -> None:
    from utils import b2b_volume as b2b

    st.caption(
        "**Report 12 Back-to-Back Institutional Volume Scanner:** finds **2–4 consecutive ≥2× volume up-days** "
        "closing in the upper half (`CLV ≥ 0.50`). Context rules: `✅ Qualified B2B` (`>200D`, `≤10%` from 52WH, "
        "run `<25%`, `≤20×` vol — **10/10 & 9/10 yrs+**, sweet spot **`4–8×` avg vol**); flags `<200D` relief rallies "
        "(−5.3%, 1/10) and lone 1-day spikes (−0.9%, 0/10 yrs)."
    )
    f1, f2, f3, f4 = st.columns([1.4, 1.4, 1.2, 1.2])
    qual_only = f1.toggle("Qualified Only", value=True, key="b2b_qual")
    bucket_sel = f2.selectbox("Bucket", list(b2b.BUCKET_OPTIONS), index=0, disabled=qual_only, key="b2b_bucket")
    lookback = f3.slider("Lookback Sessions", 1, 15, 5, 1, key="b2b_lb")
    min_turn = f4.number_input("Min Liq ₹ Cr/d", min_value=1.0, max_value=100.0, value=5.0, step=1.0, key="b2b_turn")

    run_key = "b2b_scan_enabled"
    if not st.session_state.get(run_key):
        if st.button("📊 Run Back-to-Back Volume Scan", key="b2b_run_btn", type="primary"):
            st.session_state[run_key] = True
            st.rerun()
        st.caption("Click once to load (cached for 1 hour so the rest of Setup Radar stays instant).")
        return

    from utils.screener_chart import eod_price_stamp, selected_row_indices
    _stamp = eod_price_stamp(".")
    base = _cached_b2b_scan(int(lookback), float(min_turn), 50.0, _stamp)
    if base is None or base.empty:
        st.info("No qualifying volume bursts detected in the selected window.")
        return

    out = base.copy()
    if qual_only:
        out = out[out["bucket"] == "✅ Qualified B2B"]
    elif bucket_sel == "All (2–4d runs)":
        out = out[out["run_len"] >= 2]
    else:
        out = out[out["bucket"] == bucket_sel]

    my_set = {str(x).strip().upper().removesuffix(".NS").removesuffix(".BO") for x in (my_tks or []) if x}
    out["Symbol"] = out["sym"].map(lambda s: f"⭐ {s}" if s in my_set else s)
    out = out.sort_values(["rank_score", "avg_vol_mult"], ascending=[False, False]).reset_index(drop=True)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Matches", len(out))
    m2.metric("✅ Qualified B2B", int((base["bucket"] == "✅ Qualified B2B").sum()))
    m3.metric("🎯 4–8× Sweet Spot", int(base["sweet_spot"].fillna(False).sum()))
    m4.metric("⚠️ Relief / Stretched", int(base["bucket"].isin(["❌ Downtrend Relief (<200D)", "⚠️ Stretched / Speculative"]).sum()))

    if out.empty:
        st.info("No matches for this filter — try turning off **Qualified Only** or widening **Lookback Sessions**.")
        return

    cols = [
        "Symbol", "bucket", "sweet_spot", "run_len", "sessions_ago", "run_gain_pct",
        "avg_vol_mult", "avg_clv", "px", "d50", "d200", "d52wh",
        "industry", "v3_state", "simba_tags", "ei_grade", "val_rating",
    ]
    ev = st.dataframe(
        out[[c for c in cols if c in out.columns]],
        hide_index=True,
        width="stretch",
        height=min(480, 42 + 35 * len(out)),
        on_select="rerun",
        selection_mode="single-row",
        key="sr_tbl_b2b",
        column_config={
            "bucket": "Status",
            "sweet_spot": "4–8×?",
            "run_len": "Days",
            "sessions_ago": "Ago",
            "run_gain_pct": st.column_config.NumberColumn("Run Gain", format="%+.1f%%"),
            "avg_vol_mult": st.column_config.NumberColumn("Avg Vol", format="%.1f×"),
            "avg_clv": st.column_config.NumberColumn("Avg CLV", format="%.2f"),
            "px": st.column_config.NumberColumn("Price ₹", format="₹%.1f"),
            "d50": st.column_config.NumberColumn("vs 50D", format="%+.1f%%"),
            "d200": st.column_config.NumberColumn("vs 200D", format="%+.1f%%"),
            "d52wh": st.column_config.NumberColumn("vs 52WH", format="%+.1f%%"),
            "industry": "Industry",
            "v3_state": "Sector",
            "simba_tags": "SIMBA v2",
            "ei_grade": "EI",
            "val_rating": "Val v6",
        },
    )
    sel_rows = selected_row_indices(ev, len(out))
    picked_sym = str(out.iloc[sel_rows[0]]["sym"]) if sel_rows else str(out.iloc[0]["sym"])
    fig = _cached_b2b_fig(picked_sym, int(lookback), _stamp)
    if fig is not None:
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, key=f"b2b_ch_{picked_sym}")
    b1, b2, _ = st.columns([1.6, 1.8, 2.6])
    if b1.button(f"🎛️ Open {picked_sym} in Cockpit →", key=f"b2b_go_{picked_sym}", type="primary", width="stretch"):
        st.session_state["cockpit_ticker"] = picked_sym
        st.session_state["tv_next_view"] = "🎛️ Single-Stock Cockpit"
        st.rerun()
    if b2.button(f"💰 Open {picked_sym} in Valuation Lab →", key=f"b2b_val_{picked_sym}", width="stretch"):
        st.session_state["val_lab_ticker"] = picked_sym
        st.session_state["tv_next_view"] = "💰 Valuation Lab"
        st.rerun()


def _render_sweet_spot_tab(df: pd.DataFrame):
    """View 2: 🤝 Techno-Funda Sweet Spot — Upgraded Technical x Valuation v5 Marriage Screener."""
    from utils import valuation_radar as VR
    st.caption("Marries **Technical Timing (Forensics + Trend + Sector Weather)** with **Valuation v6.2 (4 Native Tracks + Horizon Give-Back + Expectations Gap + Trap Guardrails)**. Pick a preset below or filter the full Technical × Valuation matrix freely.")

    preset_ids = [p[0] for p in VR.TF_PRESETS]
    preset_labels = {p[0]: p[1] for p in VR.TF_PRESETS}
    preset_descs = {p[0]: p[2] for p in VR.TF_PRESETS}
    pid = st.radio(
        "Techno-Funda Marriage Preset",
        preset_ids,
        format_func=lambda k: preset_labels[k],
        horizontal=True,
        index=0,
        key="tf_ss_preset",
    )
    st.caption(preset_descs[pid])
    with st.expander("ℹ️ What each Forensics flag is worth (2016–2026 backtest)", expanded=False):
        st.markdown(HELP)
    if "fx_state" not in df.columns:
        st.info("Technicals snapshot fields pending next daily run.")
        return
    _table(df, preset_id=pid)


def _render_valuation_lab_tab(df: pd.DataFrame):
    """View 4: 💰 Valuation Lab — Full-Fledge Damodaran + Capital-Cycle Monte Carlo for any NSE or US stock."""
    from utils.pattern_lab_ui import _ticker_search_box
    from utils.valuation_view import render_reference, render_stock

    pre_sym = st.session_state.pop("val_lab_ticker", None)
    if pre_sym:
        st.session_state["vl_mkt"] = "🇮🇳 NSE"
        st.session_state["vl_sym_search"] = str(pre_sym).strip().upper().removesuffix(".NS").removesuffix(".BO")

    c_mkt, c_pick, c_btn = st.columns([1.0, 2.4, 1.4])
    mkt = c_mkt.radio("Market", ["🇮🇳 NSE", "🇺🇸 US S&P 500"], horizontal=True, key="vl_mkt")
    if mkt == "🇺🇸 US S&P 500":
        _deep_dive_us()
        return

    sym = _ticker_search_box(c_pick, "NSE Stock for Full Valuation v6.2 Monte Carlo", key="vl_sym_search")
    if sym:
        c_btn.write("")
        if c_btn.button(f"🎛️ Check {sym} Chart in Cockpit →", key=f"vl_to_ck_{sym}", use_container_width=True):
            st.session_state["cockpit_ticker"] = sym
            st.session_state["tv_next_view"] = "🎛️ Single-Stock Cockpit"
            st.rerun()

    if not sym:
        st.info("👆 Pick any NSE stock above — or click **💰 Open Full Valuation Deep Dive** from Single-Stock Cockpit / Valuation Radar — to run the full Damodaran + Capital-Cycle Monte Carlo valuation.")
        st.divider()
        render_reference(df)
        return

    # Fetch live/latest price + 52w H/L & technical posture cleanly
    t_ns = f"{sym}.NS"
    price, hi52, lo52, tech_buy, below_both = np.nan, None, None, None, None
    if df is not None and not df.empty and "ticker" in df.columns:
        m_row = df[df["ticker"].astype(str).str.upper().isin([t_ns, sym])]
        if not m_row.empty:
            r0 = m_row.iloc[-1]
            for pc in ("price", "currentPrice"):
                if pc in r0 and pd.notna(r0[pc]) and float(r0[pc]) > 0:
                    price = float(r0[pc]); break
            if "fiftyTwoWeekHigh" in r0 and pd.notna(r0["fiftyTwoWeekHigh"]):
                hi52 = float(r0["fiftyTwoWeekHigh"])
            if "fiftyTwoWeekLow" in r0 and pd.notna(r0["fiftyTwoWeekLow"]):
                lo52 = float(r0["fiftyTwoWeekLow"])
            if "fx_action" in r0 and pd.notna(r0["fx_action"]):
                tech_buy = str(r0["fx_action"]) == "BUY NOW"
            if "dist_50dma" in r0 and "dist_200dma" in r0 and pd.notna(r0["dist_50dma"]) and pd.notna(r0["dist_200dma"]):
                below_both = bool(float(r0["dist_50dma"]) < 0 and float(r0["dist_200dma"]) < 0)

    if not (np.isfinite(price) and price > 0):
        try:
            from utils import pattern_engine as PE
            h = PE.fetch_history(sym)
            if h is not None and not h.empty:
                c_col = "close" if "close" in h.columns else "Close"
                h_col = "high" if "high" in h.columns else "High"
                l_col = "low" if "low" in h.columns else "Low"
                price = float(h[c_col].iloc[-1])
                h1y = h.tail(252)
                hi52 = float(h1y[h_col].max())
                lo52 = float(h1y[l_col].min())
        except Exception:
            pass

    # Compute Valuation v6.2 ONCE per (sym, price) and cache in session_state so dragging sliders
    # inside the Live Monte Carlo Sandbox tab executes in <50ms without recomputing value_stock().
    res_v62 = None
    if np.isfinite(price) and price > 0:
        from utils.valuation import value_stock
        from utils.valuation_view import ctx as _val_ctx
        _cache_key = (sym, round(float(price), 2), round(float(hi52), 2) if hi52 is not None else None, round(float(lo52), 2) if lo52 is not None else None)
        _store = st.session_state.setdefault("_vallab_res_cache", {})
        if _cache_key in _store:
            res_v62 = _store[_cache_key]
        else:
            _c = _val_ctx(extended=False)
            if not _c.annual.empty:
                res_v62 = value_stock(sym, _c, price=float(price), hi52=hi52, lo52=lo52)
                if res_v62.get("status") in ("NO DATA", "OUT OF SCOPE"):
                    _norm_t = sym if str(sym).endswith(".NS") else f"{sym}.NS"
                    if _norm_t not in set(_c.annual["ticker"]):
                        _c_ext = _val_ctx(extended=True)
                        if not _c_ext.annual.empty and _norm_t in set(_c_ext.annual["ticker"]):
                            res_v62 = value_stock(sym, _c_ext, price=float(price), hi52=hi52, lo52=lo52)
                if len(_store) >= 12:
                    _store.clear()
                _store[_cache_key] = res_v62

    tab_val, tab_mc = st.tabs(["📊 Valuation v6.2 Report", "🎛️ Live Monte Carlo Sandbox"])
    with tab_val:
        render_stock(
            sym,
            price,
            hi52=hi52,
            lo52=lo52,
            tech_buy=tech_buy,
            below_both=below_both,
            market="IN",
            precomputed=res_v62,
            key_prefix="vallab_full",
        )
        st.divider()
        render_reference(df)
    with tab_mc:
        from utils.live_monte_carlo_view import render_live_monte_carlo_tab
        render_live_monte_carlo_tab(sym, res_v62, cur="₹", key_prefix="vallab_mc")


def _render_valuation_radar_tab(df: pd.DataFrame):
    """View 5: 💎 Valuation Radar — 1,288-Stock Damodaran + Capital-Cycle Mispricing & Trap Screener."""
    from utils import valuation_radar as VR

    my_tks = _cockpit_my_tickers()
    df_val = VR.load_valuation_universe(df_screen=df, my_tickers=my_tks)
    if df_val.empty:
        st.info("Valuation v6.2 snapshot not built yet — run `valuation_run.py`.")
        return

    # KPI strip across the valued universe
    n_ok = len(df_val)
    n_clean_buy = int((df_val["gates_ok_b"] & (~df_val["has_trap"]) & (~df_val["is_early_turn"]) & df_val["Verdict"].isin(["🟢🟢 STRONG BUY", "🟢 BUY"])).sum())
    n_turn = int(df_val["is_early_turn"].sum())
    n_traps = int(df_val["has_trap"].sum())
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Valued NSE Stocks", f"{n_ok:,}", f"Median CMP Pct: P{df_val['CMP Pct'].median():.0f}", delta_color="off")
    k2.metric("🟢 Clean BUYs (Zero Traps)", f"{n_clean_buy}", "All sanity gates pass", delta_color="off")
    k3.metric("🌅 Early Turnarounds", f"{n_turn}", "PIT accel + Inst buying", delta_color="off")
    k4.metric("🚨 Value Traps Blocked", f"{n_traps}", "HARD_EXIT / Glut / Crack", delta_color="off")

    p_ids = [p[0] for p in VR.VAL_PRESETS]
    p_labs = {p[0]: p[1] for p in VR.VAL_PRESETS}
    p_desc = {p[0]: p[2] for p in VR.VAL_PRESETS}
    pid = st.radio("Valuation Radar View", p_ids, format_func=lambda k: p_labs[k], horizontal=True, index=0, key="vr_preset")
    st.caption(p_desc[pid])

    f1, f2, f3, f4 = st.columns([1.4, 1.4, 1.4, 1.2])
    tracks_avail = sorted(df_val["Track"].dropna().unique().tolist())
    sel_tracks = f1.multiselect("Native Track", tracks_avail, default=[], key="vr_tracks")
    weathers = sorted(df_val["Sector Weather"].dropna().unique().tolist())
    sel_weather = f2.multiselect("Sector Weather", weathers, default=[], key="vr_weather")
    search_q = f3.text_input("🔎 Search ticker / company / sector", value="", key="vr_search", placeholder="e.g. Hero, Finance, Hotel")
    only_mine = f4.checkbox(f"📒 My Book / Watchlist ({len(my_tks)})", value=False, key="vr_only_mine")

    sub = VR.filter_valuation_preset(df_val, pid, only_mine=only_mine)
    if sel_tracks:
        sub = sub[sub["Track"].isin(sel_tracks)]
    if sel_weather:
        sub = sub[sub["Sector Weather"].isin(sel_weather)]
    if search_q.strip():
        q_l = search_q.strip().lower()
        sub = sub[
            sub["sym"].str.lower().str.contains(q_l, na=False)
            | sub["Company"].str.lower().str.contains(q_l, na=False)
            | sub["Sub-Industry"].str.lower().str.contains(q_l, na=False)
        ]

    disp_cols = [
        "Symbol", "Company", "Sub-Industry", "Track", "Verdict", "CMP ₹", "Bear ₹", "Fair (P50) ₹", "Bull ₹",
        "Upside to P50 %", "Implied g/ROE %", "Delivered %", "Exp Gap (pp)", "Zero-Rerate %",
        "ROIC %", "Sector Weather", "Chart Action", "Traps",
    ]
    st.caption(f"Showing **{len(sub):,}** stocks. Click any row to jump directly into **💰 Valuation Lab** (full Monte Carlo) or **🎛️ Single-Stock Cockpit**.")
    if sub.empty:
        st.info("No stocks match the selected Valuation Radar filters.")
        return

    ev = st.dataframe(
        sub[disp_cols],
        hide_index=True,
        width="stretch",
        height=min(520, 44 + 35 * len(sub)),
        on_select="rerun",
        selection_mode="single-row",
        key=f"vr_tbl_{pid}",
        column_config={
            "CMP ₹": st.column_config.NumberColumn(format="₹%.1f"),
            "Bear ₹": st.column_config.NumberColumn("Bear PV ₹", format="₹%.0f", help="P10 discounted Present Value today"),
            "Fair (P50) ₹": st.column_config.NumberColumn("Fair PV (P50) ₹", format="₹%.0f", help="Today's discounted Present Value median (not a 3Y target price)"),
            "Bull ₹": st.column_config.NumberColumn("Bull PV ₹", format="₹%.0f", help="P90 discounted Present Value today"),
            "Upside to P50 %": st.column_config.NumberColumn("PV Upside %", format="%+.0f%%", help="Present-Value upside to P50 after discounting at hurdle rate"),
            "Implied g/ROE %": st.column_config.NumberColumn("Implied g/ROE %", format="%.1f%%", help="5Y growth (or ROE for lenders) priced in at CMP"),
            "Delivered %": st.column_config.NumberColumn(format="%.1f%%"),
            "Exp Gap (pp)": st.column_config.NumberColumn("Exp Gap (pp)", format="%+.1f pp", help="Delivered minus Market-Implied growth: + = cushion, − = expectations stretch"),
            "Zero-Rerate %": st.column_config.NumberColumn("Zero-Rerate PV %", format="%+.0f%%", help="Present-Value upside vs CMP if today's exact spot multiple holds unchanged (already discounted at hurdle)"),
            "ROIC %": st.column_config.NumberColumn(format="%.1f%%"),
        },
    )
    from utils.screener_chart import render_screener_chart, selected_row_indices
    sel = selected_row_indices(ev, len(sub))
    picked = str(sub.iloc[sel[0]]["sym"]) if sel else (str(sub.iloc[0]["sym"]) if len(sub) else "")
    if picked:
        render_screener_chart(picked, context_label="Valuation Radar", key=f"vr_ch_{pid}_{picked}")
        b1, b2, _ = st.columns([1.8, 1.8, 2.4])
        if b1.button(f"💰 Full Monte Carlo Valuation ({picked}) →", key=f"vr_go_val_{picked}", type="primary", width="stretch"):
            st.session_state["val_lab_ticker"] = picked
            st.session_state["tv_next_view"] = "💰 Valuation Lab"
            st.rerun()
        if b2.button(f"🎛️ Check {picked} Chart in Cockpit →", key=f"vr_go_ck_{picked}", width="stretch"):
            st.session_state["cockpit_ticker"] = picked
            st.session_state["tv_next_view"] = "🎛️ Single-Stock Cockpit"
            st.rerun()
    st.download_button("⬇️ Download Valuation Radar CSV", sub[disp_cols].to_csv(index=False).encode(),
                       f"valuation_radar_{pid}.csv", "text/csv", key="vr_dl")


_TV_VIEWS = [
    "🎛️ Single-Stock Cockpit",
    "🤝 Techno-Funda Sweet Spot",
    "🎯 Technical Setup Radar",
    "💰 Valuation Lab",
    "💎 Valuation Radar",
]


def render(df: pd.DataFrame):
    from utils.ui_components import page_header
    st.markdown(page_header(
        "🔬 Technical & Valuation Cockpit",
        "Single-Stock Execution Cockpit · Techno-Funda Sweet Spot (Chart × Valuation v5) · 5 Technical Setup Scanners · Full Valuation Lab & 1,288-Stock Valuation Radar",
    ), unsafe_allow_html=True)

    # Handle programmatic 1-click view switching BEFORE the radio widget renders
    _nxt = st.session_state.pop("tv_next_view", None)
    if _nxt in _TV_VIEWS:
        st.session_state["tv_active_view"] = _nxt
    if "tv_active_view" not in st.session_state or st.session_state["tv_active_view"] not in _TV_VIEWS:
        st.session_state["tv_active_view"] = _TV_VIEWS[0]

    view = st.radio(
        "Workspace View",
        _TV_VIEWS,
        horizontal=True,
        label_visibility="collapsed",
        key="tv_active_view",
    )
    st.divider()

    if view == "🎛️ Single-Stock Cockpit":
        _render_cockpit_tab(df)
    elif view == "🤝 Techno-Funda Sweet Spot":
        _render_sweet_spot_tab(df)
    elif view == "🎯 Technical Setup Radar":
        _render_setup_radar_tab(df)
    elif view == "💰 Valuation Lab":
        _render_valuation_lab_tab(df)
    elif view == "💎 Valuation Radar":
        _render_valuation_radar_tab(df)


def _add_distance_cols(v: pd.DataFrame) -> pd.DataFrame:
    """Compute price % distances to technical stop-loss, 50-DMA, and 52W high."""
    out = v.copy()
    px = pd.to_numeric(out["price"], errors="coerce") if "price" in out else pd.Series(np.nan, index=out.index, dtype="float64")

    stop = pd.to_numeric(out["fx_stop"], errors="coerce") if "fx_stop" in out else pd.Series(np.nan, index=out.index, dtype="float64")
    valid_stop = px.notna() & (px > 0) & stop.notna() & (stop > 0)
    out["dist_stop_pct"] = np.where(valid_stop, (px - stop) / px * 100.0, np.nan)

    ma50 = pd.to_numeric(out["fiftyDayAverage"], errors="coerce") if "fiftyDayAverage" in out else pd.Series(np.nan, index=out.index, dtype="float64")
    valid_ma50 = px.notna() & (px > 0) & ma50.notna() & (ma50 > 0)
    d_ma50 = pd.Series(np.where(valid_ma50, (px / ma50 - 1.0) * 100.0, np.nan), index=out.index, dtype="float64")
    for col in ("dist_ma50", "dist_50dma"):
        if col in out:
            d_ma50 = d_ma50.fillna(pd.to_numeric(out[col], errors="coerce"))
    out["dist_ma50_pct"] = d_ma50

    d_52w = pd.to_numeric(out["dist_52w"], errors="coerce") if "dist_52w" in out else pd.Series(np.nan, index=out.index, dtype="float64")
    for col in ("fiftyTwoWeekHigh", "high_52w"):
        if col in out:
            hi52 = pd.to_numeric(out[col], errors="coerce")
            valid_hi = px.notna() & (px > 0) & hi52.notna() & (hi52 > 0)
            d_52w = d_52w.fillna(pd.Series(np.where(valid_hi, (px / hi52 - 1.0) * 100.0, np.nan), index=out.index, dtype="float64"))
    if "fx_dist_hi" in out:
        d_52w = d_52w.fillna(pd.to_numeric(out["fx_dist_hi"], errors="coerce"))
    out["dist_52w_pct"] = d_52w
    return out


def _table(df: pd.DataFrame, preset_id: str = "full_matrix"):
    from utils.breakout_tags import load_industry_scores
    from utils.nifty1000_list import SUB_INDUSTRY_MAP
    from utils import valuation_radar as _vr

    d = df[df["extended"] != True].copy() if "extended" in df.columns else df.copy()
    d["sub_industry"] = d["ticker"].map(SUB_INDUSTRY_MAP)
    d["ind_score"] = pd.to_numeric(d["sub_industry"].map(load_industry_scores()), errors="coerce")
    if "fx_dist_hi" not in d:
        d["fx_dist_hi"] = np.nan
    for c in ("fx_gate1", "fx_shakeout", "fx_half_size", "fx_gap"):
        d[c] = d[c].map(_as_bool) if c in d else False
    px_main = pd.to_numeric(d["price"], errors="coerce") if "price" in d else pd.Series(np.nan, index=d.index)
    px_cur = pd.to_numeric(d["currentPrice"], errors="coerce") if "currentPrice" in d else pd.Series(np.nan, index=d.index)
    d["price"] = px_main.fillna(px_cur)
    from utils.valuation_view import QUALITY_LEVELS, VAL_BUCKETS, snapshot_date, table_columns
    d = table_columns(d)
    d = _add_distance_cols(d)
    try:                                       # FII + DII holding change from the quarterly filings (context, not scored)
        from utils import fund_trends as _ft
        _im = _ft.inst_map()
        _icon = {"ACCUMULATING": "🟢", "DISTRIBUTING": "🔴", "NEUTRAL": "⚪"}
        d["inst_y"] = [(_im.get(t) or {}).get("d_inst_y", np.nan) for t in d.ticker]
        d["inst_l"] = [_icon.get((_im.get(t) or {}).get("label", ""), "") for t in d.ticker]
    except Exception:
        d["inst_y"], d["inst_l"] = np.nan, ""

    d["_sym_clean"] = d["ticker"].astype(str).str.replace(".NS", "", regex=False).str.replace(".BO", "", regex=False).str.upper().str.strip()
    my_tks = set(_cockpit_my_tickers())
    d["_is_mine"] = d["_sym_clean"].isin(my_tks)

    # Distance to 200-DMA helper
    _d200 = pd.to_numeric(d["dist_200dma"], errors="coerce") if "dist_200dma" in d.columns else pd.Series(np.nan, index=d.index, dtype="float64")
    if "twoHundredDayAverage" in d.columns:
        _ma200 = pd.to_numeric(d["twoHundredDayAverage"], errors="coerce")
        _d200_calc = pd.Series(np.where((d["price"] > 0) & (_ma200 > 0), (d["price"] / _ma200 - 1.0) * 100.0, np.nan), index=d.index)
        _d200 = _d200.fillna(_d200_calc)
    d["_d200_pct"] = _d200
    _traps = d["val_trap_flag"].fillna("").astype(str)
    _exp_gap = pd.to_numeric(d["val_exp_gap"], errors="coerce")
    _d50 = pd.to_numeric(d["dist_ma50_pct"], errors="coerce")

    # Apply Techno-Funda Sweet Spot preset before fine-grained user filters
    if preset_id == "double_green":
        _chart_ok = (
            d["fx_action"].isin(["BUY NOW", "BUY ON TRIGGER"])
            | d["fx_shakeout"]
            | (_d50.between(-6.0, 4.0) & (_d200 > 0))
        )
        _val_ok = (
            d["val_bucket"].isin(["BUY", "ACCUMULATE"])
            | (_exp_gap >= 5.0)
        )
        _no_trap = (_traps.str.len() == 0) & (~_traps.str.contains("HARD_EXIT", na=False))
        d_pre = d[_chart_ok & _val_ok & _no_trap & ((_d200 > 0) | d["fx_gate1"])].copy()
    elif preset_id == "momentum_rich":
        _chart_hot = d["fx_action"].isin(["BUY NOW", "BUY ON TRIGGER"]) | (d["fx_gate1"] & (d["fx_state"] == "GO"))
        _val_rich = d["val_bucket"].isin(["REDUCE", "SELL"])
        d_pre = d[_chart_hot & _val_rich].copy()
    elif preset_id == "cheap_turnaround":
        _val_cheap = (
            d["val_rating"].fillna("").astype(str).str.contains("TURNAROUND", na=False)
            | (d["val_bucket"].isin(["BUY", "ACCUMULATE"]) & (_traps.str.len() == 0))
        )
        _wait_chart = (~d["fx_gate1"]) | (d["fx_action"].isin(["WATCH", "WAIT FOR RECLAIM"]))
        _inst_or_turn = (pd.to_numeric(d["inst_y"], errors="coerce").fillna(0) >= 0.5) | d["val_rating"].fillna("").astype(str).str.contains("TURNAROUND", na=False)
        d_pre = d[_val_cheap & _wait_chart & _inst_or_turn].copy()
    elif preset_id == "danger_zone":
        # Empirical Dec-2026 audit: don't sweep healthy Stage-2 (>50D) VETO leaders (RS <= +25) into Danger Zone.
        _rs3_s = pd.to_numeric(d["rs_3m"], errors="coerce") if "rs_3m" in d.columns else pd.Series(np.nan, index=d.index)
        _stg_s = pd.to_numeric(d["simba_stage"], errors="coerce") if "simba_stage" in d.columns else pd.Series(np.nan, index=d.index)
        _vc_s = pd.to_numeric(d["volcomp"], errors="coerce") if "volcomp" in d.columns else pd.Series(np.nan, index=d.index)
        _in_s2_above50 = (_d200 > 0) & (_d50 >= 0) & (_stg_s != 4)
        _lethal_veto = (d["fx_state"] == "VETO") & (
            (~_in_s2_above50)
            | ((_stg_s == 4) & (_vc_s <= 0.75))
            | (_rs3_s > 25.0)
        )
        _bad_chart = _lethal_veto | ((_d50 < -3.0) & (_d200 < 0))
        _has_trap = _traps.str.len() > 0
        d_pre = d[_bad_chart | _has_trap].copy()
    else:
        d_pre = d.copy()

    g1 = d_pre[d_pre.fx_gate1]
    go = g1[g1.fx_state == "GO"]
    m = st.columns(5)
    m[0].metric("Matching Preset", len(d_pre), f"of {len(d)} universe", delta_color="off")
    m[1].metric("🟢 BUY NOW", int((d_pre.fx_action == "BUY NOW").sum()))
    m[2].metric("⛔ BUY ON TRIGGER", int((d_pre.fx_action == "BUY ON TRIGGER").sum()))
    m[3].metric("🟢 Val BUY / ACC", int(d_pre.val_bucket.isin(["BUY", "ACCUMULATE"]).sum()))
    m[4].metric("🚨 Trap Flagged", int((d_pre.val_trap_flag.fillna("").astype(str).str.len() > 0).sum()))

    f1, f2, f3, f4, f5 = st.columns([2.0, 1.0, 1.0, 1.0, 1.1])
    _default_acts = ["BUY NOW", "BUY ON TRIGGER"] if preset_id == "full_matrix" else []
    with f1:
        acts = st.multiselect("Action", ACTIONS, default=_default_acts, key=f"tx_actions_{preset_id}")
    with f2:
        absorb = st.toggle("⭐ Absorption only", value=False, key="tx_absorb")
    with f3:
        shake = st.toggle("🪤 Shakeout only", value=False, key="tx_shake")
    with f4:
        lead = st.toggle("🟢 Leader ind.", value=False, key="tx_lead",
                         help="Sub-industry rotation score >= 70. BUY NOW in a leader industry: +2.2 / +3.7 pp, 12/12 years")
    with f5:
        only_mine = st.toggle(f"📒 My Book ({len(my_tks)})", value=False, key="tx_only_mine")

    g1c, g2c, g3c, g4c, g5c = st.columns([1.1, 1.4, 1.1, 1.2, 0.9])
    with g1c:
        sigs = st.multiselect("🎯 Signal (tech × val)", ["BUY", "HOLD", "SELL"], default=[], key="tx_sig",
                              help=SIGNAL_HELP)
    with g2c:
        vals = st.multiselect("💰 Valuation (v5.0)", VAL_BUCKETS + ["NOT VALUED"], default=[],
                              key="tx_val", help="Valuation v5.0 (4 Native Tracks + Cycle/Trap Guardrails): "
                              "<P20 BUY · P20-40 ACCUMULATE · P40-70 HOLD · P70-88 REDUCE · >P88 SELL. "
                              "Trap-flagged stocks are capped at HOLD (Trap). Snapshot as of "
                              + (f"{snapshot_date()}." if snapshot_date() else "pending."))
    with g3c:
        quals = st.multiselect("🧭 Val quality", QUALITY_LEVELS, default=[], key="tx_vq",
                               help="✅ clean: all v5.0 sanity gates pass · 🟡 caution · 🟠 weak / trap guardrail · 🔴 unreliable / UNRATED")
    with g4c:
        _tracks = sorted([t for t in d_pre["val_track"].dropna().unique().tolist() if str(t).strip()])
        sel_tracks = st.multiselect("🛤️ Native Track", _tracks, default=[],
                                    format_func=lambda x: _vr.TRACK_LABELS.get(x, x), key="tx_tracks")
    with g5c:
        hide_traps = st.toggle("🛡️ Hide Traps", value=False, key="tx_notrap",
                               help="Exclude stocks with active Valuation v5 Value-Trap Guardrails")

    v = d_pre
    if only_mine:
        v = v[v["_is_mine"]]
    if hide_traps:
        v = v[v["val_trap_flag"].fillna("").astype(str).str.len() == 0]
    if sel_tracks:
        v = v[v["val_track"].isin(sel_tracks)]
    if quals:
        v = v[v.val_quality.isin(quals)]
    if sigs:
        v = v[v.signal_raw.isin(sigs)]
    if vals:
        v = v[v.val_bucket.isin(vals)]
    from utils.ui_search import match
    q = st.text_input("🔎 Search name or ticker", key="tx_search", placeholder="e.g. cummins, HINDCOPPER",
                      help="Part of a company name or ticker; separate several with commas. A search shows "
                           "the stock whatever its action.")
    if q:
        v = match(d if preset_id == "full_matrix" else v, q)
    if acts and not q:
        v = v[v.fx_action.isin(acts)]
    if absorb:
        v = v[v.fx_signature == "ABSORPTION"]
    if shake:
        v = v[v.fx_shakeout]
    if lead:
        v = v[v.ind_score >= 70]

    s1, s2, s3 = st.columns(3)
    with s1:
        cap = st.number_input("Capital (₹)", min_value=10000.0, value=1_000_000.0, step=50000.0, key="tx_cap")
    with s2:
        riskp = st.number_input("Risk / trade (%)", min_value=0.1, max_value=5.0, value=1.0, step=0.25, key="tx_risk")
    with s3:
        maxpos = st.number_input("Max positions", min_value=1, max_value=50, value=15, step=1, key="tx_maxpos")

    v = v.copy()
    E = _edges()
    cells = [_cell(r) for r in v.to_dict("records")]
    v["edge_3m"] = [E.get(c, (np.nan,))[0] for c in cells]
    v["edge_6m"] = [E.get(c, (np.nan, np.nan))[1] for c in cells]
    v["edge_years"] = [E.get(c, (None, None, ""))[2] for c in cells]
    stop = pd.to_numeric(v.fx_stop, errors="coerce")
    entry = pd.to_numeric(v.fx_entry, errors="coerce").fillna(v.price) if "fx_entry" in v else v.price   # trigger price for BUY ON TRIGGER
    stop_valid = stop.notna() & (stop > 0) & v.price.notna() & (v.price > 0) & (stop < v.price) & (stop < entry)
    risk_ps = (entry - stop).where(stop_valid)
    risk_rs = cap * riskp / 100 * np.where(v.fx_half_size, 0.5, 1.0)
    slot = cap / int(maxpos)
    by_risk = np.floor(risk_rs / risk_ps)
    by_slot = np.floor(slot / entry)
    # no valid stop (<= 0 or price at/below it) -> no position
    valid = stop_valid & risk_ps.notna()
    v["shares"] = np.where(valid, np.fmin(by_risk, by_slot), 0)
    v["shares"] = pd.to_numeric(v["shares"], errors="coerce").fillna(0).astype(int)
    v["sized_by"] = np.where(~valid, "no valid stop",
                             np.where(by_risk <= by_slot, "stop risk" + np.where(v.fx_half_size, " (½)", ""), "slot cap"))
    v["buy_value"] = (v["shares"] * entry).round(0)
    v["fx_retention"] = pd.to_numeric(v.fx_retention, errors="coerce") * 100
    v["trigger"] = np.where(v.fx_supply == "NEAR OVERHANG", pd.to_numeric(v.fx_shelf_top, errors="coerce"), np.nan)
    v["state_l"] = v.fx_state.map(STATE_LABEL).fillna("")
    # Dec-2026 audit: mute GO when Gate-1 fails (-1.38 pp 4M trap) and badge proven A+ GO setups
    # (Gate-1 + CleanSec + age >= 20d + volx 3-8x + RS +5..+25; bonus tag if ABSORPTION / Shakeout).
    _go_age = pd.to_numeric(v["fx_days"], errors="coerce") if "fx_days" in v else pd.Series(np.nan, index=v.index)
    _go_vx = pd.to_numeric(v["fx_anchor_volx"], errors="coerce") if "fx_anchor_volx" in v else pd.Series(np.nan, index=v.index)
    _go_rs = pd.to_numeric(v["rs_3m"], errors="coerce") if "rs_3m" in v else pd.Series(np.nan, index=v.index)
    try:
        from utils.stock_compare_v2 import _load_v3_pulse_map as _lv3
        _v3m = _lv3(".") or {}
        _clean_sec = v["sub_industry"].map(lambda s: str((_v3m.get(s) or {}).get("v3_state") or "").upper() == "CLEAN_STAGE2")
    except Exception:
        _clean_sec = pd.Series(False, index=v.index)
    _clean_ok = _clean_sec | ((~_clean_sec.any()) & (pd.to_numeric(v.get("ind_score"), errors="coerce") >= 70))
    _a_plus_go = (v.fx_state == "GO") & v.fx_gate1 & _clean_ok & (_go_age >= 20) & _go_vx.between(3.0, 8.0) & _go_rs.between(5.0, 25.0)
    _aplus_boost = np.where((v.fx_signature == "ABSORPTION") | v.fx_shakeout, "🏆 A+ GO★", "🏆 A+ GO")
    v["state_l"] = np.where((v.fx_state == "GO") & (~v.fx_gate1), "⚪ GO (No G1)", v["state_l"])
    v["state_l"] = np.where(_a_plus_go, _aplus_boost, v["state_l"])
    v["supply_l"] = v.fx_supply.map(SUPPLY_LABEL).fillna("")
    v["flags"] = (np.where(v.fx_signature == "ABSORPTION", "⭐ ", "") + np.where(v.fx_shakeout, "🪤 ", "")
                  + np.where(v.fx_gap, "↗️ gap ", "") + np.where(v.fx_signature == "DISTRIBUTION", "dist. ", ""))
    _bare_tk = v.ticker.astype(str).str.replace(".NS", "", regex=False).str.replace(".BO", "", regex=False)
    v["link"] = "https://www.screener.in/company/" + _bare_tk + "/"
    v["_bare_tk"] = _bare_tk
    order = {a: k for k, a in enumerate(ACTIONS)}
    if preset_id == "cheap_turnaround":
        v = v.sort_values(["val_exp_gap", "inst_y", "val_pct"], ascending=[False, False, True], na_position="last")
    elif preset_id == "danger_zone":
        v = v.sort_values(["_is_mine", "dist_ma50_pct"], ascending=[False, True], na_position="last")
    else:
        v = v.assign(_o=v.fx_action.map(order)).sort_values(["_o", "edge_6m", "ind_score"],
                                                            ascending=[True, False, False], na_position="last")
    v = v.reset_index(drop=True)
    cols = [
        "link", "name", "sub_industry", "ind_score", "price",
        "dist_stop_pct", "dist_ma50_pct", "dist_52w_pct",
        "signal", "fx_action", "inst_l", "inst_y",
        "val_rating", "val_track", "val_exp_gap", "val_cf_up", "val_trap_flag", "val_band", "val_pct", "val_cagr_base", "val_note",
        "state_l", "flags", "fx_anchor_date", "fx_anchor_volx", "fx_days",
        "fx_retention", "supply_l", "trigger", "fx_stop", "fx_stop_pct",
        "shares", "buy_value", "sized_by", "fx_t1", "fx_t2",
        "edge_3m", "edge_6m", "edge_years", "fx_dist_hi", "fx_adx", "fx_bbp", "fx_rsi",
    ]
    st.caption(f"Showing **{len(v)}** stocks. Click any row to open it directly in **🎛️ Single-Stock Cockpit** or **💰 Valuation Lab** (full Monte Carlo).")
    if v.empty:
        st.info("No stocks match this preset + filter combination. Try clearing a filter or switching to **🌐 Full Technical × Valuation Matrix**.")
        return
    ev = st.dataframe(
        v[cols],
        column_config={
            "link": st.column_config.LinkColumn("Ticker", display_text=r"https://www\.screener\.in/company/(.*?)/"),
            "name": "Name", "sub_industry": "Sub-industry",
            "ind_score": st.column_config.ProgressColumn("Industry", min_value=0, max_value=100, format="%d"),
            "price": st.column_config.NumberColumn("Price", format="₹ %.2f"),
            "dist_stop_pct": st.column_config.NumberColumn("vs Stop", format="%+.1f%%",
                                                            help="% distance of current price above (+) or below (−) the technical stop-loss. Negative means price is already below the stop."),
            "dist_ma50_pct": st.column_config.NumberColumn("vs MA50", format="%+.1f%%",
                                                            help="% distance of current price above (+) or below (−) its 50-day moving average."),
            "dist_52w_pct": st.column_config.NumberColumn("vs 52W High", format="%+.1f%%",
                                                           help="% distance of current price from its 52-week high (0% = at the high)."),
            "fx_action": "Action", "state_l": "Event state",
            "inst_l": st.column_config.TextColumn("Inst.", help="🟢 FII + DII accumulating (≥ +1 pp QoQ or ≥ +2 pp YoY) · 🔴 distributing · "
                                                  "⚪ steady. Quarterly filings; context, not part of the action"),
            "inst_y": st.column_config.NumberColumn("FII+DII 1y", format="%+.1f pp", help="Change in FII + DII holding over a year"),
            "flags": st.column_config.TextColumn("Flags", help="⭐ absorption · 🪤 shakeout · ↗️ gap on the anchor day · "
                                                 "dist. = distribution (not a warning in the backtest)"),
            "fx_anchor_date": "Anchor", "fx_anchor_volx": st.column_config.NumberColumn("Vol ×", format="%.1f×"),
            "fx_days": st.column_config.NumberColumn("Days", format="%d"),
            "fx_retention": st.column_config.NumberColumn("Retention", format="%.0f%%",
                                                          help="Share of closes since the anchor at/above the close before it"),
            "supply_l": "Supply",
            "trigger": st.column_config.NumberColumn("Trigger (close >)", format="₹ %.2f",
                                                     help="Top of the overhead shelf -- buy on a close above it"),
            "fx_stop": st.column_config.NumberColumn("Stop", format="₹ %.2f"),
            "fx_stop_pct": st.column_config.NumberColumn("Stop %", format="%.1f%%"),
            "shares": st.column_config.NumberColumn("Shares", format="%d"),
            "buy_value": st.column_config.NumberColumn("Buy ₹", format="₹ %.0f"),
            "sized_by": st.column_config.TextColumn("Sized by", help="stop risk = a stop-out loses your risk per trade "
                                                    "(½ = halved, stop > 10%); slot cap = capital ÷ max positions"),
            "fx_t1": st.column_config.NumberColumn("T1 2R (ref)", format="₹ %.2f",
                                                   help="Reference only: exiting at 2R halved returns in the backtest"),
            "fx_t2": st.column_config.NumberColumn("T2 shelf", format="₹ %.2f"),
            "edge_3m": st.column_config.NumberColumn("Edge 3m", format="%+.1f pp"),
            "edge_6m": st.column_config.NumberColumn("Edge 6m", format="%+.1f pp",
                                                     help="Median 6-month return vs the typical stock for this cell, 2016-26"),
            "edge_years": "Years +",
            "fx_adx": st.column_config.NumberColumn("ADX", format="%.0f"),
            "fx_bbp": st.column_config.NumberColumn("BB width pct", format="%.0f",
                                                    help="Bollinger width percentile vs the stock's last year (< 20 = squeeze)"),
            "fx_rsi": st.column_config.NumberColumn("RSI", format="%.0f"),
            "fx_dist_hi": st.column_config.NumberColumn("From high", format="%+.1f%%",
                                                        help="Distance from the 252-day CLOSING high -- the number Gate 1 "
                                                             "tests (within 15%). The scanner's '% from 52W High' uses "
                                                             "intraday highs, so the two can differ by a point or two."),
            "signal": st.column_config.TextColumn("Signal", help=SIGNAL_HELP),
            "val_rating": st.column_config.TextColumn("Valuation v5", help="Valuation v5.0 (Damodaran ROIC + Capital-Cycle + Expectations) "
                                                      "exact verdict matching Single-Stock Cockpit, with Trap Guardrails & Quality badge."),
            "val_track": st.column_config.TextColumn("Track", help="Native Valuation Track: BFSI_EXCESS_RETURN, CAPEX_EV_EBITDA, CYCLICAL_MIDCYCLE, or COMPOUNDER_2STAGE"),
            "val_exp_gap": st.column_config.NumberColumn("Exp Gap", format="%+.0f pp", help="Delivered growth/ROE minus Market-Implied growth/ROE (positive = low expectations)"),
            "val_cf_up": st.column_config.NumberColumn("Zero-Rerate", format="%+.0f%%", help="Counterfactual upside at today's spot multiple (zero multiple expansion)"),
            "val_trap_flag": st.column_config.TextColumn("Trap Flags", help="Active Value-Trap Guardrails (HARD_EXIT, Capital Glut, Earnings Decel, Retail Crowd Exit)"),
            "val_note": st.column_config.TextColumn("Val note", help="Main reason behind the quality grade and which "
                                                    "way it bends the verdict (may be too optimistic / too harsh), "
                                                    "or why the stock is not valued"),
            "val_band": st.column_config.TextColumn(
                "Val range", help="CMP percentile as a range across the assumptions the data cannot settle "
                                  "(hurdle, own-vs-peer weight, peer multiple ± its standard error, 3y/5y/TTM "
                                  "growth). A rating shown as BUY–HOLD means the range spans those ratings."),
            "val_pct": st.column_config.NumberColumn("Val pct", format="P%.0f",
                                                     help="Where today's price sits in the stock's own fair-value "
                                                          "distribution (P50 = fair, <P20 BUY zone, >P88 SELL zone)"),
            "val_cagr_base": st.column_config.NumberColumn("3y CAGR (base)", format="%+.0f%%",
                                                           help="Implied 3-year return at today's price if the base "
                                                                "scenario plays out, incl. dividend yield; compare with "
                                                                "the 12% hurdle"),
        },
        height=520, width="stretch", hide_index=True,
        on_select="rerun", selection_mode="single-row", key=f"tx_tbl_{preset_id}",
    )
    from utils.screener_chart import render_screener_chart, selected_row_indices
    sel = selected_row_indices(ev, len(v))
    picked = str(v.iloc[sel[0]]["_bare_tk"]).upper() if sel else (str(v.iloc[0]["_bare_tk"]).upper() if len(v) else "")
    if picked:
        render_screener_chart(picked, context_label="Techno-Funda Sweet Spot", key=f"tx_ch_{preset_id}_{picked}")
        b1, b2, _ = st.columns([1.8, 2.0, 2.2])
        if b1.button(f"🎛️ Open {picked} in Single-Stock Cockpit →", key=f"tx_go_ck_{preset_id}_{picked}", type="primary", width="stretch"):
            st.session_state["cockpit_ticker"] = picked
            st.session_state["tv_next_view"] = "🎛️ Single-Stock Cockpit"
            st.rerun()
        if b2.button(f"💰 Full Monte Carlo Valuation ({picked}) →", key=f"tx_go_val_{preset_id}_{picked}", width="stretch"):
            st.session_state["val_lab_ticker"] = picked
            st.session_state["tv_next_view"] = "💰 Valuation Lab"
            st.rerun()
    _dl_cols = ["ticker"] + [c for c in cols if c not in ("link", "ticker")]
    st.download_button("⬇️ Download CSV", v[_dl_cols].to_csv(index=False).encode(), f"techno_funda_{preset_id}.csv", "text/csv",
                       key=f"tx_dl_{preset_id}")


def _norm_nse_ticker(raw: str) -> str:
    s = str(raw or "").strip().upper()
    if not s or s.endswith((".NS", ".BO")) or s.startswith("^"):
        return s
    return s + ".NS"


def _deep_dive(df: pd.DataFrame):

    st.markdown("#### 🧾 Single-stock report (v6 format)")
    mkt = st.radio("Market", ["🇮🇳 India (NSE)", "🇺🇸 US"], horizontal=True, key="tx_mkt", label_visibility="collapsed")
    if mkt.endswith("US"):
        return _deep_dive_us()
    st.caption("Fresh 2-year daily bars, same logic as the table. While NSE is open, today's candle is treated as "
               "provisional and left out.")
    core_df = df[df["extended"] != True] if (df is not None and "extended" in df.columns) else df
    tickers = sorted(core_df["ticker"].dropna().unique().tolist()) if core_df is not None and "ticker" in core_df else []
    c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
    with c1:
        pick = st.selectbox("Stock", tickers, index=None, placeholder="Choose a stock", key="tx_pick")
        custom = st.text_input("…or any NSE symbol", value="", key="tx_custom", placeholder="e.g. ASIANHOTNR")
    # a stock you hold: fill buy price and date from My Book, once per stock picked (your edits then stand)
    t0 = _norm_nse_ticker(custom.strip().upper() or pick)
    mine = _holding(t0, set(tickers))
    for k, v in (("tx_held", False), ("tx_hp", 0.0), ("tx_hd", None)):
        st.session_state.setdefault(k, v)                   # defaults live here, so filling them in raises no widget warning
    if t0 and st.session_state.get("tx_filled_for") != t0:
        st.session_state["tx_filled_for"] = t0
        if mine:
            from utils import positions as _pos
            _fac, _ = _pos.split_factor_for_position(mine, t0)
            st.session_state["tx_held"] = True
            st.session_state["tx_hp"] = round(float(mine.get("entry_price") or 0.0) * _fac, 2)
            try:
                st.session_state["tx_hd"] = pd.Timestamp(mine["entry_date"]).date() if mine.get("entry_date") else None
            except Exception:
                st.session_state["tx_hd"] = None
        else:
            st.session_state["tx_held"], st.session_state["tx_hp"], st.session_state["tx_hd"] = False, 0.0, None
    with c2:
        held = st.toggle("I hold it", key="tx_held")
    with c3:
        hp = st.number_input("Bought @", min_value=0.0, step=1.0, key="tx_hp", disabled=not held)
    with c4:
        hd = st.date_input("Since", key="tx_hd", disabled=not held)
    risk = st.number_input("Risk per trade (₹)", min_value=500.0, value=10000.0, step=500.0, key="tx_riskrs")
    if mine:
        from utils import positions as _pos
        _fac, _basis = _pos.split_factor_for_position(mine, t0)
        _adj_ep = float(mine.get("entry_price") or 0) * _fac
        _sl_adj = float(mine["stop_loss"]) * _fac if mine.get("stop_loss") else 0.0
        _split_txt = f" (split-adjusted ×{_fac:.3g})" if _fac != 1.0 else ""
        st.caption(f"📒 In My Book: {mine.get('quantity') or '?'} shares @ ₹{_adj_ep:,.2f}{_split_txt} since "
                   f"{str(mine.get('entry_date') or '?')[:10]}" + (f", stop ₹{_sl_adj:,.2f}" if _sl_adj else
                   ", no stop set") + ". Filled in above.")
    t = _norm_nse_ticker(custom.strip().upper() or pick)
    if not t:
        return
    if held and (hp <= 0 or hd is None):
        st.warning("Held mode needs the buy price and date (the exit rule tracks the peak since then).")
        return
    live_src = "yahoo" if st.session_state.get("_loaded_live_mode") else None
    key = (t, hp if held else None, str(hd) if held else None, risk, live_src)
    if st.button(f"Run report for {t.replace('.NS', '').replace('.BO', '')}", key="tx_run", type="primary"):
        st.session_state["tx_last"] = key
    if st.session_state.get("tx_last") != key:
        return
    with st.spinner("Fetching 2 years of daily bars…"):
        h = _history_live(t) if live_src == "yahoo" else _history(t)
    if h is None or h.empty:
        st.error(f"No data for {t}.")
        return
    _is_ext = t.endswith(".NS") and t not in set(tickers)
    _visual_report(h, t.replace(".NS", ""), hp if held else None, hd if held else None, risk, extended=_is_ext)
    if held and mine:
        _update_holding(h, mine, hp, hd, risk)


@st.cache_data(ttl=3600, show_spinner=False)
def _sp500_names(mtime: float) -> dict:
    sp = pd.read_csv("data/sp500_tickers.csv")
    return dict(zip(sp.iloc[:, 0].astype(str), sp.get("name", sp.iloc[:, 0]).astype(str)))


def _deep_dive_us():
    """The same v6 technical read for a US stock: chart structure, volume anchor, supply, stop, size and exit rule."""
    st.caption("Fresh 2-year daily bars from Yahoo. While New York is open, today's candle is provisional and left out. "
               "⚠️ The v6 rules were built and backtested on NSE stocks only; on US stocks they are untested. The volume "
               "anchor needs about $0.6M traded that day (the ₹5 cr rule), so nearly every US day qualifies on value. "
               "Valuation below uses SEC filings (refreshed weekly) and the same v4.1 model with S&P 500 peers and a 9% "
               "hurdle; it too was calibrated on Indian stocks.")
    try:
        names = _sp500_names(os.path.getmtime("data/sp500_tickers.csv"))
    except Exception:
        names = {}
    c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
    with c1:
        pick = st.selectbox("Stock", sorted(names), index=None, placeholder="Choose an S&P 500 stock", key="tx_us_pick",
                            format_func=lambda t: f"{t} — {names.get(t, '')}")
        custom = st.text_input("…or any US symbol", value="", key="tx_us_custom", placeholder="e.g. PLTR, ARM")
    with c2:
        held = st.toggle("I hold it", key="tx_us_held")
    with c3:
        hp = st.number_input("Bought @ ($)", min_value=0.0, step=0.5, key="tx_us_hp", disabled=not held)
    with c4:
        hd = st.date_input("Since", value=None, key="tx_us_hd", disabled=not held)
    risk = st.number_input("Risk per trade ($)", min_value=10.0, value=500.0, step=50.0, key="tx_us_risk")
    t = re.sub(r"\.([A-Z])$", r"-\1", (custom.strip().upper() or pick or "").replace(".NS", ""))   # Yahoo: BRK-B, not BRK.B
    if not t:
        return
    if held and (hp <= 0 or hd is None):
        st.warning("Held mode needs the buy price and date (the exit rule tracks the peak since then).")
        return
    key = ("US", t, hp if held else None, str(hd) if held else None, risk)
    if st.button(f"Run report for {t}", key="tx_us_run", type="primary"):
        st.session_state["tx_us_last"] = key
    if st.session_state.get("tx_us_last") != key:
        return
    with st.spinner("Fetching 2 years of daily bars…"):
        h = _history_live(t)
    if h is None or h.empty:
        st.error(f"No data for {t}.")
        return
    h = h.copy()
    h.attrs["currency"] = "USD"
    _visual_report(h, t, hp if held else None, hd if held else None, risk)


def _holding(t, known: set):
    """The active My Book position for ticker `t` (old spellings resolved), or None."""
    if not t:
        return None
    try:
        from utils import positions as pos
        for p in pos.get_all_positions():
            if p.get("status") == "active" and (p.get("ticker") == t or (pos.resolve_ticker(p.get("ticker", ""), known) or "") == t):
                return p
    except Exception:
        return None
    return None


def _update_holding(h: pd.DataFrame, mine: dict, hp: float, hd, risk: float):
    """Write what the report found back to My Book: the buy details as entered, and the exit level as the stop."""
    from utils import positions as pos
    from utils.forensics import plan
    P = plan(h, hp, hd, risk)
    if not P:
        return
    r = P["r"]
    _ma50_v, _tr_v = float(r["ma50"]), float(P["trail"])
    _cands = [x for x in (_ma50_v, _tr_v) if np.isfinite(x)]
    close, lvl = float(r["close"]), (max(_cands) if _cands else float("nan"))
    old_stop = float(mine.get("stop_loss") or 0)
    changes, notes = {}, []
    if abs(float(mine.get("entry_price") or 0) - hp) > 0.005 or str(mine.get("entry_date") or "")[:10] != str(hd)[:10]:
        changes.update(entry_price=round(hp, 2), entry_date=str(hd)[:10])
        notes.append(f"buy price ₹{hp:,.2f} and date {hd}")
    if lvl < close and abs(lvl - old_stop) > 0.005:
        notes.append(f"stop ₹{old_stop:,.2f} → ₹{lvl:,.2f} (higher of the 50-day average and 15% below the peak since you bought)"
                     if old_stop else f"stop ₹{lvl:,.2f} (higher of the 50-day average and 15% below the peak since you bought)")
    st.markdown("#### 📒 Update My Book")
    if P["action"] == "EXIT":
        st.error(f"The exit rule fired on {pd.Timestamp(P['fired']):%d %b %Y}. If you sell, tick **Sold** on My Book "
                 "(or sync your broker) so it reaches the Journal.")
    if lvl < close and old_stop > lvl:
        notes = [n for n in notes if not n.startswith("stop")]
        st.caption(f"Your stop ₹{old_stop:,.2f} is already above this report's exit level ₹{lvl:,.2f}; it is left as it is.")
    if not notes:
        st.caption("My Book already matches this report.")
        return
    c = st.columns([3, 1])
    c[0].caption("Will save: " + "; ".join(notes) + ". Quantity, target and notes are not touched.")
    if c[1].button("💾 Update holding", key="tx_update", type="primary", use_container_width=True):
        if any(n.startswith("stop") for n in notes):
            changes["stop_loss"] = round(lvl, 2)
        pos.update_position(mine["ticker"], **changes)
        st.session_state["book_ver"] = st.session_state.get("book_ver", 0) + 1
        st.toast(f"{str(mine['ticker']).replace('.NS', '')} updated in My Book", icon="📒")
        st.rerun()


def _trade_plan_card(P: dict, name: str, h: pd.DataFrame, us: bool = False, extended: bool = False):
    """Entry, stop, targets and value zones in one place, with the dates the data is from."""
    from utils import trade_plan
    from utils.valuation import _series, value_stock
    from utils.valuation_view import ctx as _val_ctx, ctx_us as _val_ctx_us
    r, val, c = P["r"], None, None
    try:
        c = _val_ctx_us() if us else _val_ctx(extended=extended)
        if not c.annual.empty:
            hh = h[h.index > h.index[-1] - pd.Timedelta(days=365)] if isinstance(h.index, pd.DatetimeIndex) else h.tail(252)
            val = value_stock(name, c, price=float(r["close"]), hi52=float(hh["High"].max()), lo52=float(hh["Low"].min()))
    except Exception:
        val = None
    tp = trade_plan.build(P, val)
    st.markdown("#### 🎯 Trade plan")
    (st.success if tp["valid"] and P["action"] == "BUY NOW" else st.info if tp["valid"] else st.error)(
        f"**{P['action']}** — {tp['summary']}" if tp["summary"] else f"**{P['action']}** — no tradable plan today.")
    for f in tp["flags"]:
        st.warning(f)
    st.dataframe(tp["levels"], hide_index=True, use_container_width=True,
                 column_config={"level": "Level", "price": st.column_config.NumberColumn("Price", format=("$" if us else "₹") + "%.2f"),
                                "vs_now": st.column_config.NumberColumn("vs now", format="%+.1f%%"),
                                "source": "From", "note": "What it means"})
    fresh = [f"prices to {pd.Timestamp(h.index[-1]):%d %b %Y}"]
    try:
        if us:
            q = _series(c.quarterly, name, "np") if c is not None else pd.Series(dtype=float)
            if len(q):
                age = (pd.Timestamp.today() - q.index.max()).days
                fresh.append(f"latest US quarterly result {q.index.max():%b %Y}" + (" ⚠️ over 6 months old" if age > 200 else ""))
            from utils import fund_paths
            us_qf = fund_paths.resolve("data/us_fundamentals_quarterly.csv")
            if os.path.exists(us_qf):
                fresh.append(f"SEC filings refreshed {pd.Timestamp(os.path.getmtime(us_qf), unit='s'):%d %b %Y}")
        else:
            t = name if name.endswith((".NS", ".BO")) else name + ".NS"
            q = _series(c.quarterly, t, "np")
            if len(q):
                age = (pd.Timestamp.today() - q.index.max()).days
                fresh.append(f"latest quarterly result {q.index.max():%b %Y}" + (" ⚠️ over 6 months old" if age > 200 else ""))
            from utils import fund_paths
            in_qf = fund_paths.resolve("data/fundamentals_quarterly.csv")
            if os.path.exists(in_qf):
                fresh.append(f"fundamentals file refreshed {pd.Timestamp(os.path.getmtime(in_qf), unit='s'):%d %b %Y}")
    except Exception:
        pass
    st.caption("Data used: " + " · ".join(fresh) + ". Targets and stops are computed levels, not advice.")
    return val


def _visual_report(h: pd.DataFrame, name: str, held_price, held_date, risk: float, extended: bool = False):
    from utils.forensics import SUPPLY_LABEL, _p, events, plan, report
    from utils.forensics_chart import levels_ladder, price_chart, retention_chart

    P = plan(h, held_price, held_date, risk)
    if not P:
        st.error(f"{name}: fewer than 60 closed sessions -- aborted.")
        return
    r = P["r"]
    dc = P["df"]
    us = P.get("currency") == "USD"
    cur = "$" if us else "₹"
    cfg = {"displayModeBar": False}
    if P["provisional"]:
        st.caption(f"⏱️ {'New York' if us else 'NSE'} is open: today's candle is provisional and left out.")

    # headline tiles -- the report's decision block at a glance
    k = st.columns(6)
    k[0].metric("Action", P["action"], help="Gate 1 + GO + no near overhang = BUY NOW; GO under an overhang = "
                "BUY ON TRIGGER; held mode applies the exit rule")
    k[1].metric("Event", r["state"], f"day {r['days']}" if "days" in r else None, delta_color="off")
    k[2].metric("Supply", SUPPLY_LABEL.get(r["supply"], r["supply"]))
    if np.isfinite(r["stop"]) and 0 < r["stop"] < r["close"]:
        k[3].metric("Stop", f"{cur}{r['stop']:,.2f}", f"-{r['stop_pct']:.1f}%" + (" · ½ size" if r["half_size"] else ""),
                    delta_color="inverse")
    else:
        k[3].metric("Stop", "—", "stop invalid (<= 0)" if not (np.isfinite(r["stop"]) and r["stop"] > 0) else "price below stop", delta_color="off")
    if P["trigger"]:
        k[4].metric("Trigger (close >)", f"{cur}{P['trigger']:,.2f}", f"{(P['trigger'] / r['close'] - 1) * 100:+.1f}%",
                    delta_color="off")
    else:
        k[4].metric("Trend (Gate 1)", "PASS" if r["gate1"] else "FAIL",
                    f"{r['dist_ma50']:+.1f}% vs MA50", delta_color="off")
    _entry_px = r.get("entry", r["close"])
    k[5].metric("Size", f"{P['shares']:,} sh", f"{cur}{P['shares'] * _entry_px:,.0f}", delta_color="off",
                help=f"Risk {cur}{risk:,.0f} ÷ ({'trigger' if P['trigger'] else 'close'} − stop), halved when the stop is wider than 10%")

    val = _trade_plan_card(P, name, dc, us=us, extended=extended)
    st.plotly_chart(price_chart(P, name), use_container_width=True, config=cfg, key=f"tx_leg_price_{name}")

    if P.get("currency", "INR") == "INR":                        # NSE delivery %, surveillance, next results (utils/nse_data.py)
        try:
            from utils import nse_data as _nd
            _t = name if name.endswith((".NS", ".BO")) else name + ".NS"
            _dp = _nd.delivery_panel(20)
            _bits = []
            if len(_dp) and _t in _dp.columns and _dp[_t].notna().any():
                _last_del = _dp[_t].dropna()
                _bits.append(f"Delivery {_last_del.iloc[-1]:.0f}% on {pd.Timestamp(_last_del.index[-1]):%d %b} (20-day avg {_last_del.mean():.0f}%)")
            _sv, _ev = _nd.surveillance_map().get(_t), _nd.upcoming_events(30).get(_t)
            if _sv:
                _bits.append(f"⚠️ {_sv}")
            if _ev:
                _bits.append(f"📅 {_ev}")
            if _bits:
                st.caption(" · ".join(_bits))
        except Exception:
            pass
    c1, c2 = st.columns([1, 1])
    with c1:
        st.plotly_chart(levels_ladder(P), use_container_width=True, config=cfg, key=f"tx_leg_lad_{name}")
    with c2:
        fr = retention_chart(P)
        if fr is not None:
            st.plotly_chart(fr, use_container_width=True, config=cfg, key=f"tx_leg_ret_{name}")
        # the report's qualitative lines, as short cards
        sig = r.get("signature")
        notes = []
        if P["trig_a"]:
            notes.append(f"**Trigger A** · {P['trig_a']}")
        if P["trig_b"]:
            notes.append(f"**Trigger B** · {P['trig_b']}")
        if sig:
            notes.append(f"**Pullback** · {sig.lower()} -- down days {_p(r.get('dn_vs_med'), 2)}× median volume"
                         + (" ⭐ (best backtested cell with GO)" if sig == "ABSORPTION" else "")
                         + (" (not a warning in the backtest)" if sig == "DISTRIBUTION" else ""))
        if r.get("shakeout"):
            notes.append(f"**🪤 Shakeout** · {pd.Timestamp(r['shakeout_date']):%d %b}: broke {cur}{_p(r['shakeout_level'])}"
                         f" intraday, closed back above on {_p(r['shakeout_volx'], 2)}× volume")
        _sq = " (squeeze)" if np.isfinite(r.get("bbp", np.nan)) and r["bbp"] < 20 else ""
        notes.append(f"**Lens** · RSI {_p(r.get('rsi'), 0)} · ADX {_p(r.get('adx'), 0)} (+DI {_p(r.get('pdi'), 0)} / −DI {_p(r.get('ndi'), 0)}) · "
                     f"Bollinger width {_p(r.get('bbp'), 0)} pct{_sq}")
        ex = (f"**Exit rule** · MA50 {cur}{_p(r['ma50'])} ({r['dist_ma50']:+.1f}%), closes below {r['closes_below_ma50']}/2"
              + (f" · trail {cur}{P['trail']:,.2f} (0.85 × peak {cur}{P['peak']:,.2f})" if P["held"] else "")
              + (f" · **FIRED {pd.Timestamp(P['fired']):%d %b %Y}**" if P["fired"] is not None else " · not fired"))
        notes.append(ex)
        st.markdown("\n\n".join(f"- {n}" for n in notes))

    ev = events(dc)
    if len(ev):
        st.markdown(f"**Volume events, last 60 sessions** (≥ 3× median volume, ≥ {'$0.6M' if us else '₹5 cr'}) -- the "
                    "highest-volume one is the anchor")
        show = ev.sort_values("date", ascending=False).assign(
            date=lambda d_: pd.to_datetime(d_["date"]).dt.strftime("%d %b %Y"),
            anchor=np.where(ev.sort_values("date", ascending=False).anchor, "⚓", ""),
            turnover_cr=lambda d_: d_["turnover_cr"] * (10 if us else 1),
            retention=lambda d_: d_["retention"] * 100)
        st.dataframe(show[["anchor", "date", "vol_ratio", "clv", "direction", "turnover_cr", "close", "low", "days",
                           "retention", "state"]],
                     column_config={"anchor": "", "date": "Date",
                                    "vol_ratio": st.column_config.NumberColumn("Vol ×", format="%.1f×"),
                                    "clv": st.column_config.NumberColumn("CLV", format="%.2f"),
                                    "direction": "Dir",
                                    "turnover_cr": st.column_config.NumberColumn("Turnover", format="$%.0fM" if us else "₹%.0f cr"),
                                    "close": st.column_config.NumberColumn("Close", format=cur + "%.2f"),
                                    "low": st.column_config.NumberColumn("Low", format=cur + "%.2f"),
                                    "days": st.column_config.NumberColumn("Days ago", format="%d"),
                                    "retention": st.column_config.NumberColumn("Retention", format="%.0f%%"),
                                    "state": "Graded as anchor"},
                     hide_index=True, use_container_width=True)
    with st.expander("🧾 Full v6 report (text)"):
        st.code(report(dc, name, P=P), language=None)
    st.divider()
    from utils.valuation_view import render_stock
    hh = dc[dc.index > dc.index[-1] - pd.Timedelta(days=365)] if isinstance(dc.index, pd.DatetimeIndex) else dc.tail(252)
    render_stock(name, float(r["close"]), hi52=float(hh["High"].max()), lo52=float(hh["Low"].min()),
                 tech_buy=P["r"]["action"] == "BUY NOW" and not P["held"],
                 below_both=bool(r["close"] < r["ma50"] and r["close"] < r["ma200"]),
                 market="US" if us else "IN", precomputed=val, extended=extended, key_prefix="tx_legacy")
