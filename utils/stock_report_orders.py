"""
Armed Dhan v2 Conditional Order Ticket for `📋 Stock Report` (`utils/stock_report_orders.py`).
==============================================================================================
Reuses the existing battle-tested `utils/order_cards.py`, `utils/dhan_alert_orders.py`, and
`utils/order_cards_view._arm_dialog` (zero duplicated broker-order logic, 100% real-money
guardrails: SEBI fixed-IP proxy, ₹0.05 tick rounding, pre-open block, per-order/daily ₹ caps,
SENDING lock, live Dhan holding check for SELL legs, and 2-step confirmation receipt dialog).
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import streamlit as st


def _safe_pos_float(v: Any, default: float = 0.0) -> float:
    try:
        x = float(v)
        return x if (np.isfinite(x) and x > 0) else default
    except Exception:
        return default


def build_prefill_levels(
    ticker: str,
    R: Dict[str, Any],
    brief: Dict[str, Any],
    ck: Optional[Dict[str, Any]],
    df: Optional[pd.DataFrame],
) -> Dict[str, float]:
    """Derive exact pre-filled entry, pullback, swing stop, disaster GTT, and target levels."""
    from utils import dhan_alert_orders as dao, order_cards as oc

    px = _safe_pos_float(R.get("price"), 0.0)
    lad = (ck or {}).get("ladder") or {}
    s3 = (brief or {}).get("sec3_risk_targets") or {}
    tgts = s3.get("targets") or []

    # Disaster-Only GTT (-12% / 200-DMA)
    disaster = _safe_pos_float(lad.get("disaster_gtt"), 0.0)
    if disaster <= 0 and df is not None and not df.empty and "ticker" in df.columns:
        m = df[df["ticker"].astype(str).str.upper() == ticker.upper()]
        if not m.empty:
            disaster = _safe_pos_float(oc.disaster_gtt_prefill(m.iloc[0]).get("stop"), 0.0)
    if disaster <= 0 and px > 0:
        disaster = dao.tick_down(px * 0.88)

    swing_stop = _safe_pos_float(lad.get("swing_stop"), _safe_pos_float(s3.get("hard_stop"), disaster))
    if px > 0 and swing_stop >= px:
        swing_stop = dao.tick_down(px * 0.94)

    brk_trig = _safe_pos_float(lad.get("breakout_trigger"), 0.0)
    if brk_trig <= 0 and px > 0:
        brk_trig = dao.tick_up(px * 1.01)

    reclaim = _safe_pos_float(lad.get("pullback_hi"), _safe_pos_float(lad.get("reclaim_level"), 0.0))
    if reclaim <= 0 or (px > 0 and reclaim >= px):
        reclaim = dao.tick_down(px * 0.97) if px > 0 else 0.0

    target1 = 0.0
    for tg in tgts:
        val = _safe_pos_float(tg.get("price_num") or tg.get("price"), 0.0)
        if val > px:
            target1 = dao.tick_up(val)
            break
    if target1 <= 0 and px > 0:
        target1 = dao.tick_up(px * 1.20)

    return {
        "price": px,
        "breakout_trigger": dao.tick_up(brk_trig) if brk_trig > 0 else 0.0,
        "pullback_trigger": dao.tick_down(reclaim) if reclaim > 0 else 0.0,
        "swing_stop": dao.tick_down(swing_stop) if swing_stop > 0 else 0.0,
        "disaster_gtt": dao.tick_down(disaster) if disaster > 0 else 0.0,
        "target": target1,
    }


def render_order_ticket(
    ticker: str,
    df: pd.DataFrame,
    R: Dict[str, Any],
    brief: Dict[str, Any],
    ck: Optional[Dict[str, Any]] = None,
) -> None:
    """Render the Armed Dhan v2 Conditional Order Ticket + Open Cards + Kite GTT Copy Box."""
    from utils import dhan_alert_orders as dao
    from utils import order_cards as oc
    from utils import order_cards_view as ocv
    from utils import positions as pos

    t = ticker.upper() if ticker.upper().endswith((".NS", ".BO")) else f"{ticker.upper()}.NS"
    sym = t.replace(".NS", "").replace(".BO", "")
    cfg = dao.settings()
    token = st.session_state.get("dhan_token")
    dhan_ready = bool(cfg.get("alerts_enabled") and cfg.get("client_id") and token)
    lv = build_prefill_levels(t, R, brief, ck, df)
    ltp = lv["price"]

    # Check if currently held in My Book
    mine = pos.get_position(t) or pos.get_position(sym)
    is_held = bool(mine and mine.get("status") == "active")
    held_qty_book = int(mine.get("quantity") or 0) if is_held else 0

    with st.container(border=True):
        h1, h2 = st.columns([3.4, 1.4])
        h1.markdown(f"#### ⚡ Armed Conditional Order Ticket — `{sym}` (Dhan v2 + Order Cards)")
        if h2.button("🧾 Open All Orders →", key=f"sro_open_orders_{sym}", use_container_width=True):
            st.session_state["nav_page"] = "📊 Return Tracker"
            st.rerun()

        # Dhan live status line
        if dhan_ready:
            st.caption(
                f"🟢 **Dhan v2 Conditional Orders Ready** · Fixed-IP Proxy: {'✅ Active' if cfg.get('proxy') else 'Direct Server IP'} · "
                f"Caps: ₹{cfg['max_order']:,.0f}/order · ₹{cfg['max_buys']:,.0f} total armed buys · Sells require DDPI/eDIS."
            )
        else:
            missing = []
            if not cfg.get("alerts_enabled"):
                missing.append("`orders_enabled` + `alert_orders_enabled` secrets")
            if not cfg.get("client_id"):
                missing.append("`client_id`")
            if not token:
                missing.append("today's Dhan login (sync in Return Tracker → Import)")
            st.caption(
                f"🟡 **Order Cards Active** (Dhan live arming needs: {', '.join(missing)}) — "
                "you can save conditional cards now and 1-click arm them once Dhan is synced."
            )

        if is_held:
            st.info(
                f"📒 **In Your Book:** Active holding (`{held_qty_book or 'tracked'} shares` @ ₹{float(mine.get('entry_price') or 0):,.1f}). "
                f"Protective Stop-Loss or Target Trim modes can arm directly against your live Dhan holding."
            )

        # Show any existing open order cards for this stock right here
        all_cards = oc.load()
        my_open = [
            c for c in all_cards
            if str(c.get("ticker", "")).strip().upper().replace(".NS", "").replace(".BO", "") == sym
            and c.get("status") in ("WAITING", "READY", "ARMED", "UNCERTAIN")
        ]
        if my_open:
            st.markdown(f"**Active Order Cards on `{sym}` ({len(my_open)}):**")
            for c in my_open:
                cid = c["id"]
                op = oc.card_operator(c)
                c_col1, c_col2, c_col3 = st.columns([3.2, 1.1, 1.1])
                c_col1.caption(
                    f"**[{c['status']}]** {oc.mode_label(c['side'], op)} · Trigger `{dao.op_symbol(op)} ₹{float(c.get('trigger') or 0):,.2f}` · "
                    f"Qty `{c.get('qty') or 'all held'}` · Stop `₹{float(c.get('stop') or 0):,.2f}` · Valid `{c.get('valid_until')}`"
                )
                if c["status"] == "READY":
                    if c_col2.button("📲 Arm on Dhan", key=f"sro_arm_ex_{cid}", type="primary",
                                     disabled=not dhan_ready, use_container_width=True):
                        ocv._arm_dialog(cid, cfg, ltp if ltp > 0 else None)
                elif c["status"] == "ARMED":
                    c_col2.success("ARMED ✅")
                else:
                    c_col2.caption(c["status"])
                if c["status"] in ("WAITING", "READY"):
                    if c_col3.button("🗑️ Delete", key=f"sro_del_ex_{cid}", use_container_width=True):
                        oc.remove(cid)
                        st.toast(f"Removed {sym} order card.", icon="🗑️")
                        st.rerun()

        # Mode selector
        modes = [
            ("BUY_BRK", "🟢 BUY — Breakout Trigger (LTP ≥ Trigger)"),
            ("BUY_DIP", "🎯 BUY — Pullback Limit (LTP ≤ Trigger)"),
            ("SELL_SL", "🛡️ SELL — Protective Stop-Loss (LTP ≤ Stop)"),
            ("SELL_TGT", "💰 SELL — Profit Target Trim (LTP ≥ Target)"),
        ]
        default_idx = 2 if is_held else 0
        m_keys = [m[0] for m in modes]
        m_labs = dict(modes)
        mode = st.radio(
            "Order Type",
            m_keys,
            index=default_idx,
            format_func=lambda k: m_labs[k],
            horizontal=True,
            key=f"sro_mode_{sym}",
        )

        is_buy = mode.startswith("BUY")
        side = "BUY" if is_buy else "SELL"
        op = "GREATER_THAN_EQUAL" if mode in ("BUY_BRK", "SELL_TGT") else "LESS_THAN_EQUAL"

        # Default price levels by mode
        if mode == "BUY_BRK":
            def_trig = lv["breakout_trigger"] or ltp
            def_buf = dao.BUY_BUFFER * 100
        elif mode == "BUY_DIP":
            def_trig = lv["pullback_trigger"] or ltp
            def_buf = dao.BUY_BUFFER * 100
        elif mode == "SELL_SL":
            def_trig = lv["disaster_gtt"] or lv["swing_stop"]
            def_buf = dao.SL_BUFFER * 100
        else:
            def_trig = lv["target"] or (ltp * 1.15 if ltp > 0 else 0.0)
            def_buf = dao.SL_BUFFER * 100

        p1, p2, p3, p4 = st.columns([1.2, 1.2, 1.2, 1.1])
        trig = p1.number_input(
            f"Trigger ₹ ({dao.op_symbol(op)})",
            min_value=0.05,
            value=max(0.05, round(float(def_trig or 1.0), 2)),
            step=1.0,
            key=f"sro_trig_{sym}_{mode}",
        )

        if is_buy:
            sl_preset = p2.selectbox(
                "Stop-Loss Anchor",
                ["🛡️ Disaster-Only GTT (-12%/200D)", "📉 Cockpit Swing Stop", "✏️ Custom"],
                index=0,
                key=f"sro_slpre_{sym}_{mode}",
            )
            if sl_preset.startswith("🛡️"):
                stop = float(lv["disaster_gtt"] or lv["swing_stop"])
                p2.caption(f"Stop: **₹{stop:,.2f}**")
            elif sl_preset.startswith("📉"):
                stop = float(lv["swing_stop"] or lv["disaster_gtt"])
                p2.caption(f"Stop: **₹{stop:,.2f}**")
            else:
                stop = p2.number_input(
                    "Custom Stop ₹",
                    min_value=0.0,
                    value=max(0.0, round(float(lv["swing_stop"]), 2)),
                    step=1.0,
                    key=f"sro_slcust_{sym}_{mode}",
                )
            tgt = p3.number_input(
                "Target ₹ (ref)",
                min_value=0.0,
                value=max(0.0, round(float(lv["target"]), 2)),
                step=5.0,
                key=f"sro_tgt_{sym}_{mode}",
            )
        else:
            stop = trig if mode == "SELL_SL" else float(lv["disaster_gtt"])
            if mode == "SELL_SL":
                sl_pick = p2.radio(
                    "Quick Stop Pick",
                    ["Disaster GTT", "Swing Stop"],
                    horizontal=True,
                    key=f"sro_slpick_{sym}",
                )
                p2.caption(f"Disaster: ₹{lv['disaster_gtt']:,.1f} · Swing: ₹{lv['swing_stop']:,.1f}")
                if sl_pick == "Swing Stop" and lv["swing_stop"] > 0:
                    st.caption(f"Tip: set Trigger to **₹{lv['swing_stop']:,.2f}** for tight swing stop.")
            else:
                p2.caption(f"Current CMP: ₹{ltp:,.2f}")
            tgt = trig if mode == "SELL_TGT" else float(lv["target"])
            p3.caption(f"Valid for up to 365d on Dhan")

        buf_pct = p4.number_input(
            "Limit Buf %",
            min_value=0.25,
            max_value=5.0,
            value=round(float(def_buf), 2),
            step=0.25,
            key=f"sro_buf_{sym}_{mode}",
            help="BUY Limit = Trigger + Buffer% · SELL Limit = Trigger − Buffer% (snapped to ₹0.05 ticks)",
        )

        # Position Sizing (BUY) or Sell Qty (SELL)
        if is_buy:
            sz1, sz2, sz3, sz4 = st.columns([1.3, 1.2, 1.0, 1.1])
            sz_mode = sz1.radio("Sizing", ["Fixed ₹", "Risk %"], horizontal=True, key=f"sro_szm_{sym}_{mode}")
            if sz_mode == "Fixed ₹":
                ord_amt = sz2.number_input(
                    "Order ₹", min_value=1000.0, value=min(25_000.0, float(cfg["max_order"])),
                    step=5000.0, format="%.0f", key=f"sro_amt_{sym}_{mode}",
                )
                sz = oc.size_by_amount(ord_amt, trig, stop, cfg["max_order"], buffer=buf_pct / 100.0)
                sz3.caption(f"Auto Risk: −{sz['stop_pct']:.1f}%")
            else:
                cap_in = sz2.number_input("Capital ₹", min_value=50_000.0, value=1_000_000.0, step=50_000.0,
                                          format="%.0f", key=f"sro_cap_{sym}_{mode}")
                rpct_in = sz3.number_input("Risk %", min_value=0.1, max_value=3.0, value=1.0, step=0.25,
                                           key=f"sro_rp_{sym}_{mode}")
                sz = oc.size(cap_in, rpct_in, trig, stop, cfg["max_order"], buffer=buf_pct / 100.0)
            qty = int(sz4.number_input("Qty", min_value=0, value=max(1, int(sz["qty"])), step=1,
                                       key=f"sro_qty_{sym}_{mode}_{int(sz['qty'])}"))
            lim_px = dao.tick_up(trig * (1.0 + buf_pct / 100.0))
            ord_val = qty * lim_px
            risk_rs = max(0.0, (trig - stop) * qty) if stop > 0 and trig > stop else 0.0
            st.caption(
                f"**Order Preview:** When LTP `{dao.op_symbol(op)} ₹{trig:,.2f}` → **BUY {qty} sh CNC LIMIT @ ₹{lim_px:,.2f}** "
                f"(Order Value **₹{ord_val:,.0f}** · Stop Risk **−₹{risk_rs:,.0f}** @ ₹{stop:,.2f} · Dhan Cap ₹{cfg['max_order']:,.0f})"
            )
        else:
            q1, q2 = st.columns([1.8, 2.8])
            qty = int(q1.number_input(
                "Sell Qty (0 = 100% of live Dhan holding)",
                min_value=0,
                value=0,
                step=1,
                key=f"sro_sqty_{sym}_{mode}",
            ))
            lim_px = dao.tick_down(trig * (1.0 - buf_pct / 100.0))
            q_lbl = "100% of live Dhan holding" if qty == 0 else f"up to {qty} held shares"
            q2.markdown("")
            q2.caption(
                f"**Order Preview:** When LTP `{dao.op_symbol(op)} ₹{trig:,.2f}` → **SELL {q_lbl} CNC LIMIT @ ₹{lim_px:,.2f}**"
            )

        # Conditions + Paired Stop + Validity + Notes
        c_row1, c_row2, c_row3 = st.columns([1.5, 1.0, 2.0])
        cond_opt = c_row1.selectbox(
            "EOD Slow Gate Conditions",
            ["Price-only (READY immediately)", "Breakout leader (Gate-1 + BUY + RS≥0)", "RS turning up (RS 1M≥0 + Gate-1)"],
            index=0,
            key=f"sro_cond_{sym}_{mode}",
            help="Price-only starts READY so you can arm on Dhan right away. Adding EOD conditions puts the card in WAITING until the nightly pipeline confirms all pass.",
        )
        cond_map = {
            "Price-only (READY immediately)": [],
            "Breakout leader (Gate-1 + BUY + RS≥0)": list(oc.PRESETS["Breakout leader"]),
            "RS turning up (RS 1M≥0 + Gate-1)": list(oc.PRESETS["RS turning up"]),
        }
        conds = cond_map[cond_opt]
        valid_days = int(c_row2.number_input("Valid (days)", min_value=1, max_value=365, value=30, step=5,
                                             key=f"sro_days_{sym}_{mode}"))
        verdict_tag = (R.get("verdict") or {}).get("tag") or ""
        notes = c_row3.text_input(
            "Order Thesis / Notes",
            value=f"Stock Report: {verdict_tag} ({mode})".strip(),
            key=f"sro_notes_{sym}_{mode}",
        )

        pair_sl = False
        if is_buy and stop > 0 and stop < trig:
            pair_sl = st.checkbox(
                f"🛡️ Also save a paired Protective Stop-Loss Card (`SELL ≤ ₹{stop:,.2f}`, ready to arm on Dhan once BUY fills)",
                value=True,
                key=f"sro_pair_{sym}_{mode}",
            )

        # Cross warning
        cross_w = dao._cross_warning(side, op, trig, ltp if ltp > 0 else None)
        if cross_w:
            st.warning(f"⚠️ {cross_w}")

        bad = (is_buy and (qty < 1 or trig <= stop)) or trig <= 0
        if bad:
            st.caption("A BUY order requires Qty ≥ 1 and Trigger strictly above Stop-Loss.")

        b_save, b_arm, b_kite = st.columns([1.6, 1.9, 1.3])
        if b_save.button("🧾 Save Order Card", key=f"sro_save_{sym}_{mode}", disabled=bad, use_container_width=True):
            card = oc.add_card(
                t, side, trig, stop, tgt if tgt > 0 else None, qty, conds,
                valid_days=valid_days, notes=notes, buffer=buf_pct / 100.0,
                ready_now=(len(conds) == 0), trigger_op=op, sync=True,
            )
            if pair_sl and is_buy and stop > 0:
                oc.add_card(
                    t, "SELL", stop, stop, tgt if tgt > 0 else None, qty, [],
                    valid_days=max(valid_days, 60),
                    notes=f"Paired Stop for {sym} BUY ({card['id'][:8]})",
                    buffer=dao.SL_BUFFER, ready_now=True, trigger_op="LESS_THAN_EQUAL", sync=True,
                )
            st.toast(f"Saved {sym} {card['status']} order card" + (" + paired Stop card!" if pair_sl else "!"), icon="✅")
            st.rerun()

        can_arm_now = bool(dhan_ready and not bad and len(conds) == 0)
        arm_help = (
            "Creates the READY order card and opens the 2-step Dhan v2 confirmation receipt before sending anything."
            if can_arm_now else
            ("Price-only mode required to arm immediately on Dhan (EOD conditions wait for nightly check)."
             if len(conds) > 0 else "Enable Dhan switches + sync today's Dhan login to arm live.")
        )
        if b_arm.button("⚡ Save & Arm Live on Dhan →", key=f"sro_arm_now_{sym}_{mode}", type="primary",
                        disabled=not can_arm_now, help=arm_help, use_container_width=True):
            card = oc.add_card(
                t, side, trig, stop, tgt if tgt > 0 else None, qty, [],
                valid_days=valid_days, notes=notes, buffer=buf_pct / 100.0,
                ready_now=True, trigger_op=op, sync=True,
            )
            if pair_sl and is_buy and stop > 0:
                oc.add_card(
                    t, "SELL", stop, stop, tgt if tgt > 0 else None, qty, [],
                    valid_days=max(valid_days, 60),
                    notes=f"Paired Stop for {sym} BUY ({card['id'][:8]})",
                    buffer=dao.SL_BUFFER, ready_now=True, trigger_op="LESS_THAN_EQUAL", sync=True,
                )
            ocv._arm_dialog(card["id"], cfg, ltp if ltp > 0 else None)

        show_kite = b_kite.toggle("📋 Kite GTT Ticket", value=False, key=f"sro_kite_tog_{sym}_{mode}")
        if show_kite:
            kite_txt = (
                f"Zerodha Kite GTT ({'OCO' if (is_buy and stop > 0) else 'Single'}):\n"
                f"  Symbol:  NSE:{sym}\n"
                f"  Side:    {side} (CNC LIMIT)\n"
                f"  Trigger: {dao.op_symbol(op)} ₹{trig:,.2f}\n"
                f"  Limit:   ₹{lim_px:,.2f} ({'+' if is_buy else '-'}{buf_pct:.2f}% buffer)\n"
                f"  Qty:     {qty if qty > 0 else 'ALL HELD'}\n"
                + (f"  Stop:    ₹{stop:,.2f} (Set OCO SL once filled)\n" if is_buy and stop > 0 else "")
                + (f"  Target:  ₹{tgt:,.2f}\n" if tgt > 0 else "")
                + f"  Valid:   {valid_days} days"
            )
            st.code(kite_txt, language="text")
