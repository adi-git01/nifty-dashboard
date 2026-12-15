"""Portfolio Manager -> 🧾 Orders: conditional order cards, armed & modified live on Dhan (utils/order_cards.py)."""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st

from utils import order_cards as oc
from utils.dhan_orders import IST

BADGE = {"WAITING": "⏳ WAITING", "READY": "🟢 READY", "ARMED": "📲 ARMED", "DONE": "✅ DONE", "CANCELLED": "✖️ CANCELLED",
         "EXPIRED": "⌛ EXPIRED", "FAILED": "❌ FAILED", "UNCERTAIN": "⚠️ UNCERTAIN"}


def _row(df: pd.DataFrame, ticker: str):
    if df is None or df.empty or "ticker" not in df.columns:
        return None
    r = df[df["ticker"] == ticker]
    return r.iloc[0] if len(r) else None


def _fmt_rs(val) -> str:
    try:
        if val is None or pd.isna(val):
            return "—"
        return f"{float(val):+.1f}"
    except (TypeError, ValueError):
        return "—"


def _flash(kind: str, msg: str) -> None:
    st.session_state["oc_flash"] = (kind, msg)


def _show_flash() -> None:
    fl = st.session_state.pop("oc_flash", None)
    if not fl:
        return
    kind, msg = fl
    if kind == "success":
        st.success(msg)
    elif kind == "warning":
        st.warning(msg)
    else:
        st.error(msg)


def _portfolio_nav(df: pd.DataFrame) -> float:
    """Real active portfolio NAV from My Book (falls back to ₹10,00,000 if empty)."""
    try:
        from utils import positions as pos
        summary = pos.get_summary(df)
        nav = float(summary.get("current_value") or summary.get("total_invested") or 0)
        if nav >= 10_000:
            return round(nav, -2)
    except Exception:
        pass
    return float(st.session_state.get("oc_capital", 1_000_000.0))


def _active_positions() -> List[Dict[str, Any]]:
    try:
        from utils import positions as pos
        return pos.get_all_positions(status="active")
    except Exception:
        return []


def _condition_builder(key: str) -> list:
    conds = st.session_state.setdefault(f"{key}_conds", [])
    pc1, pc2 = st.columns([3, 1])
    preset = pc1.selectbox("Start from a preset", ["—"] + list(oc.PRESETS), key=f"{key}_preset")
    if pc2.button("Use preset", key=f"{key}_use") and preset != "—":
        st.session_state[f"{key}_conds"] = [dict(c) for c in oc.PRESETS[preset]]
        st.rerun()
    fields = {**{k: v for k, v in oc.NUMERIC.items()}, **{k: v[0] for k, v in oc.CHOICE.items()}, **oc.FLAG}
    c1, c2, c3, c4 = st.columns([3, 2, 3, 1])
    f = c1.selectbox("Condition", list(fields), format_func=lambda k: fields[k], key=f"{key}_f")
    if f in oc.NUMERIC:
        op = c2.selectbox("op", oc.OPS_NUM, key=f"{key}_op")
        val = c3.number_input("value", value=0.0, step=1.0, key=f"{key}_v")
    elif f in oc.CHOICE:
        op = c2.selectbox("op", ["in", "not in"], key=f"{key}_op_c")
        val = c3.multiselect("values", oc.CHOICE[f][1], default=oc.CHOICE[f][1][:1], key=f"{key}_v_c")
    else:
        op = "is"
        val = c3.selectbox("value", [True, False], format_func=lambda b: "yes" if b else "no", key=f"{key}_v_f")
    if c4.button("➕", key=f"{key}_add", help="Add this condition"):
        if f in oc.CHOICE and not val:
            st.warning("Pick at least one value for this condition.")
        else:
            conds.append(dict(field=f, op=op, value=val))
            st.rerun()
    for i, c in enumerate(list(conds)):
        a, b = st.columns([8, 1])
        a.write(f"• {oc.label(c)}")
        if b.button("✖", key=f"{key}_rm_{i}"):
            conds.pop(i)
            st.rerun()
    if not conds:
        st.caption("No conditions (price trigger only): card starts READY so you can arm it right away.")
    return conds


# ------------------------------------------------------------------ 2-step confirmation dialog
@st.dialog("📲 Confirm Dhan Conditional Order")
def _arm_dialog(card_id: str, cfg: dict, ltp: Optional[float]) -> None:
    from utils import dhan_alert_orders as dao
    from utils import dhan_orders as do

    token = st.session_state.get("dhan_token")
    fresh_cards = oc.load()
    card = next((c for c in fresh_cards if c.get("id") == card_id), None)
    if not card:
        st.error("Card not found.")
        return

    sym = card["ticker"].replace(".NS", "")
    op = oc.card_operator(card)
    held = 0.0
    if card["side"] == "SELL":
        try:
            held_map = dao.held_quantities(token)
            st.session_state["oc_dhan_held"] = held_map
            held = held_map.get(sym, 0.0)
        except Exception as e:
            st.error(f"Could not verify live Dhan holding: {str(e)[:240]}")
            if st.button("Close", key=f"dlg_close_err_{card_id}"):
                st.rerun()
            return

    leg = oc.dhan_leg(card, held_qty=held, ltp=ltp)
    if not leg:
        st.error(f"Nothing to arm: you hold 0 shares of {sym} in Dhan." if card["side"] == "SELL" else "Nothing to arm.")
        if st.button("Close", key=f"dlg_close_empty_{card_id}"):
            st.rerun()
        return

    val_rs = leg["qty"] * leg["limit"]
    risk_rs = max(0.0, (leg["trigger"] - float(card.get("stop") or 0)) * leg["qty"]) if card["side"] == "BUY" and card.get("stop") else 0.0
    buf_pct = float(card.get("buffer", dao.SL_BUFFER if card["side"] == "SELL" else dao.BUY_BUFFER)) * 100
    st.markdown(f"### {sym} — {oc.mode_label(card['side'], op)}")
    receipt = pd.DataFrame([
        ("Order", leg["text"]),
        ("Trigger condition", f"NSE_EQ LTP {dao.op_symbol(op)} ₹{leg['trigger']:,.2f} (ONCE)"),
        ("Order sent on trigger", f"{leg['side']} {leg['qty']} CNC LIMIT @ ₹{leg['limit']:,.2f} ({'+' if card['side']=='BUY' else '-'}{buf_pct:.2f}% buf)"),
        ("Order value", f"₹{val_rs:,.0f} (cap ₹{cfg['max_order']:,.0f})"),
        ("Risk to stop", f"₹{risk_rs:,.0f} (stop ₹{card['stop']:,.2f})" if risk_rs > 0 else "—"),
        ("Dhan expiry", str(card.get("valid_until") or "—")),
        ("Sending route", "Registered fixed-IP proxy ✅" if cfg.get("proxy") else "Server IP (must be registered on Dhan)"),
    ], columns=["Field", "Details"])
    st.dataframe(receipt, hide_index=True, use_container_width=True)

    if leg.get("warn"):
        st.warning(f"⚠️ **Immediate execution risk:** {leg['warn']}")
    dups = dao.duplicate_open(card, fresh_cards)
    if dups:
        st.warning(f"⚠️ You already have {len(dups)} other open {card['side']} card(s) on **{sym}** — check before arming a duplicate.")
    if card["side"] == "SELL":
        st.caption(f"Live Dhan holding verified: **{int(held)} shares**. Selling requires DDPI or eDIS enabled in Dhan.")

    blocker = dao.check(card, leg, held, fresh_cards, cfg)
    if blocker:
        st.error(f"Blocked: {blocker}")

    c1, c2 = st.columns([2, 1])
    if c1.button("✅ Confirm & Arm on Dhan", type="primary", disabled=bool(blocker or not token),
                 key=f"dlg_confirm_{card_id}", use_container_width=True):
        try:
            state = dao.arm(
                card, leg, token, cfg, do.security_ids(), held, fresh_cards, store=oc.STORE,
                on_done=lambda s: dict(
                    status={"ARMED": "ARMED", "UNCERTAIN": "UNCERTAIN"}.get(s["status"], card["status"]),
                    history=oc._hist(card, f"arm: {s['status']}" + (f" ({s.get('message', '')[:80]})" if s.get("message") else "")),
                ),
            )
            if state["status"] == "ARMED":
                _flash("success", f"ARMED on Dhan (id {state.get('dhan_alert_id')}): {leg['text']}")
            else:
                _flash("error", f"{state['status']}: {state.get('message') or leg['text']}")
        except Exception as e:
            _flash("error", str(e)[:300])
        st.rerun()
    if c2.button("Cancel", key=f"dlg_cancel_{card_id}", use_container_width=True):
        st.rerun()


# ------------------------------------------------------------------ unprotected holdings & fill handoff
def _unprotected_strip(held_map: Dict[str, float], cards: List[Dict[str, Any]], df: pd.DataFrame) -> None:
    unp = oc.unprotected_holdings(held_map, cards, _active_positions(), df)
    if not unp:
        return
    with st.expander(f"🛡️ {len(unp)} Dhan holding(s) have no stop-loss card yet — create in 1 click", expanded=False):
        tbl = pd.DataFrame([
            dict(Protect=True, Stock=u["symbol"], Held=u["held_qty"], LTP=u["price"],
                 Stop=u["stop"], Dist=f"{u['dist_pct']:+.1f}%" if u["dist_pct"] is not None else "—",
                 Source=u["stop_source"])
            for u in unp
        ])
        ed = st.data_editor(
            tbl, key=f"oc_unp_tbl_{len(unp)}", hide_index=True, use_container_width=True,
            disabled=["Stock", "Held", "LTP", "Dist", "Source"],
            column_config={
                "Protect": st.column_config.CheckboxColumn("Protect"),
                "Stop": st.column_config.NumberColumn("Stop ₹", min_value=0.05, step=0.5, format="%.2f"),
                "LTP": st.column_config.NumberColumn("LTP ₹", format="₹%.2f"),
            },
        )
        if st.button("🛡️ Create READY Stop Cards for Selected", type="primary", key="oc_unp_create"):
            made = 0
            for u, (_, r) in zip(unp, ed.iterrows()):
                if r["Protect"] and pd.notna(r["Stop"]) and float(r["Stop"]) > 0:
                    sl = float(r["Stop"])
                    oc.add_card(u["ticker"], "SELL", sl, sl, None, 0, [], valid_days=30,
                                notes=f"Protective stop ({u['stop_source']})", trigger_op="LESS_THAN_EQUAL",
                                ready_now=True, sync=True)
                    made += 1
            _flash("success", f"Created {made} READY stop-loss card(s). Review and arm them on Dhan.")
            st.rerun()


def _fill_handoff_banner(cards: List[Dict[str, Any]]) -> None:
    specs = []
    for c in cards:
        sp = oc.stop_card_spec_from_buy(c, cards)
        if sp:
            specs.append((c, sp))
    if not specs:
        return
    with st.container(border=True):
        st.markdown(f"**🛡️ Buy Fill → Stop-Loss Handoff ({len(specs)})** — recent filled BUY card(s) have a saved stop-loss not yet turned into a SELL card:")
        for c, sp in specs[:5]:
            sym = sp["ticker"].replace(".NS", "")
            a, b = st.columns([4, 2])
            a.caption(f"**{sym}** bought {c.get('qty')} @ trigger ₹{c['trigger']:,.2f} · saved stop **₹{sp['stop']:,.2f}**")
            if b.button(f"🛡️ Create Stop Card (≤ ₹{sp['stop']:,.2f})", key=f"oc_handoff_{c['id']}"):
                oc.add_card(sp["ticker"], "SELL", sp["trigger"], sp["stop"], sp["target"], 0, [],
                            valid_days=30, notes=sp["notes"], trigger_op="LESS_THAN_EQUAL",
                            ready_now=True, sync=True)
                _flash("success", f"Created READY protective stop card for {sym} (≤ ₹{sp['stop']:,.2f}).")
                st.rerun()


# ------------------------------------------------------------------ new card form
def _new_card(df: pd.DataFrame, cfg: dict, cards: list, nav: float) -> None:
    from utils import dhan_alert_orders as dao
    from utils.stock_picker import pick
    st.markdown("#### ➕ New order card")
    t = pick("Stock", "oc_stock", df)
    if not t:
        st.caption("Pick a stock: entry, stop and target are filled in from its evening chart read.")
        return
    t = t if t.upper().endswith((".NS", ".BO")) else t.upper() + ".NS"
    if t.endswith(".BO"):
        st.warning("Dhan conditional orders here support NSE (.NS) equities only.")
        return
    row = _row(df, t)
    pre = oc.prefill(row) if row is not None else dict(price=0.0, entry=0.0, dip=0.0, stop=0.0, target=0.0, action="", supply="")
    if row is not None:
        st.caption(f"Now ₹{pre['price']:,.2f} · chart: {pre['action'] or '—'} · supply: {pre['supply'] or '—'} · "
                   f"RS 1M {_fmt_rs(row.get('rs_1m'))} / 3M {_fmt_rs(row.get('rs_3m'))}")

    side = st.radio("Order", ["BUY", "SELL"], horizontal=True, key=f"oc_side_{t}",
                    format_func=lambda s: "Buy" if s == "BUY" else "Sell (on Dhan holding)")
    use_disaster_gtt = False
    if side == "BUY":
        op = st.radio("Trigger mode", ["GREATER_THAN_EQUAL", "LESS_THAN_EQUAL"], horizontal=True, key=f"oc_op_{t}_BUY",
                      format_func=lambda o: "Breakout (price ≥)" if o == "GREATER_THAN_EQUAL" else "Pullback Dip (price ≤)")
        default_trig = float(pre["entry"]) if op == "GREATER_THAN_EQUAL" else float(pre["dip"] or pre["entry"])
        trig_lbl = "Buy when price ≥ ₹" if op == "GREATER_THAN_EQUAL" else "Buy on dip ≤ ₹"
    else:
        op = st.radio("Trigger mode", ["LESS_THAN_EQUAL", "GREATER_THAN_EQUAL"], horizontal=True, key=f"oc_op_{t}_SELL",
                      format_func=lambda o: "Stop-Loss (price ≤)" if o == "LESS_THAN_EQUAL" else "Target / Trim (price ≥)")
        default_trig = float(pre["stop"]) if op == "LESS_THAN_EQUAL" else float(pre["target"] or pre["price"])
        trig_lbl = "Sell stop ≤ ₹" if op == "LESS_THAN_EQUAL" else "Sell target ≥ ₹"
        if op == "LESS_THAN_EQUAL" and row is not None:
            _dg = oc.disaster_gtt_prefill(row)
            if _dg.get("stop", 0) > 0:
                use_disaster_gtt = st.checkbox(
                    f"🛡️ Use Disaster-Only GTT (₹{_dg['stop']:,.2f}, {_dg['dist_pct']:+.1f}% vs CMP — wider than 50-DMA noise)",
                    value=False,
                    key=f"oc_disaster_gtt_{t}",
                    help=_dg["note"],
                )
                if use_disaster_gtt:
                    default_trig = float(_dg["stop"])
                    st.caption(f"💡 {_dg['note']}")

    c1, c2, c3 = st.columns(3)
    _trig_suffix = "_dg" if use_disaster_gtt else ""
    trig = c1.number_input(trig_lbl, value=default_trig, min_value=0.0, step=0.5, format="%.2f",
                           key=f"oc_trig_{t}_{side}_{op}{_trig_suffix}")
    stop = c2.number_input("Stop ₹", value=float(pre["stop"]), min_value=0.0, step=0.5, format="%.2f", key=f"oc_stop_{t}")
    tgt = c3.number_input("Target ₹ (alert only)", value=float(pre["target"]), min_value=0.0, step=1.0,
                          format="%.2f", key=f"oc_tgt_{t}")

    b_default = 1.0 if side == "BUY" else 2.0
    qty = 0
    if side == "BUY":
        sz_mode = st.radio("Position sizing", ["AMOUNT", "RISK"], horizontal=True, key=f"oc_szmode_{t}",
                           format_func=lambda m: "Fixed ₹ Amount (auto risk from SL)" if m == "AMOUNT" else "Portfolio Risk % (equal-risk)")
        if sz_mode == "AMOUNT":
            s1, s2, s3 = st.columns([2.2, 1.3, 1.3])
            default_amt = min(25_000.0, float(cfg["max_order"]))
            amt = s1.number_input("Order amount ₹", value=default_amt, min_value=500.0, step=5_000.0,
                                  format="%.0f", key=f"oc_amt_{t}")
            buf_pct = s2.number_input("Limit buf %", value=b_default, min_value=0.25, max_value=5.0, step=0.25,
                                      key=f"oc_buf_{t}_BUY", help="Limit price = trigger + buffer%")
            sz = oc.size_by_amount(amt, trig, stop, cfg["max_order"], buffer=buf_pct / 100.0)
            sig = ("AMT", round(amt, 0), round(trig, 2), round(stop, 2), round(buf_pct, 2))
            sig_key, qty_key = f"oc_sig_{t}", f"oc_qty_{t}"
            if st.session_state.get(sig_key) != sig:
                st.session_state[sig_key] = sig
                st.session_state[qty_key] = int(sz["qty"])
            qty = int(s3.number_input("Quantity", min_value=0, step=1, key=qty_key))
        else:
            r1, r2 = st.columns([2.0, 1.4])
            cap = r1.number_input("Total portfolio ₹", value=float(nav), min_value=10_000.0, step=50_000.0,
                                  format="%.0f", key=f"oc_cap_{t}", help="Your total portfolio capital (not this single trade)")
            risk = r2.number_input("Max portfolio risk %", value=1.0, min_value=0.1, max_value=5.0, step=0.25,
                                   key=f"oc_risk_{t}", help="Max % of total portfolio lost if stop hits")
            r3, r4 = st.columns([1.7, 1.7])
            buf_pct = r3.number_input("Limit buf %", value=b_default, min_value=0.25, max_value=5.0, step=0.25,
                                      key=f"oc_buf_{t}_BUY", help="Limit price = trigger + buffer%")
            sz = oc.size(cap, risk, trig, stop, cfg["max_order"], buffer=buf_pct / 100.0)
            sig = ("RISK", round(cap, 0), round(risk, 3), round(trig, 2), round(stop, 2), round(buf_pct, 2))
            sig_key, qty_key = f"oc_sig_{t}", f"oc_qty_{t}"
            if st.session_state.get(sig_key) != sig:
                st.session_state[sig_key] = sig
                st.session_state[qty_key] = int(sz["qty"])
            qty = int(r4.number_input("Quantity", min_value=0, step=1, key=qty_key))

        eff_val = qty * sz["limit"]
        eff_risk = max(0.0, (trig - stop) * qty) if stop > 0 and trig > stop else 0.0
        nav_risk_pct = (eff_risk / nav * 100.0) if nav > 0 and eff_risk > 0 else 0.0
        st.caption(
            f"Order: **₹{eff_val:,.0f}** ({qty} sh @ limit ₹{sz['limit']:,.2f}) · "
            f"Stop risk: **−₹{eff_risk:,.0f}** (−{sz['stop_pct']:.1f}% on trade · {nav_risk_pct:.2f}% of NAV)"
            + (f" · {sz['note']}" if sz.get("note") else "") + f" · cap ₹{cfg['max_order']:,.0f}"
        )
    else:
        s1, s2 = st.columns([2, 2])
        qty = int(s1.number_input("Sell qty (0 = all Dhan-held)", value=0, min_value=0, step=1, key=f"oc_sqty_{t}",
                                  help="Leave 0 to sell 100% of your live Dhan holding, or enter a partial trim quantity."))
        buf_pct = s2.number_input("Limit buffer % below trigger", value=b_default, min_value=0.25, max_value=5.0, step=0.25,
                                  key=f"oc_buf_{t}_SELL", help="Limit price = trigger − buffer%")
        snap_t = dao.tick_up(trig) if op == "GREATER_THAN_EQUAL" else dao.tick_down(trig)
        lim_prev = dao.tick_down(snap_t * (1 - buf_pct / 100.0)) if snap_t > 0 else 0.0
        st.caption(f"Quantity = {'all held in Dhan' if qty == 0 else f'up to {qty} shares (capped at live Dhan holding)'} · "
                   f"limit ₹{lim_prev:,.2f} (−{buf_pct:.2f}%).")

    warn = dao._cross_warning(side, op, trig, pre["price"] if pre["price"] > 0 else None)
    if warn:
        st.warning(warn)
    dups = dao.duplicate_open(dict(id="", ticker=t, side=side), cards)
    if dups:
        same_op = [d for d in dups if oc.card_operator(d) == op]
        if same_op:
            st.warning(f"⚠️ Duplicate check: you already have {len(same_op)} open {oc.mode_label(side, op)} card(s) on **{t.replace('.NS', '')}**.")
        else:
            st.info(f"Note: {len(dups)} other open {side} card(s) exist on {t.replace('.NS', '')} with a different trigger direction.")

    st.markdown("**Conditions** (checked every evening; all must pass)")
    conds = _condition_builder(f"oc_{t}")
    v1, v2 = st.columns([1, 3])
    days = v1.number_input("Valid for days", value=30, min_value=1, max_value=365, step=5, key=f"oc_days_{t}")
    notes = v2.text_input("Notes", key=f"oc_notes_{t}")
    bad = (side == "BUY" and (qty < 1 or trig <= stop)) or trig <= 0
    if st.button("✅ Create card", type="primary", disabled=bad, key=f"oc_create_{t}"):
        ready_now = not conds
        card = oc.add_card(t, side, trig, stop, tgt or None, qty, list(conds), valid_days=int(days),
                           notes=notes, buffer=buf_pct / 100.0, ready_now=ready_now, trigger_op=op)
        st.session_state.pop(f"oc_{t}_conds", None)
        _flash("success", f"Order card created for {t.replace('.NS', '')} ({card['status']}).")
        st.rerun()
    if bad:
        st.caption("A buy needs quantity ≥ 1 and a trigger above the stop.")


# ------------------------------------------------------------------ inline edit / live trail drawer
def _edit_drawer(card: dict, cfg: dict, cards: list, ltp: Optional[float], held_map: Optional[dict]) -> None:
    from utils import dhan_alert_orders as dao
    from utils import dhan_orders as do

    k = card["id"]
    sym = card["ticker"].replace(".NS", "")
    is_armed = card["status"] == "ARMED"
    cur_op = oc.card_operator(card)
    cur_buf = float(card.get("buffer", dao.SL_BUFFER if card["side"] == "SELL" else dao.BUY_BUFFER)) * 100
    lbl = "✏️ Modify / Trail live on Dhan" if is_armed else "✏️ Edit card"
    with st.expander(lbl, expanded=False):
        e1, e2, e3 = st.columns(3)
        new_trig = e1.number_input("Trigger ₹", value=float(card["trigger"]), min_value=0.05, step=0.5,
                                   format="%.2f", key=f"ed_trig_{k}")
        new_stop = e2.number_input("Stop ₹", value=float(card.get("stop") or 0), min_value=0.0, step=0.5,
                                   format="%.2f", key=f"ed_stop_{k}")
        new_buf = e3.number_input("Limit buf %", value=cur_buf, min_value=0.25, max_value=5.0, step=0.25,
                                  key=f"ed_buf_{k}")
        e4, e5, e6 = st.columns(3)
        ops = ["GREATER_THAN_EQUAL", "LESS_THAN_EQUAL"] if card["side"] == "BUY" else ["LESS_THAN_EQUAL", "GREATER_THAN_EQUAL"]
        new_op = e4.selectbox("Mode", ops, index=ops.index(cur_op) if cur_op in ops else 0,
                              format_func=lambda o: oc.mode_label(card["side"], o), key=f"ed_op_{k}")
        new_qty = int(e5.number_input("Qty (0=all held)" if card["side"] == "SELL" else "Quantity",
                                      value=int(card.get("qty") or 0), min_value=0 if card["side"] == "SELL" else 1,
                                      step=1, key=f"ed_qty_{k}"))
        cur_vu = str(card.get("valid_until") or (datetime.now(IST) + timedelta(days=30)).date().isoformat())[:10]
        new_vu = e6.text_input("Valid until (YYYY-MM-DD)", value=cur_vu, key=f"ed_vu_{k}")
        new_notes = st.text_input("Notes", value=str(card.get("notes") or ""), key=f"ed_notes_{k}")

        if not is_armed:
            if st.button("💾 Save changes", key=f"ed_save_{k}", type="primary"):
                oc.update_card(card, trigger=new_trig, stop=new_stop, target=card.get("target"),
                               qty=new_qty, buffer=new_buf / 100.0, valid_until=new_vu,
                               notes=new_notes, trigger_op=new_op, sync=True)
                _flash("success", f"Updated {sym} card ({dao.op_symbol(new_op)} ₹{new_trig:,.2f}).")
                st.rerun()
        else:
            token = st.session_state.get("dhan_token")
            draft = {**card, "trigger": new_trig, "stop": new_stop, "qty": new_qty,
                     "buffer": new_buf / 100.0, "valid_until": new_vu, "trigger_op": new_op, "notes": new_notes}
            held_prev = (held_map or {}).get(sym, 0.0)
            leg_prev = oc.dhan_leg(draft, held_qty=held_prev, ltp=ltp, preview=True)
            if leg_prev.get("text"):
                st.info(f"**Modified Dhan order:** {leg_prev['text']} · expires `{new_vu}`")
            if leg_prev.get("warn"):
                st.warning(leg_prev["warn"])
            ok_mod = st.checkbox("Modify live order on Dhan (PUT /alerts/orders)", key=f"ed_ok_{k}")
            if st.button("📡 Push Modification to Dhan", key=f"ed_push_{k}", type="primary",
                         disabled=not (ok_mod and cfg["alerts_enabled"] and token)):
                try:
                    fresh_cards = oc.load()
                    fresh_card = next((c for c in fresh_cards if c.get("id") == k), card)
                    held = dao.held_quantities(token).get(sym, 0.0) if card["side"] == "SELL" else 0.0
                    draft_fresh = {**fresh_card, "trigger": new_trig, "stop": new_stop, "qty": new_qty,
                                   "buffer": new_buf / 100.0, "valid_until": new_vu, "trigger_op": new_op, "notes": new_notes}
                    leg = oc.dhan_leg(draft_fresh, held_qty=held, ltp=ltp)
                    if not leg:
                        raise dao.BrokerError("Nothing to modify: live Dhan holding is 0.")
                    st_new = dao.modify_armed(
                        draft_fresh, leg, token, cfg, do.security_ids(), held, fresh_cards, store=oc.STORE,
                        on_done=lambda s: dict(
                            trigger=leg["trigger"], trigger_op=leg["operator"],
                            stop=dao.tick_down(new_stop) if new_stop > 0 else 0.0,
                            qty=new_qty, buffer=new_buf / 100.0, valid_until=new_vu[:10], notes=new_notes,
                            history=oc._hist(fresh_card, f"modified on Dhan ({dao.op_symbol(leg['operator'])} ₹{leg['trigger']:,.2f})"),
                        ),
                    )
                    if st_new["status"] == "ARMED":
                        _flash("success", f"Modified on Dhan: {leg['text']}")
                    else:
                        _flash("error", f"{st_new['status']}: {st_new.get('message', '')}")
                except Exception as e:
                    _flash("error", str(e)[:300])
                st.rerun()


# ------------------------------------------------------------------ single card view
def _card(card: dict, df: pd.DataFrame, cfg: dict, cards: list, held_map: Optional[dict] = None) -> None:
    from utils import dhan_alert_orders as dao
    sym = card["ticker"].replace(".NS", "")
    op = oc.card_operator(card)
    op_s = dao.op_symbol(op)
    row = _row(df, card["ticker"])
    ev = oc.evaluate(card, row)
    ltp = ev.get("price")
    _, dist_chip = oc.distance_to_trigger(float(card["trigger"]), ltp)

    qty_lbl = str(card.get("qty")) if card.get("qty") else ("all held" if card.get("side") == "SELL" else "")
    head = f"{BADGE.get(card['status'], card['status'])} · **{sym}** {card['side']} {qty_lbl} · {op_s} ₹{card['trigger']:,.2f}"
    if dist_chip:
        head += f" `({dist_chip})`"
    if card.get("disarm_suggested"):
        head += " · 🟠 disarm"
    resize_flag = bool(held_map is not None and card.get("status") == "ARMED" and dao.needs_resize(card, held_map.get(sym, 0.0)))
    if resize_flag:
        head += " · ⚠️ qty mismatch"

    expand = card["status"] in ("READY", "UNCERTAIN") or bool(card.get("disarm_suggested")) or resize_flag
    with st.expander(head, expanded=expand):
        buf_pct = float(card.get("buffer", dao.SL_BUFFER if card["side"] == "SELL" else dao.BUY_BUFFER)) * 100
        st.caption(f"{oc.mode_label(card['side'], op)} · Stop ₹{card['stop']:,.2f}"
                   + (f" · target ₹{card['target']:,.2f}" if card.get("target") else "")
                   + f" · buf {buf_pct:.2f}% · valid until {card.get('valid_until')} · created {str(card.get('created', ''))[:10]}"
                   + (f" · 📝 {card['notes']}" if card.get("notes") else ""))
        live = pd.DataFrame([dict(Condition=r["label"], Now="—" if r["value"] is None else str(r["value"]),
                                  Pass={True: "✅", False: "❌", None: "—"}[r["passed"]])
                             for r in ev["results"]])
        if len(live):
            st.dataframe(live, hide_index=True, use_container_width=True)
        st.caption(("All conditions pass on today's data." if ev["all_pass"] else "Not all conditions pass on today's data.")
                   + (f" Last evening check: {card['last_eval']['ts'][:16]}" if card.get("last_eval") else ""))
        if card.get("disarm_suggested"):
            st.warning(f"Armed on Dhan, but {card['disarm_suggested']}.")
        if resize_flag:
            st.warning(f"Live Dhan holding for {sym} is {int(held_map.get(sym, 0))} shares, which differs from the armed sell qty — modify or disarm/re-arm.")
        dh = card.get("dhan") or {}
        for leg_k, s in dh.items():
            st.caption(f"Dhan {leg_k}: {s.get('status')} · {s.get('side')} {s.get('qty')} · trigger ₹{s.get('trigger')} · limit ₹{s.get('limit')}"
                       + (f" · id {s['dhan_alert_id']}" if s.get("dhan_alert_id") else "") + (f" · {s['message']}" if s.get("message") else ""))

        k = card["id"]
        token = st.session_state.get("dhan_token")
        if card["status"] == "READY":
            held_for_prev = held_map.get(sym, 0.0) if held_map is not None else 0.0
            leg_prev = oc.dhan_leg(card, held_qty=held_for_prev, ltp=ltp, preview=True)
            if leg_prev.get("text"):
                st.info(f"**Dhan order preview:** {leg_prev['text']} · expires `{card.get('valid_until')}`")
            if leg_prev.get("warn"):
                st.warning(leg_prev["warn"])
            pre_block = dao.check(card, leg_prev, held_for_prev if held_map is not None else max(int(card.get("qty") or 1), 1),
                                  cards, cfg) if (leg_prev and (card["side"] == "BUY" or held_map is not None)) else None
            if pre_block and cfg["alerts_enabled"]:
                st.error(f"Cannot arm yet: {pre_block}.")

        b1, b2, b3, b4 = st.columns(4)
        if card["status"] == "WAITING" and ev["all_pass"]:
            if b1.button("Mark READY", key=f"oc_ready_{k}", help="Conditions pass on today's data"):
                oc.patch(k, dict(status="READY", notified_ready=True, history=oc._hist(card, "marked ready by hand")),
                         "card ready", sync=True)
                st.rerun()
        if card["status"] == "READY":
            can_open = bool(cfg["alerts_enabled"] and token)
            if b1.button("📲 Arm on Dhan", key=f"oc_arm_dlg_{k}", type="primary", disabled=not can_open,
                         help="Opens confirmation receipt before sending anything to Dhan" if can_open else "Enable switches and sync Dhan first"):
                _arm_dialog(k, cfg, ltp)
        if card["status"] == "ARMED":
            has_id = any((s or {}).get("dhan_alert_id") for s in dh.values())
            if has_id:
                if b1.button("✖ Disarm on Dhan", key=f"oc_dis_{k}", disabled=not token,
                             help=None if token else "Sync Dhan on 📥 Import first"):
                    try:
                        msgs = dao.disarm(card, token, cfg, store=oc.STORE)
                        oc.patch(k, dict(status="CANCELLED", disarm_suggested=None, notified_disarm=False,
                                         history=oc._hist(card, "disarmed")), "card disarmed", sync=True)
                        _flash("success", f"{sym}: {', '.join(msgs) or 'disarmed'}")
                    except Exception as e:
                        _flash("error", str(e)[:300])
                    st.rerun()
            else:
                if b1.button("✖ Mark CANCELLED", key=f"oc_dis_man_{k}",
                             help="No Dhan alert id saved (armed manually). Cancel in Dhan first, then click here."):
                    new_dh = {lk: {**lv, "status": "CANCELLED"} for lk, lv in dh.items()}
                    oc.patch(k, dict(status="CANCELLED", dhan=new_dh, disarm_suggested=None,
                                     history=oc._hist(card, "marked cancelled by hand")), "card cancelled (manual)", sync=True)
                    _flash("success", f"{sym} marked CANCELLED.")
                    st.rerun()
            if b2.button("Mark DONE", key=f"oc_done_{k}", help="Dhan triggered it (check the Dhan app)"):
                new_dh = {lk: ({**lv, "status": "DONE"} if lv.get("status") == "ARMED" else lv) for lk, lv in dh.items()}
                oc.patch(k, dict(status="DONE", dhan=new_dh, disarm_suggested=None,
                                 history=oc._hist(card, "marked done")), "card done", sync=True)
                _flash("success", f"{sym} marked DONE.")
                st.rerun()
        if card["status"] == "UNCERTAIN":
            st.error("Dhan did not confirm. Press '🔄 Sync with Dhan' above or check Dhan → Orders → Conditional.")
            manual_aid = st.text_input("Optional Dhan Alert ID (if visible in Dhan app)", key=f"oc_aid_{k}")
            if b1.button("It IS on Dhan → ARMED", key=f"oc_isarmed_{k}"):
                new_dh = {}
                for lk, lv in dh.items():
                    upd = {**lv, "status": "ARMED"}
                    if manual_aid.strip():
                        upd["dhan_alert_id"] = manual_aid.strip()
                    upd.pop("message", None)
                    new_dh[lk] = upd
                oc.patch(k, dict(status="ARMED", dhan=new_dh, history=oc._hist(card, "confirmed on Dhan by hand")),
                         "card armed (manual)", sync=True)
                _flash("success", f"{sym} marked ARMED.")
                st.rerun()
            if b2.button("It is NOT on Dhan → clear", key=f"oc_clear_{k}"):
                for leg_k in list(dh):
                    dao.clear(card, leg_k, store=oc.STORE, extra=dict(status="READY", history=oc._hist(card, "cleared by hand")))
                if not dh:
                    oc.patch(k, dict(status="READY", history=oc._hist(card, "cleared by hand")), "card cleared", sync=True)
                _flash("success", f"{sym} cleared back to READY.")
                st.rerun()
        if card["status"] == "DONE":
            sp = oc.stop_card_spec_from_buy(card, cards)
            if sp and b1.button(f"🛡️ Arm Stop (≤ ₹{sp['stop']:,.2f})", key=f"oc_closed_handoff_{k}"):
                oc.add_card(sp["ticker"], "SELL", sp["trigger"], sp["stop"], sp["target"], 0, [],
                            valid_days=30, notes=sp["notes"], trigger_op="LESS_THAN_EQUAL",
                            ready_now=True, sync=True)
                _flash("success", f"Created READY protective stop card for {sym} (≤ ₹{sp['stop']:,.2f}).")
                st.rerun()
        if card["status"] not in ("ARMED", "UNCERTAIN"):
            if b4.button("🗑️ Delete", key=f"oc_del_{k}"):
                oc.remove(k)
                _flash("success", f"{sym} card deleted.")
                st.rerun()

        if card["status"] in ("WAITING", "READY") or (card["status"] == "ARMED" and any((s or {}).get("dhan_alert_id") for s in dh.values())):
            _edit_drawer(card, cfg, cards, ltp, held_map)

        if card.get("history"):
            st.caption(" · ".join(f"{h['ts'][5:16]} {h['event']}" for h in card["history"][-5:]))


# ------------------------------------------------------------------ main tab entry
def render(df: pd.DataFrame) -> None:
    from utils import dhan_alert_orders as dao
    from utils import dhan_orders as do

    cfg = dao.settings()
    st.markdown("### 🧾 Orders")
    _show_flash()
    # 1-Click Technical Cockpit Order Handoff
    _pf = st.session_state.get("prefill_order_card")
    if isinstance(_pf, dict) and _pf.get("ticker"):
        _psym = str(_pf["ticker"]).replace(".NS", "")
        st.info(
            f"🎛️ **From Technical Cockpit — {_psym}:** Trigger `₹{_pf.get('trigger', 0):,.2f}` · "
            f"Swing Stop `₹{_pf.get('stop', 0):,.2f}` · Disaster GTT `₹{_pf.get('disaster_gtt', 0):,.2f}` · "
            f"Sized `{int(_pf.get('shares', 0)):,} shares`"
        )
        _hc1, _hc2, _hc3 = st.columns([2, 2, 1])
        if _hc1.button(f"✅ Create BUY Card ({_psym} > ₹{_pf.get('trigger', 0):,.1f})", key="oc_pf_buy", type="primary", use_container_width=True):
            oc.add_card(
                _pf["ticker"], "BUY", float(_pf["trigger"]), float(_pf["stop"]),
                round(float(_pf["trigger"]) * 1.25, 2), int(_pf.get("shares") or 1), [],
                valid_days=30, notes=str(_pf.get("notes") or "Cockpit BUY"),
                trigger_op="GREATER_THAN_EQUAL", ready_now=True, sync=True,
            )
            st.session_state.pop("prefill_order_card", None)
            _flash("success", f"Created READY BUY card for {_psym} from Technical Cockpit.")
            st.rerun()
        if _hc2.button(f"🛡️ Create Disaster Stop Card (≤ ₹{_pf.get('disaster_gtt', 0):,.1f})", key="oc_pf_sl", use_container_width=True):
            oc.add_card(
                _pf["ticker"], "SELL", float(_pf["disaster_gtt"]), float(_pf["disaster_gtt"]),
                0.0, 0, [], valid_days=60, notes=f"Cockpit Disaster GTT ({_psym})",
                trigger_op="LESS_THAN_EQUAL", ready_now=True, sync=True,
            )
            st.session_state.pop("prefill_order_card", None)
            _flash("success", f"Created READY Disaster Stop card for {_psym}.")
            st.rerun()
        if _hc3.button("Dismiss", key="oc_pf_dismiss", use_container_width=True):
            st.session_state.pop("prefill_order_card", None)
            st.rerun()

    token = st.session_state.get("dhan_token")
    tok = bool(token)
    cid_ok = bool(cfg.get("client_id"))
    all_ready = bool(cfg["alerts_enabled"] and tok and cid_ok)

    # Compact collapsible status bar + live Sending IP check
    sb1, sb2 = st.columns([5, 1.5])
    if all_ready:
        sb1.caption(f"🟢 **Dhan Ready** · fixed-IP proxy {'✅' if cfg.get('proxy') else '— (direct server IP)'} · "
                    f"caps ₹{cfg['max_order']:,.0f}/order, ₹{cfg['max_buys']:,.0f} armed buys · sells need DDPI/eDIS")
    else:
        missing = []
        if not cfg["alerts_enabled"]:
            missing.append("switches (`orders_enabled` + `alert_orders_enabled`)")
        if not cid_ok:
            missing.append("`client_id`")
        if not tok:
            missing.append("today's Dhan login (sync on 📥 Import)")
        sb1.caption(f"🔴 **Setup needed:** {', '.join(missing)} · caps ₹{cfg['max_order']:,.0f}/order, ₹{cfg['max_buys']:,.0f} armed buys")
    if sb2.button("🌐 Check IP", key="oc_check_ip", help="Verify the IP address Dhan will see for orders"):
        try:
            ip = do.sending_ip(cfg)
            st.session_state["oc_ip_msg"] = f"Dhan sees sending IP: `{ip}`" + (" (via `order_proxy`)" if cfg.get("proxy") else " (direct)")
        except Exception as e:
            st.session_state["oc_ip_msg"] = f"IP check failed: {e}"
    if st.session_state.get("oc_ip_msg"):
        st.info(st.session_state.pop("oc_ip_msg"))

    cards = oc.load()
    nav = _portfolio_nav(df)
    risk = oc.portfolio_risk(cards)
    order = {"UNCERTAIN": 0, "READY": 1, "ARMED": 2, "WAITING": 3, "DONE": 4, "EXPIRED": 5, "CANCELLED": 6, "FAILED": 7}
    open_ = [c for c in cards if c.get("status") in ("UNCERTAIN", "READY", "ARMED", "WAITING")]
    closed = [c for c in cards if c not in open_]
    held_map = st.session_state.get("oc_dhan_held")

    # Top KPI strip + Sync with Dhan
    m1, m2, m3, m4, m5 = st.columns([1, 1, 1.6, 1.6, 1.5])
    m1.metric("Ready", sum(1 for c in open_ if c.get("status") == "READY"))
    m2.metric("Armed", sum(1 for c in open_ if c.get("status") == "ARMED"))
    armed_buys = dao.armed_buy_total(cards)
    m3.metric("Armed Buys", f"₹{armed_buys:,.0f}", f"cap ₹{cfg['max_buys']:,.0f}", delta_color="off")
    risk_pct = (risk["total"] / nav * 100.0) if nav > 0 else 0.0
    m4.metric("Open Buy Risk", f"₹{risk['total']:,.0f}", f"{risk_pct:.1f}% of NAV", delta_color="off")
    with m5:
        st.write("")
        if st.button("🔄 Sync Dhan", key="oc_sync_dhan", disabled=not (tok and cid_ok), use_container_width=True,
                     help="Reconcile ARMED/UNCERTAIN cards with Dhan and refresh live holdings"):
            try:
                n, notes = dao.reconcile(cards, token, cfg, store=oc.STORE, hist_fn=oc._hist)
                st.session_state["oc_dhan_held"] = dao.held_quantities(token)
                _flash("success", f"Synced {n} card(s): " + "; ".join(notes) if notes else "Synced with Dhan — all cards up to date.")
            except Exception as e:
                _flash("error", str(e)[:300])
            st.rerun()

    # Portfolio integration banners (Unprotected Dhan holdings + Buy-Fill -> Stop handoff)
    if held_map:
        _unprotected_strip(held_map, cards, df)
    _fill_handoff_banner(cards)

    left, right = st.columns([3, 2])
    with right:
        _new_card(df, cfg, cards, nav)
    with left:
        if not open_:
            st.info("No open order cards. Create one →")
        else:
            def _needs_action(c: dict) -> bool:
                sym = c["ticker"].replace(".NS", "")
                mismatch = bool(held_map is not None and c.get("status") == "ARMED" and dao.needs_resize(c, held_map.get(sym, 0.0)))
                return c.get("status") == "UNCERTAIN" or bool(c.get("disarm_suggested")) or mismatch

            n_act = sum(1 for c in open_ if _needs_action(c))
            n_rdy = sum(1 for c in open_ if c.get("status") == "READY")
            n_arm = sum(1 for c in open_ if c.get("status") == "ARMED")
            n_wt = sum(1 for c in open_ if c.get("status") == "WAITING")
            opts = [f"All ({len(open_)})", f"⚠️ Action ({n_act})", f"🟢 Ready ({n_rdy})", f"📲 Armed ({n_arm})", f"⏳ Waiting ({n_wt})"]
            flt = st.radio("Filter", opts, horizontal=True, label_visibility="collapsed", key="oc_filter")
            shown = open_
            if flt.startswith("⚠️"):
                shown = [c for c in open_ if _needs_action(c)]
            elif flt.startswith("🟢"):
                shown = [c for c in open_ if c.get("status") == "READY"]
            elif flt.startswith("📲"):
                shown = [c for c in open_ if c.get("status") == "ARMED"]
            elif flt.startswith("⏳"):
                shown = [c for c in open_ if c.get("status") == "WAITING"]

            if not shown:
                st.caption("No cards in this filter.")
            for c in sorted(shown, key=lambda c: (order.get(c.get("status"), 9), c.get("created", ""))):
                _card(c, df, cfg, cards, held_map=held_map)

        if closed:
            with st.expander(f"Closed cards ({len(closed)})"):
                for c in sorted(closed, key=lambda c: c.get("created", ""), reverse=True)[:30]:
                    _card(c, df, cfg, cards, held_map=held_map)
