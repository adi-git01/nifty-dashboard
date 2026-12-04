"""Portfolio Manager -> 🧾 Orders: conditional order cards, armed on Dhan with one confirmed tap (utils/order_cards.py)."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from utils import order_cards as oc

BADGE = {"WAITING": "⏳ WAITING", "READY": "🟢 READY", "ARMED": "📲 ARMED on Dhan", "DONE": "✅ DONE", "CANCELLED": "✖️ CANCELLED",
         "EXPIRED": "⌛ EXPIRED", "FAILED": "❌ FAILED", "UNCERTAIN": "⚠️ UNCERTAIN"}


def _row(df: pd.DataFrame, ticker: str):
    r = df[df["ticker"] == ticker]
    return r.iloc[0] if len(r) else None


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
        conds.append(dict(field=f, op=op, value=val))
        st.rerun()
    for i, c in enumerate(list(conds)):
        a, b = st.columns([8, 1])
        a.write(f"• {oc.label(c)}")
        if b.button("✖", key=f"{key}_rm_{i}"):
            conds.pop(i)
            st.rerun()
    if not conds:
        st.caption("No conditions: the card is READY at the next evening check (price trigger only).")
    return conds


def _new_card(df: pd.DataFrame, cfg: dict) -> None:
    from utils.stock_picker import pick
    st.markdown("#### ➕ New order card")
    t = pick("Stock", "oc_stock", df)
    if not t:
        st.caption("Pick a stock: entry, stop and target are filled in from its evening chart read.")
        return
    t = t if t.upper().endswith((".NS", ".BO")) else t.upper() + ".NS"
    row = _row(df, t)
    pre = oc.prefill(row) if row is not None else dict(price=0.0, entry=0.0, stop=0.0, target=0.0, action="", supply="")
    if row is not None:
        st.caption(f"Now ₹{pre['price']:,.2f} · chart: {pre['action'] or '—'} · supply: {pre['supply'] or '—'} · "
                   f"RS 1M {row.get('rs_1m', float('nan')):+.1f} / 3M {row.get('rs_3m', float('nan')):+.1f}")
    side = st.radio("Order", ["BUY", "SELL"], horizontal=True, key=f"oc_side_{t}",
                    format_func=lambda s: "Buy (entry trigger)" if s == "BUY" else "Sell (protective stop on a Dhan holding)")
    c1, c2, c3 = st.columns(3)
    if side == "BUY":
        trig = c1.number_input("Buy when price ≥ ₹", value=float(pre["entry"]), step=1.0, format="%.2f", key=f"oc_trig_{t}")
    else:
        trig = c1.number_input("Sell when price ≤ ₹", value=float(pre["stop"]), step=1.0, format="%.2f", key=f"oc_trig_{t}")
    stop = c2.number_input("Stop ₹", value=float(pre["stop"]), step=1.0, format="%.2f", key=f"oc_stop_{t}")
    tgt = c3.number_input("Target ₹ (alert only)", value=float(pre["target"]), step=1.0, format="%.2f", key=f"oc_tgt_{t}")
    qty = 0
    if side == "BUY":
        s1, s2, s3 = st.columns(3)
        cap = s1.number_input("Capital ₹", value=float(st.session_state.get("oc_capital", 1_000_000.0)), step=50_000.0, key=f"oc_cap_{t}")
        risk = s2.number_input("Risk per trade %", value=1.0, min_value=0.1, max_value=5.0, step=0.25, key=f"oc_risk_{t}")
        sz = oc.size(cap, risk, trig, stop, cfg["max_order"])
        qty = int(s3.number_input("Quantity", value=int(sz["qty"]), min_value=0, step=1, key=f"oc_qty_{t}"))
        st.caption(f"Risk-sized: {sz['qty']} shares · ₹{sz.get('value', 0):,.0f} at limit ₹{sz['limit']:,.2f} · risk "
                   f"₹{sz['risk_rs']:,.0f}" + (f" · {sz['note']}" if sz.get("note") else "") +
                   f" · per-order cap ₹{cfg['max_order']:,.0f}")
    else:
        st.caption("Quantity = everything you hold in Dhan, read live when you arm it. Limit = stop − 2%.")
    st.markdown("**Conditions** (checked every evening; all must pass)")
    conds = _condition_builder(f"oc_{t}")
    v1, v2 = st.columns([1, 3])
    days = v1.number_input("Valid for days", value=30, min_value=1, max_value=365, step=5, key=f"oc_days_{t}")
    notes = v2.text_input("Notes", key=f"oc_notes_{t}")
    bad = (side == "BUY" and (qty < 1 or trig <= stop)) or trig <= 0
    if st.button("✅ Create card", type="primary", disabled=bad, key=f"oc_create_{t}"):
        oc.add_card(t, side, trig, stop, tgt or None, qty, list(conds), valid_days=int(days), notes=notes)
        st.session_state.pop(f"oc_{t}_conds", None)
        st.toast(f"Order card created for {t.replace('.NS', '')}", icon="🧾")
        st.rerun()
    if bad:
        st.caption("A buy needs quantity ≥ 1 and a trigger above the stop.")


def _arm(card: dict, cfg: dict, cards: list) -> None:
    from utils import dhan_alert_orders as dao
    from utils import dhan_orders as do
    token = st.session_state.get("dhan_token")
    held = 0.0
    try:
        if card["side"] == "SELL":
            held = dao.held_quantities(token).get(card["ticker"].replace(".NS", ""), 0.0)
        leg = oc.dhan_leg(card, held)
        if not leg:
            st.error("Nothing to arm: you hold none of this stock in Dhan." if card["side"] == "SELL" else "Nothing to arm.")
            return
        state = dao.arm(card, leg, token, cfg, do.security_ids(), held, cards, store=oc.STORE,
                        on_done=lambda s: dict(status={"ARMED": "ARMED", "UNCERTAIN": "UNCERTAIN"}.get(s["status"], card["status"]),
                                               history=oc._hist(card, f"arm: {s['status']}" + (f" ({s.get('message', '')[:80]})" if s.get("message") else ""))))
    except Exception as e:
        st.error(str(e)[:300])
        return
    (st.success if state["status"] == "ARMED" else st.error)(f"{state['status']}: {state.get('message') or leg['text']}")


def _card(card: dict, df: pd.DataFrame, cfg: dict, cards: list) -> None:
    from utils import dhan_alert_orders as dao
    sym = card["ticker"].replace(".NS", "")
    head = f"{BADGE.get(card['status'], card['status'])} · **{sym}** {card['side']} {card.get('qty') or ''} · trigger ₹{card['trigger']:,.2f}"
    if card.get("disarm_suggested"):
        head += " · 🟠 disarm suggested"
    with st.expander(head, expanded=card["status"] in ("READY", "UNCERTAIN") or bool(card.get("disarm_suggested"))):
        st.caption(f"Stop ₹{card['stop']:,.2f}" + (f" · target ₹{card['target']:,.2f}" if card.get("target") else "")
                   + f" · valid until {card.get('valid_until')} · created {str(card.get('created', ''))[:10]}"
                   + (f" · 📝 {card['notes']}" if card.get("notes") else ""))
        ev = oc.evaluate(card, _row(df, card["ticker"]))
        live = pd.DataFrame([dict(Condition=r["label"], Now="—" if r["value"] is None else str(r["value"]), Pass={True: "✅", False: "❌", None: "—"}[r["passed"]])
                             for r in ev["results"]])
        if len(live):
            st.dataframe(live, hide_index=True, use_container_width=True)
        st.caption(("All conditions pass on today's data." if ev["all_pass"] else "Not all conditions pass on today's data.")
                   + (f" Last evening check: {card['last_eval']['ts'][:16]}" if card.get("last_eval") else ""))
        if card.get("disarm_suggested"):
            st.warning(f"Armed on Dhan, but {card['disarm_suggested']}.")
        dh = card.get("dhan") or {}
        for leg, s in dh.items():
            st.caption(f"Dhan {leg}: {s.get('status')} · {s.get('side')} {s.get('qty')} · trigger ₹{s.get('trigger')} · limit ₹{s.get('limit')}"
                       + (f" · id {s['dhan_alert_id']}" if s.get("dhan_alert_id") else "") + (f" · {s['message']}" if s.get("message") else ""))
        b1, b2, b3, b4 = st.columns(4)
        k = card["id"]
        if card["status"] == "WAITING" and ev["all_pass"]:
            if b1.button("Mark READY", key=f"oc_ready_{k}", help="Conditions pass on today's data"):
                oc.patch(k, dict(status="READY", history=oc._hist(card, "marked ready by hand")), "card ready", sync=True)
                st.rerun()
        if card["status"] == "READY":
            leg = oc.dhan_leg(card, held_qty=card.get("qty", 0))
            ok_ = b1.checkbox("Real order, I confirm", key=f"oc_conf_{k}",
                              help=leg.get("text", "") + " — Dhan sends it the moment price crosses.")
            if b2.button("📲 Arm on Dhan", key=f"oc_arm_{k}", type="primary", disabled=not (ok_ and cfg["alerts_enabled"]
                                                                                          and st.session_state.get("dhan_token"))):
                _arm(card, cfg, cards)
                st.rerun()
        if card["status"] == "ARMED":
            if b1.button("✖ Disarm on Dhan", key=f"oc_dis_{k}"):
                try:
                    dao.disarm(card, st.session_state.get("dhan_token"), cfg, store=oc.STORE)
                    oc.patch(k, dict(status="CANCELLED", disarm_suggested=None, history=oc._hist(card, "disarmed")), "card disarmed", sync=True)
                except Exception as e:
                    st.error(str(e)[:300])
                st.rerun()
            if b2.button("Mark DONE", key=f"oc_done_{k}", help="Dhan triggered it (check the Dhan app)"):
                oc.patch(k, dict(status="DONE", history=oc._hist(card, "marked done")), "card done", sync=True)
                st.rerun()
        if card["status"] == "UNCERTAIN":
            st.error("Dhan did not confirm. Check Dhan → Orders → Conditional before anything else.")
            if b1.button("It IS on Dhan → ARMED", key=f"oc_isarmed_{k}"):
                oc.patch(k, dict(status="ARMED", history=oc._hist(card, "confirmed on Dhan by hand")), "card armed (manual)", sync=True)
                st.rerun()
            if b2.button("It is NOT on Dhan → clear", key=f"oc_clear_{k}"):
                for leg in list(dh):
                    dao.clear(card, leg, store=oc.STORE, extra=dict(status="READY", history=oc._hist(card, "cleared by hand")))
                st.rerun()
        if card["status"] != "ARMED" and card["status"] != "UNCERTAIN":
            if b4.button("🗑️ Delete", key=f"oc_del_{k}"):
                oc.remove(k)
                st.rerun()
        if card.get("history"):
            st.caption(" · ".join(f"{h['ts'][5:16]} {h['event']}" for h in card["history"][-5:]))


def render(df: pd.DataFrame) -> None:
    from utils import dhan_alert_orders as dao
    cfg = dao.settings()
    st.markdown("### 🧾 Orders")
    st.caption("Conditional order cards. Every evening the dashboard checks each card's conditions on the latest data; when all pass "
               "the card turns READY and you get a Telegram message. One confirmed tap arms it on Dhan as a price-triggered "
               "conditional order, which Dhan executes the moment the price crosses — even with this dashboard closed.")
    tok = bool(st.session_state.get("dhan_token"))
    st.caption(f"Switches: orders_enabled + alert_orders_enabled {'✅' if cfg['alerts_enabled'] else '❌'} · Dhan login today "
               f"{'✅' if tok else '❌ (sync Dhan on 📥 Import)'} · fixed-IP exit {'✅' if cfg.get('proxy') else '— (needed unless this server’s IP is registered with Dhan)'}"
               f" · caps ₹{cfg['max_order']:,.0f}/order, ₹{cfg['max_buys']:,.0f} armed buys · sells need Dhan DDPI/eDIS")
    cards = oc.load()
    left, right = st.columns([3, 2])
    with right:
        _new_card(df, cfg)
    with left:
        order = {"UNCERTAIN": 0, "READY": 1, "ARMED": 2, "WAITING": 3, "DONE": 4, "EXPIRED": 5, "CANCELLED": 6, "FAILED": 7}
        open_ = [c for c in cards if c.get("status") in ("UNCERTAIN", "READY", "ARMED", "WAITING")]
        closed = [c for c in cards if c not in open_]
        if not open_:
            st.info("No open order cards. Create one →")
        for c in sorted(open_, key=lambda c: (order.get(c.get("status"), 9), c.get("created", ""))):
            _card(c, df, cfg, cards)
        if closed:
            with st.expander(f"Closed cards ({len(closed)})"):
                for c in sorted(closed, key=lambda c: c.get("created", ""), reverse=True)[:30]:
                    _card(c, df, cfg, cards)
