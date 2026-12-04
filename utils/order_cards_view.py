"""Portfolio Manager -> 🧾 Orders: conditional order cards, armed on Dhan with one confirmed tap (utils/order_cards.py)."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from utils import order_cards as oc

BADGE = {"WAITING": "⏳ WAITING", "READY": "🟢 READY", "ARMED": "📲 ARMED on Dhan", "DONE": "✅ DONE", "CANCELLED": "✖️ CANCELLED",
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


def _new_card(df: pd.DataFrame, cfg: dict) -> None:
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
    pre = oc.prefill(row) if row is not None else dict(price=0.0, entry=0.0, stop=0.0, target=0.0, action="", supply="")
    if row is not None:
        st.caption(f"Now ₹{pre['price']:,.2f} · chart: {pre['action'] or '—'} · supply: {pre['supply'] or '—'} · "
                   f"RS 1M {_fmt_rs(row.get('rs_1m'))} / 3M {_fmt_rs(row.get('rs_3m'))}")
    side = st.radio("Order", ["BUY", "SELL"], horizontal=True, key=f"oc_side_{t}",
                    format_func=lambda s: "Buy (entry trigger)" if s == "BUY" else "Sell (protective stop on a Dhan holding)")
    c1, c2, c3 = st.columns(3)
    if side == "BUY":
        trig = c1.number_input("Buy when price ≥ ₹", value=float(pre["entry"]), min_value=0.0, step=0.5,
                               format="%.2f", key=f"oc_trig_{t}_BUY")
    else:
        trig = c1.number_input("Sell when price ≤ ₹", value=float(pre["stop"]), min_value=0.0, step=0.5,
                               format="%.2f", key=f"oc_trig_{t}_SELL")
    stop = c2.number_input("Stop ₹", value=float(pre["stop"]), min_value=0.0, step=0.5, format="%.2f", key=f"oc_stop_{t}")
    tgt = c3.number_input("Target ₹ (alert only)", value=float(pre["target"]), min_value=0.0, step=1.0,
                          format="%.2f", key=f"oc_tgt_{t}")

    b_default = 1.0 if side == "BUY" else 2.0
    qty = 0
    if side == "BUY":
        s1, s2, s3, s4 = st.columns([2.2, 1.5, 1.5, 1.5])
        cap = s1.number_input("Capital ₹", value=float(st.session_state.get("oc_capital", 1_000_000.0)),
                              min_value=1000.0, step=50_000.0, key=f"oc_cap_{t}")
        risk = s2.number_input("Risk %", value=1.0, min_value=0.1, max_value=5.0, step=0.25, key=f"oc_risk_{t}")
        buf_pct = s3.number_input("Limit buf %", value=b_default, min_value=0.25, max_value=5.0, step=0.25,
                                  key=f"oc_buf_{t}_BUY", help="Limit price = trigger + buffer%")
        sz = oc.size(cap, risk, trig, stop, cfg["max_order"], buffer=buf_pct / 100.0)
        # Auto-refresh Quantity input whenever sizing inputs change (fixes Streamlit stale widget key)
        sig = (round(cap, 2), round(risk, 3), round(trig, 2), round(stop, 2), round(buf_pct, 2))
        sig_key, qty_key = f"oc_sig_{t}", f"oc_qty_{t}"
        if st.session_state.get(sig_key) != sig:
            st.session_state[sig_key] = sig
            st.session_state[qty_key] = int(sz["qty"])
        qty = int(s4.number_input("Quantity", min_value=0, step=1, key=qty_key))
        eff_val = qty * sz["limit"]
        st.caption(f"Risk-sized: {sz['qty']} sh · order ₹{eff_val:,.0f} at limit ₹{sz['limit']:,.2f} · risk "
                   f"₹{sz['risk_rs']:,.0f}" + (f" · {sz['note']}" if sz.get("note") else "") +
                   f" · cap ₹{cfg['max_order']:,.0f}")
        if pre["price"] > 0 and trig > 0 and pre["price"] >= trig:
            st.warning(f"Last close ₹{pre['price']:,.2f} is already ≥ trigger ₹{trig:,.2f}: arming this would buy immediately.")
    else:
        s1, s2 = st.columns([2, 2])
        qty = int(s1.number_input("Sell qty (0 = all Dhan-held)", value=0, min_value=0, step=1, key=f"oc_sqty_{t}",
                                  help="Leave 0 to sell 100% of your live Dhan holding when armed, or enter a partial quantity."))
        buf_pct = s2.number_input("Limit buffer % below stop", value=b_default, min_value=0.25, max_value=5.0, step=0.25,
                                  key=f"oc_buf_{t}_SELL", help="Limit price = trigger − buffer%")
        lim_prev = dao.tick_down(dao.tick_down(trig) * (1 - buf_pct / 100.0)) if trig > 0 else 0.0
        st.caption(f"Quantity = {'all held in Dhan' if qty == 0 else f'up to {qty} shares (capped at live Dhan holding)'} · "
                   f"limit ₹{lim_prev:,.2f} (−{buf_pct:.2f}%).")
        if pre["price"] > 0 and trig > 0 and pre["price"] <= trig:
            st.warning(f"Last close ₹{pre['price']:,.2f} is already ≤ stop ₹{trig:,.2f}: arming this would sell immediately.")

    st.markdown("**Conditions** (checked every evening; all must pass)")
    conds = _condition_builder(f"oc_{t}")
    v1, v2 = st.columns([1, 3])
    days = v1.number_input("Valid for days", value=30, min_value=1, max_value=365, step=5, key=f"oc_days_{t}")
    notes = v2.text_input("Notes", key=f"oc_notes_{t}")
    bad = (side == "BUY" and (qty < 1 or trig <= stop)) or trig <= 0
    if st.button("✅ Create card", type="primary", disabled=bad, key=f"oc_create_{t}"):
        ready_now = not conds
        card = oc.add_card(t, side, trig, stop, tgt or None, qty, list(conds), valid_days=int(days),
                           notes=notes, buffer=buf_pct / 100.0, ready_now=ready_now)
        st.session_state.pop(f"oc_{t}_conds", None)
        _flash("success", f"Order card created for {t.replace('.NS', '')} ({card['status']}).")
        st.rerun()
    if bad:
        st.caption("A buy needs quantity ≥ 1 and a trigger above the stop.")


def _arm(card: dict, cfg: dict, ltp: float | None = None) -> None:
    from utils import dhan_alert_orders as dao
    from utils import dhan_orders as do
    token = st.session_state.get("dhan_token")
    held = 0.0
    try:
        fresh_cards = oc.load()
        fresh_card = next((c for c in fresh_cards if c.get("id") == card["id"]), card)
        if fresh_card["side"] == "SELL":
            held = dao.held_quantities(token).get(fresh_card["ticker"].replace(".NS", ""), 0.0)
        leg = oc.dhan_leg(fresh_card, held_qty=held, ltp=ltp)
        if not leg:
            _flash("error", "Nothing to arm: you hold none of this stock in Dhan." if fresh_card["side"] == "SELL" else "Nothing to arm.")
            return
        state = dao.arm(
            fresh_card, leg, token, cfg, do.security_ids(), held, fresh_cards, store=oc.STORE,
            on_done=lambda s: dict(
                status={"ARMED": "ARMED", "UNCERTAIN": "UNCERTAIN"}.get(s["status"], fresh_card["status"]),
                history=oc._hist(fresh_card, f"arm: {s['status']}" + (f" ({s.get('message', '')[:80]})" if s.get("message") else "")),
            ),
        )
    except Exception as e:
        _flash("error", str(e)[:300])
        return
    if state["status"] == "ARMED":
        _flash("success", f"ARMED on Dhan (id {state.get('dhan_alert_id')}): {leg['text']}")
    else:
        _flash("error", f"{state['status']}: {state.get('message') or leg['text']}")


def _card(card: dict, df: pd.DataFrame, cfg: dict, cards: list, held_map: dict | None = None) -> None:
    from utils import dhan_alert_orders as dao
    sym = card["ticker"].replace(".NS", "")
    qty_lbl = str(card.get("qty")) if card.get("qty") else ("all held" if card.get("side") == "SELL" else "")
    head = f"{BADGE.get(card['status'], card['status'])} · **{sym}** {card['side']} {qty_lbl} · trigger ₹{card['trigger']:,.2f}"
    if card.get("disarm_suggested"):
        head += " · 🟠 disarm suggested"
    resize_flag = bool(held_map is not None and card.get("status") == "ARMED" and dao.needs_resize(card, held_map.get(sym, 0.0)))
    if resize_flag:
        head += " · ⚠️ qty mismatch"

    with st.expander(head, expanded=card["status"] in ("READY", "UNCERTAIN") or bool(card.get("disarm_suggested")) or resize_flag):
        buf_pct = float(card.get("buffer", dao.SL_BUFFER if card["side"] == "SELL" else dao.BUY_BUFFER)) * 100
        st.caption(f"Stop ₹{card['stop']:,.2f}" + (f" · target ₹{card['target']:,.2f}" if card.get("target") else "")
                   + f" · limit buf {buf_pct:.2f}% · valid until {card.get('valid_until')} · created {str(card.get('created', ''))[:10]}"
                   + (f" · 📝 {card['notes']}" if card.get("notes") else ""))
        row = _row(df, card["ticker"])
        ev = oc.evaluate(card, row)
        ltp = ev.get("price")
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
            st.warning(f"Live Dhan holding for {sym} is {int(held_map.get(sym, 0))} shares, which differs from the armed stop qty — disarm and re-arm to match.")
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
            leg_prev = oc.dhan_leg(card, held_qty=(held_map.get(sym, 0.0) if held_map is not None else 0.0), ltp=ltp, preview=True)
            ok_ = b1.checkbox("Real order, I confirm", key=f"oc_conf_{k}",
                              help=(leg_prev.get("text", "") + " — Dhan sends it the moment price crosses.").strip())
            can_arm = bool(ok_ and cfg["alerts_enabled"] and token)
            if b2.button("📲 Arm on Dhan", key=f"oc_arm_{k}", type="primary", disabled=not can_arm):
                _arm(card, cfg, ltp=ltp)
                st.rerun()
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
                if b1.button("✖ Mark CANCELLED (manual)", key=f"oc_dis_man_{k}",
                             help="No Dhan alert id saved (armed manually). Cancel it in Dhan first, then click here."):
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
            st.error("Dhan did not confirm. Press '🔄 Sync with Dhan' above or check Dhan → Orders → Conditional before anything else.")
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
        if card["status"] not in ("ARMED", "UNCERTAIN"):
            if b4.button("🗑️ Delete", key=f"oc_del_{k}"):
                oc.remove(k)
                _flash("success", f"{sym} card deleted.")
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
    _show_flash()
    token = st.session_state.get("dhan_token")
    tok = bool(token)
    cid_ok = bool(cfg.get("client_id"))
    st.caption(f"Switches: orders_enabled + alert_orders_enabled {'✅' if cfg['alerts_enabled'] else '❌'} · "
               f"client_id {'✅' if cid_ok else '❌'} · Dhan login today {'✅' if tok else '❌ (sync Dhan on 📥 Import)'} · "
               f"fixed-IP exit {'✅' if cfg.get('proxy') else '— (needed unless this server’s IP is registered with Dhan)'} · "
               f"caps ₹{cfg['max_order']:,.0f}/order, ₹{cfg['max_buys']:,.0f} armed buys · sells need Dhan DDPI/eDIS")

    cards = oc.load()
    order = {"UNCERTAIN": 0, "READY": 1, "ARMED": 2, "WAITING": 3, "DONE": 4, "EXPIRED": 5, "CANCELLED": 6, "FAILED": 7}
    open_ = [c for c in cards if c.get("status") in ("UNCERTAIN", "READY", "ARMED", "WAITING")]
    closed = [c for c in cards if c not in open_]

    # Top summary bar + live Sync with Dhan button
    m1, m2, m3, m4 = st.columns([1.2, 1.2, 1.8, 1.6])
    m1.metric("Ready to arm", sum(1 for c in open_ if c.get("status") == "READY"))
    m2.metric("Armed on Dhan", sum(1 for c in open_ if c.get("status") == "ARMED"))
    armed_buys = dao.armed_buy_total(cards)
    m3.metric("Armed Buy Exposure", f"₹{armed_buys:,.0f}", f"cap ₹{cfg['max_buys']:,.0f}", delta_color="off")
    with m4:
        st.write("")
        if st.button("🔄 Sync with Dhan", key="oc_sync_dhan", disabled=not (tok and cid_ok),
                     help="Reconcile ARMED/UNCERTAIN cards with Dhan and refresh live holdings"):
            try:
                n, notes = dao.reconcile(cards, token, cfg, store=oc.STORE, hist_fn=oc._hist)
                st.session_state["oc_dhan_held"] = dao.held_quantities(token)
                _flash("success", f"Synced {n} card(s): " + "; ".join(notes) if notes else "Synced with Dhan — all cards up to date.")
            except Exception as e:
                _flash("error", str(e)[:300])
            st.rerun()

    held_map = st.session_state.get("oc_dhan_held")
    left, right = st.columns([3, 2])
    with right:
        _new_card(df, cfg)
    with left:
        if not open_:
            st.info("No open order cards. Create one →")
        for c in sorted(open_, key=lambda c: (order.get(c.get("status"), 9), c.get("created", ""))):
            _card(c, df, cfg, cards, held_map=held_map)
        if closed:
            with st.expander(f"Closed cards ({len(closed)})"):
                for c in sorted(closed, key=lambda c: c.get("created", ""), reverse=True)[:30]:
                    _card(c, df, cfg, cards, held_map=held_map)
