"""
Conditional ORDER CARDS (Portfolio Manager -> 🧾 Orders).

A card says: "buy (or protect/trim) THIS stock, but only once THESE conditions hold". It pre-fills the entry
trigger, stop and target from the stock's chart read (forensics v6 in the evening snapshot) and sizes the
buy from your risk: qty = risk ₹ / (entry - stop), capped by the per-order ₹ cap.

Supports all four conditional trigger modes on Dhan (`/v2/alerts/orders`):
    BUY  + GREATER_THAN_EQUAL (≥): Breakout entry
    BUY  + LESS_THAN_EQUAL    (≤): Pullback dip-buy
    SELL + LESS_THAN_EQUAL    (≤): Protective stop-loss
    SELL + GREATER_THAN_EQUAL (≥): Profit target / trim

Two layers, because Dhan can only watch price live while RS / chart state exist only in our data:
    slow gate   every evening run (scripts/eod_pipeline.py -> evaluate_all) checks the card's conditions
                against the latest snapshot: WAITING -> READY when all pass, READY -> WAITING when one fails
    fast trigger once READY you tap "Arm on Dhan" (utils/dhan_alert_orders.py): Dhan holds a price-triggered
                conditional order and sends it the moment price crosses, even with the dashboard closed

States: WAITING · READY · ARMED · DONE (triggered/filled on Dhan) · CANCELLED · EXPIRED · FAILED · UNCERTAIN
"""
from __future__ import annotations

import html
import math
import os
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from utils.alert_store import AlertStore
from utils.dhan_orders import IST

STORE = AlertStore("order_cards.json", "Order cards")
_BG = not os.environ.get("GITHUB_ACTIONS")

# ------------------------------------------------------------------ condition catalogue (v1: price & RS, chart state)
NUMERIC = {
    "price": "Price ₹", "comp_rs": "Composite RS", "rs_1w": "RS 1W (pp vs Nifty)", "rs_1m": "RS 1M (pp vs Nifty)",
    "rs_3m": "RS 3M (pp vs Nifty)", "dist_52w": "% from 52-week high", "dist_200dma": "% vs 200-DMA",
}
CHOICE = {
    "fx_action": ("Chart action", ["BUY NOW", "BUY ON TRIGGER", "WAIT", "WATCH"]),
    "fx_supply": ("Overhead supply", ["CLEAN AIR", "FAR OVERHANG", "INSIDE shelf", "NEAR OVERHANG"]),
    "fx_state": ("Chart event state", ["GO", "WAIT (running)", "WAIT (40-80%)", "VETO", "RECLAIMED", "FADE",
                                       "MIXED anchor", "BEAR anchor", "NO ANCHOR"]),
    "trend_signal": ("Trend", ["STRONG UPTREND", "UPTREND", "NEUTRAL", "DOWNTREND", "STRONG DOWNTREND"]),
}
FLAG = {"fx_gate1": "Chart Gate-1 (trend) passes", "simba_stage2": "Stage 2 (advancing)"}
OPS_NUM = (">=", "<=", ">", "<")
PRESETS = {
    "Breakout leader": [dict(field="fx_gate1", op="is", value=True), dict(field="fx_action", op="in", value=["BUY NOW", "BUY ON TRIGGER"]),
                        dict(field="fx_supply", op="in", value=["CLEAN AIR", "FAR OVERHANG"]), dict(field="rs_3m", op=">=", value=0.0)],
    "RS turning up": [dict(field="rs_1m", op=">=", value=0.0), dict(field="comp_rs", op=">=", value=0.0),
                      dict(field="fx_gate1", op="is", value=True)],
    "🛡️ Disaster-Only GTT (-12% / 200-DMA)": [],
    "Price only": [],
}


def disaster_gtt_prefill(row: pd.Series, max_loss_pct: float = 12.0) -> Dict[str, Any]:
    """Wide overnight crash protection: min(CMP * (1 - 12%), 200-DMA * 0.99), snapped to ₹0.05 tick.
    Prevents overnight blowups without shaking you out on normal 3-6% mid-cap dips below the 50-DMA."""
    from utils import dhan_alert_orders as dao
    px = float(_value(row, "price") or 0)
    ma200 = _value(row, "twoHundredDayAverage")
    cands = [px * (1.0 - max_loss_pct / 100.0)] if px > 0 else []
    if ma200 is not None and float(ma200) > 0 and float(ma200) < px:
        cands.append(float(ma200) * 0.99)
    raw_stop = min(cands) if cands else (px * 0.88 if px > 0 else 0.0)
    stop = dao.tick_down(raw_stop) if raw_stop > 0 else 0.0
    dist_pct = round((stop / px - 1.0) * 100.0, 1) if (px > 0 and stop > 0) else -max_loss_pct
    return {
        "price": px,
        "stop": stop,
        "dist_pct": dist_pct,
        "note": (
            "Disaster-Only GTT protects against overnight crashes/gaps WITHOUT getting shaken out by normal "
            "3–6% dips below the 50-DMA (Workflow v3 proved tight intraday stops leak alpha)."
        ),
    }


def label(c: Dict[str, Any]) -> str:
    f, op, v = c.get("field"), c.get("op"), c.get("value")
    if f in FLAG:
        return FLAG[f] if v else f"NOT {FLAG[f]}"
    if f in CHOICE:
        vals = v if isinstance(v, list) else [v]
        return f"{CHOICE[f][0]} {'is' if op == 'in' else 'is not'} {' / '.join(map(str, vals))}"
    return f"{NUMERIC.get(f, f)} {op} {v:g}" if isinstance(v, (int, float)) else f"{f} {op} {v}"


def _value(row: pd.Series, field: str) -> Any:
    if field == "simba_stage2":
        s = row.get("simba_stage")
        return None if s is None or pd.isna(s) else float(s) == 2.0
    v = row.get(field)
    if field == "price" and (v is None or pd.isna(v)):
        v = row.get("currentPrice")
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else v


def check_condition(c: Dict[str, Any], row: pd.Series) -> Tuple[Optional[bool], Any]:
    """(passed, current value). passed is None when the data is missing (counts as not passed)."""
    v = _value(row, c["field"])
    if v is None:
        return None, None
    op, want = c.get("op"), c.get("value")
    if c["field"] in FLAG or op == "is":
        return bool(v) == bool(want), bool(v)
    if op in ("in", "not in"):
        vals = [str(x).upper() for x in (want if isinstance(want, list) else [want])]
        hit = str(v).upper() in vals
        return (hit if op == "in" else not hit), v
    try:
        x, w = float(v), float(want)
    except (TypeError, ValueError):
        return None, v
    return {">=": x >= w, "<=": x <= w, ">": x > w, "<": x < w}.get(op), x


def evaluate(card: Dict[str, Any], row: Optional[pd.Series]) -> Dict[str, Any]:
    """{'all_pass', 'results': [{label, passed, value}], 'price'}"""
    if row is None:
        return dict(all_pass=False, results=[dict(label="stock is in today's snapshot", passed=None, value=None)], price=None)
    res = []
    for c in card.get("conditions") or []:
        ok, val = check_condition(c, row)
        res.append(dict(label=label(c), passed=ok, value=val if not isinstance(val, float) else round(val, 2)))
    return dict(all_pass=all(r["passed"] is True for r in res), results=res, price=_value(row, "price"))


# ------------------------------------------------------------------ prefill, sizing & portfolio analytics
def prefill(row: pd.Series) -> Dict[str, Any]:
    """Entry trigger / stop / target from the evening chart read (forensics v6), snapped to ₹0.05 ticks."""
    from utils import dhan_alert_orders as dao
    px = float(_value(row, "price") or 0)
    raw_stop = row.get("fx_stop")
    stop_val = float(raw_stop) if raw_stop is not None and not pd.isna(raw_stop) and 0 < float(raw_stop) < px else px * 0.9
    stop = dao.tick_down(stop_val) if stop_val > 0 else 0.0
    raw_entry = row.get("fx_entry")
    base_entry = max(px, float(raw_entry)) if raw_entry is not None and not pd.isna(raw_entry) else px
    entry = dao.tick_up(base_entry * 1.005) if base_entry > 0 else 0.0
    t1 = row.get("fx_t1")
    target = float(t1) if t1 is not None and not pd.isna(t1) and float(t1) > entry else round(entry + 2 * (entry - stop), 2)
    dip = dao.tick_down(px * 0.96) if px > 0 else 0.0
    return dict(price=round(px, 2), entry=entry, dip=dip, stop=stop, target=round(target, 2),
                action=str(row.get("fx_action") or ""), supply=str(row.get("fx_supply") or ""))


def size(capital: float, risk_pct: float, entry: float, stop: float, max_order: float, buffer: float = 0.01) -> Dict[str, Any]:
    """Risk-based quantity: (capital × risk%) / (entry − stop), capped by the per-order ₹ cap at the limit price."""
    from utils import dhan_alert_orders as dao
    limit = dao.tick_up(entry * (1 + buffer)) if entry > 0 else 0.0
    per = entry - stop
    stop_pct = round((per / entry) * 100.0, 1) if entry > 0 and stop > 0 and per > 0 else 0.0
    if per <= 0 or entry <= 0 or limit <= 0:
        return dict(qty=0, limit=limit, risk_rs=0.0, value=0.0, stop_pct=stop_pct, note="stop must be below entry")
    q_risk = int((capital * risk_pct / 100.0) // per)
    q_cap = int(max_order // limit) if max_order > 0 else q_risk
    q = max(0, min(q_risk, q_cap))
    return dict(qty=q, limit=limit, risk_rs=round(q * per, 0), value=round(q * limit, 0), stop_pct=stop_pct,
                note="capped by the per-order ₹ limit" if q_cap < q_risk else "")


def size_by_amount(amount: float, entry: float, stop: float, max_order: float, buffer: float = 0.01) -> Dict[str, Any]:
    """Fixed-rupee allocation sizing: qty = floor(min(amount, max_order) / limit); derives stop-loss risk automatically."""
    from utils import dhan_alert_orders as dao
    limit = dao.tick_up(entry * (1 + buffer)) if entry > 0 else 0.0
    if entry <= 0 or limit <= 0 or amount <= 0:
        return dict(qty=0, limit=limit, risk_rs=0.0, value=0.0, stop_pct=0.0, note="enter an amount and trigger price")
    eff = min(float(amount), float(max_order)) if max_order > 0 else float(amount)
    q = max(0, int(eff // limit))
    per = max(0.0, entry - stop) if stop > 0 else 0.0
    stop_pct = round((per / entry) * 100.0, 1) if entry > 0 and stop > 0 and per > 0 else 0.0
    return dict(qty=q, limit=limit, risk_rs=round(q * per, 0), value=round(q * limit, 0), stop_pct=stop_pct,
                note="capped by the per-order ₹ limit" if (max_order > 0 and amount > max_order) else "")


def card_operator(card: Dict[str, Any]) -> str:
    """Resolved Dhan operator ('GREATER_THAN_EQUAL' | 'LESS_THAN_EQUAL') with backwards-compatible default."""
    from utils import dhan_alert_orders as dao
    op = str(card.get("trigger_op") or "").strip()
    if op in dao.VALID_OPS:
        return op
    return dao.default_operator(card.get("side", "BUY"))


def mode_label(side: str, operator: str) -> str:
    s = str(side).upper()
    if s == "BUY":
        return "Dip Buy (≤)" if operator == "LESS_THAN_EQUAL" else "Breakout Buy (≥)"
    return "Target Trim (≥)" if operator == "GREATER_THAN_EQUAL" else "Stop-Loss (≤)"


def distance_to_trigger(trigger: float, ltp: Optional[float]) -> Tuple[Optional[float], str]:
    """(pct_from_ltp, human_chip) e.g. (-9.5, '-9.5% from ₹1,884')."""
    if ltp is None or ltp <= 0 or trigger <= 0:
        return None, ""
    pct = (float(trigger) / float(ltp) - 1.0) * 100.0
    return round(pct, 1), f"{pct:+.1f}% from ₹{ltp:,.0f}"


def portfolio_risk(cards: List[Dict[str, Any]]) -> Dict[str, float]:
    """Total ₹ risk at stop across open BUY cards (WAITING/READY/ARMED/UNCERTAIN)."""
    ready_r = armed_r = waiting_r = 0.0
    for c in cards:
        st = c.get("status")
        if st not in ("WAITING", "READY", "ARMED", "UNCERTAIN") or str(c.get("side", "")).upper() != "BUY":
            continue
        trig, stop, qty = float(c.get("trigger") or 0), float(c.get("stop") or 0), int(c.get("qty") or 0)
        if trig > stop > 0 and qty > 0:
            r = (trig - stop) * qty
            if st == "ARMED":
                armed_r += r
            elif st == "READY":
                ready_r += r
            else:
                waiting_r += r
    return dict(armed=round(armed_r, 0), ready=round(ready_r, 0), waiting=round(waiting_r, 0),
                total=round(armed_r + ready_r + waiting_r, 0))


def unprotected_holdings(held_map: Dict[str, float], cards: List[Dict[str, Any]],
                         positions: Optional[List[Dict[str, Any]]] = None,
                         df: Optional[pd.DataFrame] = None) -> List[Dict[str, Any]]:
    """Live Dhan holdings that do NOT yet have an open protective SELL (<=) stop-loss card."""
    if not held_map:
        return []
    protected = set()
    for c in cards:
        if c.get("status") in ("WAITING", "READY", "ARMED", "UNCERTAIN") and str(c.get("side", "")).upper() == "SELL":
            if card_operator(c) == "LESS_THAN_EQUAL":
                protected.add(str(c.get("ticker", "")).upper().replace(".NS", ""))
    pos_by_sym = {}
    for p in positions or []:
        if p.get("status") == "active":
            s = str(p.get("ticker", "")).upper().replace(".NS", "")
            pos_by_sym[s] = p
    df_by = df.drop_duplicates("ticker").set_index("ticker") if (df is not None and not df.empty and "ticker" in df.columns) else None
    from utils import dhan_alert_orders as dao
    out: List[Dict[str, Any]] = []
    for sym, qty in sorted(held_map.items()):
        s = str(sym).upper().replace(".NS", "")
        if not qty or qty < 1 or s in protected:
            continue
        t = s + ".NS"
        row = df_by.loc[t] if (df_by is not None and t in df_by.index) else None
        px = float(_value(row, "price") or 0) if row is not None else 0.0
        p_rec = pos_by_sym.get(s) or {}
        raw_sl = float(p_rec.get("stop_loss") or 0)
        src = "My Book"
        if raw_sl <= 0 and row is not None:
            fx_s = row.get("fx_stop")
            if fx_s is not None and not pd.isna(fx_s) and 0 < float(fx_s) < (px or 1e12):
                raw_sl = float(fx_s)
                src = "Chart fx_stop"
        if raw_sl <= 0 and px > 0:
            raw_sl = px * 0.92
            src = "Default −8%"
        stop = dao.tick_down(raw_sl) if raw_sl > 0 else 0.0
        dist_pct, _ = distance_to_trigger(stop, px if px > 0 else None)
        out.append(dict(symbol=s, ticker=t, held_qty=int(qty), price=round(px, 2),
                        stop=stop, stop_source=src, dist_pct=dist_pct))
    return out


def stop_card_spec_from_buy(card: Dict[str, Any], cards: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """If a DONE BUY card has stop > 0 and no open SELL <= stop card exists for that ticker, return spec."""
    if card.get("status") != "DONE" or str(card.get("side", "")).upper() != "BUY":
        return None
    stop = float(card.get("stop") or 0)
    if stop <= 0:
        return None
    tk = str(card.get("ticker", "")).upper()
    has_stop = any(
        c.get("status") in ("WAITING", "READY", "ARMED", "UNCERTAIN")
        and str(c.get("ticker", "")).upper() == tk
        and str(c.get("side", "")).upper() == "SELL"
        and card_operator(c) == "LESS_THAN_EQUAL"
        for c in cards
    )
    if has_stop:
        return None
    return dict(ticker=tk, side="SELL", trigger=stop, stop=stop, target=card.get("target"),
                qty=0, trigger_op="LESS_THAN_EQUAL", notes=f"Stop for filled buy {card.get('id', '')[:8]}")


# ------------------------------------------------------------------ store
def load() -> List[Dict[str, Any]]:
    return STORE.load()


def _now() -> str:
    return datetime.now(IST).isoformat(timespec="seconds")


def _hist(card: Dict[str, Any], event: str) -> List[Dict[str, str]]:
    return (list(card.get("history") or []) + [dict(ts=_now(), event=event)])[-30:]


def add_card(ticker: str, side: str, trigger: float, stop: float, target: Optional[float], qty: int,
             conditions: List[Dict[str, Any]], valid_days: int = 30, notes: str = "", buffer: Optional[float] = None,
             sync: Optional[bool] = None, ready_now: bool = False, trigger_op: Optional[str] = None) -> Dict[str, Any]:
    from utils import dhan_alert_orders as dao
    t = ticker.upper()
    t = t if t.endswith((".NS", ".BO")) else t + ".NS"
    s = side.upper()
    op = trigger_op if trigger_op in dao.VALID_OPS else dao.default_operator(s)
    buf = float(buffer) if buffer is not None else (dao.SL_BUFFER if s == "SELL" else dao.BUY_BUFFER)
    trig = dao.tick_down(trigger) if op == "LESS_THAN_EQUAL" else dao.tick_up(trigger)
    stp = dao.tick_down(stop) if stop > 0 else 0.0
    init_status = "READY" if (ready_now or not conditions) else "WAITING"
    card = dict(
        id=datetime.now(IST).strftime("%Y%m%d%H%M%S%f"), ticker=t, side=s, trigger=trig, trigger_op=op,
        stop=stp, target=round(float(target), 2) if target else None, qty=int(qty), buffer=buf,
        conditions=conditions, created=_now(),
        valid_until=(datetime.now(IST) + timedelta(days=int(valid_days))).date().isoformat(),
        notes=notes, status=init_status, notified_ready=bool(init_status == "READY"),
        notified_disarm=False,
        history=[dict(ts=_now(), event="created (ready)" if init_status == "READY" else "created")],
    )
    STORE.commit({"adds": [card]}, f"order card {t}", background=_BG if sync is None else not sync)
    return card


def update_card(card: Dict[str, Any], *, trigger: float, stop: float, target: Optional[float], qty: int,
                buffer: float, valid_until: str, notes: str, trigger_op: Optional[str] = None,
                sync: bool = True, store=None) -> Dict[str, Any]:
    """Edit a WAITING / READY card in place, snapping prices to ₹0.05 ticks."""
    from utils import dhan_alert_orders as dao
    s = str(card.get("side", "BUY")).upper()
    op = trigger_op if trigger_op in dao.VALID_OPS else card_operator(card)
    trig = dao.tick_down(trigger) if op == "LESS_THAN_EQUAL" else dao.tick_up(trigger)
    stp = dao.tick_down(stop) if stop > 0 else 0.0
    fields = dict(
        trigger=trig, trigger_op=op, stop=stp, target=round(float(target), 2) if target else None,
        qty=int(qty), buffer=float(buffer), valid_until=str(valid_until)[:10], notes=notes,
        history=_hist(card, f"edited ({dao.op_symbol(op)} ₹{trig:,.2f}, qty {int(qty)})"),
    )
    (store or STORE).commit({"patches": {card["id"]: fields}}, f"edit order card {card['ticker']}", background=not sync)
    return {**card, **fields}


def patch(card_id: str, fields: Dict[str, Any], reason: str, sync: bool = False) -> bool:
    return STORE.commit({"patches": {card_id: fields}}, reason, background=not sync)


def remove(card_id: str) -> None:
    STORE.commit({"removes": [card_id]}, "remove order card", background=_BG)


def dhan_leg(card: Dict[str, Any], held_qty: float = 0.0, ltp: Optional[float] = None,
             preview: bool = False) -> Dict[str, Any]:
    """The Dhan conditional-order leg for this card (supports all 4 BUY/SELL x >=/<= modes)."""
    from utils import dhan_alert_orders as dao
    if str(card.get("ticker", "")).upper().endswith(".BO"):
        return {}
    side = str(card.get("side") or "BUY").upper()
    op = card_operator(card)
    sym_op = dao.op_symbol(op)
    if side == "SELL":
        buf = max(0.001, min(float(card.get("buffer", dao.SL_BUFFER)), 0.20))
        req_qty = int(card.get("qty") or 0)
        a = dict(ticker=card["ticker"], stop_loss=card["trigger"], sl_buffer=buf, sell_qty=req_qty, sl_operator=op)
        legs = dao.plan(a, held_qty=held_qty, ltp=ltp)
        if legs:
            return legs[0]
        if preview and float(card.get("trigger") or 0) > 0:
            trig = dao.tick_up(float(card["trigger"])) if op == "GREATER_THAN_EQUAL" else dao.tick_down(float(card["trigger"]))
            lim = dao.tick_down(trig * (1 - buf))
            q_lbl = f"up to {req_qty} held" if req_qty > 0 else "all Dhan-held"
            leg_name = "TGT" if op == "GREATER_THAN_EQUAL" else "SL"
            leg = dict(leg=leg_name, side="SELL", qty=0, trigger=trig, limit=lim, operator=op,
                       text=f"When price {sym_op} ₹{trig:,.2f}: SELL {q_lbl} shares at limit ₹{lim:,.2f}")
            warn = dao._cross_warning("SELL", op, trig, ltp)
            if warn:
                leg["warn"] = warn
            return leg
        return {}
    buf = max(0.001, min(float(card.get("buffer", dao.BUY_BUFFER)), 0.20))
    trig = dao.tick_down(float(card["trigger"])) if op == "LESS_THAN_EQUAL" else dao.tick_up(float(card["trigger"]))
    lim = dao.tick_up(trig * (1 + buf))
    qty = int(card.get("qty") or 0)
    leg = dict(leg="BUY", side="BUY", qty=qty, trigger=trig, limit=lim, operator=op,
               text=f"When price {sym_op} ₹{trig:,.2f}: BUY {qty} (₹{qty * lim:,.0f}) at limit ₹{lim:,.2f}")
    if qty < 1:
        leg["warn"] = "Quantity is below 1 share."
    else:
        warn = dao._cross_warning("BUY", op, trig, ltp)
        if warn:
            leg["warn"] = warn
    return leg


# ------------------------------------------------------------------ evening evaluation (pipeline)
def latest_snapshot(root: str = ".") -> Optional[pd.DataFrame]:
    import glob
    files = sorted(glob.glob(os.path.join(root, "data", "cache", "market_master_*.parquet")))
    return pd.read_parquet(files[-1]) if files else None


def _ready_msg(card: Dict[str, Any], ev: Dict[str, Any]) -> str:
    from utils import dhan_alert_orders as dao
    sym = html.escape(card["ticker"].replace(".NS", ""))
    n = len(ev["results"])
    cond_txt = f"All {n} condition(s) met." if n else "Price-only trigger ready."
    qty_str = str(card.get("qty")) if card.get("qty") else ("all held" if card.get("side") == "SELL" else "")
    op_s = dao.op_symbol(card_operator(card))
    return (f"🟢 <b>ORDER READY: {sym}</b> {card['side']} {qty_str} · trigger {op_s} ₹{card['trigger']:,.2f}"
            f" · stop ₹{card['stop']:,.2f}\n{cond_txt} Open Portfolio Manager → 🧾 Orders to arm it on Dhan.")


def transition(card: Dict[str, Any], ev: Dict[str, Any], today: str) -> Tuple[Dict[str, Any], Optional[str], Optional[str]]:
    """Pure state machine: (fields to patch, telegram line or None, notify_flag_key or None)."""
    st = card.get("status", "WAITING")
    sym = html.escape(card["ticker"].replace(".NS", ""))
    fields: Dict[str, Any] = dict(last_eval=dict(ts=_now(), all_pass=ev["all_pass"], results=ev["results"], price=ev.get("price")))
    msg: Optional[str] = None
    flag_key: Optional[str] = None
    expired = str(card.get("valid_until") or "9999") < today

    if st in ("WAITING", "READY") and expired:
        fields.update(status="EXPIRED", history=_hist(card, "expired"))
    elif st == "WAITING" and ev["all_pass"]:
        fields.update(status="READY", notified_ready=False, history=_hist(card, "all conditions met"))
        msg = _ready_msg(card, ev)
        flag_key = "notified_ready"
    elif st == "READY" and ev["all_pass"] and not card.get("notified_ready"):
        msg = _ready_msg(card, ev)
        flag_key = "notified_ready"
    elif st == "READY" and not ev["all_pass"]:
        failed = [r["label"] for r in ev["results"] if r["passed"] is not True]
        fields.update(status="WAITING", notified_ready=False,
                      history=_hist(card, "condition failed: " + "; ".join(failed)[:120]))
    elif st == "ARMED" and (expired or not ev["all_pass"]):
        why = "expired" if expired else "condition failed: " + "; ".join(r["label"] for r in ev["results"] if r["passed"] is not True)[:120]
        if not card.get("disarm_suggested"):
            fields.update(disarm_suggested=why, notified_disarm=False, history=_hist(card, "disarm suggested — " + why))
            msg = f"🟠 <b>DISARM SUGGESTED: {sym}</b> armed on Dhan, but {html.escape(why)}. Open 🧾 Orders to cancel it."
            flag_key = "notified_disarm"
        elif not card.get("notified_disarm"):
            msg = f"🟠 <b>DISARM SUGGESTED: {sym}</b> armed on Dhan, but {html.escape(why)}. Open 🧾 Orders to cancel it."
            flag_key = "notified_disarm"
    elif st == "ARMED" and card.get("disarm_suggested") and ev["all_pass"] and not expired:
        fields.update(disarm_suggested=None, notified_disarm=False, history=_hist(card, "conditions met again"))
    return fields, msg, flag_key


def evaluate_all(df: Optional[pd.DataFrame] = None, send: bool = True) -> Dict[str, int]:
    """Evening step: evaluate every open card, persist state, announce READY / disarm on Telegram."""
    df = df if df is not None else latest_snapshot()
    cards = [c for c in load() if c.get("status") in ("WAITING", "READY", "ARMED")]
    if df is None or not cards:
        return dict(cards=len(cards), ready=0, messages=0)
    by = df.set_index("ticker")
    today = datetime.now(IST).date().isoformat()
    patches, notify, msgs = {}, {}, []
    for c in cards:
        row = by.loc[c["ticker"]] if c["ticker"] in by.index else None
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        fields, msg, flag_key = transition(c, evaluate(c, row), today)
        patches[c["id"]] = fields
        if msg:
            msgs.append(msg)
            if flag_key:
                notify[c["id"]] = {flag_key: True}
    STORE.commit({"patches": patches}, f"order cards evaluated ({len(patches)})", background=False)
    sent = 0
    if send and msgs:
        try:
            from utils.telegram_notifier import is_telegram_configured, queue_commit, send_telegram_message
            if is_telegram_configured():
                ok, err = send_telegram_message("\n\n".join(msgs))
                if ok:
                    sent = len(msgs)
                    if notify and not queue_commit({"kind": "order_cards_patch", "patches": notify, "reason": "order cards announced"}):
                        STORE.commit({"patches": notify}, "order cards announced", background=False)   # only after delivery
                else:
                    print(f"[order cards] Telegram failed: {err}")
        except Exception as e:
            print(f"[order cards] notify failed: {type(e).__name__}: {e}")
    return dict(cards=len(cards), ready=sum(1 for f in patches.values() if f.get("status") == "READY"), messages=sent)
