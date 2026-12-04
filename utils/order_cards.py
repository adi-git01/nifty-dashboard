"""
Conditional ORDER CARDS (Portfolio Manager -> 🧾 Orders).

A card says: "buy (or protect) THIS stock, but only once THESE conditions hold". It pre-fills the entry
trigger, stop and target from the stock's chart read (forensics v6 in the evening snapshot) and sizes the
buy from your risk: qty = risk ₹ / (entry - stop), capped by the per-order ₹ cap.

Two layers, because Dhan can only watch price live while RS / chart state exist only in our data:
    slow gate   every evening run (scripts/eod_pipeline.py -> evaluate_all) checks the card's conditions
                against the latest snapshot: WAITING -> READY when all pass, READY -> WAITING when one fails
    fast trigger once READY you tap "Arm on Dhan" (utils/dhan_alert_orders.py): Dhan holds a price-triggered
                conditional order and sends it the moment price crosses, even with the dashboard closed

States: WAITING · READY · ARMED · DONE (triggered/filled on Dhan) · CANCELLED · EXPIRED · FAILED · UNCERTAIN
A READY card is announced on Telegram once (the flag is written only after the message is delivered).
An ARMED card whose conditions later fail, or that expires, is flagged "disarm suggested" on Telegram:
nothing is cancelled on Dhan without your tap.
"""
from __future__ import annotations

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
    "fx_action": ("Chart action", ["BUY NOW", "BUY ON TRIGGER", "WATCH", "WAIT", "AVOID"]),
    "fx_supply": ("Overhead supply", ["CLEAN AIR", "FAR OVERHANG", "INSIDE shelf", "NEAR OVERHANG"]),
    "fx_state": ("Chart event state", ["GO", "ARMED", "WATCH", "VETO", "NONE"]),
    "trend_signal": ("Trend", ["STRONG UPTREND", "UPTREND", "NEUTRAL", "DOWNTREND", "STRONG DOWNTREND"]),
}
FLAG = {"fx_gate1": "Chart Gate-1 (trend) passes", "simba_stage2": "Stage 2 (advancing)"}
OPS_NUM = (">=", "<=", ">", "<")
PRESETS = {
    "Breakout leader": [dict(field="fx_gate1", op="is", value=True), dict(field="fx_action", op="in", value=["BUY NOW", "BUY ON TRIGGER"]),
                        dict(field="fx_supply", op="in", value=["CLEAN AIR", "FAR OVERHANG"]), dict(field="rs_3m", op=">=", value=0.0)],
    "RS turning up": [dict(field="rs_1m", op=">=", value=0.0), dict(field="comp_rs", op=">=", value=0.0),
                      dict(field="fx_gate1", op="is", value=True)],
    "Price only": [],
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


# ------------------------------------------------------------------ prefill & sizing
def prefill(row: pd.Series) -> Dict[str, Any]:
    """Entry trigger / stop / target from the evening chart read (forensics v6)."""
    px = float(_value(row, "price") or 0)
    stop = row.get("fx_stop")
    stop = float(stop) if stop is not None and not pd.isna(stop) and 0 < float(stop) < px else round(px * 0.9, 2)
    entry = round(max(px, float(row.get("fx_entry") or 0) if not pd.isna(row.get("fx_entry")) else px) * 1.005, 2)
    t1 = row.get("fx_t1")
    target = float(t1) if t1 is not None and not pd.isna(t1) and float(t1) > entry else round(entry + 2 * (entry - stop), 2)
    return dict(price=round(px, 2), entry=entry, stop=round(stop, 2), target=round(target, 2),
                action=str(row.get("fx_action") or ""), supply=str(row.get("fx_supply") or ""))


def size(capital: float, risk_pct: float, entry: float, stop: float, max_order: float, buffer: float = 0.01) -> Dict[str, Any]:
    """Risk-based quantity: (capital × risk%) / (entry − stop), capped by the per-order ₹ cap at the limit price."""
    limit = math.ceil(round(entry * (1 + buffer) / 0.05, 6)) * 0.05
    per = entry - stop
    if per <= 0 or entry <= 0:
        return dict(qty=0, limit=round(limit, 2), risk_rs=0.0, note="stop must be below entry")
    q_risk = int((capital * risk_pct / 100.0) // per)
    q_cap = int(max_order // limit) if max_order > 0 else q_risk
    q = max(0, min(q_risk, q_cap))
    return dict(qty=q, limit=round(limit, 2), risk_rs=round(q * per, 0), value=round(q * limit, 0),
                note="capped by the per-order ₹ limit" if q_cap < q_risk else "")


# ------------------------------------------------------------------ store
def load() -> List[Dict[str, Any]]:
    return STORE.load()


def _now() -> str:
    return datetime.now(IST).isoformat(timespec="seconds")


def _hist(card: Dict[str, Any], event: str) -> List[Dict[str, str]]:
    return (list(card.get("history") or []) + [dict(ts=_now(), event=event)])[-30:]


def add_card(ticker: str, side: str, trigger: float, stop: float, target: Optional[float], qty: int,
             conditions: List[Dict[str, Any]], valid_days: int = 30, notes: str = "", buffer: float = 0.01,
             sync: Optional[bool] = None) -> Dict[str, Any]:
    t = ticker.upper()
    t = t if t.endswith((".NS", ".BO")) else t + ".NS"
    card = dict(id=datetime.now(IST).strftime("%Y%m%d%H%M%S%f"), ticker=t, side=side.upper(), trigger=float(trigger),
                stop=float(stop), target=float(target) if target else None, qty=int(qty), buffer=float(buffer),
                conditions=conditions, created=_now(), valid_until=(datetime.now(IST) + timedelta(days=int(valid_days))).date().isoformat(),
                notes=notes, status="WAITING", notified_ready=False, history=[dict(ts=_now(), event="created")])
    STORE.commit({"adds": [card]}, f"order card {t}", background=_BG if sync is None else not sync)
    return card


def patch(card_id: str, fields: Dict[str, Any], reason: str, sync: bool = False) -> bool:
    return STORE.commit({"patches": {card_id: fields}}, reason, background=not sync)


def remove(card_id: str) -> None:
    STORE.commit({"removes": [card_id]}, "remove order card", background=_BG)


def dhan_leg(card: Dict[str, Any], held_qty: float = 0.0) -> Dict[str, Any]:
    """The Dhan conditional-order leg for this card (see utils/dhan_alert_orders)."""
    from utils import dhan_alert_orders as dao
    if card["side"] == "SELL":
        a = dict(ticker=card["ticker"], stop_loss=card["trigger"])
        legs = dao.plan(a, held_qty=held_qty)
    else:
        lim = dao.tick_up(card["trigger"] * (1 + float(card.get("buffer", 0.01))))
        legs = [dict(leg="BUY", side="BUY", qty=int(card["qty"]), trigger=round(card["trigger"], 2), limit=lim,
                     operator="GREATER_THAN_EQUAL",
                     text=f"When price ≥ ₹{card['trigger']:,.2f}: BUY {int(card['qty'])} at limit ₹{lim:,.2f}")]
    return legs[0] if legs else {}


# ------------------------------------------------------------------ evening evaluation (pipeline)
def latest_snapshot(root: str = ".") -> Optional[pd.DataFrame]:
    import glob
    files = sorted(glob.glob(os.path.join(root, "data", "cache", "market_master_*.parquet")))
    return pd.read_parquet(files[-1]) if files else None


def transition(card: Dict[str, Any], ev: Dict[str, Any], today: str) -> Tuple[Dict[str, Any], Optional[str]]:
    """Pure state machine: (fields to patch, telegram line or None)."""
    st = card.get("status", "WAITING")
    sym = card["ticker"].replace(".NS", "")
    fields: Dict[str, Any] = dict(last_eval=dict(ts=_now(), all_pass=ev["all_pass"], results=ev["results"], price=ev.get("price")))
    msg = None
    expired = str(card.get("valid_until") or "9999") < today
    if st in ("WAITING", "READY") and expired:
        fields.update(status="EXPIRED", history=_hist(card, "expired"))
    elif st == "WAITING" and ev["all_pass"]:
        fields.update(status="READY", notified_ready=False, history=_hist(card, "all conditions met"))
        msg = (f"🟢 <b>ORDER READY: {sym}</b> {card['side']} {card.get('qty', '')} · trigger ₹{card['trigger']:,.2f}"
               f" · stop ₹{card['stop']:,.2f}\nAll {len(ev['results'])} condition(s) met. Open Portfolio Manager → 🧾 Orders to arm it on Dhan.")
    elif st == "READY" and not ev["all_pass"]:
        failed = [r["label"] for r in ev["results"] if r["passed"] is not True]
        fields.update(status="WAITING", history=_hist(card, "condition failed: " + "; ".join(failed)[:120]))
    elif st == "ARMED" and (expired or not ev["all_pass"]):
        why = "expired" if expired else "condition failed: " + "; ".join(r["label"] for r in ev["results"] if r["passed"] is not True)[:120]
        if not card.get("disarm_suggested"):
            fields.update(disarm_suggested=why, history=_hist(card, "disarm suggested — " + why))
            msg = f"🟠 <b>DISARM SUGGESTED: {sym}</b> armed on Dhan, but {why}. Open 🧾 Orders to cancel it."
    elif st == "ARMED" and card.get("disarm_suggested") and ev["all_pass"] and not expired:
        fields.update(disarm_suggested=None, history=_hist(card, "conditions met again"))
    return fields, msg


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
        fields, msg = transition(c, evaluate(c, row), today)
        patches[c["id"]] = fields
        if msg:
            msgs.append(msg)
            if fields.get("status") == "READY":
                notify[c["id"]] = {"notified_ready": True}
    STORE.commit({"patches": patches}, f"order cards evaluated ({len(patches)})")
    sent = 0
    if send and msgs:
        try:
            from utils.telegram_notifier import is_telegram_configured, queue_commit, send_telegram_message
            if is_telegram_configured():
                ok, err = send_telegram_message("\n\n".join(msgs))
                if ok:
                    sent = len(msgs)
                    if notify and not queue_commit({"kind": "order_cards_patch", "patches": notify, "reason": "order cards announced"}):
                        STORE.commit({"patches": notify}, "order cards announced")   # only after delivery
                else:
                    print(f"[order cards] Telegram failed: {err}")
        except Exception as e:
            print(f"[order cards] notify failed: {type(e).__name__}: {e}")
    return dict(cards=len(cards), ready=sum(1 for f in patches.values() if f.get("status") == "READY"), messages=sent)
