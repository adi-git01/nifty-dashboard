"""
Arm order cards / price alerts on Dhan as CONDITIONAL ORDERS (DhanHQ v2 `/alerts/orders`), so Dhan itself watches
the price and sends the order the moment it is crossed, even when this dashboard is closed. The
dashboard's own alert checks run a few times a day on delayed GitHub runs; they could never act in time.

What an alert becomes (one Dhan conditional order per "leg"):
    STOP-LOSS  (stock you hold in Dhan): when LTP <= stop  -> SELL all Dhan-held shares, CNC limit at stop - 2%
    BUY        (alert with "buy above" + amount):          when LTP >= level -> BUY floor(amount / limit) shares,
                                                              CNC limit at level + 1%
Targets stay notifications only (your choice). Nothing is armed until you press "Arm on Dhan" and confirm.

Switches (Streamlit secrets, [dhan] section; every call here refuses without them):
    orders_enabled        = true     # the existing master switch for any Dhan order (utils/dhan_orders.py)
    alert_orders_enabled  = true     # this feature's own switch
    alert_max_order       = 50000    # ₹ cap per armed order (default 50,000)
    alert_max_buys        = 200000   # ₹ cap on all armed BUY orders together (default 2,00,000)
    order_proxy           = "..."    # same fixed-IP exit as Model Orders (SEBI: API orders only from a registered IP)

Real-money guard rails (CLAUDE.md §4):
    - the leg is locked as SENDING in the GitHub-backed alert store synchronously BEFORE Dhan is called;
      if that write fails, nothing is sent
    - a timeout / unreadable reply marks the leg UNCERTAIN and it is never re-sent automatically:
      check the Dhan app (Orders -> Conditional / Alerts) and clear it by hand
    - not during the 09:00-09:15 IST pre-open window; limit orders only; CNC delivery on NSE only
    - a SELL is never larger than the Dhan holding read at arming time
    - every requests failure becomes a BrokerError whose message is safe to show
"""
from __future__ import annotations

import math
from datetime import datetime
from typing import Any, Dict, List, Optional

import requests

from utils import dhan_orders as do
from utils.broker_sync import DHAN_API, TIMEOUT, BrokerError, _http, _json
from utils.dhan_orders import IST, UncertainOrder

SL_BUFFER = 0.02            # stop-loss sells no lower than 2% under the stop
BUY_BUFFER = 0.01           # buy pays no more than 1% over the trigger level
DEFAULT_MAX_ORDER = 50_000.0
DEFAULT_MAX_BUYS = 200_000.0
LIVE = ("SENDING", "ARMED", "UNCERTAIN")   # a leg in one of these states must not be sent again
LEGS = ("SL", "BUY")


# ------------------------------------------------------------------ settings & prices
def settings(secrets: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if secrets is None:
        try:
            import streamlit as st
            secrets = dict(st.secrets["dhan"]) if "dhan" in st.secrets else {}
        except Exception:
            secrets = {}
    base = do.settings(secrets)

    def num(k: str, d: float) -> float:
        try:
            v = float(secrets.get(k))
            return v if v > 0 else d
        except (TypeError, ValueError):
            return d
    on = str(secrets.get("alert_orders_enabled", "")).strip().lower() in ("true", "1", "yes")
    return {**base, "alerts_enabled": bool(base["enabled"] and on),
            "max_order": num("alert_max_order", DEFAULT_MAX_ORDER), "max_buys": num("alert_max_buys", DEFAULT_MAX_BUYS)}


def tick_down(px: float) -> float:
    """Round down to ₹0.05 (a valid NSE price for every tick size)."""
    return round(math.floor(round(float(px) / 0.05, 6)) * 0.05, 2)


def tick_up(px: float) -> float:
    return round(math.ceil(round(float(px) / 0.05, 6)) * 0.05, 2)


def _sym(ticker: str) -> str:
    return str(ticker).upper().replace(".NS", "")


# ------------------------------------------------------------------ what each alert becomes
def plan(alert: Dict[str, Any], held_qty: float = 0.0, ltp: Optional[float] = None) -> List[Dict[str, Any]]:
    """The orders this alert would arm on Dhan (empty when there is nothing to arm). Pure function."""
    out: List[Dict[str, Any]] = []
    if str(alert.get("ticker", "")).upper().endswith(".BO"):
        return out                                              # NSE only
    sl = float(alert.get("stop_loss") or 0)
    if sl > 0 and held_qty and held_qty >= 1:
        limit = tick_down(sl * (1 - SL_BUFFER))
        leg = dict(leg="SL", side="SELL", qty=int(held_qty), trigger=round(sl, 2), limit=limit, operator="LESS_THAN_EQUAL",
                   text=f"When price ≤ ₹{sl:,.2f}: SELL {int(held_qty)} (all held) at limit ₹{limit:,.2f}")
        if ltp is not None and ltp <= sl:
            leg["warn"] = f"Price ₹{ltp:,.2f} is already at or below the stop: this sells as soon as it is armed."
        out.append(leg)
    lvl, amt = float(alert.get("buy_above") or 0), float(alert.get("buy_amount") or 0)
    if lvl > 0 and amt > 0:
        limit = tick_up(lvl * (1 + BUY_BUFFER))
        qty = int(amt // limit)
        leg = dict(leg="BUY", side="BUY", qty=qty, trigger=round(lvl, 2), limit=limit, operator="GREATER_THAN_EQUAL",
                   text=f"When price ≥ ₹{lvl:,.2f}: BUY {qty} (₹{qty * limit:,.0f}) at limit ₹{limit:,.2f}")
        if qty < 1:
            leg["warn"] = f"₹{amt:,.0f} buys less than one share at ₹{limit:,.2f}."
        elif ltp is not None and ltp >= lvl:
            leg["warn"] = f"Price ₹{ltp:,.2f} is already at or above ₹{lvl:,.2f}: this buys as soon as it is armed."
        out.append(leg)
    return out


def armed_buy_total(alerts: List[Dict[str, Any]]) -> float:
    tot = 0.0
    for a in alerts:
        st = (a.get("dhan") or {}).get("BUY") or {}
        if st.get("status") in LIVE:
            tot += float(st.get("qty") or 0) * float(st.get("limit") or 0)
    return tot


def check(alert: Dict[str, Any], leg: Dict[str, Any], held_qty: float, alerts: List[Dict[str, Any]], cfg: Dict[str, Any]) -> Optional[str]:
    """A sentence saying why this leg must not be armed, or None."""
    if not cfg.get("alerts_enabled"):
        return "alert orders are switched off (set orders_enabled and alert_orders_enabled = true under [dhan] in secrets)"
    prior = ((alert.get("dhan") or {}).get(leg["leg"]) or {})
    if prior.get("status") in LIVE:
        return f"already {prior['status'].lower()} on Dhan"
    q, lim = int(leg.get("qty") or 0), float(leg.get("limit") or 0)
    if leg.get("side") not in ("BUY", "SELL") or q < 1 or lim <= 0:
        return "not a valid order (quantity below one share or no price)"
    if q * lim > float(cfg.get("max_order", DEFAULT_MAX_ORDER)) * 1.0001:
        return f"₹{q * lim:,.0f} is over the per-order cap of ₹{cfg.get('max_order', DEFAULT_MAX_ORDER):,.0f}"
    if leg["side"] == "SELL" and q > float(held_qty) + 1e-9:
        return "more shares than the Dhan holding"
    if leg["side"] == "BUY" and armed_buy_total(alerts) + q * lim > float(cfg.get("max_buys", DEFAULT_MAX_BUYS)) * 1.0001:
        return f"armed buys would exceed the cap of ₹{cfg.get('max_buys', DEFAULT_MAX_BUYS):,.0f}"
    return None


def payload(leg: Dict[str, Any], security_id: str, note: str = "") -> Dict[str, Any]:
    """DhanHQ v2 conditional-order body: price condition on NSE_EQ + one CNC limit order."""
    return {
        "condition": {"comparisonType": "PRICE_WITH_VALUE", "exchangeSegment": "NSE_EQ", "securityId": str(security_id),
                      "operator": leg["operator"], "comparingValue": float(leg["trigger"]), "frequency": "ONCE",
                      "userNote": note[:60]},
        "orders": [{"transactionType": leg["side"], "exchangeSegment": "NSE_EQ", "productType": "CNC", "orderType": "LIMIT",
                    "securityId": str(security_id), "quantity": int(leg["qty"]), "validity": "DAY",
                    "price": float(leg["limit"]), "discQuantity": 0, "triggerPrice": 0}],
    }


# ------------------------------------------------------------------ Dhan calls
def _headers(token: str) -> Dict[str, str]:
    return {"access-token": token, "Content-Type": "application/json", "Accept": "application/json"}


def _alert_id(d: Any) -> str:
    if isinstance(d, dict):
        for k in ("alertId", "alert_id", "id"):
            if d.get(k):
                return str(d[k])
        if isinstance(d.get("data"), dict):
            return _alert_id(d["data"])
    return ""


def create(token: str, leg: Dict[str, Any], security_id: str, cfg: Dict[str, Any], note: str = "",
           now: Optional[datetime] = None) -> str:
    """Create one conditional order; returns Dhan's alert id. Raises BrokerError / UncertainOrder."""
    if not cfg.get("alerts_enabled"):
        raise BrokerError("Alert orders are switched off (orders_enabled and alert_orders_enabled under [dhan]).")
    if not token:
        raise BrokerError("The day's Dhan login token is missing: sync Dhan on the Import tab first.")
    if do.is_pre_open(now):
        raise BrokerError("NSE pre-open session (09:00–09:15 IST): try again after 09:15 IST.")
    try:
        r = _http().post(f"{DHAN_API}/alerts/orders", json=payload(leg, security_id, note), headers=_headers(token),
                         timeout=TIMEOUT, proxies=do._proxies(cfg))
    except Exception as e:
        raise UncertainOrder(f"No reply from Dhan ({type(e).__name__}). The order may have been armed: check Dhan "
                             "(Orders → Conditional) before doing anything else; it will not be resent from here.")
    try:
        d = _json(r)
    except BrokerError:
        if r.status_code in (200, 201, 202):
            raise UncertainOrder("Dhan answered but the reply was unreadable; check Dhan's conditional orders.")
        raise
    aid = _alert_id(d)
    if r.status_code not in (200, 201, 202) or not aid:
        if r.status_code in (200, 201, 202):
            raise UncertainOrder("Dhan accepted the request but returned no alert id; check Dhan's conditional orders.")
        raise BrokerError(f"Dhan refused the conditional order: {do._error(d, r.status_code)}")
    return aid


def cancel(token: str, alert_id: str, cfg: Dict[str, Any]) -> bool:
    try:
        r = _http().delete(f"{DHAN_API}/alerts/orders/{alert_id}", headers=_headers(token), timeout=TIMEOUT,
                           proxies=do._proxies(cfg))
    except requests.RequestException as e:
        raise BrokerError(f"Could not cancel the conditional order with Dhan ({type(e).__name__}).") from e
    except Exception as e:
        raise BrokerError(f"Could not cancel the conditional order with Dhan ({type(e).__name__}).") from e
    return r.status_code in (200, 202, 204)


def list_orders(token: str, cfg: Dict[str, Any]) -> Dict[str, str]:
    """Dhan alert id -> status (e.g. ACTIVE / TRIGGERED / EXPIRED / CANCELLED) for every conditional order."""
    try:
        r = _http().get(f"{DHAN_API}/alerts/orders", headers=_headers(token), timeout=TIMEOUT, proxies=do._proxies(cfg))
    except Exception as e:
        raise BrokerError(f"Could not read conditional orders from Dhan ({type(e).__name__}).") from e
    d = _json(r)
    rows = d if isinstance(d, list) else (d.get("data") if isinstance(d, dict) and isinstance(d.get("data"), list) else [])
    out = {}
    for x in rows or []:
        aid = _alert_id(x)
        if aid:
            out[aid] = str(x.get("alertStatus") or x.get("status") or x.get("orderStatus") or "").upper()
    return out


def held_quantities(token: str) -> Dict[str, float]:
    """SYMBOL -> shares in the Dhan demat, read live (never the dashboard's own copy)."""
    from utils import broker_sync as bs
    try:
        h = bs.dhan_holdings(token)
    except BrokerError:
        raise
    except Exception as e:
        raise BrokerError(f"Could not read Dhan holdings ({type(e).__name__}).") from e
    if h is None or h.empty:
        return {}
    return {str(s).upper(): float(q) for s, q in zip(h["symbol"], h["qty"]) if q and q > 0}


# ------------------------------------------------------------------ state (on the alert, in the GitHub-backed store)
def _store(store=None):
    if store is not None:
        return store
    from utils import order_cards
    return order_cards.STORE


def _set(alert_id: str, leg: str, state: Dict[str, Any], current: Dict[str, Any], sync: bool, store=None,
         extra: Optional[Dict[str, Any]] = None) -> bool:
    dh = dict(current or {})
    dh[leg] = {**state, "ts": datetime.now(IST).isoformat(timespec="seconds")}
    return _store(store).commit({"patches": {alert_id: {"dhan": dh, **(extra or {})}}}, f"dhan {leg} {state.get('status')}",
                                background=not sync)


def arm(alert: Dict[str, Any], leg: Dict[str, Any], token: str, cfg: Dict[str, Any], ids: Dict[str, str],
        held_qty: float, alerts: List[Dict[str, Any]], now: Optional[datetime] = None, store=None,
        on_done=None) -> Dict[str, Any]:
    """Arm one leg on Dhan for a record (an order card) kept in `store`. Returns the leg's new state.
    on_done(state) -> extra fields to write with the final state (e.g. the card's status)."""
    why = check(alert, leg, held_qty, alerts, cfg)
    if why:
        raise BrokerError(f"Not armed: {why}.")
    sid = ids.get(_sym(alert["ticker"]))
    if not sid:
        raise BrokerError(f"{_sym(alert['ticker'])} was not found in Dhan's instrument list.")
    base = {k: leg[k] for k in ("side", "qty", "trigger", "limit")}
    current = dict(alert.get("dhan") or {})
    ok = _set(alert["id"], leg["leg"], {**base, "status": "SENDING"}, current, sync=True, store=store)   # lock BEFORE the call
    if not ok:
        try:
            from utils import repo_store
            if repo_store.is_configured():
                raise BrokerError("Could not record the order lock in the alert store; nothing was sent.")
        except ImportError:
            pass
    current[leg["leg"]] = {**base, "status": "SENDING"}
    try:
        aid = create(token, leg, sid, cfg, note=f"dash {alert['id']} {leg['leg']}", now=now)
        state = {**base, "status": "ARMED", "dhan_alert_id": aid}
    except UncertainOrder as e:
        state = {**base, "status": "UNCERTAIN", "message": str(e)[:240]}
    except BrokerError as e:
        state = {**base, "status": "FAILED", "message": str(e)[:240]}
    except Exception as e:                                   # never leave a silent SENDING lock
        state = {**base, "status": "UNCERTAIN", "message": f"unexpected error: {type(e).__name__}"}
    _set(alert["id"], leg["leg"], state, current, sync=True, store=store, extra=on_done(state) if on_done else None)
    return state


def disarm(alert: Dict[str, Any], token: str, cfg: Dict[str, Any], store=None) -> List[str]:
    """Cancel every armed leg of this alert on Dhan. Returns messages; raises if any armed leg could not be cancelled."""
    msgs, failed = [], []
    current = dict(alert.get("dhan") or {})
    for leg in LEGS:
        st = current.get(leg) or {}
        if st.get("status") == "ARMED" and st.get("dhan_alert_id"):
            if cancel(token, st["dhan_alert_id"], cfg):
                current[leg] = {**st, "status": "CANCELLED"}
                _set(alert["id"], leg, current[leg], current, sync=True, store=store)
                msgs.append(f"{leg} cancelled on Dhan")
            else:
                failed.append(leg)
        elif st.get("status") in ("SENDING", "UNCERTAIN"):
            failed.append(leg)
    if failed:
        raise BrokerError(f"Could not confirm cancellation of {', '.join(failed)} on Dhan: cancel it in the Dhan app, "
                          "then press 'Clear' on this alert.")
    return msgs


def clear(alert: Dict[str, Any], leg: str, store=None, extra: Optional[Dict[str, Any]] = None) -> bool:
    """You checked Dhan by hand: forget this leg's state (e.g. after an UNCERTAIN send)."""
    current = dict(alert.get("dhan") or {})
    current.pop(leg, None)
    return _store(store).commit({"patches": {alert["id"]: {"dhan": current, **(extra or {})}}}, f"dhan {leg} cleared",
                                background=False)


def needs_resize(alert: Dict[str, Any], held_qty: float) -> bool:
    """The armed stop sells a different number of shares than you now hold (you bought or sold since)."""
    st = (alert.get("dhan") or {}).get("SL") or {}
    return st.get("status") == "ARMED" and int(st.get("qty") or 0) != int(held_qty or 0)
