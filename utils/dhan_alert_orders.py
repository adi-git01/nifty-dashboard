"""
Arm order cards / price alerts on Dhan as CONDITIONAL ORDERS (DhanHQ v2 `/alerts/orders`), so Dhan itself watches
the price and sends the order the moment it is crossed, even when this dashboard is closed. The
dashboard's own alert checks run a few times a day on delayed GitHub runs; they could never act in time.

What an alert becomes (one Dhan conditional order per "leg"):
    BUY  (Breakout >= or Pullback Dip <=):  when LTP >= / <= trigger -> BUY qty shares, CNC limit at trigger + buffer (default 1%)
    SELL (Stop-Loss <= or Target Trim >=):  when LTP <= / >= trigger -> SELL held (or custom <= held) shares,
                                            CNC limit at trigger - buffer (default 2%)
Nothing is armed or modified until you explicitly confirm.

Switches (Streamlit secrets, [dhan] section; every call here refuses without them):
    orders_enabled        = true     # the existing master switch for any Dhan order (utils/dhan_orders.py)
    alert_orders_enabled  = true     # this feature's own switch
    alert_max_order       = 50000    # ₹ cap per armed order (default 50,000)
    alert_max_buys        = 200000   # ₹ cap on all armed BUY orders together (default 2,00,000)
    order_proxy           = "..."    # same fixed-IP exit as Model Orders (SEBI: API orders only from a registered IP)

Real-money guard rails (CLAUDE.md §4):
    - all pure pre-flight checks (switch, client_id, token, pre-open, expiry, caps, holdings, security_id)
      run BEFORE taking the SENDING lock so failed pre-flights never leave stale locks or noise commits
    - the leg is locked as SENDING in the GitHub-backed alert store synchronously BEFORE Dhan is called;
      if that write fails, the local outbox lock is rolled back and nothing is sent
    - a timeout / unreadable reply marks the leg UNCERTAIN and it is never re-sent automatically:
      use "Sync with Dhan" (which matches userNote against GET /alerts/orders) or check the Dhan app
    - live edits to ARMED orders use PUT /alerts/orders/{alertId} so trailing stops never leave an unprotected gap
    - not during the 09:00-09:15 IST pre-open window; limit orders only; CNC delivery on NSE only
    - both trigger (comparingValue) and limit price are rounded to valid ₹0.05 NSE ticks
    - a SELL is never larger than the Dhan holding read live at arming time
    - every requests failure becomes a BrokerError whose message is safe to show
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

import requests

from utils import dhan_orders as do
from utils.broker_sync import DHAN_API, TIMEOUT, BrokerError, _http, _json
from utils.dhan_orders import IST, UncertainOrder

SL_BUFFER = 0.02            # sells accept no lower than 2% under trigger by default
BUY_BUFFER = 0.01           # buys pay no more than 1% over trigger by default
DEFAULT_MAX_ORDER = 50_000.0
DEFAULT_MAX_BUYS = 200_000.0
LIVE = ("SENDING", "ARMED", "UNCERTAIN")   # a leg in one of these states must not be sent again
LEGS = ("SL", "TGT", "BUY")
VALID_OPS = ("GREATER_THAN_EQUAL", "LESS_THAN_EQUAL")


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


def default_operator(side: str) -> str:
    return "LESS_THAN_EQUAL" if str(side).upper() == "SELL" else "GREATER_THAN_EQUAL"


def op_symbol(operator: str) -> str:
    return "≤" if operator == "LESS_THAN_EQUAL" else "≥"


def _exp_date(valid_until: Optional[str], now: Optional[datetime] = None) -> Optional[str]:
    """Clamp card expiry to Dhan's YYYY-MM-DD window (today .. today + 365d), or None if unset."""
    if not valid_until:
        return None
    s = str(valid_until).strip()[:10]
    try:
        dt = datetime.strptime(s, "%Y-%m-%d").date()
    except ValueError:
        return None
    today = (now or datetime.now(IST)).astimezone(IST).date()
    max_dt = today + timedelta(days=365)
    if dt < today:
        return dt.isoformat()
    return min(dt, max_dt).isoformat()


def _cross_warning(side: str, operator: str, trig: float, ltp: Optional[float]) -> Optional[str]:
    if ltp is None or trig <= 0:
        return None
    verb = "buys" if side == "BUY" else "sells"
    if operator == "GREATER_THAN_EQUAL" and ltp >= trig:
        return f"Price ₹{ltp:,.2f} is already at or above ₹{trig:,.2f}: this {verb} as soon as it is armed."
    if operator == "LESS_THAN_EQUAL" and ltp <= trig:
        return f"Price ₹{ltp:,.2f} is already at or below ₹{trig:,.2f}: this {verb} as soon as it is armed."
    return None


# ------------------------------------------------------------------ what each alert becomes
def plan(alert: Dict[str, Any], held_qty: float = 0.0, ltp: Optional[float] = None) -> List[Dict[str, Any]]:
    """The orders this alert would arm on Dhan (empty when there is nothing to arm). Pure function."""
    out: List[Dict[str, Any]] = []
    if str(alert.get("ticker", "")).upper().endswith(".BO"):
        return out                                              # NSE only
    sl = float(alert.get("stop_loss") or 0)
    if sl > 0 and held_qty and held_qty >= 1:
        sl_op = str(alert.get("sl_operator") or "LESS_THAN_EQUAL")
        if sl_op not in VALID_OPS:
            sl_op = "LESS_THAN_EQUAL"
        sl_buf = max(0.001, min(float(alert.get("sl_buffer", SL_BUFFER)), 0.20))
        trig = tick_up(sl) if sl_op == "GREATER_THAN_EQUAL" else tick_down(sl)
        limit = tick_down(trig * (1 - sl_buf))
        req_qty = int(alert.get("sell_qty") or 0)
        qty = min(req_qty, int(held_qty)) if req_qty > 0 else int(held_qty)
        qty_note = f"{qty} of {int(held_qty)} held" if req_qty > 0 and qty < int(held_qty) else f"{qty} (all held)"
        leg_name = "TGT" if sl_op == "GREATER_THAN_EQUAL" else "SL"
        leg = dict(leg=leg_name, side="SELL", qty=qty, trigger=trig, limit=limit, operator=sl_op,
                   text=f"When price {op_symbol(sl_op)} ₹{trig:,.2f}: SELL {qty_note} at limit ₹{limit:,.2f}")
        warn = _cross_warning("SELL", sl_op, trig, ltp)
        if warn:
            leg["warn"] = warn
        out.append(leg)
    lvl, amt = float(alert.get("buy_above") or 0), float(alert.get("buy_amount") or 0)
    if lvl > 0 and amt > 0:
        buy_op = str(alert.get("buy_operator") or "GREATER_THAN_EQUAL")
        if buy_op not in VALID_OPS:
            buy_op = "GREATER_THAN_EQUAL"
        buy_buf = max(0.001, min(float(alert.get("buy_buffer", BUY_BUFFER)), 0.20))
        trig = tick_down(lvl) if buy_op == "LESS_THAN_EQUAL" else tick_up(lvl)
        limit = tick_up(trig * (1 + buy_buf))
        qty = int(amt // limit)
        leg = dict(leg="BUY", side="BUY", qty=qty, trigger=trig, limit=limit, operator=buy_op,
                   text=f"When price {op_symbol(buy_op)} ₹{trig:,.2f}: BUY {qty} (₹{qty * limit:,.0f}) at limit ₹{limit:,.2f}")
        if qty < 1:
            leg["warn"] = f"₹{amt:,.0f} buys less than one share at ₹{limit:,.2f}."
        else:
            warn = _cross_warning("BUY", buy_op, trig, ltp)
            if warn:
                leg["warn"] = warn
        out.append(leg)
    return out


def armed_buy_total(alerts: List[Dict[str, Any]], exclude_id: Optional[str] = None) -> float:
    tot = 0.0
    for a in alerts:
        if exclude_id and a.get("id") == exclude_id:
            continue
        st = (a.get("dhan") or {}).get("BUY") or {}
        if st.get("status") in LIVE:
            tot += float(st.get("qty") or 0) * float(st.get("limit") or 0)
    return tot


def duplicate_open(alert: Dict[str, Any], alerts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Other open cards (WAITING / READY / ARMED / UNCERTAIN) on the same (ticker, side)."""
    tk = str(alert.get("ticker") or "").upper()
    side = str(alert.get("side") or "").upper()
    aid = alert.get("id")
    if not tk or not side:
        return []
    return [
        a for a in alerts
        if a.get("id") != aid
        and str(a.get("ticker") or "").upper() == tk
        and str(a.get("side") or "").upper() == side
        and a.get("status") in ("WAITING", "READY", "ARMED", "UNCERTAIN")
    ]


def check(alert: Dict[str, Any], leg: Dict[str, Any], held_qty: float, alerts: List[Dict[str, Any]],
          cfg: Dict[str, Any], now: Optional[datetime] = None, allow_live_modify: bool = False) -> Optional[str]:
    """A sentence saying why this leg must not be armed (or modified), or None."""
    if not cfg.get("alerts_enabled"):
        return "alert orders are switched off (set orders_enabled and alert_orders_enabled = true under [dhan] in secrets)"
    if str(alert.get("ticker", "")).upper().endswith(".BO"):
        return "BSE (.BO) stocks are not supported (NSE CNC only)"
    today = (now or datetime.now(IST)).astimezone(IST).date().isoformat()
    vu = str(alert.get("valid_until") or "").strip()[:10]
    if vu and vu < today:
        return f"card expired on {vu}"
    prior = ((alert.get("dhan") or {}).get(leg["leg"]) or {})
    if not allow_live_modify and prior.get("status") in LIVE:
        return f"already {prior['status'].lower()} on Dhan"
    q, lim, trig = int(leg.get("qty") or 0), float(leg.get("limit") or 0), float(leg.get("trigger") or 0)
    if leg.get("side") not in ("BUY", "SELL") or q < 1 or lim <= 0 or trig <= 0:
        return "not a valid order (quantity below one share or invalid price)"
    if leg.get("operator") not in VALID_OPS:
        return "unsupported trigger operator"
    if q * lim > float(cfg.get("max_order", DEFAULT_MAX_ORDER)) * 1.0001:
        return f"₹{q * lim:,.0f} is over the per-order cap of ₹{cfg.get('max_order', DEFAULT_MAX_ORDER):,.0f}"
    if leg["side"] == "SELL" and q > float(held_qty) + 1e-9:
        return "more shares than the Dhan holding"
    excl = alert.get("id") if allow_live_modify else None
    if leg["side"] == "BUY" and armed_buy_total(alerts, exclude_id=excl) + q * lim > float(cfg.get("max_buys", DEFAULT_MAX_BUYS)) * 1.0001:
        return f"armed buys would exceed the cap of ₹{cfg.get('max_buys', DEFAULT_MAX_BUYS):,.0f}"
    return None


def payload(leg: Dict[str, Any], security_id: str, note: str = "", client_id: str = "",
            exp_date: Optional[str] = None, alert_id: Optional[str] = None) -> Dict[str, Any]:
    """DhanHQ v2 conditional-order body (`/v2/alerts/orders`): matches DhanHTTP + ConditionalOrder spec."""
    cond: Dict[str, Any] = {
        "comparisonType": "PRICE_WITH_VALUE",
        "exchangeSegment": "NSE_EQ",
        "securityId": str(security_id),
        "operator": leg["operator"],
        "comparingValue": float(leg["trigger"]),
        "frequency": "ONCE",
        "userNote": note[:60],
    }
    if exp_date:
        cond["expDate"] = str(exp_date)[:10]
    body: Dict[str, Any] = {
        "condition": cond,
        "orders": [{
            "transactionType": leg["side"],
            "exchangeSegment": "NSE_EQ",
            "productType": "CNC",
            "orderType": "LIMIT",
            "securityId": str(security_id),
            "quantity": int(leg["qty"]),
            "validity": "DAY",
            "price": float(leg["limit"]),
            "discQuantity": 0,
            "triggerPrice": 0,
        }],
    }
    if alert_id:
        body["alertId"] = str(alert_id)
    if client_id:
        body["dhanClientId"] = str(client_id).strip()
    return body


# ------------------------------------------------------------------ Dhan calls
def _headers(token: str, client_id: str = "") -> Dict[str, str]:
    h = {"access-token": token, "Content-Type": "application/json", "Accept": "application/json"}
    if client_id:
        h["client-id"] = str(client_id).strip()
    return h


def _alert_id(d: Any) -> str:
    if isinstance(d, dict):
        for k in ("alertId", "alert_id", "id"):
            if d.get(k):
                return str(d[k])
        if isinstance(d.get("data"), dict):
            return _alert_id(d["data"])
    return ""


def _require_auth(token: str, cfg: Dict[str, Any]) -> str:
    cid = str(cfg.get("client_id") or "").strip()
    if not cid or not token:
        raise BrokerError("Dhan client_id or the day's login token is missing: sync Dhan on the Import tab first.")
    return cid


def create(token: str, leg: Dict[str, Any], security_id: str, cfg: Dict[str, Any], note: str = "",
           now: Optional[datetime] = None, exp_date: Optional[str] = None) -> str:
    """Create one conditional order; returns Dhan's alert id. Raises BrokerError / UncertainOrder."""
    if not cfg.get("alerts_enabled"):
        raise BrokerError("Alert orders are switched off (orders_enabled and alert_orders_enabled under [dhan]).")
    cid = _require_auth(token, cfg)
    if do.is_pre_open(now):
        raise BrokerError("NSE pre-open session (09:00–09:15 IST): try again after 09:15 IST.")
    body = payload(leg, security_id, note=note, client_id=cid, exp_date=_exp_date(exp_date, now))
    try:
        r = _http().post(f"{DHAN_API}/alerts/orders", json=body, headers=_headers(token, cid),
                         timeout=TIMEOUT, proxies=do._proxies(cfg))
    except Exception as e:
        raise UncertainOrder(f"No reply from Dhan ({type(e).__name__}). The order may have been armed: press 'Sync with Dhan' "
                             "or check Dhan (Orders → Conditional) before doing anything else; it will not be resent from here.")
    try:
        d = _json(r)
    except BrokerError:
        if r.status_code in (200, 201, 202):
            raise UncertainOrder("Dhan answered but the reply was unreadable; press 'Sync with Dhan' or check Dhan.")
        raise
    aid = _alert_id(d)
    if r.status_code not in (200, 201, 202) or not aid:
        if r.status_code in (200, 201, 202):
            raise UncertainOrder("Dhan accepted the request but returned no alert id; press 'Sync with Dhan' or check Dhan.")
        raise BrokerError(f"Dhan refused the conditional order: {do._error(d, r.status_code)}")
    return aid


def modify(token: str, alert_id: str, leg: Dict[str, Any], security_id: str, cfg: Dict[str, Any],
           note: str = "", now: Optional[datetime] = None, exp_date: Optional[str] = None) -> str:
    """Modify an existing conditional order in place via PUT /alerts/orders/{alertId}."""
    if not cfg.get("alerts_enabled"):
        raise BrokerError("Alert orders are switched off (orders_enabled and alert_orders_enabled under [dhan]).")
    cid = _require_auth(token, cfg)
    if do.is_pre_open(now):
        raise BrokerError("NSE pre-open session (09:00–09:15 IST): try again after 09:15 IST.")
    body = payload(leg, security_id, note=note, client_id=cid, exp_date=_exp_date(exp_date, now), alert_id=alert_id)
    try:
        r = _http().put(f"{DHAN_API}/alerts/orders/{alert_id}", json=body, headers=_headers(token, cid),
                        timeout=TIMEOUT, proxies=do._proxies(cfg))
    except Exception as e:
        raise UncertainOrder(f"No reply from Dhan while modifying ({type(e).__name__}). Press 'Sync with Dhan' or check Dhan.")
    try:
        d = _json(r)
    except BrokerError:
        if r.status_code in (200, 201, 202):
            return str(alert_id)
        raise
    if r.status_code not in (200, 201, 202):
        raise BrokerError(f"Dhan refused the modification: {do._error(d, r.status_code)}")
    return _alert_id(d) or str(alert_id)


def cancel(token: str, alert_id: str, cfg: Dict[str, Any]) -> bool:
    cid = _require_auth(token, cfg)
    try:
        r = _http().delete(f"{DHAN_API}/alerts/orders/{alert_id}", headers=_headers(token, cid), timeout=TIMEOUT,
                           proxies=do._proxies(cfg))
    except requests.RequestException as e:
        raise BrokerError(f"Could not cancel the conditional order with Dhan ({type(e).__name__}).") from e
    except Exception as e:
        raise BrokerError(f"Could not cancel the conditional order with Dhan ({type(e).__name__}).") from e
    if r.status_code in (200, 202, 204):
        return True
    try:
        d = _json(r)
    except BrokerError:
        d = {}
    msg = do._error(d, r.status_code)
    if r.status_code == 404 or "not found" in msg.lower() or "already" in msg.lower():
        return True                                             # already cancelled / gone on Dhan
    raise BrokerError(f"Dhan refused cancellation: {msg}")


def list_orders_detail(token: str, cfg: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Dhan alert id -> {'status', 'note', 'security_id', 'exp_date'} for every conditional order."""
    cid = _require_auth(token, cfg)
    try:
        r = _http().get(f"{DHAN_API}/alerts/orders", headers=_headers(token, cid), timeout=TIMEOUT,
                        proxies=do._proxies(cfg))
    except Exception as e:
        raise BrokerError(f"Could not read conditional orders from Dhan ({type(e).__name__}).") from e
    d = _json(r)
    if r.status_code != 200:
        raise BrokerError(f"Dhan refused conditional order lookup: {do._error(d, r.status_code)}")
    rows = d if isinstance(d, list) else (d.get("data") if isinstance(d, dict) and isinstance(d.get("data"), list) else [])
    out: Dict[str, Dict[str, Any]] = {}
    for x in rows or []:
        if not isinstance(x, dict):
            continue
        aid = _alert_id(x)
        if not aid:
            continue
        cond = x.get("condition") if isinstance(x.get("condition"), dict) else {}
        status = str(x.get("alertStatus") or x.get("status") or x.get("orderStatus") or "").upper()
        note = str(cond.get("userNote") or x.get("userNote") or "").strip()
        sid = str(cond.get("securityId") or x.get("securityId") or "").strip()
        exp = str(cond.get("expDate") or x.get("expDate") or "").strip()[:10]
        out[aid] = dict(status=status, note=note, security_id=sid, exp_date=exp)
    return out


def list_orders(token: str, cfg: Dict[str, Any]) -> Dict[str, str]:
    """Dhan alert id -> status (e.g. ACTIVE / TRIGGERED / EXPIRED / CANCELLED) for every conditional order."""
    return {aid: info["status"] for aid, info in list_orders_detail(token, cfg).items()}


def held_quantities(token: str) -> Dict[str, float]:
    """SYMBOL -> shares in the Dhan demat, read live (never the dashboard's own copy)."""
    from utils import broker_sync as bs
    if not token:
        raise BrokerError("The day's Dhan login token is missing: sync Dhan on the Import tab first.")
    try:
        h = bs.dhan_holdings(token)
    except BrokerError:
        raise
    except Exception as e:
        raise BrokerError(f"Could not read Dhan holdings ({type(e).__name__}).") from e
    return held_map_from_df(h)


def held_map_from_df(h) -> Dict[str, float]:
    if h is None or getattr(h, "empty", True):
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
    why = check(alert, leg, held_qty, alerts, cfg, now=now)
    if why:
        raise BrokerError(f"Not armed: {why}.")
    _require_auth(token, cfg)
    if do.is_pre_open(now):
        raise BrokerError("NSE pre-open session (09:00–09:15 IST): try again after 09:15 IST.")
    sid = ids.get(_sym(alert["ticker"]))
    if not sid:
        raise BrokerError(f"{_sym(alert['ticker'])} was not found in Dhan's instrument list.")

    base = {k: leg[k] for k in ("side", "qty", "trigger", "limit", "operator")}
    prior_dhan = dict(alert.get("dhan") or {})
    ok = _set(alert["id"], leg["leg"], {**base, "status": "SENDING"}, prior_dhan, sync=True, store=store)   # lock BEFORE call
    if not ok:
        try:
            from utils import repo_store
            if repo_store.is_configured():
                _store(store).commit({"patches": {alert["id"]: {"dhan": prior_dhan}}},
                                     f"rollback dhan {leg['leg']} lock", background=True)
                raise BrokerError("Could not record the order lock in the alert store; nothing was sent.")
        except ImportError:
            pass

    current = dict(prior_dhan)
    current[leg["leg"]] = {**base, "status": "SENDING"}
    note = f"dash {alert['id']} {leg['leg']}"
    try:
        aid = create(token, leg, sid, cfg, note=note, now=now, exp_date=alert.get("valid_until"))
        state = {**base, "status": "ARMED", "dhan_alert_id": aid}
    except UncertainOrder as e:
        state = {**base, "status": "UNCERTAIN", "message": str(e)[:240]}
    except BrokerError as e:
        state = {**base, "status": "FAILED", "message": str(e)[:240]}
    except Exception as e:                                   # never leave a silent SENDING lock
        state = {**base, "status": "UNCERTAIN", "message": f"unexpected error: {type(e).__name__}"}
    _set(alert["id"], leg["leg"], state, current, sync=True, store=store, extra=on_done(state) if on_done else None)
    return state


def modify_armed(alert: Dict[str, Any], leg: Dict[str, Any], token: str, cfg: Dict[str, Any], ids: Dict[str, str],
                 held_qty: float, alerts: List[Dict[str, Any]], now: Optional[datetime] = None, store=None,
                 on_done=None) -> Dict[str, Any]:
    """Trail / modify an already-ARMED conditional order on Dhan via PUT /alerts/orders/{alertId}."""
    prior_dhan = dict(alert.get("dhan") or {})
    # Locate the armed leg (support switching SL <-> TGT on same SELL card if operator flipped)
    existing_key = next(
        (k for k in (leg["leg"], *LEGS) if (prior_dhan.get(k) or {}).get("status") == "ARMED"
         and (prior_dhan.get(k) or {}).get("dhan_alert_id")),
        None,
    )
    if not existing_key:
        raise BrokerError("No armed Dhan alert id found on this card; disarm or sync first.")
    aid = str(prior_dhan[existing_key]["dhan_alert_id"])
    why = check(alert, leg, held_qty, alerts, cfg, now=now, allow_live_modify=True)
    if why:
        raise BrokerError(f"Not modified: {why}.")
    _require_auth(token, cfg)
    if do.is_pre_open(now):
        raise BrokerError("NSE pre-open session (09:00–09:15 IST): try again after 09:15 IST.")
    sid = ids.get(_sym(alert["ticker"]))
    if not sid:
        raise BrokerError(f"{_sym(alert['ticker'])} was not found in Dhan's instrument list.")

    base = {k: leg[k] for k in ("side", "qty", "trigger", "limit", "operator")}
    note = f"dash {alert['id']} {leg['leg']}"
    try:
        new_aid = modify(token, aid, leg, sid, cfg, note=note, now=now, exp_date=alert.get("valid_until"))
        state = {**base, "status": "ARMED", "dhan_alert_id": new_aid}
    except UncertainOrder as e:
        state = {**base, "status": "UNCERTAIN", "dhan_alert_id": aid, "message": str(e)[:240]}
        _set(alert["id"], existing_key, state, prior_dhan, sync=True, store=store,
             extra=dict(status="UNCERTAIN"))
        return state
    except BrokerError:
        raise                                                # old order still live & untouched on Dhan
    cleaned = dict(prior_dhan)
    if existing_key != leg["leg"]:
        cleaned.pop(existing_key, None)
    _set(alert["id"], leg["leg"], state, cleaned, sync=True, store=store, extra=on_done(state) if on_done else None)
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
        elif st.get("status") in ("SENDING", "UNCERTAIN") or (st.get("status") == "ARMED" and not st.get("dhan_alert_id")):
            failed.append(leg)
    if failed:
        raise BrokerError(f"Could not confirm cancellation of {', '.join(failed)} on Dhan: press 'Sync with Dhan' "
                          "or cancel it in the Dhan app, then clear it here.")
    return msgs


def clear(alert: Dict[str, Any], leg: str, store=None, extra: Optional[Dict[str, Any]] = None) -> bool:
    """You checked Dhan by hand: forget this leg's state (e.g. after an UNCERTAIN send)."""
    current = dict(alert.get("dhan") or {})
    current.pop(leg, None)
    return _store(store).commit({"patches": {alert["id"]: {"dhan": current, **(extra or {})}}}, f"dhan {leg} cleared",
                                background=False)


def reconcile(cards: List[Dict[str, Any]], token: str, cfg: Dict[str, Any],
              store=None, hist_fn=None) -> Tuple[int, List[str]]:
    """Sync ARMED and UNCERTAIN cards against Dhan's live conditional order list (GET /alerts/orders).
    Returns (updated_count, human_messages). Never places or cancels anything."""
    remote = list_orders_detail(token, cfg)
    by_note = {info["note"]: (aid, info) for aid, info in remote.items() if info.get("note")}
    status_map = {"ACTIVE": "ARMED", "PENDING": "ARMED", "TRIGGERED": "DONE", "EXECUTED": "DONE",
                  "TRADED": "DONE", "FILLED": "DONE", "CANCELLED": "CANCELLED", "EXPIRED": "EXPIRED",
                  "REJECTED": "FAILED"}
    patches: Dict[str, Dict[str, Any]] = {}
    notes: List[str] = []
    for c in cards:
        cst = c.get("status")
        if cst not in ("ARMED", "UNCERTAIN"):
            continue
        dh = dict(c.get("dhan") or {})
        sym = _sym(c.get("ticker", ""))
        changed = False
        new_card_status = cst
        for leg in LEGS:
            st = dh.get(leg)
            if not isinstance(st, dict) or st.get("status") not in ("ARMED", "UNCERTAIN", "SENDING"):
                continue
            aid = str(st.get("dhan_alert_id") or "")
            info = remote.get(aid) if aid else None
            if info is None:
                expected_note = f"dash {c['id']} {leg}"[:60]
                hit = by_note.get(expected_note)
                if hit:
                    aid, info = hit
            if info is None:
                continue
            mapped = status_map.get(info["status"])
            if not mapped:
                continue
            updated_leg = {**st, "status": mapped, "dhan_alert_id": aid,
                           "ts": datetime.now(IST).isoformat(timespec="seconds")}
            updated_leg.pop("message", None)
            if updated_leg.get("status") != st.get("status") or aid != str(st.get("dhan_alert_id") or ""):
                dh[leg] = updated_leg
                changed = True
                new_card_status = mapped
                notes.append(f"{sym} ({leg}): synced → {mapped} (id {aid})")
        if changed:
            p: Dict[str, Any] = {"dhan": dh, "status": new_card_status}
            if new_card_status in ("DONE", "CANCELLED", "EXPIRED"):
                p["disarm_suggested"] = None
            if hist_fn is not None:
                p["history"] = hist_fn(c, f"synced from Dhan: {new_card_status}")
            patches[c["id"]] = p
    if patches:
        _store(store).commit({"patches": patches}, f"dhan sync ({len(patches)})", background=False)
    return len(patches), notes


def sync_after_dhan_login(token: str, holdings_df=None, cfg: Optional[Dict[str, Any]] = None,
                          store=None) -> Tuple[Dict[str, float], int, List[str]]:
    """Quiet post-login sync helper called from 📥 Import right after Dhan holdings are fetched.
    Returns (held_map, reconciled_count, notes). Never raises on optional reconciliation errors."""
    held = held_map_from_df(holdings_df) if holdings_df is not None else {}
    if not held and token:
        try:
            held = held_quantities(token)
        except Exception:
            held = {}
    cfg = cfg or settings()
    if not token or not cfg.get("client_id"):
        return held, 0, []
    try:
        from utils import order_cards as oc
        st = _store(store)
        cards = st.load()
        if not any(c.get("status") in ("ARMED", "UNCERTAIN") for c in cards):
            return held, 0, []
        n, notes = reconcile(cards, token, cfg, store=st, hist_fn=oc._hist)
        return held, n, notes
    except Exception:
        return held, 0, []


def needs_resize(alert: Dict[str, Any], held_qty: float) -> bool:
    """The armed sell order sells more shares than you now hold, or differs from an all-held stop."""
    dh = alert.get("dhan") or {}
    st = next((dh[k] for k in ("SL", "TGT") if (dh.get(k) or {}).get("status") == "ARMED"), None)
    if not st:
        return False
    armed_q = int(st.get("qty") or 0)
    held_i = int(held_qty or 0)
    req_q = int(alert.get("qty") or 0)
    if req_q > 0:
        return armed_q > held_i                                 # partial sell only breaks if holding dropped below armed qty
    return armed_q != held_i                                    # all-held stop drifts whenever holding changes
