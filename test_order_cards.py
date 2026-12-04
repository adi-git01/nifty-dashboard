"""Offline tests: conditional order cards + Dhan conditional-order execution layer (no network)."""
from __future__ import annotations

from datetime import datetime

import pandas as pd
import pytest
import requests

from utils import dhan_alert_orders as dao
from utils import order_cards as oc
from utils.dhan_orders import IST


class FakeStore:
    def __init__(self, rows=None, ok=True):
        self.rows, self.ok, self.commits = list(rows or []), ok, []

    def load(self):
        return self.rows

    def commit(self, delta, reason, background=False):
        self.commits.append((delta, reason, background))
        for cid, f in (delta.get("patches") or {}).items():
            for r in self.rows:
                if r.get("id") == cid:
                    r.update(f)
        self.rows += list(delta.get("adds") or [])
        return self.ok


class Resp:
    def __init__(self, code=200, body=None):
        self.status_code, self._b = code, body

    def json(self):
        if isinstance(self._b, Exception):
            raise self._b
        return self._b


ROW = pd.Series(dict(ticker="ABC.NS", price=100.0, rs_1m=4.0, rs_3m=-2.0, comp_rs=10.0, fx_gate1=True, fx_action="BUY NOW",
                     fx_supply="CLEAN AIR", fx_state="GO", simba_stage=2.0, fx_stop=92.0, fx_entry=100.0, fx_t1=118.0))
CFG = dict(enabled=True, alerts_enabled=True, client_id="10000001", proxy="", max_order=50_000.0, max_buys=200_000.0)
OPEN = datetime(2026, 12, 4, 11, 0, tzinfo=IST)


def test_conditions_numeric_choice_flag_missing():
    assert oc.check_condition(dict(field="rs_1m", op=">=", value=0), ROW) == (True, 4.0)
    assert oc.check_condition(dict(field="rs_3m", op=">=", value=0), ROW)[0] is False
    assert oc.check_condition(dict(field="fx_action", op="in", value=["BUY NOW", "BUY ON TRIGGER"]), ROW)[0] is True
    assert oc.check_condition(dict(field="fx_supply", op="not in", value=["NEAR OVERHANG"]), ROW)[0] is True
    assert oc.check_condition(dict(field="fx_state", op="in", value=["GO", "WAIT (running)"]), ROW)[0] is True
    assert oc.check_condition(dict(field="fx_gate1", op="is", value=True), ROW)[0] is True
    assert oc.check_condition(dict(field="simba_stage2", op="is", value=True), ROW)[0] is True
    assert oc.check_condition(dict(field="dist_200dma", op=">", value=0), ROW) == (None, None)   # missing -> not passed
    ev = oc.evaluate(dict(conditions=[dict(field="rs_1m", op=">=", value=0), dict(field="dist_200dma", op=">", value=0)]), ROW)
    assert ev["all_pass"] is False
    assert oc.evaluate(dict(conditions=[]), None)["all_pass"] is False
    # Real parquet fx_state values must be in CHOICE catalogue
    assert "WAIT (running)" in oc.CHOICE["fx_state"][1] and "FADE" in oc.CHOICE["fx_state"][1]


def test_prefill_and_risk_sizing_tick_aligned():
    p = oc.prefill(ROW)
    assert p["stop"] == 92.0 and p["entry"] == 100.5 and p["target"] == 118.0
    # Non-tick inputs snap cleanly to ₹0.05 ticks
    r2 = pd.Series(dict(ticker="XYZ.NS", price=1878.4, fx_stop=1706.33, fx_entry=1878.4, fx_t1=2100.0))
    p2 = oc.prefill(r2)
    assert round((p2["entry"] * 100) % 5, 6) == 0.0
    assert round((p2["stop"] * 100) % 5, 6) == 0.0
    s = oc.size(1_000_000, 1.0, 100.0, 92.0, max_order=50_000)
    assert s["qty"] == 495 and s["limit"] == 101.0 and "capped" in s["note"]          # 1,250 by risk, 495 by the cap
    assert oc.size(100_000, 1.0, 100.0, 92.0, max_order=50_000)["qty"] == 125
    assert oc.size(100_000, 1.0, 100.0, 101.0, max_order=50_000)["qty"] == 0


def test_transitions_ready_retry_waiting_disarm_retry_expired():
    card = dict(id="1", ticker="ABC.NS", side="BUY", qty=10, trigger=101.0, stop=92.0, status="WAITING", valid_until="2099-01-01")
    passed = dict(all_pass=True, results=[dict(label="x", passed=True, value=1)])
    failed = dict(all_pass=False, results=[dict(label="RS 1M >= 0", passed=False, value=-1)])

    # WAITING -> READY announces once
    f, msg, fk = oc.transition(card, passed, "2026-12-04")
    assert f["status"] == "READY" and f["notified_ready"] is False and "ORDER READY" in msg and fk == "notified_ready"

    # If Telegram failed on evening 1 (still READY with notified_ready=False), evening 2 MUST retry!
    f2, msg2, fk2 = oc.transition({**card, "status": "READY", "notified_ready": False}, passed, "2026-12-04")
    assert msg2 is not None and "ORDER READY" in msg2 and fk2 == "notified_ready"

    # Once delivered (notified_ready=True), do NOT re-announce
    f3, msg3, fk3 = oc.transition({**card, "status": "READY", "notified_ready": True}, passed, "2026-12-04")
    assert msg3 is None and fk3 is None

    # READY -> WAITING when a condition fails
    f, msg, fk = oc.transition({**card, "status": "READY", "notified_ready": True}, failed, "2026-12-04")
    assert f["status"] == "WAITING" and f["notified_ready"] is False and msg is None

    # ARMED -> disarm suggested (never auto-cancels); retries if Telegram failed (notified_disarm=False)
    f, msg, fk = oc.transition({**card, "status": "ARMED"}, failed, "2026-12-04")
    assert "RS 1M" in f["disarm_suggested"] and "DISARM" in msg and "status" not in f and fk == "notified_disarm"
    _, msg_retry, _ = oc.transition({**card, "status": "ARMED", "disarm_suggested": "x", "notified_disarm": False}, failed, "2026-12-04")
    assert msg_retry is not None and "DISARM" in msg_retry
    _, msg_done, _ = oc.transition({**card, "status": "ARMED", "disarm_suggested": "x", "notified_disarm": True}, failed, "2026-12-04")
    assert msg_done is None

    # Expired card
    f, _, _ = oc.transition({**card, "valid_until": "2026-12-01"}, passed, "2026-12-04")
    assert f["status"] == "EXPIRED"


def test_leg_partial_sell_preview_and_dhan_v2_payload():
    card = dict(ticker="ABC.NS", side="BUY", qty=10, trigger=100.03, buffer=0.01)
    leg = oc.dhan_leg(card, ltp=101.0)
    assert leg["side"] == "BUY" and leg["trigger"] == 100.05 and leg["operator"] == "GREATER_THAN_EQUAL"
    assert "already at or above" in leg["warn"]

    # SELL all held vs partial sell + custom buffer + preview when held_qty=0
    sl_all = oc.dhan_leg(dict(ticker="ABC.NS", side="SELL", trigger=90.03, buffer=0.02), held_qty=7, ltp=89.0)
    assert sl_all["qty"] == 7 and sl_all["trigger"] == 90.0 and sl_all["limit"] == 88.2 and "already at or below" in sl_all["warn"]
    sl_part = oc.dhan_leg(dict(ticker="ABC.NS", side="SELL", trigger=90.0, qty=3, buffer=0.01), held_qty=7)
    assert sl_part["qty"] == 3 and sl_part["limit"] == 89.1
    assert oc.dhan_leg(dict(ticker="ABC.NS", side="SELL", trigger=90.0), held_qty=0) == {}
    prev = oc.dhan_leg(dict(ticker="ABC.NS", side="SELL", trigger=90.0), held_qty=0, preview=True)
    assert "SELL all Dhan-held" in prev["text"] and prev["limit"] == 88.2

    # Payload MUST include dhanClientId and expDate matching DhanHTTP + ConditionalOrder spec
    body = dao.payload(leg, "1333", note="note", client_id="10000001", exp_date="2027-01-03")
    assert body["dhanClientId"] == "10000001"
    assert body["condition"]["comparisonType"] == "PRICE_WITH_VALUE" and body["condition"]["frequency"] == "ONCE"
    assert body["condition"]["expDate"] == "2027-01-03"
    o = body["orders"][0]
    assert (o["productType"], o["orderType"], o["exchangeSegment"], o["quantity"], o["price"]) == ("CNC", "LIMIT", "NSE_EQ", 10, leg["limit"])


def test_check_caps_expiry_and_switch():
    rec = dict(id="1", ticker="ABC.NS", valid_until="2099-01-01")
    big = dict(leg="BUY", side="BUY", qty=1000, trigger=100.0, limit=101.0)
    assert "per-order cap" in dao.check(rec, big, 0, [], CFG, now=OPEN)
    assert "switched off" in dao.check(rec, dict(leg="BUY", side="BUY", qty=1, trigger=1.0, limit=1.0), 0, [], {**CFG, "alerts_enabled": False}, now=OPEN)
    assert "more shares" in dao.check(rec, dict(leg="SL", side="SELL", qty=5, trigger=92.0, limit=90.0), 3, [], CFG, now=OPEN)
    assert "expired" in dao.check({**rec, "valid_until": "2026-12-01"}, dict(leg="BUY", side="BUY", qty=1, trigger=10.0, limit=10.1), 0, [], CFG, now=OPEN)
    armed = [dict(dhan={"BUY": dict(status="ARMED", qty=1900, limit=100.0)})]
    assert "armed buys" in dao.check(rec, dict(leg="BUY", side="BUY", qty=200, trigger=99.0, limit=100.0), 0, armed, CFG, now=OPEN)
    assert "already armed" in dao.check(dict(id="1", ticker="ABC.NS", dhan={"BUY": dict(status="ARMED")}),
                                       dict(leg="BUY", side="BUY", qty=1, trigger=1.0, limit=1.0), 0, [], CFG, now=OPEN)


def _card_store():
    card = dict(id="c1", ticker="ABC.NS", side="BUY", qty=10, trigger=100.0, buffer=0.01, status="READY", valid_until="2027-01-03")
    return card, FakeStore([card])


def test_arm_locks_before_call_sends_client_id_and_expdate(monkeypatch):
    card, store = _card_store()
    seen = {}

    class H:
        @staticmethod
        def post(url, json, headers, timeout, proxies):
            seen["lock"] = store.commits[-1][0]["patches"]["c1"]["dhan"]["BUY"]["status"]
            seen["sync"] = store.commits[-1][2] is False
            seen["dhanClientId"] = json.get("dhanClientId")
            seen["client_hdr"] = headers.get("client-id")
            seen["expDate"] = json["condition"].get("expDate")
            return Resp(200, {"alertId": "A42", "alertStatus": "ACTIVE"})
    monkeypatch.setattr(dao, "_http", lambda: H)
    st = dao.arm(card, oc.dhan_leg(card), "tok", CFG, {"ABC": "1333"}, 0, [card], now=OPEN, store=store,
                 on_done=lambda s: dict(status="ARMED"))
    assert seen == {"lock": "SENDING", "sync": True, "dhanClientId": "10000001", "client_hdr": "10000001", "expDate": "2027-01-03"}
    assert st["status"] == "ARMED" and st["dhan_alert_id"] == "A42" and card["status"] == "ARMED"


def test_arm_timeout_is_uncertain_and_never_resent(monkeypatch):
    card, store = _card_store()
    calls = []

    class H:
        @staticmethod
        def post(*a, **k):
            calls.append(1)
            raise requests.Timeout("slow")
    monkeypatch.setattr(dao, "_http", lambda: H)
    st = dao.arm(card, oc.dhan_leg(card), "tok", CFG, {"ABC": "1333"}, 0, [card], now=OPEN, store=store)
    assert st["status"] == "UNCERTAIN" and "will not be resent" in st["message"]
    with pytest.raises(dao.BrokerError, match="already uncertain"):
        dao.arm(card, oc.dhan_leg(card), "tok", CFG, {"ABC": "1333"}, 0, [card], now=OPEN, store=store)
    assert len(calls) == 1


def test_arm_preflight_blocks_before_lock_and_rolls_back_failed_lock(monkeypatch):
    card, store = _card_store()
    monkeypatch.setattr(dao, "_http", lambda: pytest.fail("must not call Dhan"))

    # Pre-open MUST raise BEFORE taking SENDING lock (0 commits!)
    with pytest.raises(dao.BrokerError, match="pre-open"):
        dao.arm(card, oc.dhan_leg(card), "tok", CFG, {"ABC": "1333"}, 0, [card],
                now=datetime(2026, 12, 4, 9, 5, tzinfo=IST), store=store)
    assert len(store.commits) == 0

    # Missing client_id MUST raise BEFORE lock
    with pytest.raises(dao.BrokerError, match="client_id"):
        dao.arm(card, oc.dhan_leg(card), "tok", {**CFG, "client_id": ""}, {"ABC": "1333"}, 0, [card], now=OPEN, store=store)
    assert len(store.commits) == 0

    # Failed GitHub lock rolls back local outbox so no poisoned SENDING lock remains
    card2, store2 = _card_store()
    store2.ok = False
    from utils import repo_store
    monkeypatch.setattr(repo_store, "is_configured", lambda: True)
    with pytest.raises(dao.BrokerError, match="lock"):
        dao.arm(card2, oc.dhan_leg(card2), "tok", CFG, {"ABC": "1333"}, 0, [card2], now=OPEN, store=store2)
    assert card2.get("dhan", {}) == {}


def test_reconcile_recovers_uncertain_and_syncs_triggered(monkeypatch):
    c_unc = dict(id="u1", ticker="ABC.NS", side="BUY", status="UNCERTAIN",
                 dhan={"BUY": dict(status="UNCERTAIN", side="BUY", qty=10, trigger=100.0, limit=101.0)})
    c_arm = dict(id="a1", ticker="XYZ.NS", side="SELL", status="ARMED", disarm_suggested="expired",
                 dhan={"SL": dict(status="ARMED", dhan_alert_id="A99", side="SELL", qty=5, trigger=90.0, limit=88.2)})
    store = FakeStore([c_unc, c_arm])

    class H:
        @staticmethod
        def get(url, headers, timeout, proxies):
            assert headers.get("client-id") == "10000001"
            return Resp(200, {"data": [
                {"alertId": "A77", "alertStatus": "ACTIVE", "condition": {"userNote": "dash u1 BUY", "securityId": "1333"}},
                {"alertId": "A99", "alertStatus": "TRIGGERED", "condition": {"userNote": "dash a1 SL", "securityId": "2222"}},
            ]})
    monkeypatch.setattr(dao, "_http", lambda: H)
    n, notes = dao.reconcile([c_unc, c_arm], "tok", CFG, store=store, hist_fn=oc._hist)
    assert n == 2 and len(notes) == 2
    assert c_unc["status"] == "ARMED" and c_unc["dhan"]["BUY"]["dhan_alert_id"] == "A77"
    assert c_arm["status"] == "DONE" and c_arm["dhan"]["SL"]["status"] == "DONE" and c_arm["disarm_suggested"] is None


def test_disarm_cancels_or_raises(monkeypatch):
    card = dict(id="c1", ticker="ABC.NS", dhan={"BUY": dict(status="ARMED", dhan_alert_id="A42")})
    store = FakeStore([card])
    deleted = []

    class H:
        @staticmethod
        def delete(url, headers, timeout, proxies):
            assert headers.get("client-id") == "10000001"
            deleted.append(url)
            return Resp(200, {})
    monkeypatch.setattr(dao, "_http", lambda: H)
    dao.disarm(card, "tok", CFG, store=store)
    assert deleted and deleted[0].endswith("/alerts/orders/A42") and card["dhan"]["BUY"]["status"] == "CANCELLED"

    card = dict(id="c2", ticker="ABC.NS", dhan={"BUY": dict(status="ARMED", dhan_alert_id="A43")})

    class Bad:
        @staticmethod
        def delete(*a, **k):
            raise requests.ConnectionError("down")
    monkeypatch.setattr(dao, "_http", lambda: Bad)
    with pytest.raises(dao.BrokerError):
        dao.disarm(card, "tok", CFG, store=FakeStore([card]))


def test_needs_resize_all_vs_partial():
    c_all = dict(qty=0, dhan={"SL": dict(status="ARMED", qty=10)})
    assert dao.needs_resize(c_all, 10) is False
    assert dao.needs_resize(c_all, 15) is True
    c_part = dict(qty=5, dhan={"SL": dict(status="ARMED", qty=5)})
    assert dao.needs_resize(c_part, 10) is False
    assert dao.needs_resize(c_part, 3) is True


def test_evaluate_all_marks_notified_only_after_delivery_and_retries(monkeypatch):
    card = dict(id="c1", ticker="ABC.NS", side="BUY", qty=10, trigger=101.0, stop=92.0, status="WAITING",
                valid_until="2099-01-01", conditions=[dict(field="rs_1m", op=">=", value=0)])
    store = FakeStore([card])
    monkeypatch.setattr(oc, "STORE", store)
    import utils.telegram_notifier as tn
    monkeypatch.setattr(tn, "is_telegram_configured", lambda: True)
    monkeypatch.setattr(tn, "send_telegram_message", lambda m: (False, "down"))
    monkeypatch.delenv("TELEGRAM_BATCH", raising=False)
    out = oc.evaluate_all(pd.DataFrame([ROW]))
    assert out["ready"] == 1 and card["status"] == "READY" and card["notified_ready"] is False

    # Next evening while STILL READY (without resetting to WAITING!): MUST retry and succeed!
    monkeypatch.setattr(tn, "send_telegram_message", lambda m: (True, "ok"))
    out2 = oc.evaluate_all(pd.DataFrame([ROW]))
    assert out2["messages"] == 1 and card["notified_ready"] is True

    # Third evening: already notified -> 0 messages
    out3 = oc.evaluate_all(pd.DataFrame([ROW]))
    assert out3["messages"] == 0


def test_pipeline_runs_order_cards_step():
    import scripts.eod_pipeline as ep
    assert "order_cards" in ep.STEPS and ep.STEPS.index("order_cards") > ep.STEPS.index("alert_daemon")
