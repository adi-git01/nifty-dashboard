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
                     fx_supply="CLEAN AIR", simba_stage=2.0, fx_stop=92.0, fx_entry=100.0, fx_t1=118.0))
CFG = dict(enabled=True, alerts_enabled=True, client_id="1", proxy="", max_order=50_000.0, max_buys=200_000.0)
OPEN = datetime(2026, 12, 4, 11, 0, tzinfo=IST)


def test_conditions_numeric_choice_flag_missing():
    assert oc.check_condition(dict(field="rs_1m", op=">=", value=0), ROW) == (True, 4.0)
    assert oc.check_condition(dict(field="rs_3m", op=">=", value=0), ROW)[0] is False
    assert oc.check_condition(dict(field="fx_action", op="in", value=["BUY NOW", "BUY ON TRIGGER"]), ROW)[0] is True
    assert oc.check_condition(dict(field="fx_supply", op="not in", value=["NEAR OVERHANG"]), ROW)[0] is True
    assert oc.check_condition(dict(field="fx_gate1", op="is", value=True), ROW)[0] is True
    assert oc.check_condition(dict(field="simba_stage2", op="is", value=True), ROW)[0] is True
    assert oc.check_condition(dict(field="dist_200dma", op=">", value=0), ROW) == (None, None)   # missing -> not passed
    ev = oc.evaluate(dict(conditions=[dict(field="rs_1m", op=">=", value=0), dict(field="dist_200dma", op=">", value=0)]), ROW)
    assert ev["all_pass"] is False
    assert oc.evaluate(dict(conditions=[]), None)["all_pass"] is False


def test_prefill_and_risk_sizing():
    p = oc.prefill(ROW)
    assert p["stop"] == 92.0 and p["entry"] == 100.5 and p["target"] == 118.0
    s = oc.size(1_000_000, 1.0, 100.0, 92.0, max_order=50_000)
    assert s["qty"] == 495 and s["limit"] == 101.0 and "capped" in s["note"]          # 1,250 by risk, 495 by the cap
    assert oc.size(100_000, 1.0, 100.0, 92.0, max_order=50_000)["qty"] == 125
    assert oc.size(100_000, 1.0, 100.0, 101.0, max_order=50_000)["qty"] == 0


def test_transitions_ready_waiting_disarm_expired():
    card = dict(id="1", ticker="ABC.NS", side="BUY", qty=10, trigger=101.0, stop=92.0, status="WAITING", valid_until="2099-01-01")
    passed, failed = dict(all_pass=True, results=[dict(label="x", passed=True, value=1)]), dict(all_pass=False, results=[dict(label="RS 1M >= 0", passed=False, value=-1)])
    f, msg = oc.transition(card, passed, "2026-12-04")
    assert f["status"] == "READY" and f["notified_ready"] is False and "ORDER READY" in msg
    f, msg = oc.transition({**card, "status": "READY"}, failed, "2026-12-04")
    assert f["status"] == "WAITING" and msg is None
    f, msg = oc.transition({**card, "status": "ARMED"}, failed, "2026-12-04")
    assert "RS 1M" in f["disarm_suggested"] and "DISARM" in msg and "status" not in f          # never auto-cancels
    f, msg = oc.transition({**card, "status": "ARMED", "disarm_suggested": "x"}, failed, "2026-12-04")
    assert msg is None                                                                         # announced once
    f, _ = oc.transition({**card, "valid_until": "2026-12-01"}, passed, "2026-12-04")
    assert f["status"] == "EXPIRED"


def test_leg_and_payload_shape():
    card = dict(ticker="ABC.NS", side="BUY", qty=10, trigger=100.0, buffer=0.01)
    leg = oc.dhan_leg(card)
    assert leg["side"] == "BUY" and leg["limit"] == 101.0 and leg["operator"] == "GREATER_THAN_EQUAL"
    sl = oc.dhan_leg(dict(ticker="ABC.NS", side="SELL", trigger=90.0), held_qty=7)
    assert sl["qty"] == 7 and sl["limit"] == 88.2 and sl["operator"] == "LESS_THAN_EQUAL"     # stop - 2%
    assert oc.dhan_leg(dict(ticker="ABC.NS", side="SELL", trigger=90.0), held_qty=0) == {}
    body = dao.payload(leg, "1333", "note")
    assert body["condition"]["comparisonType"] == "PRICE_WITH_VALUE" and body["condition"]["frequency"] == "ONCE"
    o = body["orders"][0]
    assert (o["productType"], o["orderType"], o["exchangeSegment"], o["quantity"], o["price"]) == ("CNC", "LIMIT", "NSE_EQ", 10, 101.0)


def test_check_caps_and_switch():
    rec = dict(id="1", ticker="ABC.NS")
    big = dict(leg="BUY", side="BUY", qty=1000, limit=101.0)
    assert "per-order cap" in dao.check(rec, big, 0, [], CFG)
    assert "switched off" in dao.check(rec, dict(leg="BUY", side="BUY", qty=1, limit=1.0), 0, [], {**CFG, "alerts_enabled": False})
    assert "more shares" in dao.check(rec, dict(leg="SL", side="SELL", qty=5, limit=90.0), 3, [], CFG)
    armed = [dict(dhan={"BUY": dict(status="ARMED", qty=1900, limit=100.0)})]
    assert "armed buys" in dao.check(rec, dict(leg="BUY", side="BUY", qty=200, limit=100.0), 0, armed, CFG)
    assert "already armed" in dao.check(dict(id="1", dhan={"BUY": dict(status="ARMED")}), dict(leg="BUY", side="BUY", qty=1, limit=1.0), 0, [], CFG)


def _card_store():
    card = dict(id="c1", ticker="ABC.NS", side="BUY", qty=10, trigger=100.0, buffer=0.01, status="READY")
    return card, FakeStore([card])


def test_arm_locks_before_call_then_armed(monkeypatch):
    card, store = _card_store()
    seen = {}

    class H:
        @staticmethod
        def post(url, json, headers, timeout, proxies):
            seen["lock"] = store.commits[-1][0]["patches"]["c1"]["dhan"]["BUY"]["status"]
            seen["sync"] = store.commits[-1][2] is False
            return Resp(200, {"alertId": "A42", "alertStatus": "ACTIVE"})
    monkeypatch.setattr(dao, "_http", lambda: H)
    st = dao.arm(card, oc.dhan_leg(card), "tok", CFG, {"ABC": "1333"}, 0, [card], now=OPEN, store=store,
                 on_done=lambda s: dict(status="ARMED"))
    assert seen == {"lock": "SENDING", "sync": True}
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


def test_arm_refuses_pre_open_and_failed_lock(monkeypatch):
    card, store = _card_store()
    monkeypatch.setattr(dao, "_http", lambda: pytest.fail("must not call Dhan"))
    st = dao.arm(card, oc.dhan_leg(card), "tok", CFG, {"ABC": "1333"}, 0, [card],
                 now=datetime(2026, 12, 4, 9, 5, tzinfo=IST), store=store)
    assert st["status"] == "FAILED" and "pre-open" in st["message"]
    card2, store2 = _card_store()
    store2.ok = False
    from utils import repo_store
    monkeypatch.setattr(repo_store, "is_configured", lambda: True)
    with pytest.raises(dao.BrokerError, match="lock"):
        dao.arm(card2, oc.dhan_leg(card2), "tok", CFG, {"ABC": "1333"}, 0, [card2], now=OPEN, store=store2)


def test_disarm_cancels_or_raises(monkeypatch):
    card = dict(id="c1", ticker="ABC.NS", dhan={"BUY": dict(status="ARMED", dhan_alert_id="A42")})
    store = FakeStore([card])
    deleted = []

    class H:
        @staticmethod
        def delete(url, headers, timeout, proxies):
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


def test_evaluate_all_marks_notified_only_after_delivery(monkeypatch):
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
    card.update(status="WAITING")
    monkeypatch.setattr(tn, "send_telegram_message", lambda m: (True, "ok"))
    oc.evaluate_all(pd.DataFrame([ROW]))
    assert card["notified_ready"] is True


def test_pipeline_runs_order_cards_step():
    import scripts.eod_pipeline as ep
    assert "order_cards" in ep.STEPS and ep.STEPS.index("order_cards") > ep.STEPS.index("alert_daemon")
