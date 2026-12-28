"""Unit tests for P/E & Valuation Discount Alerts (`utils/valuation_alerts.py` & `valuation_alert_daemon.py`)."""
from __future__ import annotations

import subprocess
import sys

import pandas as pd
import pytest

from utils import valuation_alerts as va
from utils.alert_store import AlertStore


@pytest.fixture
def isolated_store(tmp_path, monkeypatch):
    store = AlertStore(str(tmp_path / "valuation_alerts.json"), "Valuation alerts")
    store.cache = str(tmp_path / "valuation_alerts.cache.json")
    store.outbox_path = str(tmp_path / "valuation_alerts.pending.json")
    monkeypatch.setattr(va, "STORE", store)
    monkeypatch.setattr(va, "_BG", False)
    return store


def test_live_pe_selloff_triggers_and_implied_price(isolated_store):
    vmap = va.load_valuation_snapshot_map(".")
    assert "FIEMIND" in vmap

    # Live at ~₹2,107 -> Clean P/E ~20.3x (above 16.0x -> should NOT trigger)
    df_now = pd.DataFrame([{"ticker": "FIEMIND.NS", "price": 2107.0, "pe": 20.3}])
    a = va.add_valuation_alert("FIEMIND", 16.0, metric="pe", direction="below", notes="2W selloff buy", df=df_now)
    assert a["symbol"] == "FIEMIND"
    assert a["implied_trigger_px"] is not None and 1500.0 <= a["implied_trigger_px"] <= 1850.0

    hits_now = va.check_valuation_alerts(df_now, persist=True, today="2026-12-28", val_map=vmap)
    assert hits_now == []

    # Simulate a broad-market selloff dropping FIEMIND to ₹1,600 -> Live Clean P/E ~15.4x <= 16.0x -> FIRES!
    df_dip = pd.DataFrame([{"ticker": "FIEMIND.NS", "price": 1600.0, "pe": 20.3}])  # stale pe column intentionally!
    hits_dip = va.check_valuation_alerts(df_dip, persist=True, today="2026-12-29", val_map=vmap)
    assert len(hits_dip) == 1
    assert hits_dip[0]["symbol"] == "FIEMIND"
    assert hits_dip[0]["current_value"] <= 16.0
    assert "FIEMIND" in hits_dip[0]["alert_message"]

    # One-shot suppression: next day still at ₹1,580 must NOT re-fire until re-armed
    df_dip2 = pd.DataFrame([{"ticker": "FIEMIND.NS", "price": 1580.0}])
    assert va.check_valuation_alerts(df_dip2, persist=True, today="2026-12-30", val_map=vmap) == []

    # Re-arming allows it to fire again
    va.rearm_valuation_alert(a["id"])
    hits_rearm = va.check_valuation_alerts(df_dip2, persist=True, today="2026-12-31", val_map=vmap)
    assert len(hits_rearm) == 1


def test_repeat_cooldown_and_hysteresis(isolated_store):
    vmap = va.load_valuation_snapshot_map(".")
    df_hi = pd.DataFrame([{"ticker": "FIEMIND.NS", "price": 2107.0}])
    va.add_valuation_alert("FIEMIND", 16.0, metric="pe", direction="below", repeat=True, cooldown_days=5, df=df_hi)

    df_dip = pd.DataFrame([{"ticker": "FIEMIND.NS", "price": 1600.0}])
    assert len(va.check_valuation_alerts(df_dip, persist=True, today="2026-12-20", val_map=vmap)) == 1
    # Within 5d cooldown -> silent
    assert va.check_valuation_alerts(df_dip, persist=True, today="2026-12-22", val_map=vmap) == []
    # Past 5d cooldown, but never bounced > 16.0 * 1.03 = 16.48x -> hysteresis keeps it quiet
    assert va.check_valuation_alerts(df_dip, persist=True, today="2026-12-27", val_map=vmap) == []
    # Bounce above hysteresis (₹1,850 -> ~17.8x), record reading, then dip again -> fires!
    df_bounce = pd.DataFrame([{"ticker": "FIEMIND.NS", "price": 1850.0}])
    assert va.check_valuation_alerts(df_bounce, persist=True, today="2026-12-28", val_map=vmap) == []
    assert len(va.check_valuation_alerts(df_dip, persist=True, today="2026-12-29", val_map=vmap)) == 1


def test_pb_and_val_pct_and_bad_bar_guard(isolated_store):
    vmap = va.load_valuation_snapshot_map(".")
    assert "HDFCBANK" in vmap

    # Valuation percentile alert on FIEMIND: at very low price ₹800 -> val_pct <= P20 fires
    va.add_valuation_alert("FIEMIND", 20.0, metric="val_pct", direction="below")
    df_crash = pd.DataFrame([{"ticker": "FIEMIND.NS", "price": 800.0}])
    hits = va.check_valuation_alerts(df_crash, persist=True, today="2026-12-29", val_map=vmap)
    assert len(hits) == 1 and hits[0]["metric"] == "val_pct" and hits[0]["current_value"] <= 20.0

    # Bad-bar guard: impossible negative/zero P/E from corrupt row never fires
    va.add_valuation_alert("FAKECO", 15.0, metric="pe", direction="below")
    df_bad = pd.DataFrame([{"ticker": "FAKECO.NS", "price": 100.0, "pe": -5.0}])
    assert va.check_valuation_alerts(df_bad, persist=True, today="2026-12-29", val_map={}) == []


def test_valuation_alert_daemon_dry_run():
    proc = subprocess.run(
        [sys.executable, "valuation_alert_daemon.py", "--dry-run"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
