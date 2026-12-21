"""Unit tests for 1-click Execution Ladder Alert Watch (`utils/ladder_alerts.py`)."""
from __future__ import annotations

import pandas as pd
import pytest

from utils import ladder_alerts as la
from utils.alert_store import AlertStore


def _patch_store(monkeypatch, tmp_path):
    st = AlertStore(str(tmp_path / "ladder_alerts.json"), "Test ladder")
    st.cache = str(tmp_path / "cache.json")
    st.outbox_path = str(tmp_path / "pending.json")
    monkeypatch.setattr(la, "STORE", st)
    monkeypatch.setattr(st, "_ready", lambda: False)
    return st


def _hero_ck():
    return {
        "symbol": "HEROMOTOCO",
        "asof": "2026-12-21",
        "close": 5316.0,
        "verdict": {"headline": "WATCHLIST — Wait for Clean Setup"},
        "ladder": {
            "breakout_trigger": 5876.58,
            "pullback_lo": 5050.2,
            "pullback_hi": 5209.68,
            "pullback_label": "Wait for Stage-2 base reclaim",
            "swing_stop": 5089.15,
            "disaster_gtt": 4678.08,
            "core_exit_rule": "3 consecutive closes below 200-DMA",
            "archetype": "Structural Compounder",
        },
    }


def _yatharth_ck():
    return {
        "symbol": "YATHARTH",
        "asof": "2026-12-21",
        "close": 1116.1,
        "verdict": {"headline": "BUY NOW — Clean Stage-2 Institutional Breakout"},
        "ladder": {
            "breakout_trigger": 1189.92,
            "pullback_lo": 882.88,
            "pullback_hi": 918.96,
            "pullback_label": "₹882.9–₹919.0 (Floor · 4×)",
            "swing_stop": 1021.92,
            "disaster_gtt": 880.24,
            "core_exit_rule": "3 consecutive closes below 200-DMA",
            "archetype": "Structural Compounder",
        },
    }


def test_build_alert_skips_placeholder_pullback_zone(monkeypatch, tmp_path):
    _patch_store(monkeypatch, tmp_path)
    rec = la.build_alert_from_cockpit("HEROMOTOCO", _hero_ck())
    lv = rec["levels"]
    assert rec["id"] == "LAD_HEROMOTOCO"
    assert rec["ticker"] == "HEROMOTOCO.NS"
    assert lv["breakout_trigger"] == 5876.58
    assert lv["pullback_lo"] is None and lv["pullback_hi"] is None
    assert lv["swing_stop"] == 5089.15
    assert lv["disaster_gtt"] == 4678.08
    assert lv["core_exit_dma"] == 200 and lv["core_exit_days"] == 3

    yrec = la.build_alert_from_cockpit("YATHARTH", _yatharth_ck())
    assert yrec["levels"]["pullback_lo"] == 882.88
    assert yrec["levels"]["pullback_hi"] == 918.96


def test_breakout_stop_gtt_pullback_and_dedupe(monkeypatch, tmp_path):
    _patch_store(monkeypatch, tmp_path)
    la.add_or_update_ladder_alert("HEROMOTOCO", _hero_ck(), background=False)
    la.add_or_update_ladder_alert("YATHARTH", _yatharth_ck(), background=False)

    # Neutral day: zero hits
    df_mid = pd.DataFrame([
        {"ticker": "HEROMOTOCO.NS", "currentPrice": 5316.0},
        {"ticker": "YATHARTH.NS", "currentPrice": 1116.1},
    ])
    assert la.check_ladder_alerts(df_mid, persist=True, today="2026-12-21") == []

    # HERO breaks out; YATHARTH hits pullback zone + breaches swing stop
    df_hit = pd.DataFrame([
        {"ticker": "HEROMOTOCO.NS", "currentPrice": 5910.0},
        {"ticker": "YATHARTH.NS", "currentPrice": 900.0},
    ])
    hits = la.check_ladder_alerts(df_hit, persist=True, today="2026-12-22")
    got = {(h["symbol"], h["level"]) for h in hits}
    assert ("HEROMOTOCO", "breakout_trigger") in got
    assert ("YATHARTH", "pullback_zone") in got
    assert ("YATHARTH", "swing_stop") in got
    assert ("YATHARTH", "disaster_gtt") not in got

    # Re-evaluating on same state does NOT re-fire (one-shot deduplication)
    assert la.check_ladder_alerts(df_hit, persist=True, today="2026-12-23") == []

    # Re-arming HERO breakout allows it to fire again
    la.rearm_ladder_alert("LAD_HEROMOTOCO", level="breakout_trigger", background=False)
    hits2 = la.check_ladder_alerts(df_hit, persist=True, today="2026-12-24")
    assert [(h["symbol"], h["level"]) for h in hits2] == [("HEROMOTOCO", "breakout_trigger")]


def test_core_exit_streak_and_status_enrichment(monkeypatch, tmp_path):
    _patch_store(monkeypatch, tmp_path)
    la.add_or_update_ladder_alert("HEROMOTOCO", _hero_ck(), background=False)

    df = pd.DataFrame([{"ticker": "HEROMOTOCO.NS", "currentPrice": 5100.0}])
    # 2 days below 200-DMA -> NOT yet triggered (requires 3)
    s2 = {"HEROMOTOCO": {"ma200": 5200.0, "below_200_streak": 2}}
    assert la.check_ladder_alerts(df, persist=True, today="2026-12-22", streak_map=s2) == []

    # 3 days below 200-DMA -> triggers core_exit!
    s3 = {"HEROMOTOCO": {"ma200": 5200.0, "below_200_streak": 3}}
    hits = la.check_ladder_alerts(df, persist=True, today="2026-12-23", streak_map=s3)
    assert len(hits) == 1 and hits[0]["level"] == "core_exit"

    rows = la.get_ladder_alerts_with_status(df)
    assert len(rows) == 1
    assert rows[0]["cmp"] == 5100.0
    assert rows[0]["bo_dist_pct"] == pytest.approx(round((5876.58 / 5100.0 - 1) * 100, 1))
    assert rows[0]["n_fired"] == 1

    la.remove_ladder_alert("LAD_HEROMOTOCO", background=False)
    assert la.load_ladder_alerts() == []


def test_persist_fired_hits_skips_edited_alert_and_preserves_other_levels(monkeypatch, tmp_path):
    _patch_store(monkeypatch, tmp_path)
    rec = la.add_or_update_ladder_alert("YATHARTH", _yatharth_ck(), background=False)
    old_ts = rec["updated"]
    # Simulate daemon sending ONLY breakout_trigger; concurrent edit should NOT be overwritten
    checked = {"LAD_YATHARTH": "2020-01-01T00:00:00"}  # older than rec['updated']
    n = la.persist_fired_hits(
        [{"id": "LAD_YATHARTH", "level": "breakout_trigger", "price": 1200.0}],
        today="2026-12-22",
        checked_ids=checked,
    )
    assert n == 0
    assert la.load_ladder_alerts()[0]["fired_levels"] == {}

    # Matching version persists cleanly and preserves sibling fired levels on single-level rearm
    checked_ok = {"LAD_YATHARTH": old_ts}
    n2 = la.persist_fired_hits(
        [
            {"id": "LAD_YATHARTH", "level": "breakout_trigger", "price": 1200.0},
            {"id": "LAD_YATHARTH", "level": "swing_stop", "price": 1000.0},
        ],
        today="2026-12-22",
        checked_ids=checked_ok,
    )
    assert n2 == 2
    la.rearm_ladder_alert("LAD_YATHARTH", level="breakout_trigger", background=False)
    fl = la.load_ladder_alerts()[0]["fired_levels"]
    assert "breakout_trigger" not in fl and "swing_stop" in fl


def test_daily_llm_cache_default_day_and_extract_json_prose(tmp_path, monkeypatch):
    from utils import expert_council as ec, llm_client as lc
    from utils.atomic_io import atomic_json_dump

    monkeypatch.setattr(ec, "_LLM_CACHE_DIR", str(tmp_path))
    # Default day=None previously crashed with NameError: datetime not defined
    ec.save_daily_llm_cache("business_levers_web", "HEROMOTOCO", "opencode_go", "gemini-4-argon", {"markdown": "ok"})
    got = ec.load_daily_llm_cache("business_levers_web", "HEROMOTOCO", "opencode_go", "gemini-4-argon")
    assert got and got["markdown"] == "ok"
    assert ec.load_daily_llm_cache("business_levers_noweb", "HEROMOTOCO", "opencode_go", "gemini-4-argon") is None

    # Fenced JSON followed by trailing prose must parse cleanly
    raw = '```json\n{"a": 1}\n```\nSome trailing note.'
    assert lc._extract_json(raw) == '{"a": 1}'

    # atomic_json_dump(obj, path) round-trip
    p = tmp_path / "cfg.json"
    atomic_json_dump({"ok": True}, str(p), indent=2)
    assert p.exists() and '"ok": true' in p.read_text(encoding="utf-8")
