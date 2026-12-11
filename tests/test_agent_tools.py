"""Targeted regression tests for live MCP/agent_tools bugs B1-B8 (date-invariant + synthetic)."""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from utils import agent_tools as at
from utils import cycle_pulse as cp
from utils import tf_max_alpha as tfm
from utils import trade_journal as tj


@pytest.fixture(autouse=True)
def _clear_agent_cache():
    at._CACHE.clear()
    yield
    at._CACHE.clear()


# ===================================================================== B1: Single Canonical V3-Cycle Authority
def test_b1_single_canonical_v3_cycle_authority_live():
    """get_market_regime, get_sub_industry_cycle, get_stock_dossier, and snapshots share ONE canonical V3-Cycle authority."""
    tf_snap = json.load(open(os.path.join(REPO, "data", "tf_max_alpha_snapshot.json"), encoding="utf-8"))
    reg = at.get_market_regime(root=REPO)
    g4c_sh = reg["g4c_v3_cycle_shield"]
    v3c_th = reg["v3_cycle_book_throttle"]
    sec_sum = reg["sector_pulse_summary"]

    assert sec_sum["pulse_source"] == "canonical_liquid_eq_pit"
    assert g4c_sh["regime"] == v3c_th["regime"] == sec_sum["regime"]
    assert g4c_sh["throttle_pct"] == v3c_th["throttle_pct"] == sec_sum["throttle_pct"]
    assert g4c_sh["rot_6m"] == sec_sum["rot_6m"]
    assert g4c_sh["clean_sectors_count"] == sec_sum["clean_sectors_count"]
    assert set(sec_sum["top5_sectors"]) == set(tf_snap.get("top5_sectors") or [])
    for sec in sec_sum["top5_sectors"]:
        assert sec not in sec_sum["hard_exit_sectors"]

    # get_sub_industry_cycle agrees with get_market_regime on Top-5 leader
    lead_sec = sec_sum["top5_sectors"][0]
    lead_cyc = at.get_sub_industry_cycle(industry=lead_sec, root=REPO)
    assert lead_cyc["pulse_source"] == "canonical_liquid_eq_pit"
    assert lead_cyc["throttle_pct"] == g4c_sh["throttle_pct"]
    assert lead_cyc["regime"] == g4c_sh["regime"]
    lead_row = next(s for s in lead_cyc["sectors"] if s["industry"] == lead_sec)
    assert lead_row["v3_state"] in ("CLEAN_STAGE2", "START_v3")
    assert lead_row["v3_rank"] is not None and lead_row["v3_rank"] <= 5

    # Zero self-contradictory dossiers among live G4c Top-15 ranked stocks (no g4c_rank + HARD_EXIT / g4c_eligible=False)
    df_u, _ = at._enriched_universe(root=REPO)
    in_master = set(df_u["_sym"])
    checked = 0
    for rec in (tf_snap.get("g4c_top_ranked") or [])[:15]:
        sym = rec["symbol"]
        if sym not in in_master:
            continue
        dos = at.get_stock_dossier(sym, root=REPO)
        assert dos["summary"]["g4c_rank"] is not None
        assert dos["summary"]["g4c_eligible"] is True, f"{sym} has g4c_rank but g4c_eligible=False"
        assert dos["summary"]["v3_sector_state"] in ("CLEAN_STAGE2", "START_v3"), f"{sym} sector contradiction"
        assert dos["sector_cycle"]["v3_state"] in ("CLEAN_STAGE2", "START_v3")
        assert dos["model_books"]["g4c_shielded_eligible"] is True
        checked += 1
    assert checked >= 5


def test_b1_format_canonical_pulse_df_schema():
    raw_pulse = pd.DataFrame([
        {
            "industry": "Retailing",
            "n_liq": 25,
            "b50": 60.0,
            "b200": 60.0,
            "dist_dma200": 7.68,
            "rs_63": -13.5,
            "comp_rs": -5.2,
            "signed_dacc": 0.01,
            "b_spread": 0.0,
            "v3_state": "CLEAN_STAGE2",
            "v3_ew4_score": 73.9,
            "v3_tier": "T3_SECULAR_HOLD",
            "v3_rank": 5,
            "_js": [1, 2, 3],
        }
    ])
    meta = {"as_of": "2026-12-09", "throttle_pct": 48.6, "regime": "CAUTIOUS_NARROW", "rot_6m": 3}
    formatted = cp.format_canonical_pulse_df(raw_pulse, meta)
    assert "_js" not in formatted.columns
    assert formatted.iloc[0]["pulse_source"] == "canonical_liquid_eq_pit"
    assert formatted.iloc[0]["throttle_pct"] == 48.6
    assert formatted.iloc[0]["mkt_regime"] == "CAUTIOUS_NARROW"
    assert int(formatted.iloc[0]["rot_6m"]) == 3
    assert formatted.iloc[0]["v3_tier_label"] == "T3 · Secular Hold"


# ===================================================================== B2: V3_LEAN Leaderboard & Rank
def test_b2_v3_lean_screener_reads_leaderboard_top25():
    res = at.screen_stocks(book_eligible="V3_LEAN", min_turn_cr=0.0, limit=30, root=REPO)
    assert res["matched_count"] >= 15
    assert len(res["results"]) >= 15
    ranks = [r["v3_lean_rank"] for r in res["results"]]
    assert all(rk is not None and rk >= 1 for rk in ranks)
    assert ranks == sorted(ranks)

    mb = at.get_model_books("v3_lean", root=REPO)
    assert len(mb["v3_lean"]["leaderboard_top25"]) == 25


# ===================================================================== B3: V3-Cycle NAV Mapping
def test_b3_v3_cycle_model_book_nav_and_return_not_none():
    mb = at.get_model_books("v3_cycle", root=REPO)
    v3c = mb["v3_cycle"]
    assert v3c["nav"] is not None and v3c["nav"] > 0
    assert v3c["return_pct"] is not None
    assert v3c["cycle_ew_nav"] is not None and v3c["cycle_ew_nav"] > 0
    assert len(v3c["active_sectors"]) >= 1


# ===================================================================== B4: TF/G4c Eligibility & Surveillance Sync
def test_b4_live_surveillance_nan_dma200_and_ret12m_blocked():
    df_u, _ = at._enriched_universe(root=REPO)

    # 1. Zero hard-surveillance stocks may pass tf_eligible or g4c_eligible
    hard_rows = df_u[df_u["_hard_blocked"]]
    assert len(hard_rows) >= 1
    assert not hard_rows["_tf_elig_now"].any(), "Hard surveillance stock leaked into tf_eligible"
    assert not hard_rows["_g4c_elig_now"].any(), "Hard surveillance stock leaked into g4c_eligible"

    # 2. Zero NaN 200-DMA or Close <= 200-DMA or 50DMA <= 200-DMA stocks may pass tf_eligible
    tf_rows = df_u[df_u["_tf_elig_now"]]
    assert tf_rows["_d200"].notna().all()
    assert (tf_rows["_px"] > tf_rows["_d200"]).all()
    assert (tf_rows["_d50"] > tf_rows["_d200"]).all()

    # 3. Verify BLISSGVS (ASM Stage IV) and SEDEMAC (NaN 200DMA) if present in master
    for sym in ("BLISSGVS", "SEDEMAC"):
        if sym in set(df_u["_sym"]):
            dos = at.get_stock_dossier(sym, root=REPO)
            assert dos["summary"]["tf_eligible"] is False
            assert dos["summary"]["g4c_eligible"] is False

    # 4. Parity with live tf_max_alpha_snapshot eligible counts (within master coverage)
    g4c_scr = at.screen_stocks(book_eligible="G4C", min_turn_cr=0.0, limit=40, root=REPO)
    tf_scr = at.screen_stocks(book_eligible="TF", min_turn_cr=0.0, limit=40, root=REPO)
    tf_snap = json.load(open(os.path.join(REPO, "data", "tf_max_alpha_snapshot.json"), encoding="utf-8"))
    assert abs(g4c_scr["matched_count"] - int(tf_snap["g4c_eligible_count"])) <= 3
    assert abs(tf_scr["matched_count"] - int(tf_snap["eligible_count"])) <= 4


def test_b4_tf_max_alpha_fallback_surveillance_map_underscore_fix(tmp_path):
    """When panel lacks 'surveillance', tf_max_alpha.py must call v3._load_surveillance_map and block ASM Stage IV."""
    from utils.nifty1000_list import SUB_INDUSTRY_MAP

    pharma_sym = next(k[:-3] for k, v in SUB_INDUSTRY_MAP.items() if v == "Pharmaceuticals & Biotechnology")
    nse_dir = tmp_path / "data" / "nse"
    nse_dir.mkdir(parents=True)
    pd.DataFrame([
        {"symbol": pharma_sym, "list": "ASM long-term", "stage": "Stage IV", "as_of": "2026-12-09"},
    ]).to_csv(nse_dir / "surveillance.csv", index=False)

    T = 270
    dates = pd.bdate_range("2025-11-01", periods=T)
    C = np.exp(np.linspace(0.0, 0.5, T)).reshape(T, 1) * 100.0
    panel = {
        "dates": dates,
        "symbols": [pharma_sym],
        "O": C, "H": C * 1.01, "C": C,
        "TURN": np.full((T, 1), 25.0),
        "IS_EQ": np.ones((T, 1), dtype=bool),
        "UC": np.zeros((T, 1), dtype=bool),
        "LC": np.zeros((T, 1), dtype=bool),
        "nifty50": np.linspace(22000, 25000, T),
        "nifty500": np.linspace(20000, 23000, T),
    }
    funda = pd.DataFrame([
        dict(sym=pharma_sym, sales_yoy=30.0, pat_yoy=60.0, d_opm=3.0, roce_eff=24.0, d_roce=2.0, bad_cash_3y=0.0, inv_trap=0.0),
    ]).set_index("sym")
    cinfo = {
        "sector_states": {"Pharmaceuticals & Biotechnology": "CLEAN_STAGE2"},
        "top5_sectors": {"Pharmaceuticals & Biotechnology"},
        "clean_sectors": {"Pharmaceuticals & Biotechnology"},
        "throttle_pct": 80.0,
        "regime": "NORMAL",
        "rot_6m": 0,
    }
    ranked, _ = tfm.compute_tf_signals_at_day(panel, T - 1, root=str(tmp_path), funda_df=funda, cycle_info=cinfo)
    assert ranked.empty, "ASM Stage IV stock must be blocked via v3._load_surveillance_map fallback"


# ===================================================================== B5: Untruncated hard_exit_sectors
def test_b5_hard_exit_sectors_not_truncated():
    reg = at.get_market_regime(root=REPO)
    sec = reg["sector_pulse_summary"]
    assert len(sec["hard_exit_sectors"]) == sec["hard_exit_count"]
    assert sec["hard_exit_count"] > 20


# ===================================================================== B6: audit_portfolio Downgrade on Broken Holdings
def test_b6_audit_portfolio_downgrades_broken_holdings_live():
    df_u, _ = at._enriched_universe(root=REPO)
    fx_stop = pd.to_numeric(df_u.get("fx_stop"), errors="coerce")
    broken_mask = (
        df_u["_g4c_elig_now"]
        & (
            (fx_stop.notna() & (df_u["_px"] < fx_stop))
            | (df_u["_dist_50dma"] < 0)
            | df_u.get("fx_state", "").isin(["VETO", "FADE", "BEAR anchor"])
        )
    )
    clean_mask = (
        df_u["_g4c_elig_now"]
        & (fx_stop.isna() | (df_u["_px"] >= fx_stop))
        & (df_u["_dist_50dma"] >= 0)
        & (~df_u.get("fx_state", "").isin(["VETO", "FADE", "BEAR anchor"]))
    )
    test_syms = []
    broken_syms = df_u.loc[broken_mask, "_sym"].head(3).tolist()
    clean_syms = df_u.loc[clean_mask, "_sym"].head(2).tolist()
    test_syms.extend(broken_syms)
    test_syms.extend(clean_syms)
    assert len(clean_syms) >= 1

    aud = at.audit_portfolio(test_syms, root=REPO)
    by_sym = {r["symbol"]: r for r in aud["holdings_audit"]}
    for s in broken_syms:
        assert "STRONG_HOLD" not in by_sym[s]["audit_grade"], f"Broken G4c holding {s} must not be STRONG_HOLD"
        assert len(by_sym[s]["technical_flags"]) >= 1
    for s in clean_syms:
        assert by_sym[s]["audit_grade"] == "STRONG_HOLD (G4c Clean)"
        assert by_sym[s]["technical_flags"] == []


def test_b6_audit_portfolio_each_individual_break_trigger(monkeypatch):
    """Verify each trigger independently (close < fx_stop, dist_50dma < 0, fx_state in VETO/FADE/BEAR anchor) blocks STRONG_HOLD."""
    base_row = {
        "ticker": "TEST.NS", "_sym": "TEST", "name": "Test", "_industry": "Banks",
        "_v3_state": "CLEAN_STAGE2", "_v3_rank": 3.0, "_v3_tier": "T1_CYCLE_TIMER",
        "_px": 100.0, "change_p": 0.5, "_stage": 2, "_dist_50dma": 5.0, "_dist_200dma": 15.0,
        "_dist_52wh": -3.0, "rs_3m": 10.0, "_med_turn_cr": 20.0,
        "_ei_grade": "A+", "_ei_pit_pass": True, "_ei_unlagged_q_pass": False, "_ei_source": "PIT_ANNUAL_92D",
        "_sales_yoy": 20.0, "_pat_yoy": 30.0, "_d_opm": 1.0, "_roce": 20.0,
        "_tf_elig_now": True, "_g4c_elig_now": True, "_g4c_rank": 1.0, "_tf_rank": 1.0, "_v3_lean_rank": 1.0,
        "_surveillance": "", "_hard_blocked": False,
        "fx_state": "GO", "fx_action": "BUY NOW", "fx_entry": 100.0, "fx_stop": 92.0,
        "fx_signature": "ABSORPTION", "fx_shakeout": False, "simba_vol_x": 1.1,
        "_val_rating": "FAIR",
        "_is_fresh_breakout": False, "_is_near_breakout": False, "_is_50dma_bounce": False,
        "_is_vcp_dryup": False, "_in_g4c_book": False, "_in_tf_book": False, "_in_v3l_book": False,
    }
    cases = [
        dict(base_row, _sym="CLEAN", ticker="CLEAN.NS"),
        dict(base_row, _sym="STOPB", ticker="STOPB.NS", fx_stop=105.0),
        dict(base_row, _sym="D50B", ticker="D50B.NS", _dist_50dma=-1.5),
        dict(base_row, _sym="FXVETO", ticker="FXVETO.NS", fx_state="VETO"),
        dict(base_row, _sym="FXFADE", ticker="FXFADE.NS", fx_state="FADE"),
        dict(base_row, _sym="FXBEAR", ticker="FXBEAR.NS", fx_state="BEAR anchor"),
    ]
    fake_df = pd.DataFrame(cases)
    monkeypatch.setattr(at, "_enriched_universe", lambda root=".": (fake_df, "2026-12-09"))
    monkeypatch.setattr(at, "_ohlcv_derived_metrics", lambda syms, root=".", as_of="": {})

    aud = at.audit_portfolio(["CLEAN", "STOPB", "D50B", "FXVETO", "FXFADE", "FXBEAR"])
    grades = {r["symbol"]: r["audit_grade"] for r in aud["holdings_audit"]}
    assert grades["CLEAN"] == "STRONG_HOLD (G4c Clean)"
    for sym in ("STOPB", "D50B", "FXVETO", "FXFADE", "FXBEAR"):
        assert "STRONG_HOLD" not in grades[sym], f"{sym} should be downgraded, got {grades[sym]}"


# ===================================================================== B7: Missing Fields + Strict PIT EI Separation
def test_b7_missing_technical_fields_exposed_in_dossier_and_audit():
    dos = at.get_stock_dossier("CUB", root=REPO)
    pt = dos["price_and_trend"]
    st = dos["simba_and_technicals"]
    for k in ("dma100", "dist_100dma_pct", "vol_x_50m", "closes_below_ma50"):
        assert k in pt and pt[k] is not None, f"get_stock_dossier.price_and_trend missing {k}"
    for k in ("fx_entry", "fx_signature", "fx_shakeout"):
        assert k in st, f"get_stock_dossier.simba_and_technicals missing {k}"
    assert st["fx_entry"] is not None

    aud = at.audit_portfolio(["CUB", "LAURUSLABS"], root=REPO)
    for row in aud["holdings_audit"]:
        for k in ("dma100", "dist_100dma_pct", "vol_x_50m", "closes_below_ma50", "fx_entry", "fx_signature", "fx_shakeout"):
            assert k in row, f"audit_portfolio row missing {k}"
        assert row["dma100"] is not None
        assert row["vol_x_50m"] is not None


def test_b7_strict_pit_ei_separated_from_unlagged_grade_b():
    strict_res = at.screen_stocks(earnings_inflection=True, min_turn_cr=5.0, limit=40, root=REPO)
    assert strict_res["matched_count"] >= 20
    for row in strict_res["results"]:
        assert row["ei_grade"] in ("A+", "A")
        assert row["ei_pit_pass"] is True
        assert row["ei_source"] == "PIT_ANNUAL_92D"

    broad_res = at.screen_stocks(earnings_inflection=True, include_unlagged_grade_b=True, min_turn_cr=5.0, limit=40, root=REPO)
    assert broad_res["matched_count"] >= strict_res["matched_count"]

    df_u, _ = at._enriched_universe(root=REPO)
    grade_b = df_u[df_u["_ei_grade"] == "B"]
    if not grade_b.empty:
        sym_b = str(grade_b.iloc[0]["_sym"])
        dos = at.get_stock_dossier(sym_b, root=REPO)
        fp = dos["fundamentals_pit"]
        assert fp["ei_grade"] == "B"
        assert fp["ei_pit_pass"] is False
        assert fp["ei_unlagged_q_pass"] is True
        assert fp["ei_source"] == "UNLAGGED_YAHOO_QUARTERLY"


# ===================================================================== B8: get_journal_insights Wired to trade_journal.events()
def test_b8_journal_insights_cohorts_anecdotal_and_15_codes(monkeypatch):
    fake_events = [
        {"id": "e1", "ts": "2026-11-16T10:00:00", "date": "2026-11-15", "ticker": "OLDLOSS.NS",
         "action": "BUY", "qty": 100, "price": 500.0, "source": "before the journal", "tags": "", "metrics": {}},
        {"id": "e2", "ts": "2026-11-20T10:00:00", "date": "2026-11-20", "ticker": "OLDLOSS.NS",
         "action": "SELL", "qty": 100, "price": 400.0, "source": "zerodha", "tags": "X-STOP",
         "metrics": {"exit_rule_hit": True}},
        {"id": "e3", "ts": "2026-11-18T10:00:00", "date": "2026-11-18", "ticker": "LIVEWIN.NS",
         "action": "BUY", "qty": 50, "price": 100.0, "source": "zerodha", "tags": "PILOT", "metrics": {}},
        {"id": "e4", "ts": "2026-11-22T10:00:00", "date": "2026-11-22", "ticker": "LIVEWIN.NS",
         "action": "ADD", "qty": 50, "price": 110.0, "source": "zerodha", "tags": "PYRAMID", "metrics": {}},
        {"id": "e5", "ts": "2026-12-01T10:00:00", "date": "2026-12-01", "ticker": "LIVEWIN.NS",
         "action": "SELL", "qty": 100, "price": 126.0, "source": "zerodha", "tags": "TRAIL-EXIT",
         "metrics": {"exit_rule_hit": True}},
        {"id": "e6", "ts": "2026-11-25T10:00:00", "date": "2026-11-25", "ticker": "SHAKE.NS",
         "action": "BUY", "qty": 20, "price": 200.0, "source": "zerodha", "tags": "PILOT", "metrics": {}},
        {"id": "e7", "ts": "2026-11-28T10:00:00", "date": "2026-11-28", "ticker": "SHAKE.NS",
         "action": "ADD", "qty": 20, "price": 185.0, "source": "zerodha", "tags": "OVERRIDE", "metrics": {}},
        {"id": "e8", "ts": "2026-12-02T10:00:00", "date": "2026-12-02", "ticker": "SHAKE.NS",
         "action": "SELL", "qty": 40, "price": 190.0, "source": "zerodha", "tags": "OVERRIDE",
         "metrics": {"exit_rule_hit": False}},
    ]
    monkeypatch.setattr(tj, "events", lambda: fake_events)

    res = at.get_journal_insights(root=REPO)
    assert res["sample_status"] == "ANECDOTAL (N < 100)"
    assert res["live_sample_status"] == "INSUFFICIENT_EVIDENCE (N < 20)"
    assert res["closed_trades"] == 3
    assert res["cohorts"]["legacy"]["closed"] == 1
    assert res["cohorts"]["legacy"]["hold_days_truncated"] is True
    assert res["cohorts"]["live"]["closed"] == 2
    assert res["cohorts"]["live"]["hold_days_truncated"] is False

    ra = res["reason_attribution"]
    assert len(ra["valid_reason_codes"]) == 15
    assert set(ra["valid_reason_codes"]) == set(at.JOURNAL_REASON_CODES)
    assert ra["by_reason_code"]["X-STOP"]["n_closed"] == 1
    assert ra["by_reason_code"]["TRAIL-EXIT"]["n_closed"] == 1
    assert ra["by_reason_code"]["OVERRIDE"]["n_closed"] == 1
    assert ra["by_reason_code"]["OVERRIDE"]["group_status"] == "INSUFFICIENT_GROUP_SIZE (N < 20)"

    assert res["add_discipline_audit"]["pyramid_up_n"] == 1
    assert res["add_discipline_audit"]["avg_down_n"] == 1
    assert res["override_audit"]["override_events"] == 2
    assert res["override_audit"]["premature_live_exits_without_rule_hit"] == 1

    json.dumps(res, allow_nan=False)


def test_b8_journal_insights_live_alert_state():
    """Verify get_journal_insights reads live alert-state:trade_journal.json (never no_local_closed_journal_csv)."""
    res = at.get_journal_insights(root=REPO)
    assert res.get("status") != "no_local_closed_journal_csv"
    assert res["closed_trades"] >= 11
    assert res["sample_status"] == "ANECDOTAL (N < 100)"
    assert res["cohorts"]["legacy"]["closed"] >= 9
    assert res["cohorts"]["live"]["closed"] >= 2
    assert len(res["reason_attribution"]["valid_reason_codes"]) == 15
    json.dumps(res, allow_nan=False)
