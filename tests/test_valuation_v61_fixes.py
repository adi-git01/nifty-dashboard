"""
Regression tests for the 3 verified Valuation v6.1 surgical fixes:
  1. Live excess_cash_ps double-counting fix + Holding-Company scope guard (GANGESSECU, HEROMOTOCO, MARUTI).
  2. Display-only F3_Cliff Earnings-Quality warning (zero FV / rating / trap_flags mutation; False on BFSI).
  3. A0-SANITY 3Y-median dep/ebitda trigger & unit-aligned exported business_path (EBITDA/sh on CAPEX_EV_EBITDA).
"""
from __future__ import annotations

import dataclasses
import os
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils import valuation as V
from utils.valuation_view import _executive_summary_html


@pytest.fixture(scope="module")
def ctx():
    return V.load_context(root=ROOT)


def _px(ctx, sym: str) -> float:
    return float(ctx.monthly[f"{sym}.NS"].dropna().iloc[-1])


def test_holding_company_scope_guard_gangessecu(ctx):
    res = V.value_stock("GANGESSECU", ctx, price=_px(ctx, "GANGESSECU"), n=500, knobs=False)
    assert res["status"] == "OUT OF SCOPE"
    assert "holding company" in res.get("reason", "").lower()


def test_excess_cash_not_double_counted_hero_and_maruti(ctx):
    hero = V.value_stock("HEROMOTOCO", ctx, price=_px(ctx, "HEROMOTOCO"), n=1000, knobs=False)
    assert hero["status"] == "OK"
    # Previously ~₹6,379 due to double-counted excess cash on ₹5,230 CMP; without double-counting should be ~₹5,100-₹5,800
    assert hero["dist"]["P50"] < 5900.0
    assert any("not double-counted" in n for n in hero.get("notes", []))

    maruti = V.value_stock("MARUTI", ctx, price=_px(ctx, "MARUTI"), n=1000, knobs=False)
    assert maruti["status"] == "OK"
    # Previously ~₹15,772 due to double-counted excess cash on ₹13,231 CMP; without double-counting should be ~₹12,000-₹14,200
    assert maruti["dist"]["P50"] < 14500.0
    assert any("not double-counted" in n for n in maruti.get("notes", []))


def test_f3_cliff_display_only_and_bfsi_exempt(ctx):
    # BFSI must always have earnings_quality_cliff = False
    hdfc = V.value_stock("HDFCBANK", ctx, price=_px(ctx, "HDFCBANK"), n=500, knobs=False)
    assert hdfc["status"] == "OK"
    assert hdfc["earnings_quality_cliff"] is False
    assert np.isnan(hdfc["accrual_ratio"])
    assert "EARNINGS_QUALITY_CLIFF" not in (hdfc.get("trap_flags") or [])

    # Non-BFSI: verify fields exist, never leak into trap_flags, and render cleanly in UI HTML
    manorama = V.value_stock("MANORAMA", ctx, price=_px(ctx, "MANORAMA"), n=500, knobs=False)
    assert manorama["status"] == "OK"
    assert isinstance(manorama["earnings_quality_cliff"], bool)
    assert "EARNINGS_QUALITY_CLIFF" not in (manorama.get("trap_flags") or [])
    row = V.summary_row(manorama)
    assert "earnings_quality_cliff" in row
    assert "accrual_ratio" in row
    html = _executive_summary_html(manorama)
    if manorama["earnings_quality_cliff"]:
        assert any(tok in html for tok in ("Cash-Quality Watch", "Cash-Quality Yellow Flag", "Cash-Quality Red Trap"))
    else:
        assert "Cash-Quality" not in html


def test_a0_sanity_business_path_unit_alignment(ctx):
    # Check an EV/EBITDA track stock (e.g. INDHOTEL or TATAPOWER or ADANIPORTS or POWERGRID)
    found_ev = False
    for sym in ("TATAPOWER", "NTPC", "POWERGRID", "INDHOTEL", "ADANIPORTS", "BHARTIARTL"):
        res = V.value_stock(sym, ctx, price=_px(ctx, sym), n=500, knobs=False)
        if res.get("status") == "OK" and res.get("track") == "CAPEX_EV_EBITDA":
            found_ev = True
            assert res["multiple"]["kind"] == "EV/EBITDA"
            bp = res["business_path"]
            assert bp["metric"] == "EBITDA/sh"
            assert np.isfinite(bp["ttm"]) and bp["ttm"] > 0
            assert "net_debt_ps" in bp
            break
    assert found_ev, "Expected at least one CAPEX_EV_EBITDA stock in test sample"


def test_h2_clean_cyclical_gate_rescues_high_roce_franchises(ctx):
    # High-ROCE franchises must stay INDUSTRIAL (not auto-COMMODITY), while true commodity remains COMMODITY
    for sym in ("CDSL", "DIVISLAB"):
        res = V.value_stock(sym, ctx, price=_px(ctx, sym), n=500, knobs=False)
        assert res["status"] == "OK"
        assert res["identity"] == "INDUSTRIAL", f"{sym} should be INDUSTRIAL under H2 (got {res['identity']})"
        assert not res.get("auto_cyclical", False)

    tata = V.value_stock("TATASTEEL", ctx, price=_px(ctx, "TATASTEEL"), n=500, knobs=False)
    assert tata["status"] == "OK"
    assert tata["identity"] == "COMMODITY"


def test_pivot_stage_and_yellow_red_cash_flags(ctx):
    # BFSI must always have empty pivot_stage / clean_pivot=False / empty pivot_cash_flag
    hdfc = V.value_stock("HDFCBANK", ctx, price=_px(ctx, "HDFCBANK"), n=500, knobs=False)
    assert hdfc["status"] == "OK"
    assert hdfc["pivot_stage"] == ""
    assert hdfc["clean_pivot"] is False
    assert hdfc["pivot_cash_flag"] == ""

    # Non-BFSI must export pivot fields in res, snapshot, and summary_row, and render cleanly in HTML
    valid_stages = {
        "", "Stage_1_Capex_JCurve", "Stage_2_Inflection",
        "Stage_3_Breakout", "Stage_4A_Plateau", "Stage_4B_Rollover_Trap",
    }
    valid_flags = {"", "WATCH", "YELLOW_FLAG", "RED_TRAP"}
    for sym in ("MANORAMA", "HEROMOTOCO"):
        res = V.value_stock(sym, ctx, price=_px(ctx, sym), n=500, knobs=False)
        assert res["status"] == "OK"
        assert res["pivot_stage"] in valid_stages
        assert isinstance(res["clean_pivot"], bool)
        assert res["pivot_cash_flag"] in valid_flags
        row = V.summary_row(res)
        assert row["pivot_stage"] == res["pivot_stage"]
        assert row["clean_pivot"] is res["clean_pivot"]
        assert row["pivot_cash_flag"] == res["pivot_cash_flag"]
        assert "EARNINGS_QUALITY_CLIFF" not in (res.get("trap_flags") or [])
        html = _executive_summary_html(res)
        if res["pivot_stage"]:
            assert "Pivot Stage" in html

    # Verify synthetic Yellow Flag & Red Trap HTML rendering
    mock_y = {**hdfc, "pivot_stage": "Stage_3_Breakout", "clean_pivot": True,
              "earnings_quality_cliff": True, "pivot_cash_flag": "YELLOW_FLAG", "accrual_ratio": 0.08}
    html_y = _executive_summary_html(mock_y)
    assert "Pivot Stage 3 Breakout" in html_y and "iROIC&gt;ROIC" in html_y
    assert "Cash-Quality Yellow Flag" in html_y

    mock_r = {**hdfc, "pivot_stage": "Stage_4B_Rollover_Trap", "clean_pivot": False,
              "earnings_quality_cliff": True, "pivot_cash_flag": "RED_TRAP", "accrual_ratio": 0.09}
    html_r = _executive_summary_html(mock_r)
    assert "Pivot Stage 4B Rollover" in html_r
    assert "Cash-Quality Red Trap" in html_r


def test_verified_pivot_override_uses_clean_margin_without_mutating_ctx(ctx):
    base_res = V.value_stock("MANORAMA", ctx, price=_px(ctx, "MANORAMA"), n=500, knobs=False)
    assert base_res["status"] == "OK"
    m_ttm = float((base_res.get("scenario_inputs") or {}).get("margin_ttm", np.nan))
    assert np.isfinite(m_ttm) and m_ttm > 0.01

    ov_before = dict(ctx.overrides)
    ctx_piv = dataclasses.replace(ctx, overrides={**ctx.overrides, "MANORAMA": {"identity": "INDUSTRIAL", "m_base": m_ttm}})
    piv_res = V.value_stock("MANORAMA", ctx_piv, price=_px(ctx, "MANORAMA"), n=500, knobs=False)
    assert piv_res["status"] == "OK"
    assert piv_res["identity"] == "INDUSTRIAL"
    assert piv_res["label"] == "MECHANICAL + OVERRIDES"
    assert np.isclose(piv_res["scenario_inputs"]["terminal_margin"]["base"], m_ttm, rtol=1e-4)
    # Original ctx must remain untouched
    assert ctx.overrides == ov_before


def test_near_zero_eps_guard_eliminates_eternal_and_tarsons_blowups(ctx):
    for sym in ("ETERNAL", "TARSONS"):
        px = _px(ctx, sym)
        res = V.value_stock(sym, ctx, price=px, n=500, knobs=False)
        assert res["status"] == "OK"
        assert res["multiple"]["near_zero_eps_guard"] is True
        assert 0.5 * px <= res["dist"]["P50"] <= 1.8 * px, f"{sym} P50={res['dist']['P50']:.1f} vs px={px:.1f}"
        assert "gate 1F" in res["rating"]

    # Normal high-P/E compounders that pass Gate 1F must NOT trigger near_zero_eps_guard
    for sym in ("DIVISLAB", "MANORAMA"):
        res = V.value_stock(sym, ctx, price=_px(ctx, sym), n=500, knobs=False)
        assert res["status"] == "OK"
        assert res["multiple"]["near_zero_eps_guard"] is False


def test_top250_caveat_and_weak_smallcap_avoid_display_only(ctx):
    for sym in ("HEROMOTOCO", "HDFCBANK"):
        res = V.value_stock(sym, ctx, price=_px(ctx, sym), n=500, knobs=False)
        assert res["status"] == "OK"
        assert res["top250_ranking_caveat"] is True
        assert res["weak_smallcap_avoid"] is False
        html = _executive_summary_html(res)
        assert "Use Range &amp; EPS Path" in html
        assert "Fragile Small-Cap Avoid" not in html

    # MANORAMA: Small cap with YELLOW_FLAG & ROIC > 15% must NOT trigger weak_smallcap_avoid
    manorama = V.value_stock("MANORAMA", ctx, price=_px(ctx, "MANORAMA"), n=500, knobs=False)
    assert manorama["status"] == "OK"
    assert manorama["weak_smallcap_avoid"] is False
    row = V.summary_row(manorama)
    assert "top250_ranking_caveat" in row and "weak_smallcap_avoid" in row and "near_zero_eps_guard" in row

    # Synthetic weak_smallcap_avoid renders badge without touching trap_flags
    mock_avoid = {**manorama, "weak_smallcap_avoid": True, "top250_ranking_caveat": False}
    html_a = _executive_summary_html(mock_avoid)
    assert "Fragile Small-Cap Avoid" in html_a
    assert "WEAK_SMALLCAP_AVOID" not in (manorama.get("trap_flags") or [])


def test_horizon_giveback_impg_tilt_and_v62_regime_badges(ctx):
    # Low-ImpG HEROMOTOCO gets upward Y2-Y3 ImpG tilt (>1.0); high-ImpG MANORAMA/TRENT get downward tilt (<1.0)
    hero = V.value_stock("HEROMOTOCO", ctx, price=_px(ctx, "HEROMOTOCO"), n=500, knobs=False)
    assert hero["status"] == "OK"
    assert hero["valuation_mode"] == "RICH_HORIZON_GIVEBACK_V62"
    assert 1.0 < hero["impg_tilt_23"] <= 1.21

    manorama = V.value_stock("MANORAMA", ctx, price=_px(ctx, "MANORAMA"), n=500, knobs=False)
    assert manorama["status"] == "OK"
    assert 0.80 <= manorama["impg_tilt_23"] < 1.0

    # BFSI must always keep impg_tilt_23 == 1.0
    hdfc = V.value_stock("HDFCBANK", ctx, price=_px(ctx, "HDFCBANK"), n=500, knobs=False)
    assert hdfc["status"] == "OK"
    assert hdfc["impg_tilt_23"] == 1.0

    # Summary row & synthetic UI pill rendering for all 3 new badges
    row = V.summary_row(hero)
    for col in ("confirmed_2q_pat_fall", "cyclical_low_pe_mirage", "trough_conviction_score", "high_conviction_trough", "impg_tilt_23"):
        assert col in row

    mock_ui = {
        **hero,
        "confirmed_2q_pat_fall": True,
        "high_conviction_trough": True,
        "trough_conviction_score": 4,
        "multiple": {**hero["multiple"], "cyclical_low_pe_mirage": True},
    }
    html = _executive_summary_html(mock_ui)
    assert "Cyclical Peak-EPS Mirage" in html
    assert "Confirmed 2Q PAT Decline" in html
    assert "High-Conviction Trough (4/5" in html
