"""
Regression tests for the 3 verified Valuation v6.1 surgical fixes:
  1. Live excess_cash_ps double-counting fix + Holding-Company scope guard (GANGESSECU, HEROMOTOCO, MARUTI).
  2. Display-only F3_Cliff Earnings-Quality warning (zero FV / rating / trap_flags mutation; False on BFSI).
  3. A0-SANITY 3Y-median dep/ebitda trigger & unit-aligned exported business_path (EBITDA/sh on CAPEX_EV_EBITDA).
"""
from __future__ import annotations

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
        assert "Cash-Quality Watch" in html
    else:
        assert "Cash-Quality Watch" not in html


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
