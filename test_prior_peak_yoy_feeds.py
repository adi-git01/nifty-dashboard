"""Regression tests: prior 52W peak as resistance, date-aligned YoY, missing-feed warnings.

Offline only (synthetic prices, tmp_path roots, no network).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from utils import pattern_engine as PE
from utils import stock_rating as SR
from utils.valuation import yoy_change_aligned


def _ohlcv(close: np.ndarray) -> pd.DataFrame:
    idx = pd.bdate_range("2024-01-01", periods=len(close))
    c = pd.Series(close, index=idx)
    return pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1e6}, index=idx)


def _peak_then_pullback(days_since_peak: int = 40, pullback: float = 0.07) -> pd.DataFrame:
    up = np.linspace(100, 200, 300)                          # steady uptrend into a single peak
    down = np.linspace(200, 200 * (1 - pullback), days_since_peak)
    return _ohlcv(np.concatenate([up, down]))


# ---- Prior peak ------------------------------------------------------------------------

def test_single_prior_peak_is_resistance_not_blue_sky():
    d = PE.add_features(_peak_then_pullback(days_since_peak=40, pullback=0.07))
    sr = PE.sr_analysis(d)
    res = sr["nearest_resistance"]
    assert res is not None, "a lone prior 52W high above price must not read as Blue Sky"
    assert res.get("prior_peak") is True
    assert res["label"] == "Prior Peak (52W High)"
    assert abs(res["level"] - 202.0) < 0.5                    # high = close * 1.01 at the peak
    assert res["dist_pct"] > PE.PRIOR_PEAK_AT_RES_PCT
    assert sr["at_resistance_now"] is False                   # ~7.5% below: not "at" the ceiling yet


def test_prior_peak_close_above_counts_as_at_resistance():
    # peak high = 202 (close 200 * 1.01); a 1.5% pullback closes at 197 -> 2.5% under the peak
    d = PE.add_features(_peak_then_pullback(days_since_peak=30, pullback=0.015))
    sr = PE.sr_analysis(d)
    assert sr["nearest_resistance"] and sr["nearest_resistance"].get("prior_peak")
    assert sr["at_resistance_now"] is True                    # within 3.5% under the peak


def test_fresh_high_stays_blue_sky():
    # Peak only 5 sessions old -> the stock is making new highs, not under a prior ceiling.
    d = PE.add_features(_peak_then_pullback(days_since_peak=5, pullback=0.03))
    sr = PE.sr_analysis(d)
    assert sr["prior_peak"] is None
    assert not (sr["nearest_resistance"] or {}).get("prior_peak")


def test_prior_peak_helper_respects_min_gap():
    h = np.linspace(100, 110, 300)
    h[200] = 111.0                                             # peak 99 sessions ago, only ~0.9% above close
    out = PE._prior_peak(h, close_now=110.0, t=len(h) - 1, dates=pd.bdate_range("2024-01-01", periods=len(h)))
    assert out is None


# ---- Date-aligned YoY (guardrail 5) ---------------------------------------------------

def test_yoy_change_aligned_matches_year_ago_quarter():
    idx = pd.to_datetime(["2025-06-30", "2025-09-30", "2025-12-31", "2026-03-31", "2026-06-30"])
    s = pd.Series([2.0, 2.1, 2.2, 2.3, 1.5], index=idx)
    assert abs(yoy_change_aligned(s) - (1.5 - 2.0)) < 1e-9


def test_yoy_change_aligned_refuses_misaligned_quarter():
    # Two quarters missing: iloc[-5] would be Mar-2025 (15 months back). Must return NaN, not a wrong delta.
    idx = pd.to_datetime(["2024-12-31", "2025-03-31", "2025-12-31", "2026-03-31", "2026-06-30"])
    s = pd.Series([5.0, 4.0, 2.2, 2.1, 1.5], index=idx)
    assert np.isnan(yoy_change_aligned(s))


def test_yoy_change_aligned_short_series():
    assert np.isnan(yoy_change_aligned(pd.Series([1.0], index=pd.to_datetime(["2026-06-30"]))))


# ---- Missing-feed warnings in /100 rating --------------------------------------------

def test_score_universe_flags_missing_feeds(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    snap = pd.DataFrame({
        "ticker": ["AAA.NS", "BBB.NS"], "price": [100.0, 50.0], "name": ["A", "B"],
        "sector": ["Industrials", "Industrials"], "marketCap": [5e10, 2e10],
        "dist_50dma": [5.0, -3.0], "dist_200dma": [12.0, -8.0], "rs_3m": [4.0, -6.0],
    })
    out = SR.score_universe(snap, root=str(tmp_path))
    fw = out.attrs.get("feed_warnings") or []
    names = {w.split(":")[0] for w in fw}
    assert {"v3_cycle", "valuation_v5", "business_brief"} <= names
    txt = SR.feed_warning_text(fw)
    assert "Sector & Cycle" in txt and "Valuation" in txt


def test_feed_warning_text_empty_when_all_feeds_present():
    assert SR.feed_warning_text([]) == ""
