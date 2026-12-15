"""Offline tests for the survivorship-safe rating backtest (research/backtest_stock_rating.py)."""
from __future__ import annotations

import importlib.util
import json
import os

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.abspath(__file__))


def _load_bt():
    spec = importlib.util.spec_from_file_location("bt_rating", os.path.join(ROOT, "research", "backtest_stock_rating.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def bt():
    return _load_bt()


def _panel():
    # 3 stocks x 10 sessions: A trades throughout, B delists after row 4, C halts on rows 6-7 then resumes
    C = np.full((10, 3), np.nan)
    C[:, 0] = np.linspace(100, 110, 10)
    C[:5, 1] = [100, 90, 80, 70, 60]
    C[:, 2] = [100, 101, 102, 103, 104, 105, np.nan, np.nan, 108, 109]
    C_ff = C.copy()
    for j in range(3):
        for i in range(1, 10):
            if not np.isfinite(C_ff[i, j]):
                C_ff[i, j] = C_ff[i - 1, j]
    fin = np.isfinite(C)
    last_valid = C.shape[0] - 1 - np.argmax(fin[::-1], axis=0)
    return C, C_ff, last_valid


def test_forward_returns_keep_delisted_at_last_price(bt):
    C, C_ff, lv = _panel()
    fr = bt.forward_returns(C, C_ff, lv, idx=0, h=7)
    # A: normal
    assert fr["drop"][0] == pytest.approx(C[7, 0] / 100 - 1)
    assert not fr["gap"][0] and not fr["delisted"][0]
    # B: legacy drop loses the row; last-price keeps it at -40%; stress variant -100%
    assert np.isnan(fr["drop"][1])
    assert fr["last"][1] == pytest.approx(-0.40)
    assert fr["delisted"][1]
    assert fr["d100"][1] == -1.0
    # C: halted at t+h but trades again -> gap, NOT delisted, last traded price used
    assert fr["gap"][2] and not fr["delisted"][2]
    assert fr["last"][2] == pytest.approx(0.05)
    assert fr["d100"][2] == pytest.approx(0.05)


def test_fund_like_filter_excludes_etfs_and_rights(bt):
    for s in ("NIFTYBEES", "GOLDBEES", "LIQUIDBEES", "ADANI-RE", "LLOYDS-RE1"):
        assert bt.is_fund_like(s), s
    for s in ("GENSOL", "COFFEEDAY", "DISHTV"):
        assert not bt.is_fund_like(s), s


def test_live_weights_come_from_production(bt):
    from utils.stock_rating import PILLAR_WEIGHTS as PW

    specs = bt.build_weight_specs()
    tot = sum(PW.values())
    expected = [PW[k] / tot for k in ("cycle", "trend", "business", "setup", "valuation")]
    assert specs["W7_LIVE"] == pytest.approx(expected)
    for name, w in specs.items():
        assert sum(w) == pytest.approx(1.0), name


def test_committed_summary_matches_shipped_weights_and_horizons(bt):
    """The committed evidence must cover every horizon and the weights production ships."""
    path = os.path.join(ROOT, "research", "stock_rating_backtest_summary.json")
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    prov = d["provenance"]
    assert set(prov["horizons"]) == {"1M", "3M", "6M", "12M"}
    assert set(prov["return_variants"]) == {"drop", "last", "d100"}
    assert prov["inputs_sha256_16"]["data/fundamentals_annual.csv"]
    assert prov["weights"]["W7_LIVE"] == pytest.approx(list(bt.build_weight_specs()["W7_LIVE"]))
    grid = d["horizon_grid"]["all"]
    for col in ("p_cyc", "p_trd", "p_biz", "p_set", "p_val", "W7_LIVE__CAP_NONE"):
        for hn in ("1M", "3M", "6M", "12M"):
            assert set(grid[col][hn]) == {"drop", "last", "d100"}
    assert d["survivorship"]["universe"] == "full"
