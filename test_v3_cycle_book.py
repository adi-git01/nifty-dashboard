"""Tests for fixed cycle_pulse.py (real delivery & multi-month clamp) and Frozen V3-Cycle Mock Book."""
from __future__ import annotations

import glob
import os
import pandas as pd
import numpy as np

from utils import cycle_pulse as cp
from utils import v3_cycle_book as vc

REPO = os.path.dirname(os.path.abspath(__file__))


def test_cycle_pulse_real_delivery_and_persistence_clamp():
    files = sorted(glob.glob(os.path.join(REPO, "data", "cache", "market_master_*.parquet")))
    assert files
    mm = pd.read_parquet(files[-1])
    pulse, meta = cp.compute_cycle_pulse(mm, root=REPO)
    assert not pulse.empty
    # Real NSE delivery accumulation must be populated (not flat 0.0!)
    assert (pulse["signed_dacc"] != 0.0).sum() >= 30
    # True persistence check recorded in meta
    assert "rot_6m" in meta
    assert 20.0 <= float(meta["throttle_pct"]) <= 100.0
    if meta["rot_6m"] < 4:
        assert meta["regime"] != "CHRONIC_BEAR_CLAMP"


def test_oneil_sector_hysteresis_and_hard_exit():
    pulse = pd.DataFrame([
        {"industry": "Defense", "n_liq": 10, "v3_state": "CLEAN_STAGE2", "v3_rank": 1},
        {"industry": "Banks", "n_liq": 20, "v3_state": "CLEAN_STAGE2", "v3_rank": 2},
        {"industry": "Pharma", "n_liq": 30, "v3_state": "CLEAN_STAGE2", "v3_rank": 3},
        {"industry": "AutoComp", "n_liq": 20, "v3_state": "CLEAN_STAGE2", "v3_rank": 4},
        {"industry": "Dairy", "n_liq": 5, "v3_state": "CLEAN_STAGE2", "v3_rank": 5},
        {"industry": "CapMkts", "n_liq": 15, "v3_state": "CLEAN_STAGE2", "v3_rank": 8},
        {"industry": "Steel", "n_liq": 15, "v3_state": "HARD_EXIT", "v3_rank": pd.NA},
    ])
    # Held: CapMkts (#8 <= 10, clean -> KEEP!), Steel (HARD_EXIT -> DROP!)
    chosen = vc._select_sectors_with_hysteresis(["CapMkts", "Steel"], pulse)
    assert len(chosen) == 5
    assert "CapMkts" in chosen       # preserved by Hold-10 hysteresis
    assert "Steel" not in chosen     # evicted immediately on HARD_EXIT
    assert "Defense" in chosen and "Banks" in chosen


def test_v3_cycle_book_day0_and_idempotency(tmp_path, monkeypatch):
    # Build synthetic 260-day panel across 6 sectors x 5 stocks so we test Day-0 -> Day-1 Open fill & idempotency fast
    rng = np.random.default_rng(42)
    T = 260
    dates = pd.bdate_range("2025-12-01", periods=T)
    secs = ["Aerospace & Defense", "Banks", "Healthcare Services", "Auto Components", "Capital Markets", "Ferrous Metals"]
    syms = []
    fake_map = {}
    for si, sec in enumerate(secs):
        for k in range(5):
            sym = f"S{si}K{k}"
            syms.append(sym)
            fake_map[sym + ".NS"] = sec
    N = len(syms)

    # First 5 sectors trend up smoothly; 6th sector (Ferrous) trends down
    C = np.zeros((T, N))
    O = np.zeros((T, N))
    V = np.full((T, N), 5e5)
    for j in range(N):
        drift = 0.0022 if j < 25 else -0.0025
        rets = rng.normal(drift, 0.015, size=T)
        px = 200.0 * np.cumprod(1.0 + rets)
        C[:, j] = px
        O[:, j] = px * 1.001

    panel = {
        "dates": dates,
        "symbols": syms,
        "O": O, "H": C * 1.01, "L": C * 0.99, "C": C, "RC": C, "V": V,
        "TURN": (C * V) / 1e7,
        "IS_EQ": np.ones((T, N), dtype=np.int8),
        "UC": np.zeros((T, N), dtype=np.int8),
        "LC": np.zeros((T, N), dtype=np.int8),
        "SPLIT_FAC": np.ones((T, N)),
        "vix": np.full(T, 15.0),
        "nifty50": 24000.0 * np.cumprod(1.0 + rng.normal(0.0003, 0.006, size=T)),
        "nifty500": 22000.0 * np.cumprod(1.0 + rng.normal(0.0003, 0.006, size=T)),
        "surveillance": {},
    }

    monkeypatch.setattr(vc, "SUB_INDUSTRY_MAP", fake_map)
    monkeypatch.setattr(vc, "INCEPTION_SIGNAL_DATE", str(dates[-2])[:10])

    # Day 0: slice up to T-1 (signals generated, orders queued for Day 1 Open)
    p0 = {k: (v[:-1] if isinstance(v, (np.ndarray, pd.DatetimeIndex)) and len(v) == T else v) for k, v in panel.items()}
    s0 = vc.update_forward_cycle_book(root=str(tmp_path), panel=p0)
    assert s0["sessions_live"] == 0
    assert s0["cycle_stock_nav"] == vc.INITIAL_CAPITAL
    assert len(s0["active_sectors"]) == 5
    assert "Ferrous Metals" not in s0["active_sectors"]
    assert len(s0["action_queue"]) > 0

    # Day 1: execute queued orders at Open[T-1]
    s1 = vc.update_forward_cycle_book(root=str(tmp_path), panel=panel)
    assert s1["sessions_live"] == 1
    assert s1["holdings_count"] > 0
    assert len(s1["action_queue"]) == 0
    tr = pd.read_csv(os.path.join(tmp_path, vc.TRADE_LOG_FILE))
    assert len(tr) == s1["holdings_count"]

    # Idempotent rerun on same Day 1 must not duplicate trades or change NAV
    s1_again = vc.update_forward_cycle_book(root=str(tmp_path), panel=panel)
    assert s1_again["cycle_stock_nav"] == s1["cycle_stock_nav"]
    tr2 = pd.read_csv(os.path.join(tmp_path, vc.TRADE_LOG_FILE))
    assert len(tr2) == len(tr)


def test_v3_cycle_book_wired_into_eod_ui_and_health():
    from scripts import eod_pipeline
    from utils import industry_board_view

    assert "v3_cycle_book" in eod_pipeline.STEPS
    assert callable(industry_board_view._render_v3_cycle_book)
    with open(os.path.join(REPO, "scripts", "health_check.py"), "r", encoding="utf-8") as fh:
        hc_src = fh.read()
    assert "v3_cycle_snapshot.json" in hc_src
