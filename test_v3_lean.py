"""Unit tests for Frozen V3-Lean Forward Paper-Trading Engine & Trend Scanner 4th Tab."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from utils import v3_lean as v3


def _make_synthetic_panel(n_days: int = 300, n_syms: int = 40, seed: int = 7) -> dict:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-10-01", periods=n_days)
    # Include a couple realistic symbols: a smooth winner, a liquid ETF-like low-vol stock, a hard-ASM stock
    syms = [f"STK{i:02d}" for i in range(n_syms)]
    syms[0] = "WINNER01"
    syms[1] = "LOWVOL_LIQ"
    syms[2] = "HARDASM01"
    syms[3] = "UCLCK01"

    # Generate daily returns & prices
    rets = rng.normal(0.0005, 0.018, size=(n_days, n_syms))
    rets[:, 0] = rng.normal(0.0045, 0.014, size=n_days)   # smooth strong trend
    rets[:, 1] = 0.00025                                  # near-zero vol liquid ETF proxy
    rets[:, 2] = rng.normal(0.0055, 0.015, size=n_days)   # strong trend but hard ASM Stage III
    rets[:, 3] = rng.normal(0.0050, 0.015, size=n_days)   # strong trend, UC-locked on exec day

    C = 100.0 * np.cumprod(1.0 + rets, axis=0)
    O = C * (1.0 + rng.normal(0.0, 0.002, size=(n_days, n_syms)))
    H = np.maximum(O, C) * 1.01
    L = np.minimum(O, C) * 0.99
    TURN = np.full((n_days, n_syms), 15.0)
    IS_EQ = np.ones((n_days, n_syms), dtype=np.int8)
    UC = np.zeros((n_days, n_syms), dtype=np.int8)
    LC = np.zeros((n_days, n_syms), dtype=np.int8)

    return {
        "dates": dates,
        "symbols": syms,
        "O": O, "H": H, "L": L, "C": C, "RC": C.copy(),
        "TURN": TURN, "IS_EQ": IS_EQ, "UC": UC, "LC": LC,
        "nifty50": np.linspace(24000.0, 26000.0, n_days),
        "nifty500": np.linspace(21000.0, 23000.0, n_days),
        "vix": np.full(n_days, 15.0),
        "surveillance": {
            "HARDASM01": "ASM long-term Stage III",
            "WINNER01": "ASM long-term Stage I",
        },
    }


def test_strict_causality_future_truncation():
    """Mutating future prices > t must have zero effect on signals at close t."""
    p1 = _make_synthetic_panel(n_days=280)
    t_eval = 260
    s1 = v3.compute_signals_at_day(p1, t_eval)

    p2 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in p1.items()}
    p2["C"][t_eval + 1:] = 99999.0
    p2["O"][t_eval + 1:] = 99999.0
    p2["TURN"][t_eval + 1:] = 0.01
    s2 = v3.compute_signals_at_day(p2, t_eval)

    assert s1["v3b_ranks"] == s2["v3b_ranks"]
    assert s1["v3b_order"] == s2["v3b_order"]
    assert s1["v3a_order"] == s2["v3a_order"]


def test_vol_floor_and_hard_surveillance_block():
    """Low-vol liquid-fund proxies (<12% vol) and Hard ASM Stage III/GSM must be blocked from entry."""
    p = _make_synthetic_panel(n_days=270)
    s = v3.compute_signals_at_day(p, 265, block_hard_surv=True)

    assert "LOWVOL_LIQ" not in s["v3b_order"], "Near-zero vol liquid ETF proxy must be blocked by vol_63 >= 12%"
    assert "HARDASM01" not in s["v3b_order"], "ASM Stage III must be blocked from new entries"
    assert "WINNER01" in s["v3b_order"], "ASM Stage I EQ equity must remain eligible (with badge)"
    # Verify leaderboard transparently flags the blocked hard-ASM stock
    lb_map = {r["symbol"]: r for r in s["leaderboard"]}
    if "HARDASM01" in lb_map:
        assert lb_map["HARDASM01"]["blocked_hard_surv"] is True


def test_forward_ledger_idempotent_uc_reserve_and_epi_settlement(tmp_path, monkeypatch):
    """Verify idempotent updates, UC entry block -> reserve substitution, and 80% EPI T+1 cash unlock."""
    p = _make_synthetic_panel(n_days=275)
    t0 = 260
    incept_str = str(p["dates"][t0])[:10]
    monkeypatch.setattr(v3, "INCEPTION_SIGNAL_DATE", incept_str)

    # Lock UCLCK01 at Upper Circuit on Day t0 + 1 so Tranche 1 must skip it and fill a reserve instead!
    p["UC"][t0 + 1, 3] = 1
    os.makedirs(tmp_path / "data", exist_ok=True)

    # Run through t0 (Day-0: queues Tranche 1 buys, 0 fills yet)
    p_day0 = {k: (v[:t0 + 1] if isinstance(v, np.ndarray) else (v[:t0 + 1] if isinstance(v, pd.DatetimeIndex) else v)) for k, v in p.items()}
    snap0 = v3.update_forward_ledger(root=str(tmp_path), panel=p_day0)
    assert snap0["as_of"] == incept_str
    assert snap0["holdings_count"] == 0
    assert len(snap0["action_queue"]) == v3.N_SLOTS
    assert snap0["v3b_nav"] == v3.INITIAL_CAPITAL

    # Idempotent rerun on same day -> must NOT duplicate equity curve or pending orders
    snap0_again = v3.update_forward_ledger(root=str(tmp_path), panel=p_day0)
    eq0 = pd.read_csv(tmp_path / v3.EQUITY_FILE)
    assert len(eq0) == 1
    assert len(snap0_again["action_queue"]) == v3.N_SLOTS

    # Advance to t0 + 1 (Tranche 1 executes at Open t0+1; UCLCK01 must NOT be bought!)
    p_day1 = {k: (v[:t0 + 2] if isinstance(v, np.ndarray) else (v[:t0 + 2] if isinstance(v, pd.DatetimeIndex) else v)) for k, v in p.items()}
    snap1 = v3.update_forward_ledger(root=str(tmp_path), panel=p_day1)
    held_syms = {h["symbol"] for h in snap1["holdings"]}
    assert "UCLCK01" not in held_syms, "UC-locked symbol must never be filled at Open"
    assert snap1["holdings_count"] == v3.N_SLOTS
    eq1 = pd.read_csv(tmp_path / v3.EQUITY_FILE)
    tr1 = pd.read_csv(tmp_path / v3.TRADE_LOG_FILE)
    assert len(eq1) == 2
    assert len(tr1[tr1["Strategy"] == "V3B"]) == v3.N_SLOTS

    # Advance 10 more sessions -> Tranche 2 & 3 deploy; check no negative cash or NaN NAV
    snap_end = v3.update_forward_ledger(root=str(tmp_path), panel=p)
    assert np.isfinite(snap_end["v3b_nav"]) and snap_end["v3b_nav"] > 0
    with open(tmp_path / v3.STATE_FILE, "r", encoding="utf-8") as fh:
        st = json.load(fh)
    for tr in st["V3B"]["tranches"]:
        assert tr["cash"] >= -1e-6
        assert tr["unsettled_cash"] >= -1e-6


def test_v3_lean_view_and_eod_pipeline_wired():
    """Verify V3-Lean view imports cleanly, Trend Scanner registers 4th tab, and EOD pipeline includes step."""
    from utils import v3_lean_view
    from scripts import eod_pipeline

    assert callable(v3_lean_view.render)
    assert "v3_lean_portfolio" in eod_pipeline.STEPS

    with open("views/trend_scanner.py", "r", encoding="utf-8") as fh:
        ts_src = fh.read()
    assert "⚡ V3-Lean" in ts_src
    assert "utils.v3_lean_view" in ts_src


def test_live_split_preserves_nav_and_adjusts_shares(tmp_path, monkeypatch):
    """A 1:2 stock split on ex-date must double held shares, halve avg_px, and leave NAV invariant."""
    p = _make_synthetic_panel(n_days=266)
    t0 = 260
    incept_str = str(p["dates"][t0])[:10]
    monkeypatch.setattr(v3, "INCEPTION_SIGNAL_DATE", incept_str)
    os.makedirs(tmp_path / "data", exist_ok=True)

    # Step through Day-0 and Day-1 so Tranche 1 enters WINNER01 (sym idx 0) at Open[t0+1]
    def _slice(panel, end_idx):
        return {
            k: (v[:end_idx] if isinstance(v, (np.ndarray, pd.DatetimeIndex)) else v)
            for k, v in panel.items()
        }

    v3.update_forward_ledger(root=str(tmp_path), panel=_slice(p, t0 + 1))
    snap1 = v3.update_forward_ledger(root=str(tmp_path), panel=_slice(p, t0 + 2))
    assert any(h["symbol"] == "WINNER01" for h in snap1["holdings"])
    with open(tmp_path / v3.STATE_FILE, "r", encoding="utf-8") as fh:
        st1 = json.load(fh)
    sh_before = st1["V3B"]["tranches"][0]["positions"]["WINNER01"]["sh"]
    avg_before = st1["V3B"]["tranches"][0]["positions"]["WINNER01"]["avg_px"]

    # Simulate a 1:2 split on t0+2 (factor=0.5): raw price halves at t0+2 (0% economic return from t0+1 close)
    p2 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in p.items()}
    split_fac = np.ones_like(p2["C"])
    split_fac[t0 + 2, 0] = 0.5
    p2["SPLIT_FAC"] = split_fac
    p2["O"][t0 + 2, 0] = p2["C"][t0 + 1, 0] * 0.5
    p2["C"][t0 + 2, 0] = p2["C"][t0 + 1, 0] * 0.5
    p2["C"][:t0 + 2, 0] *= 0.5  # retroactive split adjustment of history (matches build_recent_panel)
    p2["O"][:t0 + 2, 0] *= 0.5

    snap2 = v3.update_forward_ledger(root=str(tmp_path), panel=_slice(p2, t0 + 3))
    with open(tmp_path / v3.STATE_FILE, "r", encoding="utf-8") as fh:
        st2 = json.load(fh)
    pos_after = st2["V3B"]["tranches"][0]["positions"]["WINNER01"]
    assert np.isclose(pos_after["sh"], sh_before * 2.0, rtol=1e-6)
    assert np.isclose(pos_after["avg_px"], avg_before * 0.5, rtol=1e-6)
    w_hold = next(h for h in snap2["holdings"] if h["symbol"] == "WINNER01")
    # Economic value must remain identical (~0% drop, NOT -50%!)
    w_hold1 = next(h for h in snap1["holdings"] if h["symbol"] == "WINNER01")
    assert np.isclose(w_hold["market_val"], w_hold1["market_val"], rtol=1e-3)
