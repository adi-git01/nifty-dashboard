"""Tests for utils/dma50_hugger.py (50-DMA Base Hugger Scanner)."""
import numpy as np
import pandas as pd

from utils import dma50_hugger as dh


def _make_base_series(undercut_200: bool = False, falling: bool = False, wide: bool = False):
    idx = pd.bdate_range("2025-11-01", periods=280)
    if falling:
        c = np.linspace(200.0, 100.0, 280)
        return pd.Series(c, idx), pd.Series(1e5, idx)

    # First 215 bars: steady Stage-2 markup (100 -> 150)
    ramp = np.linspace(100.0, 150.0, 215)
    # Last 65 bars: hug around ~148 with gentle oscillations
    t = np.linspace(0, 5.5 * np.pi, 65)
    amp = 28.0 if wide else 4.0
    base = 148.0 + amp * np.sin(t)
    if undercut_200:
        # Brief shakeout below rising 200-DMA (~132), then reclaim > 50-DMA (~148)
        base[35:43] = [138, 134, 129, 126, 129, 134, 141, 146]
    # End slightly above 50-DMA after dipping below inside last 25 bars
    base[-10:-3] = base[-10:-3] - 4.0
    base[-3:] = [149.0, 150.5, 152.0]
    c = np.concatenate([ramp, base])
    v = np.full(280, 1e5)
    v[-20:] = 7e4
    return pd.Series(c, idx), pd.Series(v, idx)


def test_shakeout_and_reclaim_classified():
    c, v = _make_base_series(undercut_200=True)
    res = dh.classify_hugger_bars(c, v)
    assert res is not None
    assert res["pattern"] == "💎 Shakeout + Reclaim"
    assert res["undercut_200"] is True
    assert res["reclaiming"] is True
    assert res["hug_5_pct"] >= 50.0


def test_launch_edge_classified():
    c, v = _make_base_series(undercut_200=False)
    res = dh.classify_hugger_bars(c, v)
    assert res is not None
    assert res["pattern"] == "🚀 Launch Edge"
    assert res["undercut_200"] is False
    assert res["reclaiming"] is True
    assert res["slope_200_60d"] >= 2.0


def test_falling_or_wide_box_rejected():
    c_dn, v_dn = _make_base_series(falling=True)
    assert dh.classify_hugger_bars(c_dn, v_dn) is None
    c_wd, v_wd = _make_base_series(wide=True)
    assert dh.classify_hugger_bars(c_wd, v_wd) is None
