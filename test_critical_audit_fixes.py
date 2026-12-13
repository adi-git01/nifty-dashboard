"""Regression tests for critical systems audit fixes:
1. squeeze_release computes sq_volx / sq_anchor / sq_held and breakout_log heals missing fields.
2. cycle_pulse NaN-safe b50/b200 (young IPOs not counted as below 200DMA) & T4_THIN excluded from v3_rank.
3. regime_manager classify_regime RECOVERY override & clean BEAR condition.
"""
import numpy as np
import pandas as pd

from utils import breakout_tags, breakout_log, cycle_pulse, regime_manager


def _make_squeeze_bars(n: int = 260) -> pd.DataFrame:
    """Synthetic OHLCV with tight Bollinger squeeze followed by a high-volume upside release."""
    idx = pd.bdate_range("2025-01-01", periods=n)
    rng = np.random.default_rng(42)
    # Earlier volatile phase so recent band width sits below 20th percentile
    close = np.empty(n, dtype=float)
    close[:200] = 100.0 + np.sin(np.linspace(0, 12 * np.pi, 200)) * 12.0 + rng.normal(0, 1.0, 200)
    # Tight 55-bar coil
    close[200:256] = 105.0 + rng.normal(0, 0.25, 56)
    # Sharp breakout release on bar 256 (3 sessions ago), holding above low afterwards
    close[256] = 112.0
    close[257] = 113.5
    close[258] = 114.0
    close[259] = 115.0

    high = close * 1.01
    low = close * 0.99
    low[256] = 109.0
    high[256] = 112.5
    vol = np.full(n, 1_000_000.0)
    vol[256] = 5_000_000.0  # 5x median volume, Rs 56 Cr turnover, CLV ~0.86 -> volume anchor
    return pd.DataFrame({"Open": close, "High": high, "Low": low, "Close": close, "Volume": vol}, index=idx)


def test_squeeze_release_computes_volx_anchor_held():
    df = _make_squeeze_bars()
    res = breakout_tags.squeeze_release(df)
    assert res["sq_days"] == 3
    assert np.isfinite(res["sq_volx"]) and res["sq_volx"] >= 4.5
    assert res["sq_anchor"] is True
    assert res["sq_held"] is True

    # If a later close breaks below the release day's low, sq_held flips False
    df_fail = df.copy()
    df_fail.iloc[-1, df_fail.columns.get_loc("Close")] = 106.0
    res_fail = breakout_tags.squeeze_release(df_fail)
    assert res_fail["sq_held"] is False


def test_breakout_log_heals_missing_size_tier_and_volx(tmp_path, monkeypatch):
    log_file = tmp_path / "breakout_log.csv"
    monkeypatch.setattr(breakout_log, "LOG_FILE", str(log_file))

    # Seed legacy log row with NaN size_tier and vol_x
    seed = pd.DataFrame([{
        "breakout_date": "2026-12-03",
        "first_seen": "2026-12-03",
        "ticker": "TESTCO.NS",
        "name": "Test Co",
        "kind": "squeeze release",
        "momentum": False,
        "mom_rank": 60.0,
        "gate1": False,
        "size_tier": np.nan,
        "ind_score": np.nan,
        "vol_x": np.nan,
        "anchor": False,
        "held": True,
        "loss_maker": False,
        "absorption": False,
        "signal_price": 100.0,
        "current_price": 100.0,
        "return_pct": 0.0,
        "last_seen": "2026-12-03",
        "sessions_since": 0,
    }])
    seed.to_csv(log_file, index=False)

    # Snapshot carries marketCap (gives size_tier) and sq_volx/sq_anchor
    snap_df = pd.DataFrame([{
        "ticker": "TESTCO.NS",
        "name": "Test Co",
        "currentPrice": 105.0,
        "price": 105.0,
        "marketCap": 5e10,
        "return_6m": 25.0,
        "fiftyDayAverage": 95.0,
        "twoHundredDayAverage": 90.0,
        "dist_52w": -5.0,
        "sq_days": 1,
        "sq_volx": 3.4,
        "sq_anchor": True,
        "sq_held": True,
    }])
    log, _ = breakout_log.update_log(snap_df, pd.Timestamp("2026-12-04"), save=True)
    row = log[log["ticker"] == "TESTCO.NS"].iloc[0]
    assert row["size_tier"] == "Large"
    assert abs(float(row["vol_x"]) - 3.4) < 1e-6
    assert bool(row["anchor"]) is True


def test_cycle_pulse_nan_safe_breadth_and_excludes_t4_thin(tmp_path):
    # Build synthetic master df with one T1_CYCLE_TIMER (Banks) and one T4_THIN (IT - Hardware)
    from utils.nifty1000_list import SUB_INDUSTRY_MAP
    bank_tks = [k for k, v in SUB_INDUSTRY_MAP.items() if v == "Banks"][:6]
    hw_tks = [k for k, v in SUB_INDUSTRY_MAP.items() if v == "IT - Hardware"][:4]
    assert len(bank_tks) == 6
    rows = []
    # 4 banks above 200DMA + 2 young IPO banks with NaN 200DMA -> b200 must be 100%, NOT 66.7%
    for i, tk in enumerate(bank_tks):
        rows.append({
            "ticker": tk,
            "currentPrice": 120.0,
            "fiftyDayAverage": 110.0,
            "twoHundredDayAverage": np.nan if i >= 4 else 100.0,
            "rs_3m": 5.0,
            "comp_rs": 8.0,
            "deliv_pct": 60.0,
            "bar_date": "2026-12-04",
        })
    for tk in hw_tks:
        rows.append({
            "ticker": tk,
            "currentPrice": 150.0,
            "fiftyDayAverage": 120.0,
            "twoHundredDayAverage": 100.0,
            "rs_3m": 20.0,
            "comp_rs": 25.0,
            "deliv_pct": 65.0,
            "bar_date": "2026-12-04",
        })
    pulse, _ = cycle_pulse.compute_cycle_pulse(pd.DataFrame(rows), root=str(tmp_path))
    b_row = pulse[pulse["industry"] == "Banks"].iloc[0]
    assert abs(float(b_row["b200"]) - 100.0) < 1e-6
    assert pd.notna(b_row["v3_rank"])
    if len(hw_tks) >= 4:
        hw_row = pulse[pulse["industry"] == "IT - Hardware"].iloc[0]
        assert hw_row["v3_tier"] == "T4_THIN"
        assert pd.isna(hw_row["v3_rank"])


def test_regime_recovery_override_and_bear_threshold():
    # >5% below 200DMA is BEAR without recovery, RECOVERY with recovery active
    assert regime_manager.classify_regime(18000, 20000, 22000) == "BEAR"
    assert regime_manager.classify_regime(18000, 20000, 22000, recovery={"active": True}) == "RECOVERY"
    # CRISIS (-30% DD) is NEVER overridden by recovery
    assert regime_manager.classify_regime(14000, 20000, 22000, recovery={"active": True}) == "CRISIS"
