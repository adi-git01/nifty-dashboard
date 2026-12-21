"""
Tests for utils/simba.py (Ghoomega / Machayega / Bachayega port of GMB_Suite_Reconstruction.pine).

    python -m pytest -q test_simba.py
"""
import numpy as np
import pandas as pd
import pytest

from utils import simba


def _bars(breakout=True, n=300, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end="2026-11-06", periods=n)          # ends on a Friday
    base = 100 + rng.normal(0, 1.2, n - 100).cumsum() * 0.15   # Stage 1: flat, noisy
    turn = np.linspace(base[-1], base[-1] * 1.18, 84) + rng.normal(0, 0.6, 84)
    tight = np.full(15, turn[-1]) + rng.normal(0, 0.5, 15)
    last = tight[-1] * (1.07 if breakout else 0.995)
    c = pd.Series(np.r_[base, turn, tight, [last]], idx)
    h, l, o = c * 1.01, c * 0.99, c.shift(1).fillna(c)
    v = pd.Series(1e6, idx)
    v.iloc[-26:-1] = 6e5
    if breakout:
        h.iloc[-1], l.iloc[-1], o.iloc[-1] = last * 1.002, tight[-1] * 1.004, tight[-1] * 1.005
        v.iloc[-1] = 3.5e6
    return pd.DataFrame({"Open": o, "High": h, "Low": l, "Close": c, "Volume": v}), \
        pd.Series(np.linspace(100, 104, n), idx)


def test_stage2_breakout_fires_ghoomega_machayega_and_si():
    df, bench = _bars()
    s = simba.chart_signals(df, bench)
    assert s["simba_g_bits"] == "1111111" and s["simba_g"]
    assert s["simba_m_bits"] == "11111" and s["simba_m"] and s["simba_m_since"] == 0
    assert s["simba_si_since"] == 0 and s["simba_mtf"] == 3
    assert s["simba_stage"] == 2 and s["simba_good_wc"] is True     # Friday close above the pivot
    assert s["simba_vol_x_m"] >= 3 and s["simba_dryup"]


def test_no_breakout_no_machayega():
    df, bench = _bars(breakout=False)
    s = simba.chart_signals(df, bench)
    assert not s["simba_m"] and np.isnan(s["simba_m_since"]) and np.isnan(s["simba_si_since"])


def test_falling_stock_is_stage4_with_breach_caution():
    idx = pd.bdate_range(end="2026-11-06", periods=300)
    c = pd.Series(np.linspace(200, 100, 300), idx)
    df = pd.DataFrame({"Open": c, "High": c * 1.01, "Low": c * 0.99, "Close": c, "Volume": 1e6})
    s = simba.chart_signals(df, pd.Series(100.0, idx))
    assert s["simba_stage"] == 4 and s["simba_caution"] == 3 and not s["simba_g"]


def test_short_history_returns_only_bar_count():
    df, bench = _bars()
    assert simba.chart_signals(df.tail(100), bench) == {"simba_bars": 100}


def test_weekly_rsi_uses_last_completed_week():
    idx = pd.bdate_range("2026-01-01", periods=200)
    c = pd.Series(np.linspace(100, 200, 200), idx)
    w = simba._htf_rsi(c, "W-FRI")
    # every bar of the same week sees the same (previous-week) value
    wk = idx.to_period("W-FRI")
    assert w.groupby(wk).nunique().max() == 1


def test_fundamentals_yoy_matches_by_date_and_ignores_shareholding_rows(tmp_path):
    (tmp_path / "data").mkdir()
    q = [("X.NS", "sales", "2025-06-30", 100), ("X.NS", "np", "2025-06-30", 10),
         ("X.NS", "sales", "2025-09-30", 100), ("X.NS", "np", "2025-09-30", 10),
         ("X.NS", "sales", "2025-12-31", 110), ("X.NS", "np", "2025-12-31", 12),
         ("X.NS", "sales", "2026-03-31", 115), ("X.NS", "np", "2026-03-31", 14),
         ("X.NS", "sales", "2026-06-30", 130), ("X.NS", "np", "2026-06-30", 20),   # +30% sales, +100% profit
         ("X.NS", "promoters", "2026-09-30", 65)]                                  # a quarter ahead
    pd.DataFrame(q, columns=["ticker", "field", "period", "value"]).to_csv(
        tmp_path / "data" / "fundamentals_quarterly.csv.gz", index=False)
    F = simba.fundamentals(root=str(tmp_path), stale_days=10_000).set_index("ticker")
    r = F.loc["X.NS"]
    assert r["quarter"] == "Jun 2026" and r["sales_g"] == 30.0 and r["np_g"] == 100.0
    assert r["er_oplev"] and r["er"] and r["promoters"] == 65


def test_regime_classification():
    idx = pd.bdate_range(end="2026-11-06", periods=400)
    up = pd.DataFrame({"Close": np.linspace(20000, 26000, 400)}, index=idx)
    assert simba.market_regime(up, 60)["regime"] == "NORMAL BULL"
    down = pd.DataFrame({"Close": np.linspace(26000, 20000, 400)}, index=idx)
    assert simba.market_regime(down, 30)["regime"] == "BEAR CONTRACTION"
    assert simba.market_regime(down, 15)["regime"] == "WASHOUT"
    r = simba.market_regime(up, 60)
    assert 1 <= r["risk_scale"] <= 10 and r["holdings"][0] <= r["holdings"][1]


def test_score_table_grades_and_gates():
    df, bench = _bars()
    s = simba.chart_signals(df, bench)
    snap = pd.DataFrame([{**s, "ticker": "X.NS", "name": "X", "currentPrice": float(df.Close.iloc[-1]),
                          "averageVolume": 1e6, "return_6m": 30.0, "pe": 20, "sector": "A"},
                         {**s, "ticker": "Y.NS", "name": "Y", "currentPrice": float(df.Close.iloc[-1]),
                          "averageVolume": 10, "return_6m": 5.0, "pe": 20, "sector": "A"}])
    fund = pd.DataFrame([{"ticker": "X.NS", "er": True, "er_oplev": True, "roce": 25, "opm_cv": 0.1,
                          "promoters": 70, "de": 0.2, "cfo_ebitda": 0.9}])
    S = simba.score_table(snap, {"regime": "NORMAL BULL"}, fund, {"X.NS": "LEADING"}).set_index("ticker")
    # X: top-down 20 + Ghoomega 14+3(RS) + Machayega 12+3+2+2 + quality 12+4+4+4 + float 4 + MTF 5 = 89
    assert S.at["X.NS", "score"] == 89 and S.at["X.NS", "grade"] == "A+" and S.at["X.NS", "gates"] == ""
    assert "liquidity" in S.at["Y.NS", "gates"] and S.at["Y.NS", "grade"].endswith("(gated)")


# ---------------------------------------------------------------- search + agreement log
def test_search_matches_name_or_ticker_any_term():
    from utils.ui_search import match
    d = pd.DataFrame({"name": ["Cummins India", "Hindustan Copper", "Tata Motors"],
                      "ticker": ["CUMMINSIND.NS", "HINDCOPPER.NS", "TATAMOTORS.NS"]})
    assert match(d, "cummins, hindcopper").ticker.tolist() == ["CUMMINSIND.NS", "HINDCOPPER.NS"]
    assert match(d, "TATA").ticker.tolist() == ["TATAMOTORS.NS"] and len(match(d, "")) == 3


def test_agreement_log_adds_once_tracks_return_and_reentry(tmp_path, monkeypatch):
    from utils import consensus
    monkeypatch.setattr(consensus, "LOG_FILE", str(tmp_path / "log.csv"))
    snap = lambda px, a_buy=True: pd.DataFrame({
        "ticker": ["A.NS", "B.NS", "C.NS"], "name": ["A", "B", "C"], "currentPrice": px,
        "dna_signal": ["BUY" if a_buy else "HOLD", "BUY", "HOLD"], "fx_action": ["BUY NOW", "WATCH", "BUY NOW"]})
    d1, d2, d3 = pd.Timestamp("2026-11-09"), pd.Timestamp("2026-11-10"), pd.Timestamp("2026-12-10")
    log, new = consensus.update_log(snap([100, 50, 10]), d1, nifty_close=25000)
    assert new.ticker.tolist() == ["A.NS"] and log.loc[log.ticker == "A.NS", "votes"].iloc[0] == 2   # no SIMBA data
    log, new = consensus.update_log(snap([110, 50, 10], a_buy=False), d2, nifty_close=25250)
    r = log.set_index("ticker").loc["A.NS"]
    assert len(new) == 0 and len(log) == 1
    assert round(r.return_pct, 1) == 10.0 and round(r.excess_pct, 1) == 9.0 and not r.active and r.max_votes == 2
    log, new = consensus.update_log(snap([120, 50, 10]), d3, nifty_close=25250)   # back after a month: new row
    assert len(log) == 2 and new.signal_price.iloc[0] == 120
    assert consensus.summary(log).stocks.sum() == 2


# ---------------------------------------------------------------- SIMBA v2 + Books + X-Ray + MCP
def test_simba_v2_gcore_ignores_g1_g7_and_dist_days():
    assert simba.g_core_from_bits("0111110") is True          # G2-G6 pass, G1=0 & G7=0
    assert simba.g_core_from_bits("1111011") is False         # G5 fails
    assert simba.caution_v2(1, 60.0, 5.0) == 0                # dist_days >= 4 ignored
    assert simba.caution_v2(0, 45.0, 5.0) == 2                # W-RSI < 50 warns
    assert simba.caution_v2(0, 60.0, -2.0) == 2               # MRS < 0 warns
    assert simba.caution_v2(3, 60.0, 5.0) == 3                # L3 stage breach exits


def test_score_table_v2_vcp_bimodal_and_mach_suppression():
    base_row = {
        "ticker": "A.NS", "name": "A", "currentPrice": 500.0, "averageVolume": 1e6,
        "return_6m": 30.0, "pe": 20.0, "sector": "X", "simba_full": True,
        "simba_stage": 2, "simba_g": False, "simba_g_bits": "0111110", "simba_g_since": np.nan,
        "simba_m": False, "simba_m_bits": "00000", "simba_m_since": 3.0, "simba_vol_x_m": 3.5,
        "simba_dryup": True, "simba_vcp": True, "simba_mtf": 3, "simba_mrs": 12.0,
        "simba_rsi_d": 65.0, "simba_rsi_w": 68.0, "simba_rsi_m": 60.0, "simba_caution": 1,
        "simba_dist_days": 5, "simba_ext": False, "simba_ext_ma150": 35.0, "simba_base_low": 400.0,
    }
    trap_row = {
        **base_row, "ticker": "B.NS", "name": "B", "simba_stage": 4, "simba_g_bits": "0000000",
        "simba_mtf": 1, "simba_mrs": -8.0, "simba_caution": 3, "simba_rsi_w": 40.0,
    }
    fund = pd.DataFrame([
        {"ticker": "A.NS", "er": True, "er_oplev": True, "roce": 25, "opm_cv": 0.1, "promoters": 65, "de": 0.1, "cfo_ebitda": 0.9},
        {"ticker": "B.NS", "er": False, "roce": 10, "opm_cv": 0.4, "promoters": 40, "de": 0.2, "cfo_ebitda": 0.8},
    ])
    S = simba.score_table_v2(pd.DataFrame([base_row, trap_row]), {"regime": "NORMAL BULL"}, fund, {"A.NS": "LEADING"}).set_index("ticker")
    # A passes cleanly despite G1=0, G7=0 (ext 35%), dist_days=5, stop=20%
    assert S.at["A.NS", "g_core"] is True or bool(S.at["A.NS", "g_core"]) is True
    assert bool(S.at["A.NS", "vcp_s2_mtf3"]) is True
    assert S.at["A.NS", "caution_v2"] == 0
    assert S.at["A.NS", "gates"] == ""
    assert S.at["A.NS", "pts_trend"] == 24                    # 16 (G-Core) + 6 (VCP+S2+MTF3) + 2 (MRS>0)
    assert S.at["A.NS", "pts_mtf"] == 18
    assert S.at["A.NS", "pts_machayega"] == 13
    # B is blocked as VCP+Stage-4 trap + Stage-4 + Caution L3, and Mach suppressed
    assert bool(S.at["B.NS", "vcp_s4_trap"]) is True
    assert S.at["B.NS", "pts_machayega"] == 0
    assert "Stage-4" in S.at["B.NS", "gates"] and "VCP + Stage-4 trap" in S.at["B.NS", "gates"]
    assert "Caution v2 L3" in S.at["B.NS", "gates"]


def test_simba_books_rebalance_and_cost(tmp_path):
    from utils import simba_books as sb
    day = pd.DataFrame([
        {
            "date": "2026-01-01", "sym": f"S{i}", "px": 100.0, "ghoo": 1 if i < 3 else 0,
            "g_since": 0.0 if i < 3 else np.nan, "g_core": 1, "sb_stage": 2, "mtf": 3,
            "vcp": 1 if i == 0 else 0, "dry_up": 1, "mrs": 10.0, "mrs_cross": 1,
            "m_since": 2.0, "ext150": 10.0, "ext_rsi": 0, "stop_pct": 8.0, "sb_cau": 0,
            "rsi_w": 65.0, "rs63_pp": float(20 - i),
        }
        for i in range(20)
    ])
    c1, c2 = sb.score_candidates_from_panel_day(day)
    assert len(c1) == 3 and len(c2) == 20
    trades = []
    pmap = {f"S{i}": 100.0 for i in range(20)}
    h2, cash2 = sb._rebalance_book("v2_backtested", "2026-01-01", {}, sb.INIT_CAP, pmap, c2, trades)
    assert len(h2) == sb.MAX_SLOTS
    assert cash2 < 1000.0                                     # fully invested after costs
    nav2, _ = sb._book_nav(h2, cash2)
    assert nav2 < sb.INIT_CAP                                 # 20 bps entry cost deducted


def test_simba_flags_in_xray_and_mcp_helper():
    from utils import stock_report_xray as xr, agent_tools as at
    row_df = pd.DataFrame([{
        "ticker": "DEMO.NS", "name": "Demo", "simba_stage": 2, "simba_g": False,
        "simba_g_bits": "0111110", "simba_m_bits": "11111", "simba_m_since": 2.0,
        "simba_si_since": 2.0, "simba_mtf": 3, "simba_rsi_d": 64.0, "simba_rsi_w": 62.0,
        "simba_rsi_m": 58.0, "simba_vcp": True, "simba_dryup": True, "simba_mrs": 9.5,
        "simba_mrs_cross": True, "simba_ext_ma150": 18.0, "simba_dist_days": 5,
        "simba_caution": 1, "simba_trail": 25,
    }])
    xray = xr.build_scanner_xray("DEMO", row_df, {"price": 100, "tech": {}, "plan": {}}, {}, root=".")
    engines = [h["Engine / Scanner"] for h in xray["bullish"]]
    assert any("G-Core" in e for e in engines)
    assert any("VCP + Stage-2 + MTF 3/3" in e for e in engines)
    sf = at._dossier_simba_flags(row_df.iloc[0], "DEMO", root=".")
    assert sf["simba_g_core"] is True and sf["simba_vcp_s2_mtf3"] is True and sf["simba_caution_v2"] == 0
