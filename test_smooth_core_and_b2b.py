"""Tests for v6.0 Valuation overhaul, Capital-Cycle M&A helpers, Smooth-Leader Core, and Back-to-Back Volume."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def test_capital_cycle_ma_helpers():
    from utils import capital_cycle as cc

    # High-ROE BFSI lifts P/B cap from 5.50 to 7.50
    pb_hi = cc.bfsi_terminal_pb(0.30, 0.105, alpha=0.90, us=False)
    assert pb_hi > 5.50 and pb_hi <= 7.50
    pb_mid = cc.bfsi_terminal_pb(0.16, 0.115, alpha=0.55, us=False)
    assert 0.55 <= pb_mid <= 5.50

    # Implied CAP years increases monotonically with spot P/E
    cap_lo = cc.solve_implied_cap_years(18.0, 0.12, 0.18, 0.25, us=False)
    cap_hi = cc.solve_implied_cap_years(45.0, 0.12, 0.18, 0.25, us=False)
    assert np.isfinite(cap_lo) and np.isfinite(cap_hi)
    assert cap_hi > cap_lo
    assert np.isnan(cc.solve_implied_cap_years(25.0, 0.12, 0.06, 0.20, us=False))

    # Incremental ROIC (3-year ΔNOPAT / ΔIC_op)
    idx = pd.to_datetime(["2022-03-31", "2023-03-31", "2024-03-31", "2025-03-31"])
    a_op = pd.Series([100.0, 120.0, 150.0, 200.0], index=idx)
    a_dep = pd.Series([20.0, 22.0, 25.0, 28.0], index=idx)
    a_book = pd.Series([400.0, 450.0, 520.0, 600.0], index=idx)
    a_borr = pd.Series([100.0, 100.0, 100.0, 100.0], index=idx)
    a_inv = pd.Series([0.0, 0.0, 0.0, 0.0], index=idx)
    iroic = cc.compute_incremental_roic(a_op, a_dep, None, None, a_book, a_borr, a_inv, tax_eff=0.25)
    # ΔNOPAT = ((200-28)-(100-20))*0.75 = 92*0.75 = 69.0; ΔIC = 700-500 = 200 -> 0.345
    assert np.isclose(iroic, 0.345, atol=1e-3)


def test_valuation_v6_spot_mult_and_no_hard_exit_cut():
    from utils import valuation as V

    # Synthetic context mimicking a clean high-ROE compounder in both CLEAN_STAGE2 and HARD_EXIT
    idx_a = pd.to_datetime(["2021-03-31", "2022-03-31", "2023-03-31", "2024-03-31", "2025-03-31"])
    rows_a = []
    for i, dt in enumerate(idx_a):
        s = 1000.0 * (1.16 ** i)
        op = s * 0.22
        np_v = s * 0.14
        rows_a.extend([
            ("SYNTH.NS", "sales", dt, s),
            ("SYNTH.NS", "op", dt, op),
            ("SYNTH.NS", "opm", dt, 22.0),
            ("SYNTH.NS", "np", dt, np_v),
            ("SYNTH.NS", "dep", dt, s * 0.03),
            ("SYNTH.NS", "interest", dt, s * 0.005),
            ("SYNTH.NS", "pbt", dt, op - s * 0.035),
            ("SYNTH.NS", "eq_cap", dt, 100.0),
            ("SYNTH.NS", "reserves", dt, 800.0 * (1.15 ** i)),
            ("SYNTH.NS", "borrowings", dt, 20.0),
            ("SYNTH.NS", "investments", dt, 50.0),
            ("SYNTH.NS", "fixed_assets", dt, 400.0 * (1.10 ** i)),
            ("SYNTH.NS", "cwip", dt, 20.0),
            ("SYNTH.NS", "cfo", dt, np_v * 0.95),
            ("SYNTH.NS", "cfi", dt, -np_v * 0.35),
            ("SYNTH.NS", "roce", dt, 26.0),
            ("SYNTH.NS", "payout", dt, 15.0),
        ])
    A = pd.DataFrame(rows_a, columns=["ticker", "field", "period", "value"])
    q_dts = pd.date_range("2023-06-30", "2025-03-31", freq="QE")
    rows_q = []
    for i, dt in enumerate(q_dts):
        sq = 450.0 * (1.04 ** i)
        rows_q.extend([
            ("SYNTH.NS", "sales", dt, sq),
            ("SYNTH.NS", "op", dt, sq * 0.22),
            ("SYNTH.NS", "opm", dt, 22.0),
            ("SYNTH.NS", "np", dt, sq * 0.14),
            ("SYNTH.NS", "interest", dt, sq * 0.005),
        ])
    Q = pd.DataFrame(rows_q, columns=["ticker", "field", "period", "value"])
    m_dts = pd.date_range("2021-01-01", "2025-06-01", freq="MS")
    M = pd.DataFrame({"SYNTH.NS": np.linspace(40.0, 90.0, len(m_dts))}, index=m_dts)
    F = pd.DataFrame([{
        "ticker": "SYNTH.NS", "name": "Synth Ltd", "sector": "Capital Goods",
        "sector_granular": "Industrial Products", "pe": 32.0, "pb": 6.0,
        "marketCap": 1.2e12, "beta": 1.0,
    }]).set_index("ticker")

    ctx_clean = V.Context(A, Q, M, F, {}, pulse={"Industrial Products": {"state": "CLEAN_STAGE2", "tier": "HIGH", "shield": False}})
    ctx_clean.peer_cagr3 = {"SYNTH.NS": 0.16}
    ctx_clean.peer_mult = pd.DataFrame({"pe": [32.0], "pb": [6.0], "ev_ebitda": [20.0]}, index=["SYNTH.NS"])

    ctx_he = V.Context(A, Q, M, F, {}, pulse={"Industrial Products": {"state": "HARD_EXIT", "tier": "LOW", "shield": True}})
    ctx_he.peer_cagr3 = {"SYNTH.NS": 0.16}
    ctx_he.peer_mult = pd.DataFrame({"pe": [32.0], "pb": [6.0], "ev_ebitda": [20.0]}, index=["SYNTH.NS"])

    r_clean = V.value_stock("SYNTH", ctx_clean, price=90.0, n=2000, knobs=True, as_of="2025-07-15")
    r_he = V.value_stock("SYNTH", ctx_he, price=90.0, n=2000, knobs=True, as_of="2025-07-15")
    assert r_clean["status"] == "OK" and r_he["status"] == "OK"
    assert r_clean["valuation_mode"] == "RICH_HORIZON_GIVEBACK_V62"
    # Base multiple uses OOS half give-back m0 * (E0/E_base)^0.5 (NOT slashed by HARD_EXIT!)
    gb = r_clean["multiple"]["giveback_mult"]
    assert 0.5 <= gb <= 1.5
    assert np.isclose(r_clean["multiple"]["base"], r_clean["multiple"]["spot"] * gb, rtol=0.02)
    assert np.isclose(r_he["multiple"]["base"], r_clean["multiple"]["base"], rtol=0.01)
    assert np.isclose(r_he["multiple"]["historical_anchor"], r_clean["multiple"]["historical_anchor"], rtol=0.01)
    assert "business_path" in r_clean and len(r_clean["business_path"]["base"]) == 3
    row = V.summary_row(r_clean)
    for col in ("rating", "p10", "p50", "p90", "cmp_pct", "grid", "hist_base_mult", "implied_cap_yrs", "iroic_3y", "cyclical_peak_guard"):
        assert col in row


def test_valuation_v6_auto_cyclical_and_peak_guard():
    from utils import valuation as V

    def _run_case(opms, nps, roce_val: float = 14.0):
        idx_a = pd.to_datetime(["2021-03-31", "2022-03-31", "2023-03-31", "2024-03-31", "2025-03-31"])
        rows_a = []
        for dt, om, npv in zip(idx_a, opms, nps):
            s = 2000.0
            rows_a.extend([
                ("CYC.NS", "sales", dt, s),
                ("CYC.NS", "op", dt, s * om / 100.0),
                ("CYC.NS", "opm", dt, om),
                ("CYC.NS", "np", dt, npv),
                ("CYC.NS", "dep", dt, 60.0),
                ("CYC.NS", "interest", dt, 15.0),
                ("CYC.NS", "pbt", dt, s * om / 100.0 - 75.0),
                ("CYC.NS", "eq_cap", dt, 100.0),
                ("CYC.NS", "reserves", dt, 900.0),
                ("CYC.NS", "borrowings", dt, 50.0),
                ("CYC.NS", "investments", dt, 0.0),
                ("CYC.NS", "cfo", dt, 200.0),
                ("CYC.NS", "cfi", dt, -50.0),
                ("CYC.NS", "roce", dt, roce_val),
                ("CYC.NS", "payout", dt, 10.0),
            ])
        A = pd.DataFrame(rows_a, columns=["ticker", "field", "period", "value"])
        q_dts = pd.date_range("2023-06-30", "2025-03-31", freq="QE")
        rows_q = []
        for dt in q_dts:
            rows_q.extend([
                ("CYC.NS", "sales", dt, 500.0),
                ("CYC.NS", "op", dt, 140.0),
                ("CYC.NS", "opm", dt, 28.0),
                ("CYC.NS", "np", dt, 90.0),
                ("CYC.NS", "interest", dt, 4.0),
            ])
        Q = pd.DataFrame(rows_q, columns=["ticker", "field", "period", "value"])
        m_dts = pd.date_range("2021-01-01", "2025-06-01", freq="MS")
        M = pd.DataFrame({"CYC.NS": np.full(len(m_dts), 120.0)}, index=m_dts)
        F = pd.DataFrame([
            {"ticker": "CYC.NS", "name": "Cyc Chem", "sector": "Chemicals", "sector_granular": "Chemicals", "pe": 30.0, "pb": 3.0, "marketCap": 1e11, "beta": 1.1},
            {"ticker": "P1.NS", "name": "P1", "sector": "Chemicals", "sector_granular": "Chemicals", "pe": 12.0, "pb": 2.0, "marketCap": 1e11, "beta": 1.1},
            {"ticker": "P2.NS", "name": "P2", "sector": "Chemicals", "sector_granular": "Chemicals", "pe": 14.0, "pb": 2.2, "marketCap": 1e11, "beta": 1.1},
            {"ticker": "P3.NS", "name": "P3", "sector": "Chemicals", "sector_granular": "Chemicals", "pe": 13.0, "pb": 2.1, "marketCap": 1e11, "beta": 1.1},
        ]).set_index("ticker")
        ctx = V.Context(A, Q, M, F, {})
        ctx.peer_mult = pd.DataFrame({"pe": [30.0, 12.0, 14.0, 13.0], "pb": [3.0, 2.0, 2.2, 2.1]}, index=F.index)
        return V.value_stock("CYC", ctx, price=120.0, n=1000, knobs=False, as_of="2025-07-15")

    # (a) Pure upward margin expander (zero down-years, like MANORAMA) stays INDUSTRIAL!
    res_up = _run_case([10.0, 14.0, 18.0, 22.0, 28.0], [120.0, 170.0, 230.0, 290.0, 360.0])
    assert res_up["status"] == "OK"
    assert res_up["identity"] == "INDUSTRIAL"
    assert not res_up.get("auto_cyclical")

    # (b) True boom-bust cyclical (prior margin & PAT crash, ROCE < 20%) auto-classifies COMMODITY + peak watch badge
    res_cyc = _run_case([24.0, 12.0, 10.0, 14.0, 28.0], [300.0, 140.0, 110.0, 160.0, 360.0], roce_val=14.0)
    assert res_cyc["status"] == "OK"
    assert res_cyc["identity"] == "COMMODITY"
    assert res_cyc.get("auto_cyclical") is True
    assert res_cyc["multiple"]["cyclical_peak_guard"] is True
    assert res_cyc["multiple"]["base"] >= res_cyc["multiple"]["spot"] * 0.90

    # (c) High-ROCE franchise (5Y med ROCE >= 20%) stays INDUSTRIAL under H2 ROCE guard
    res_hi_roce = _run_case([24.0, 12.0, 10.0, 14.0, 28.0], [300.0, 140.0, 110.0, 160.0, 360.0], roce_val=24.0)
    assert res_hi_roce["status"] == "OK"
    assert res_hi_roce["identity"] == "INDUSTRIAL"

    # (d) Loss-to-profit recovery (prev PAT < 0 -> curr PAT > 0) must NOT trigger false COMMODITY via pct_change sign inversion
    res_rec = _run_case([8.0, 12.0, 18.0, 24.0, 28.0], [-200.0, -50.0, 120.0, 240.0, 360.0], roce_val=14.0)
    assert res_rec["status"] == "OK"
    assert res_rec["identity"] == "INDUSTRIAL"
    assert not res_rec.get("auto_cyclical")


def test_smooth_core_metrics():
    from utils import smooth_core as sc

    idx = pd.date_range("2024-01-01", periods=300, freq="B")
    # Smooth steady uptrend (+50%)
    smooth_c = 100.0 * (1.0015 ** np.arange(300))
    smooth_df = pd.DataFrame({
        "Close": smooth_c,
        "High": smooth_c * 1.005,
        "Low": smooth_c * 0.990,   # closes near high -> CLV ~0.67
        "Volume": np.full(300, 1_000_000.0),
    }, index=idx)

    # Choppy uptrend with same end price
    rng = np.random.default_rng(7)
    noise = rng.normal(0.0, 0.03, 300)
    noise[-1] = 0.0
    chop_c = smooth_c * np.exp(noise)
    chop_c[-1] = smooth_c[-1]
    chop_df = pd.DataFrame({
        "Close": chop_c,
        "High": chop_c * 1.025,
        "Low": chop_c * 0.995,     # closes near low -> low CLV
        "Volume": np.full(300, 1_000_000.0),
    }, index=idx)

    # Market series with realistic daily variance so beta_6m is well-defined (~1.0)
    mkt_rng = np.random.default_rng(19)
    mkt_r = 0.0006 + mkt_rng.normal(0.0, 0.008, 300)
    nifty = pd.Series(20000.0 * np.cumprod(1.0 + mkt_r), index=idx)
    smooth_df["Close"] = 100.0 * np.cumprod(1.0 + mkt_r + 0.0009)
    smooth_df["High"] = smooth_df["Close"] * 1.005
    smooth_df["Low"] = smooth_df["Close"] * 0.990
    m_sm = sc.compute_smooth_core_metrics(smooth_df, nifty_close=nifty)
    m_ch = sc.compute_smooth_core_metrics(chop_df, nifty_close=nifty)
    assert m_sm is not None and m_ch is not None
    assert m_sm["trend_eff"] > m_ch["trend_eff"]
    assert m_sm["clv_50d"] > m_ch["clv_50d"]
    assert np.isfinite(m_sm["days_since_52wh"]) and np.isfinite(m_sm["dist_3yh_pct"])
    assert np.isfinite(m_sm["beta_6m"]) and m_sm["beta_6m"] > 0.5
    assert np.isfinite(m_sm["resid_mom"]) and m_sm["resid_mom"] < m_sm["ret_6m"]


def test_b2b_volume_buckets():
    from utils import b2b_volume as b2b

    def _make_df(base_trend: np.ndarray, run_days: int, run_vol_mult: float, run_step_pct: float, run_clv: float = 0.85):
        n = len(base_trend)
        idx = pd.date_range("2025-01-01", periods=n, freq="B")
        c = base_trend.copy()
        v = np.full(n, 100_000.0)
        for k in range(run_days):
            i = n - run_days + k
            c[i] = c[i - 1] * (1.0 + run_step_pct)
            v[i] = 100_000.0 * run_vol_mult
        h = c * 1.01
        l = c * 0.99
        for k in range(run_days):
            i = n - run_days + k
            # Set Close inside [L, H] with exact CLV
            lo_i = c[i] - 0.02 * c[i] * run_clv
            hi_i = lo_i + 0.02 * c[i]
            l[i], h[i] = lo_i, hi_i
        return pd.DataFrame({"Close": c, "High": h, "Low": l, "Volume": v}, index=idx)

    # Qualified 3d B2B in sweet spot (5x vol, >200D, at 52WH, +9% run)
    up = np.linspace(100.0, 150.0, 240)
    h_qual = b2b.classify_b2b_bars(_make_df(up, run_days=3, run_vol_mult=5.0, run_step_pct=0.03))
    assert h_qual is not None and h_qual["bucket"] == "✅ Qualified B2B" and h_qual["sweet_spot"] is True and h_qual["run_len"] == 3

    # Downtrend relief (<200D)
    down = np.linspace(150.0, 100.0, 240)
    h_rel = b2b.classify_b2b_bars(_make_df(down, run_days=2, run_vol_mult=4.0, run_step_pct=0.03))
    assert h_rel is not None and h_rel["bucket"] == "❌ Downtrend Relief (<200D)"

    # Stretched (>=25% run gain)
    h_str = b2b.classify_b2b_bars(_make_df(up, run_days=3, run_vol_mult=4.0, run_step_pct=0.10))
    assert h_str is not None and h_str["bucket"] == "⚠️ Stretched / Speculative"

    # Speculative (>20x vol)
    h_sp = b2b.classify_b2b_bars(_make_df(up, run_days=2, run_vol_mult=25.0, run_step_pct=0.02))
    assert h_sp is not None and h_sp["bucket"] == "⚠️ Stretched / Speculative"

    # Lone 1-day spike
    h_1d = b2b.classify_b2b_bars(_make_df(up, run_days=1, run_vol_mult=5.0, run_step_pct=0.03))
    assert h_1d is not None and h_1d["bucket"] == "⚠️ 1-Day Spike Only (0/10 yrs)"

    # 3-day B2B run followed by 1 quiet day and 1 follow-through spike must NOT be overwritten as 1-day spike
    df_ft = _make_df(up, run_days=3, run_vol_mult=5.0, run_step_pct=0.03)
    # Shift the 3-day run 2 bars earlier and put a 1-day spike on the final bar
    df_ft2 = df_ft.copy()
    v_ft = np.full(len(df_ft2), 100_000.0)
    v_ft[-5:-2] = 500_000.0
    v_ft[-1] = 450_000.0
    c_ft = up.copy()
    for pos in (-5, -4, -3):
        c_ft[pos] = c_ft[pos - 1] * 1.03
    c_ft[-2] = c_ft[-3] * 0.995
    c_ft[-1] = c_ft[-2] * 1.025
    h_ft = c_ft * 1.01
    l_ft = c_ft * 0.99
    for pos in (-5, -4, -3, -1):
        l_ft[pos] = c_ft[pos] * 0.985
        h_ft[pos] = c_ft[pos] * 1.003
    df_ft2 = pd.DataFrame({"Close": c_ft, "High": h_ft, "Low": l_ft, "Volume": v_ft}, index=df_ft.index)
    h_pres = b2b.classify_b2b_bars(df_ft2, lookback_bars=5)
    assert h_pres is not None and h_pres["run_len"] == 3 and h_pres["bucket"] == "✅ Qualified B2B"


def test_screener_chart_helpers_and_secondary_clv_axis():
    from types import SimpleNamespace
    from utils.screener_chart import clean_symbol, selected_row_indices
    from utils.smooth_core import build_smooth_core_figure

    assert clean_symbol("⚠️ ⭐ kopran.ns") == "KOPRAN"
    assert clean_symbol(float("nan")) == ""
    assert clean_symbol(None) == ""
    ev = SimpleNamespace(selection=SimpleNamespace(rows=[0, 5, -1, 12]))
    assert selected_row_indices(ev, 6) == [0, 5]

    fig = build_smooth_core_figure("reliance.ns", root=".")
    assert fig is not None
    clv_tr = [t for t in fig.data if t.name == "50d CLV"]
    vol_tr = [t for t in fig.data if t.name == "Volume"]
    assert len(clv_tr) == 1 and len(vol_tr) == 1
    assert clv_tr[0].yaxis != vol_tr[0].yaxis


def test_mcp_scan_types_registered():
    import dashboard_mcp as dmcp
    from utils import agent_tools as at

    tool_defs = [t for t in at.OPENAI_TOOLS_SCHEMA if t["function"]["name"] == "get_scans_and_breakouts"]
    assert len(tool_defs) == 1
    enum_vals = tool_defs[0]["function"]["parameters"]["properties"]["scan_type"]["enum"]
    assert "smooth_core" in enum_vals and "b2b_volume" in enum_vals and "multibagger" in enum_vals
    assert callable(dmcp.build_mcp_server)
