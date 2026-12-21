"""Unit & integration tests for Technical Cockpit v2 (ta_core, 4 TA bug fixes, cockpit, chart,
setup_scanners, MCP parity) and Valuation v5.0 (capital_cycle, BFSI CET1/CFO fixes, trap guardrails)."""
from __future__ import annotations

import json
import numpy as np
import pandas as pd

from utils import capital_cycle as CC
from utils import forensics as FX
from utils import forensics_chart as FC
from utils import setup_scanners as SS
from utils import simba as SB
from utils import ta_core as TA
from utils import technical_cockpit as TC
from utils import volume_analysis as VA
from utils import agent_tools as AT


def _synth_ohlcv(n: int = 260, trend: float = 0.0015, deliv: float = 55.0) -> pd.DataFrame:
    idx = pd.bdate_range("2025-01-01", periods=n)
    rng = np.random.default_rng(7)
    rets = trend + rng.normal(0, 0.012, n)
    close = 100.0 * np.exp(np.cumsum(rets))
    high = close * (1.0 + rng.uniform(0.003, 0.02, n))
    low = close * (1.0 - rng.uniform(0.003, 0.02, n))
    open_ = close * (1.0 + rng.uniform(-0.008, 0.008, n))
    vol = rng.integers(200_000, 600_000, n).astype(float)
    dp = np.clip(deliv + rng.normal(0, 5.0, n), 15, 85)
    return pd.DataFrame({"Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol, "deliv_pct": dp}, index=idx)


def test_ta_core_rsi_and_regime_classification():
    # Monotonically rising series -> RSI == 100.0; flat series -> RSI == 50.0
    idx = pd.bdate_range("2025-01-01", periods=30)
    up = pd.Series(np.linspace(100, 130, 30), index=idx)
    flat = pd.Series(np.full(30, 100.0), index=idx)
    assert float(TA.rsi(up, 14).iloc[-1]) == 100.0
    assert float(TA.rsi(flat, 14).iloc[-1]) == 50.0

    # Stage-2 Bull Pullback Dip (RSI 46 > 200D)
    b_dip = TA.classify_rsi_regime(46.0, close=120, ma50=118, ma100=112, ma200=100, d50_pct=1.7, d200_pct=20.0)
    assert b_dip["regime"] == "BULL" and b_dip["zone"] == "BULL_PULLBACK_40_50"
    # Stage-2 Power Momentum (RSI 72 is NOT overbought!)
    b_pow = TA.classify_rsi_regime(72.0, close=125, ma50=118, ma100=112, ma200=100, d50_pct=5.9, d200_pct=25.0)
    assert b_pow["zone"] == "BULL_POWER_60_80"
    # Stage-4 Bear Rally Ceiling (RSI 58 < 200D)
    br_cap = TA.classify_rsi_regime(58.0, close=85, ma50=90, ma100=95, ma200=105, d50_pct=-5.5, d200_pct=-19.0)
    assert br_cap["regime"] == "BEAR" and br_cap["zone"] == "BEAR_CEILING_55_65"


def test_ta_bugfixes_circuit_clv_vol_ratio_and_consec_ma50():
    # Bug 1: Upper-circuit locked bar (H == L, up close) must get CLV == 1.0 (not 0.0!)
    idx = pd.bdate_range("2025-01-01", periods=5)
    c = pd.Series([100.0, 102.0, 104.0, 106.0, 111.3], index=idx)
    h = pd.Series([101.0, 103.0, 105.0, 107.0, 111.3], index=idx)
    l = pd.Series([99.0, 101.0, 103.0, 105.0, 111.3], index=idx)
    clv = TA.circuit_safe_clv(h, l, c)
    assert float(clv.iloc[-1]) == 1.0

    # Bug 2: volume_analysis.calculate_volume_ratio must exclude current spike from denominator
    v = pd.Series([100.0] * 20 + [1000.0])
    assert abs(VA.calculate_volume_ratio(v, lookback=20) - 10.0) < 1e-6

    # Bug 3: Delivery intraday-churn filter flags 3x volume spike at 12% delivery (vs 55% norm)
    df = _synth_ohlcv(80, deliv=55.0)
    df.iloc[-1, df.columns.get_loc("Volume")] = df["Volume"].iloc[-51:-1].median() * 3.5
    df.iloc[-1, df.columns.get_loc("deliv_pct")] = 12.0
    dc = TA.delivery_conviction(df["High"], df["Low"], df["Close"], df["Volume"], df["deliv_pct"])
    assert dc["intraday_churn"] is True

    # Bug 4: forensics.analyse closes_below_ma50 must be 0 when today closes ABOVE ma50 (even if yesterday was below!)
    df2 = _synth_ohlcv(260, trend=0.001)
    ma50_last = df2["Close"].rolling(50).mean().iloc[-2]
    df2.iloc[-2, df2.columns.get_loc("Close")] = ma50_last * 0.96
    df2.iloc[-1, df2.columns.get_loc("Close")] = ma50_last * 1.04
    r = FX.analyse(df2[["Open", "High", "Low", "Close", "Volume"]])
    assert r["closes_below_ma50"] == 0


def test_delivery_weighted_shelves_find_both_overhead_and_demand():
    df = _synth_ohlcv(260, trend=0.0)
    # Create heavy volume shelf below and above current price
    cur = float(df["Close"].iloc[-1])
    df.iloc[40:55, df.columns.get_loc("Close")] = cur * 1.18
    df.iloc[40:55, df.columns.get_loc("Volume")] = 5_000_000.0
    df.iloc[40:55, df.columns.get_loc("deliv_pct")] = 70.0
    df.iloc[100:115, df.columns.get_loc("Close")] = cur * 0.85
    df.iloc[100:115, df.columns.get_loc("Volume")] = 5_000_000.0
    df.iloc[100:115, df.columns.get_loc("deliv_pct")] = 70.0
    sh = TA.delivery_weighted_shelves(df["Close"], df["Volume"], df["deliv_pct"])
    assert len(sh["overhead"]) >= 1
    assert len(sh["demand"]) >= 1
    assert sh["overhead"][0]["low"] > cur
    assert sh["demand"][0]["high"] < cur


def test_capital_cycle_damodaran_math_invariants():
    # Higher ROE -> strictly higher Justified P/B; higher growth -> higher implied P/E
    pb_lo = CC.bfsi_terminal_pb(0.11, ke=0.125, alpha=0.55)
    pb_hi = CC.bfsi_terminal_pb(0.20, ke=0.125, alpha=0.55)
    assert pb_hi > pb_lo > 0.5
    # Implied growth bisection round-trips cleanly
    pe_for_20 = CC._pv_pe_for_growth(0.20, ke=0.12, roic_op=0.25)
    g_back = CC.solve_implied_growth_5y(pe_for_20, ke=0.12, roic_op=0.25)
    assert abs(g_back - 0.20) < 1e-3
    # BFSI implied ROE round-trips cleanly
    pb_for_17 = CC.bfsi_justified_pb(0.17, ke=0.125, payout=0.15, alpha=0.55)
    roe_back = CC.solve_implied_roe_bfsi(pb_for_17, ke=0.125, payout=0.15, alpha=0.55)
    assert abs(roe_back - 0.17) < 1e-3


def test_setup_scanners_mutual_exclusivity_and_cockpit_mcp_json():
    buckets = SS.build_setup_buckets(None, my_tickers=["HEROMOTOCO"])
    # Buckets 1-4 must be strictly mutually exclusive!
    seen = set()
    for k in ("fresh_breakouts", "tight_coils", "stage2_pullbacks", "sleeping_leaders"):
        dfb = buckets[k]
        if not dfb.empty:
            syms = set(dfb["_sym"])
            assert seen.isdisjoint(syms), f"Overlap in {k}: {seen & syms}"
            seen |= syms

    # MCP get_technical_cockpit must be registered and return strict JSON-serializable dict
    assert "get_technical_cockpit" in AT._DISPATCH_MAP
    res = AT.dispatch_tool("get_technical_cockpit", {"symbol": "HEROMOTOCO"})
    assert "error" not in res
    assert res["ladder"]["disaster_gtt"] <= res["ladder"]["swing_stop"] < res["close"] < res["ladder"]["breakout_trigger"]
    # Must serialize cleanly to JSON without NaN/Timestamp failures
    dumped = json.dumps(res)
    assert len(dumped) > 200


def test_valuation_radar_presets_and_invariants():
    from utils import valuation_radar as VR
    df_val = VR.load_valuation_universe(my_tickers=["HEROMOTOCO", "HDFCBANK"])
    assert len(df_val) >= 500
    assert "Verdict" in df_val.columns and "Track" in df_val.columns

    clean = VR.filter_valuation_preset(df_val, "clean_buys")
    assert not clean.empty
    # Clean BUYs must NEVER include trap-flagged stocks or failed sanity gates
    assert (clean["has_trap"] == False).all()
    assert (clean["gates_ok_b"] == True).all()

    traps = VR.filter_valuation_preset(df_val, "blocked_traps")
    assert not traps.empty
    assert (traps["has_trap"] == True).all()

    eg = VR.filter_valuation_preset(df_val, "expectations_gap")
    if not eg.empty:
        assert (eg["Exp Gap (pp)"] >= 8.0).all()
        assert (eg["has_trap"] == False).all()

    mine = VR.filter_valuation_preset(df_val, "all_valued", only_mine=True)
    assert set(mine["sym"]).issubset({"HEROMOTOCO", "HDFCBANK"})
    assert len(mine) >= 1


def test_stock_report_xray_and_order_prefill():
    from utils import stock_report_orders as SRO
    from utils import stock_report_xray as XRAY
    vc = XRAY.load_valuation_v5_card("HEROMOTOCO")
    assert vc["ok"] is True
    assert vc["p50"] and vc["p50"] > 0
    assert vc["track"] in XRAY.TRACK_LABELS

    ck = TC.build_cockpit("HEROMOTOCO")
    R_min = {
        "price": ck["close"],
        "industry": ck.get("sector"),
        "tech": {"scanner": "UPTREND", "rs_3m": 5.0, "ma50": ck["close"] * 1.03, "ma200": ck["close"] * 0.90, "dist_200dma": 10.0},
        "plan": {"action": "BUY ON TRIGGER", "state": "GO", "supply": "CLEAN AIR"},
        "simba": {"grade": "A", "score": 78},
    }
    xr = XRAY.build_scanner_xray("HEROMOTOCO", None, R_min, {}, ck=ck, val_card=vc)
    assert xr["n_hits"] >= 2
    assert isinstance(xr["bullish"], list) and isinstance(xr["warnings"], list)

    cavs = XRAY.build_study_caveats("HEROMOTOCO", R_min, {}, ck=ck, val_card=vc)
    assert len(cavs) >= 2
    assert any("50-DMA Dip" in c["title"] for c in cavs)

    lv = SRO.build_prefill_levels("HEROMOTOCO.NS", R_min, {}, ck, None)
    assert lv["disaster_gtt"] <= lv["swing_stop"] < lv["price"] < lv["breakout_trigger"]
    assert lv["target"] > lv["price"]


def test_stock_rating_and_compare_v2_invariants():
    import glob
    from utils import stock_compare_v2 as SC2
    from utils import stock_rating as SR

    # 1. Hard-Veto Cap invariant: broken Exit Watch or Stage 4 must NEVER score > 49!
    broken = SR.compute_stock_rating(
        "BROKEN", v3_state="CLEAN_STAGE2", sec_b50=80, d200_pct=-10, comp_rs=15,
        biz_score=90, val_ok=True, val_gates_ok=True, val_bucket="BUY", val_upside_p50=45,
        exit_watch_triggered=True, exit_watch_label="3d < 200D",
    )
    assert broken["total"] <= 49 and broken["veto_cap"]["cap"] == 49

    # 2. Double-Green Stage-2 leader must outscore Rich Momentum, which must outscore Stage-1 Turnaround
    dg = SR.compute_stock_rating(
        "DG", v3_state="CLEAN_STAGE2", sec_b50=75, ind_score=80, d50_pct=3, d200_pct=15, dist_52w=-3,
        comp_rs=18, rs_3m=15, biz_score=80, sales_yoy=22, pat_yoy=35, inst_label="ACCUMULATING",
        fx_action="BUY NOW", fx_state="GO", fx_supply="CLEAN AIR", rsi14=55,
        val_ok=True, val_gates_ok=True, val_bucket="BUY", val_upside_p50=25, val_exp_gap=12, val_cf_up=18,
    )
    turn = SR.compute_stock_rating(
        "TURN", v3_state="SOFT_TRIM_50%", sec_b50=45, d50_pct=-4, d200_pct=-6, dist_52w=-25,
        comp_rs=-10, biz_score=65, val_ok=True, val_gates_ok=True, val_bucket="BUY", val_upside_p50=40,
        val_early_turn=True,
    )
    assert dg["total"] >= 75 and dg["veto_cap"] is None
    assert turn["total"] <= 62 and turn["veto_cap"] is not None
    assert dg["total"] > turn["total"]

    # 3. Compare v2 workbench end-to-end on real snapshot
    snaps = sorted(glob.glob("data/cache/market_master_*.parquet"))
    df = pd.read_parquet(snaps[-1])
    peers = SC2.preset_sector_peers("HEROMOTOCO.NS", df, max_items=3)
    assert len(peers) >= 2 and peers[0] == "HEROMOTOCO.NS"
    wb = SC2.build_workbench(peers, df)
    assert wb["ok"] is True
    assert len(wb["cards"]) == len(peers)
    assert len(wb["grouped_matrices"]) == 5
    cdf, ns, note = SC2.fetch_comparison_prices(peers, days=185)
    assert not cdf.empty
    corr, _ = SC2.pairwise_correlation(cdf)
    assert corr.shape[0] >= 2


def test_cockpit_business_chart_mismatch_and_6_levers():
    import glob
    from utils import business_levers as BL

    snaps = sorted(glob.glob("data/cache/market_master_*.parquet"))
    df = pd.read_parquet(snaps[-1])

    # Non-financial (KPRMILL): 3-column 6-lever scorecard + Valuation v5 prompt injection
    ck_kpr = TC.build_cockpit("KPRMILL")
    qp_kpr = BL.build_cockpit_mismatch_fast(ck_kpr, df=df)
    assert qp_kpr["bfsi_mode"] == "NON_FINANCIAL"
    assert len(qp_kpr["levers_3col"]) == 6
    assert len(qp_kpr["levers_3col"][0]) == 3
    assert "OPM" in qp_kpr["levers_3col"][0]["Current Metric (Latest Q / FY)"]
    assert "D/E" in qp_kpr["levers_3col"][4]["Current Metric (Latest Q / FY)"]
    _, usr_p = BL.build_levers_prompt(qp_kpr["mini_brief"], qp_kpr)
    assert "valuation_v5" in usr_p

    # Bank (HDFCBANK): native financial template (NO OPM / D-E / Debtors noise)
    ck_hdfc = TC.build_cockpit("HDFCBANK")
    qp_hdfc = BL.build_cockpit_mismatch_fast(ck_hdfc, df=df)
    assert qp_hdfc["bfsi_mode"] == "BANK"
    assert len(qp_hdfc["levers_3col"]) == 6
    assert "OPM" not in qp_hdfc["mismatch_p1"]
    assert "RoA" in qp_hdfc["levers_3col"][0]["Current Metric (Latest Q / FY)"]
    assert "Debtors" not in qp_hdfc["levers_3col"][4]["Current Metric (Latest Q / FY)"]


def test_stock_score_universe_screener_and_mcp():
    import glob
    from utils import agent_tools as AT
    from utils import stock_rating as SR

    snaps = sorted(glob.glob("data/cache/market_master_*.parquet"))
    df = pd.read_parquet(snaps[-1])

    scored = SR.score_universe(df, my_tickers={"HEROMOTOCO", "KPRMILL"})
    assert len(scored) >= 500
    assert scored["stock_score"].is_monotonic_decreasing
    from utils.stock_rating import PILLAR_WEIGHTS as _PW
    assert sum(_PW.values()) == 100
    for _k, _mx in _PW.items():
        assert (scored[f"pts_{_k}"].between(0, _mx)).all(), _k

    # Preset & Industry filtering invariants
    clean_leaders = SR.filter_score_universe(scored, min_score=75, hide_veto=True)
    assert (clean_leaders["stock_score"] >= 75).all()
    assert (~clean_leaders["veto_capped"]).all()

    sec0 = str(scored["sector"].iloc[0])
    by_sec = SR.filter_score_universe(scored, sectors=[sec0], v3_states=["🟢 Clean"])
    if not by_sec.empty:
        assert (by_sec["sector"] == sec0).all()
        assert (by_sec["v3_state"] == "🟢 Clean").all()

    # MCP screen_stocks parity
    res = AT.screen_stocks(sort_by="stock_score", min_stock_score=70, hide_veto=True, limit=10)
    assert "results" in res and len(res["results"]) >= 1
    scores_mcp = [r["stock_score"] for r in res["results"]]
    assert scores_mcp == sorted(scores_mcp, reverse=True)
    assert all(s >= 70 for s in scores_mcp)
    assert all(r["veto_cap"] is None for r in res["results"])


def test_universal_stock_report_links():
    from utils import stock_link as SL

    # 1. Ticker table gets clean ?report= URLs without mutating original DataFrame
    orig = pd.DataFrame({
        "sym": ["BANCOINDIA", "KPRMILL.NS", "BAJAJ-AUTO", "M&M"],
        "price": [771.5, 1234.5, 9200.0, 3100.0],
    })
    linked, cfg = SL.linkify_stock_df(orig)
    assert orig["sym"].tolist() == ["BANCOINDIA", "KPRMILL.NS", "BAJAJ-AUTO", "M&M"]
    assert linked["sym"].tolist() == [
        "?report=BANCOINDIA", "?report=KPRMILL", "?report=BAJAJ-AUTO", "?report=M%26M"
    ]
    assert "sym" in cfg and cfg["sym"]["type_config"]["type"] == "link"

    # 2. Non-ticker table is NEVER falsely linkified
    non_tk = pd.DataFrame({"Stock": ["PASS", "FAIL", "WATCH", "TOTAL"], "val": [1, 2, 3, 4]})
    same, _ = SL.linkify_stock_df(non_tk)
    assert same is non_tk

    # 3. End-to-end Streamlit AppTest: global wrapper + ?report= routing
    from streamlit.testing.v1 import AppTest
    app_src = """
import pandas as pd, streamlit as st
from utils import stock_link as SL
SL.install_global_stock_links()
st.query_params["report"] = "M%26M"
routed = SL.handle_report_query_param()
st.session_state["routed_out"] = routed
df_t = pd.DataFrame({"Symbol": ["BANCOINDIA", "KPRMILL"], "Score": [79, 76]})
st.dataframe(df_t, hide_index=True)
"""
    at = AppTest.from_string(app_src, default_timeout=30).run()
    assert not at.exception, f"Stock-link AppTest failed: {at.exception}"
    assert at.session_state["routed_out"] == "M&M.NS"
    assert at.session_state["report_ticker"] == "M&M.NS"
    assert at.session_state["nav_page"] == "📋 Stock Report"


def test_opencode_live_model_fetch_and_normalization():
    from utils import expert_council as EC

    models = EC.get_live_models("opencode_go", force_refresh=True)
    assert len(models) >= 10
    assert all("embedding" not in m.lower() for m in models)
    assert all(isinstance(m, str) and m.strip() == m and " " not in m for m in models)
    # Normalization works for both live catalog entries and human-readable display names
    assert EC.normalize_model_id("Muse Spark 1.3 Contributor") == "muse-spark-1.3-contributor"
    sample = models[0]
    assert EC.normalize_model_id(sample.upper()) == sample.lower()
