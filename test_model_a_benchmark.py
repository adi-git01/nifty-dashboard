"""Tests for read-only Nifty 500 Model A Business-Path Benchmark (`utils/model_a_benchmark.py`)."""
from __future__ import annotations

import subprocess
import numpy as np


def test_model_a_live_smoke_and_bfsi():
    from utils import model_a_benchmark as ma

    for sym in ("HEROMOTOCO", "BALRAMCHIN", "LAURUSLABS"):
        res = ma.score_stock_model_a(sym, root=".")
        assert res["status"] == "OK", f"{sym} failed: {res}"
        assert np.isfinite(res["model_a_1y_pct"])
        assert np.isfinite(res["model_a_2y_pct"])
        assert np.isfinite(res["shrinkage_gap_2y_pp"])
        assert len(res["drivers"]) == 12
        assert "Hybrid" in res["oos_meta"]

    bfsi = ma.score_stock_model_a("HDFCBANK", root=".")
    assert bfsi["status"] == "NOT_APPLICABLE"


def test_model_a_nifty500_ranking():
    from utils import model_a_benchmark as ma

    df = ma.rank_nifty500_model_a(root=".")
    assert len(df) > 300
    assert df["model_a_2y_pct"].notna().all()
    assert df["shrinkage_gap_2y_pp"].notna().all()
    # Sorted descending by model_a_2y_pct
    assert df["model_a_2y_pct"].is_monotonic_decreasing


def test_model_a_economic_signs():
    from utils import model_a_benchmark as ma

    # Peak-cycle spike (high trailing g_firm + elevated cyclical OPM z_cyc) -> negative fade gap
    fade = ma.predict_from_features(g_firm=0.45, g_ind=0.10, z_cyc=2.0, cfo_pat=0.5, capg_spr=-0.05, root=".")
    assert fade["shrinkage_gap_2y_pp"] < -15.0

    # Trough + capex expansion + strong cash conversion -> positive uplift gap
    uplift = ma.predict_from_features(g_firm=-0.20, g_ind=0.15, z_cyc=-1.5, cfo_pat=1.4, capg_spr=0.30, root=".")
    assert uplift["shrinkage_gap_2y_pp"] > 15.0


def test_model_a_does_not_import_valuation():
    import inspect
    from utils import model_a_benchmark as ma
    src = inspect.getsource(ma)
    assert "from utils import valuation" not in src and "import utils.valuation" not in src


def test_visual_builders_live():
    import plotly.graph_objects as go
    from utils import model_a_benchmark as ma, valuation as V, valuation_view as vv

    ctx = V.load_context(root=".")
    for sym, px in (("MANORAMA", 1651.2), ("HEROMOTOCO", 5316.0), ("HDFCBANK", 1750.0)):
        res = V.value_stock(sym, ctx, price=px, n=1000, knobs=False)
        assert res["status"] == "OK", f"{sym} failed"
        html_exec = vv._executive_summary_html(res, cur="₹", combined_sig=("HOLD", "technical neutral x valuation HOLD"))
        assert "CMP" in html_exec and "Bear" in html_exec and "Bull" in html_exec
        fig_bp = vv._business_path_chart(res, cur="₹")
        assert isinstance(fig_bp, go.Figure) and len(fig_bp.data) == 4
        if res["identity"] != "BFSI":
            mab = ma.score_stock_model_a(sym, root=".")
            assert mab["status"] == "OK"
            html_ma = vv._model_a_header_html(mab)
            assert "Model A 2Y EBIT" in html_ma
            fig_ma = vv._model_a_drivers_chart(mab)
            assert isinstance(fig_ma, go.Figure) and len(fig_ma.data) == 1
            html_exp = vv._model_a_drivers_explain_html(mab)
            assert "Plain-English Driver Read" in html_exp
            for drv in mab["drivers"]:
                assert drv.get("headline") and drv.get("detail") and drv.get("tone") in ("pos", "neg", "neutral")


def test_explain_model_a_driver_edge_cases():
    from utils import model_a_benchmark as ma

    # Peak-cycle spike + weak cash conversion + under-investing vs peers
    d_spike = ma.explain_model_a_driver({"feature": "g_firm", "value": 0.60, "impact_2y_pp": -18.8}, is_cyc=True)
    assert "base-effect" in d_spike["headline"].lower() and d_spike["tone"] == "neg"

    d_peak = ma.explain_model_a_driver({"feature": "z_cyc", "value": 1.22, "impact_2y_pp": -5.6}, is_cyc=True)
    assert "peak-margin" in d_peak["headline"].lower() and d_peak["tone"] == "neg"

    d_steady = ma.explain_model_a_driver({"feature": "z_cyc", "value": 0.0, "impact_2y_pp": 0.0}, is_cyc=False)
    assert "steady-margin" in d_steady["headline"].lower() and d_steady["tone"] == "neutral"

    d_cap = ma.explain_model_a_driver({"feature": "capg_spr", "value": -0.252, "impact_2y_pp": -4.8}, is_cyc=True)
    assert "under-investing" in d_cap["headline"].lower()

    d_cash = ma.explain_model_a_driver({"feature": "cfo_pat", "value": 0.12, "impact_2y_pp": -1.2}, is_cyc=True)
    assert "red flag" in d_cash["headline"].lower() and "12%" in d_cash["detail"] and d_cash["tone"] == "neg"

    d_trough = ma.explain_model_a_driver({"feature": "g_firm", "value": -0.15, "impact_2y_pp": 6.5}, is_cyc=True)
    assert "rebound" in d_trough["headline"].lower() and d_trough["tone"] == "pos"

    # New Hybrid v2 driver explanations
    d_roic = ma.explain_model_a_driver({"feature": "roic_level", "value": 0.32, "impact_2y_pp": -7.5}, is_cyc=False)
    assert "roic" in d_roic["headline"].lower() and d_roic["tone"] == "neg"

    d_px = ma.explain_model_a_driver({"feature": "stock_ret_12m", "value": 0.35, "impact_2y_pp": 8.0}, is_cyc=False)
    assert "leading" in d_px["headline"].lower() and d_px["tone"] == "pos"

    d_pe = ma.explain_model_a_driver({"feature": "log_pe_pit", "value": np.log(55.0), "impact_2y_pp": 6.2}, is_cyc=False)
    assert "55.0×" in d_pe["detail"] and d_pe["tone"] == "pos"

    d_opm = ma.explain_model_a_driver({"feature": "opm_gap_all", "value": 0.08, "impact_2y_pp": -4.1}, is_cyc=True)
    assert "above" in d_opm["headline"].lower() and d_opm["tone"] == "neg"

