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
        assert len(res["drivers"]) == 5
        assert res["oos_meta"]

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


def test_valuation_py_untouched():
    out = subprocess.check_output(["git", "diff", "utils/valuation.py"], text=True)
    assert out.strip() == ""
