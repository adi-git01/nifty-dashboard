"""Unit tests for the Interactive Live Monte Carlo Sandbox (`utils/live_monte_carlo.py` & UI chart builders)."""
from __future__ import annotations

import time
from dataclasses import replace

import numpy as np
import pytest

from utils.live_monte_carlo import (
    MonteCarloParams,
    build_preset_params,
    compute_tornado_sensitivity,
    run_live_monte_carlo,
    seed_params_from_valuation,
)
from utils.live_monte_carlo_view import (
    build_distribution_chart,
    build_tornado_chart,
    build_trajectory_chart,
)
from utils.valuation import load_context, value_stock


@pytest.fixture(scope="module")
def val_ctx():
    return load_context()


def test_seed_and_run_non_bfsi_fiemind(val_ctx):
    res = value_stock("FIEMIND", val_ctx, price=2107.0)
    assert res["status"] == "OK"
    p = seed_params_from_valuation(res)
    assert p.mode == "NON_BFSI"
    assert p.symbol == "FIEMIND"
    assert p.sales_ps_0 > 500.0
    assert 8.0 <= p.opm_0_pct <= 22.0
    assert 10.0 <= p.exit_pe <= 35.0

    t0 = time.perf_counter()
    sim = run_live_monte_carlo(p)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.5, f"10k Monte Carlo took {elapsed:.3f}s"

    assert len(sim["yearly"]) == p.horizon_years + 1
    term = sim["terminal"]
    assert term["pv_p10"] < term["pv_p50"] < term["pv_p90"]
    assert term["price_p10"] < term["price_p50"] < term["price_p90"]
    assert np.isfinite(term["cagr_p50"])
    assert 0.0 <= term["prob_beat_hurdle"] <= 100.0
    assert 0.0 <= term["prob_crash_20pct"] <= 100.0


def test_seed_and_run_bfsi_hdfcbank(val_ctx):
    res = value_stock("HDFCBANK", val_ctx, price=1700.0)
    assert res["status"] == "OK"
    p = seed_params_from_valuation(res)
    assert p.mode == "BFSI"
    assert p.bvps_0 > 100.0
    assert 8.0 <= p.roe_pct <= 25.0

    sim = run_live_monte_carlo(p)
    term = sim["terminal"]
    assert term["pv_p10"] < term["pv_p50"] < term["pv_p90"]
    tornado = compute_tornado_sensitivity(p)
    assert len(tornado) == 4
    assert all(np.isfinite(r["span"]) for r in tornado)


def test_lever_monotonicity_and_correlation():
    base = MonteCarloParams(
        symbol="TEST",
        mode="NON_BFSI",
        price=2100.0,
        horizon_years=3,
        n_sims=8000,
        seed=42,
        sales_ps_0=1200.0,
        opm_0_pct=14.0,
        dep_int_pct=2.5,
        eps_0=103.5,
        spot_pe=20.0,
        sales_growth_pct=16.0,
        sales_growth_sd_pct=5.0,
        term_opm_pct=14.0,
        term_opm_sd_pp=1.5,
        exit_pe=19.0,
        exit_pe_sd=3.5,
        roic_base_pct=20.0,
        roic_target_pct=20.0,
        link_roic_to_mult=True,
        shock_prob_pct=25.0,
        shock_sales_hit_pp=-10.0,
        shock_opm_hit_pp=-2.0,
        shock_pe_hit_pct=-20.0,
    )
    pv0 = run_live_monte_carlo(base)["terminal"]["pv_p50"]

    assert run_live_monte_carlo(replace(base, sales_growth_pct=22.0))["terminal"]["pv_p50"] > pv0
    assert run_live_monte_carlo(replace(base, term_opm_pct=16.0))["terminal"]["pv_p50"] > pv0
    assert run_live_monte_carlo(replace(base, exit_pe=23.0))["terminal"]["pv_p50"] > pv0
    assert run_live_monte_carlo(replace(base, roic_target_pct=26.0))["terminal"]["pv_p50"] > pv0
    assert run_live_monte_carlo(replace(base, shock_prob_pct=55.0))["terminal"]["pv_p50"] < pv0
    assert run_live_monte_carlo(replace(base, hurdle_pct=16.0))["terminal"]["pv_p50"] < pv0

    # Negative correlation (give-back) narrows terminal price spread vs positive correlation (pro-cyclical)
    s_neg = run_live_monte_carlo(replace(base, mult_corr=-0.50, shock_prob_pct=0.0))["terminal"]
    s_pos = run_live_monte_carlo(replace(base, mult_corr=+0.50, shock_prob_pct=0.0))["terminal"]
    spread_neg = (s_neg["price_p90"] - s_neg["price_p10"]) / s_neg["price_p50"]
    spread_pos = (s_pos["price_p90"] - s_pos["price_p10"]) / s_pos["price_p50"]
    assert spread_neg < spread_pos

    # Presets order cleanly: Bull > Blended > Bear
    pv_bull = run_live_monte_carlo(build_preset_params(base, "bull_sustaining"))["terminal"]["pv_p50"]
    pv_blend = run_live_monte_carlo(build_preset_params(base, "blended_cycle"))["terminal"]["pv_p50"]
    pv_bear = run_live_monte_carlo(build_preset_params(base, "bear_downturn"))["terminal"]["pv_p50"]
    assert pv_bull > pv_blend > pv_bear


def test_plotly_chart_builders_and_tornado():
    p = MonteCarloParams(symbol="FIEMIND", price=2107.0, sales_ps_0=1200.0, opm_0_pct=14.0, dep_int_pct=2.5, eps_0=103.8, spot_pe=20.3, exit_pe=19.0)
    sim = run_live_monte_carlo(p)
    tornado = compute_tornado_sensitivity(p)
    assert len(tornado) == 6
    assert tornado[0]["span"] >= tornado[-1]["span"]

    f1 = build_trajectory_chart(sim, p.price, view_mode="Projected Price")
    f2 = build_trajectory_chart(sim, p.price, view_mode="Discounted PV Today")
    f3 = build_distribution_chart(sim, p.price, view_mode="Discounted PV Today")
    f4 = build_tornado_chart(tornado)
    for fig in (f1, f2, f3, f4):
        assert len(fig.data) >= 2
