"""
Interactive Live Monte Carlo Valuation Engine (`utils/live_monte_carlo.py`)
===========================================================================
Pure-Python vectorized NumPy simulation engine (zero Streamlit dependency) for
interactive what-if valuation exploration across 2Y / 3Y / 5Y horizons.

Auto-seeds from `utils.valuation.value_stock()` outputs and supports:
  - Non-BFSI: Sales Growth × OPM → Clean EPS × Exit P/E + ROIC quality link
              + Cycle Downturn Bernoulli shock (Sales, OPM & P/E hits)
  - BFSI:     BVPS × Sustainable ROE × (1 - Payout) × Exit P/B
              + Credit-Cost Bernoulli shock (ROE & P/B hits)
  - Correlated earnings-vs-multiple draws (`mult_corr` from -0.60 give-back
    to +0.50 pro-cyclical re-rating)
  - Live lever-by-lever Tornado Sensitivity on P50 Fair Value Today (PV)
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Dict, List

import numpy as np


def _sf(v: Any, default: float) -> float:
    try:
        x = float(v)
        return x if np.isfinite(x) else default
    except (TypeError, ValueError):
        return default


@dataclass
class MonteCarloParams:
    symbol: str
    mode: str = "NON_BFSI"          # "NON_BFSI" or "BFSI"
    price: float = 100.0
    horizon_years: int = 3          # 2, 3, or 5
    n_sims: int = 10_000
    seed: int = 42

    # Capital & discount settings
    hurdle_pct: float = 12.5
    div_yield_pct: float = 1.0
    dilution_pct: float = 0.0
    mult_corr: float = -0.35        # -0.60 give-back .. 0.0 indep .. +0.50 pro-cyclical

    # Non-BFSI operating anchors & levers
    sales_ps_0: float = 100.0
    opm_0_pct: float = 15.0
    dep_int_pct: float = 3.0
    tax_eff_pct: float = 25.0
    eps_0: float = 9.0
    spot_pe: float = 20.0
    own_5y_med_mult: float = 20.0
    peer_med_mult: float = 20.0

    sales_growth_pct: float = 15.0
    sales_growth_sd_pct: float = 6.0
    term_opm_pct: float = 14.5
    term_opm_sd_pp: float = 1.5
    exit_pe: float = 18.0
    exit_pe_sd: float = 3.5

    roic_base_pct: float = 18.0
    roic_target_pct: float = 18.0
    wacc_pct: float = 12.0
    link_roic_to_mult: bool = True
    payout_pct: float = 15.0

    # Non-BFSI cycle downturn / stress shock
    shock_prob_pct: float = 20.0
    shock_sales_hit_pp: float = -10.0
    shock_opm_hit_pp: float = -2.0
    shock_pe_hit_pct: float = -20.0

    # BFSI levers (BVPS × ROE → Exit P/B)
    bvps_0: float = 100.0
    roe_pct: float = 15.0
    roe_sd_pp: float = 2.0
    spot_pb: float = 2.5
    exit_pb: float = 2.4
    exit_pb_sd: float = 0.45
    shock_roe_hit_pp: float = -3.5
    shock_pb_hit_pct: float = -25.0


def seed_params_from_valuation(res: Dict[str, Any]) -> MonteCarloParams:
    """Auto-seed realistic starting parameters directly from a `value_stock()` result dict."""
    sym = str(res.get("ticker", "STOCK")).strip().upper().removesuffix(".NS").removesuffix(".BO")
    ident = str(res.get("identity", "INDUSTRIAL")).upper()
    snap = res.get("snapshot") or {}
    mult = res.get("multiple") or {}
    si = res.get("scenario_inputs") or {}

    price = max(_sf(snap.get("price"), 100.0), 1.0)
    hurdle_pct = round(float(np.clip(_sf(res.get("hurdle"), 0.125) * 100.0, 7.0, 22.0)), 1)
    div_yield_pct = round(float(np.clip(_sf(res.get("div_yield"), 0.01) * 100.0, 0.0, 10.0)), 2)
    own_med = _sf(mult.get("own_5y_median"), np.nan)
    peer_med = _sf(mult.get("peer_median"), np.nan)

    if ident == "BFSI":
        bvps_0 = max(_sf(si.get("BVPS0"), _sf(snap.get("bvps"), price / 2.5)), 1.0)
        roe_map = si.get("ROE") or {}
        roe_base = _sf(roe_map.get("base"), 0.15) * 100.0
        roe_bear = _sf(roe_map.get("bear"), roe_base / 100.0 - 0.02) * 100.0
        roe_bull = _sf(roe_map.get("bull"), roe_base / 100.0 + 0.02) * 100.0
        roe_sd = float(np.clip((roe_bull - roe_bear) / 2.6, 1.0, 5.0))
        payout_pct = round(float(np.clip(_sf(si.get("payout"), 0.18) * 100.0, 0.0, 70.0)), 1)
        spot_pb = float(np.clip(_sf(mult.get("spot"), price / bvps_0), 0.4, 10.0))
        exit_pb = float(np.clip(_sf(mult.get("base"), spot_pb), 0.4, 10.0))
        exit_pb_sd = round(float(np.clip(exit_pb * 0.18, 0.15, 2.0)), 2)
        return MonteCarloParams(
            symbol=sym,
            mode="BFSI",
            price=price,
            hurdle_pct=hurdle_pct,
            div_yield_pct=div_yield_pct,
            mult_corr=-0.25,
            bvps_0=round(bvps_0, 2),
            roe_pct=round(float(np.clip(roe_base, 3.0, 30.0)), 1),
            roe_sd_pp=round(roe_sd, 1),
            payout_pct=payout_pct,
            spot_pb=round(spot_pb, 2),
            exit_pb=round(exit_pb, 2),
            exit_pb_sd=exit_pb_sd,
            own_5y_med_mult=round(own_med, 2) if np.isfinite(own_med) else round(spot_pb, 2),
            peer_med_mult=round(peer_med, 2) if np.isfinite(peer_med) else round(spot_pb, 2),
            shock_prob_pct=20.0,
            shock_roe_hit_pp=-3.5,
            shock_pb_hit_pct=-25.0,
        )

    # Non-BFSI seeding
    attr = float(np.clip(_sf(res.get("attributable"), 1.0), 0.3, 1.0))
    shares_cr = _sf(snap.get("shares_cr"), np.nan)
    ttm_sales_cr = _sf(snap.get("ttm_sales_cr"), np.nan)
    clean_eps = _sf(snap.get("clean_eps"), _sf(snap.get("ttm_eps"), np.nan))
    margin_ttm = _sf(si.get("margin_ttm"), _sf(snap.get("margin_ttm"), 0.10))
    if not (np.isfinite(margin_ttm) and margin_ttm > 0.005):
        margin_ttm = 0.08
    if not (np.isfinite(clean_eps) and clean_eps > 0):
        clean_eps = max(price / 20.0, 0.5)

    if np.isfinite(ttm_sales_cr) and ttm_sales_cr > 0 and np.isfinite(shares_cr) and shares_cr > 0:
        sales_ps_0 = float(ttm_sales_cr * attr / shares_cr)
    else:
        sales_ps_0 = float(clean_eps / margin_ttm)
    sales_ps_0 = max(sales_ps_0, 1.0)

    opm_raw = _sf(snap.get("opm_ttm"), np.nan)
    if np.isfinite(opm_raw) and opm_raw > 0:
        opm_0_pct = opm_raw * 100.0 if opm_raw <= 1.0 else opm_raw
    else:
        opm_0_pct = (margin_ttm / 0.75 + 0.03) * 100.0
    opm_0_pct = float(np.clip(opm_0_pct, 2.0, 75.0))

    tax_eff_pct = 25.0
    clean_nm_pct = float(np.clip((clean_eps / sales_ps_0) * 100.0, 0.5, opm_0_pct * 0.95))
    dep_int_pct = float(np.clip(opm_0_pct - clean_nm_pct / (1.0 - tax_eff_pct / 100.0), 0.0, opm_0_pct * 0.80))

    g_map = si.get("growth") or {}
    g_base = _sf(g_map.get("base"), 0.12) * 100.0
    g_bear = _sf(g_map.get("bear"), g_base / 100.0 - 0.05) * 100.0
    g_bull = _sf(g_map.get("bull"), g_base / 100.0 + 0.05) * 100.0
    g_sd = float(np.clip((g_bull - g_bear) / 2.2, 3.0, 14.0))

    # Terminal OPM seed
    term_opm_map = si.get("terminal_opm") or {}
    if np.isfinite(_sf(term_opm_map.get("base"), np.nan)):
        t_opm = _sf(term_opm_map.get("base"), opm_0_pct / 100.0) * 100.0
        t_opm_b = _sf(term_opm_map.get("bear"), t_opm / 100.0 - 0.02) * 100.0
        t_opm_u = _sf(term_opm_map.get("bull"), t_opm / 100.0 + 0.02) * 100.0
        t_opm_sd = float(np.clip((t_opm_u - t_opm_b) / 2.6, 0.8, 5.0))
    else:
        tm_map = si.get("terminal_margin") or {}
        tm_base_pct = _sf(tm_map.get("base"), clean_nm_pct / 100.0) * 100.0
        t_opm = float(np.clip(tm_base_pct / (1.0 - tax_eff_pct / 100.0) + dep_int_pct, 2.0, 75.0))
        tm_bear_pct = _sf(tm_map.get("bear"), tm_base_pct / 100.0 * 0.82) * 100.0
        tm_bull_pct = _sf(tm_map.get("bull"), tm_base_pct / 100.0 * 1.12) * 100.0
        t_opm_sd = float(np.clip(((tm_bull_pct - tm_bear_pct) / (1.0 - tax_eff_pct / 100.0)) / 2.6, 0.8, 5.0))

    # Always express interactive sandbox multiple in P/E terms (even for EV/EBITDA stocks, cleanly bridged)
    spot_pe = _sf(snap.get("spot_pe_clean"), _sf(snap.get("spot_pe"), price / clean_eps))
    spot_pe = float(np.clip(spot_pe, 4.0, 120.0))
    if str(mult.get("kind", "PE")) == "PE":
        exit_pe = float(np.clip(_sf(mult.get("base"), spot_pe), 4.0, 100.0))
    else:
        gb_f = float(np.clip(_sf(mult.get("giveback_mult"), 1.0), 0.55, 1.45))
        exit_pe = float(np.clip(spot_pe * gb_f, 4.0, 100.0))
    exit_pe_sd = round(float(np.clip(exit_pe * 0.18, 1.5, 18.0)), 1)

    roic_raw = _sf(snap.get("roic_op"), _sf(snap.get("roce"), 0.16))
    roic_pct = roic_raw * 100.0 if abs(roic_raw) <= 2.5 else roic_raw
    roic_pct = float(np.clip(roic_pct, 4.0, 65.0))
    wacc_pct = float(np.clip(_sf(snap.get("wacc"), 0.12) * 100.0, 7.0, 20.0))

    is_cyc = (ident == "COMMODITY") or bool(mult.get("cyclical_peak_guard"))
    shock_prob = 30.0 if is_cyc else 20.0
    shock_opm_hit = -3.0 if is_cyc else -2.0

    return MonteCarloParams(
        symbol=sym,
        mode="NON_BFSI",
        price=price,
        horizon_years=3,
        n_sims=10_000,
        seed=42,
        hurdle_pct=hurdle_pct,
        div_yield_pct=div_yield_pct,
        dilution_pct=0.0,
        mult_corr=-0.35,
        sales_ps_0=round(sales_ps_0, 2),
        opm_0_pct=round(opm_0_pct, 1),
        dep_int_pct=round(dep_int_pct, 2),
        tax_eff_pct=tax_eff_pct,
        eps_0=round(clean_eps, 2),
        spot_pe=round(spot_pe, 1),
        own_5y_med_mult=round(own_med, 1) if (np.isfinite(own_med) and str(mult.get("kind", "PE")) == "PE") else round(spot_pe, 1),
        peer_med_mult=round(peer_med, 1) if (np.isfinite(peer_med) and str(mult.get("kind", "PE")) == "PE") else round(spot_pe, 1),
        sales_growth_pct=round(float(np.clip(g_base, -10.0, 40.0)), 1),
        sales_growth_sd_pct=round(g_sd, 1),
        term_opm_pct=round(float(np.clip(t_opm, 2.0, 75.0)), 1),
        term_opm_sd_pp=round(t_opm_sd, 1),
        exit_pe=round(exit_pe, 1),
        exit_pe_sd=exit_pe_sd,
        roic_base_pct=round(roic_pct, 1),
        roic_target_pct=round(roic_pct, 1),
        wacc_pct=round(wacc_pct, 1),
        link_roic_to_mult=True,
        payout_pct=round(float(np.clip((div_yield_pct / 100.0) * price / max(clean_eps, 0.1) * 100.0, 0.0, 75.0)), 1),
        shock_prob_pct=shock_prob,
        shock_sales_hit_pp=-10.0,
        shock_opm_hit_pp=shock_opm_hit,
        shock_pe_hit_pct=-20.0,
    )


def build_preset_params(base: MonteCarloParams, preset: str) -> MonteCarloParams:
    """Return a preset parameter set derived cleanly from the stock's v6.2 baseline."""
    key = str(preset or "baseline").lower()
    if key == "baseline":
        return replace(base)
    if base.mode == "BFSI":
        if key == "bull_sustaining":
            return replace(
                base,
                roe_pct=round(min(base.roe_pct + 2.0, 28.0), 1),
                exit_pb=round(min(max(base.exit_pb, base.spot_pb) * 1.10, 10.0), 2),
                shock_prob_pct=10.0,
                mult_corr=0.10,
            )
        if key == "blended_cycle":
            return replace(
                base,
                roe_pct=base.roe_pct,
                exit_pb=round(max(base.exit_pb, base.spot_pb * 0.95), 2),
                shock_prob_pct=35.0,
                shock_roe_hit_pp=-3.5,
                shock_pb_hit_pct=-25.0,
                mult_corr=-0.25,
            )
        if key == "bear_downturn":
            return replace(
                base,
                roe_pct=round(max(base.roe_pct - 2.5, 4.0), 1),
                exit_pb=round(max(base.exit_pb * 0.82, 0.5), 2),
                shock_prob_pct=50.0,
                shock_roe_hit_pp=-4.5,
                shock_pb_hit_pct=-30.0,
                mult_corr=-0.40,
            )
        return replace(base)

    # Non-BFSI presets
    if key == "bull_sustaining":
        return replace(
            base,
            sales_growth_pct=round(min(base.sales_growth_pct + 3.0, 40.0), 1),
            term_opm_pct=round(max(base.term_opm_pct, base.opm_0_pct), 1),
            exit_pe=round(min(max(base.exit_pe, base.spot_pe) * 1.08, 100.0), 1),
            roic_target_pct=round(min(base.roic_base_pct + 2.5, 65.0), 1),
            shock_prob_pct=10.0,
            mult_corr=0.15,
        )
    if key == "blended_cycle":
        return replace(
            base,
            sales_growth_pct=base.sales_growth_pct,
            term_opm_pct=round(max(base.term_opm_pct, base.opm_0_pct - 0.5), 1),
            exit_pe=round(max(base.exit_pe, base.spot_pe * 0.95), 1),
            shock_prob_pct=35.0,
            shock_sales_hit_pp=-10.0,
            shock_opm_hit_pp=-2.0,
            shock_pe_hit_pct=-20.0,
            mult_corr=-0.35,
        )
    if key == "bear_downturn":
        return replace(
            base,
            sales_growth_pct=round(max(base.sales_growth_pct - 4.0, -10.0), 1),
            term_opm_pct=round(max(base.term_opm_pct - 1.5, 2.0), 1),
            exit_pe=round(max(base.exit_pe * 0.85, 5.0), 1),
            roic_target_pct=round(max(base.roic_base_pct - 3.0, 4.0), 1),
            shock_prob_pct=50.0,
            shock_sales_hit_pp=-12.0,
            shock_opm_hit_pp=-3.0,
            shock_pe_hit_pct=-28.0,
            mult_corr=-0.45,
        )
    return replace(base)


def _pcts(arr: np.ndarray) -> Dict[str, float]:
    q = np.percentile(arr, [10, 25, 50, 75, 90])
    return {"p10": float(q[0]), "p25": float(q[1]), "p50": float(q[2]), "p75": float(q[3]), "p90": float(q[4])}


def run_live_monte_carlo(p: MonteCarloParams) -> Dict[str, Any]:
    """Run vectorized N-path Monte Carlo across years 1..H and return yearly + terminal distributions."""
    n = int(np.clip(p.n_sims, 500, 50_000))
    H = int(np.clip(p.horizon_years, 1, 10))
    rng = np.random.default_rng(int(p.seed))

    rho = float(np.clip(p.mult_corr, -0.85, 0.85))
    z1 = rng.standard_normal(n)
    z2 = rng.standard_normal(n)
    z3 = rng.standard_normal(n)
    z_mult = rho * z1 + np.sqrt(max(1.0 - rho * rho, 1e-6)) * z2

    shock_p = float(np.clip(p.shock_prob_pct / 100.0, 0.0, 1.0))
    is_shock = rng.random(n) < shock_p
    shock_f = is_shock.astype(float)

    r_hurdle = max(p.hurdle_pct / 100.0, 0.01)
    dy = max(p.div_yield_pct / 100.0, 0.0)
    dil = max(p.dilution_pct / 100.0, 0.0)

    yearly: List[Dict[str, Any]] = []

    if p.mode == "BFSI":
        roe_base = p.roe_pct / 100.0
        roe_sd = max(p.roe_sd_pp / 100.0, 0.002)
        payout = float(np.clip(p.payout_pct / 100.0, 0.0, 0.85))
        roe_path = np.clip(roe_base + z1 * roe_sd + shock_f * (p.shock_roe_hit_pp / 100.0), 0.01, 0.35)
        pb_target = np.maximum(
            p.exit_pb * (1.0 + shock_f * (p.shock_pb_hit_pct / 100.0)) + z_mult * max(p.exit_pb_sd, 0.05),
            0.35,
        )
        yearly.append({
            "year": 0,
            "label": "Today",
            "proj_price": {k: float(p.price) for k in ("p10", "p25", "p50", "p75", "p90")},
            "pv_today": {k: float(p.price) for k in ("p10", "p25", "p50", "p75", "p90")},
            "metric": {k: float(p.bvps_0) for k in ("p10", "p25", "p50", "p75", "p90")},
            "margin_or_roe": float(p.roe_pct),
            "mult_p50": float(p.spot_pb),
            "sales_p50": np.nan,
            "cagr_p10": 0.0, "cagr_p50": 0.0, "cagr_p90": 0.0,
            "hurdle_line": float(p.price),
        })

        div_cum = np.zeros(n, dtype=float)
        bvps_t = np.full(n, float(p.bvps_0), dtype=float)
        proj_t = np.full(n, float(p.price), dtype=float)
        pv_t = np.full(n, float(p.price), dtype=float)
        cagr_t = np.zeros(n, dtype=float)

        for t in range(1, H + 1):
            frac = t / float(H)
            bvps_t = bvps_t * (1.0 + roe_path * (1.0 - payout)) / (1.0 + dil)
            mult_t = p.spot_pb + (pb_target - p.spot_pb) * frac
            proj_t = np.maximum(bvps_t * mult_t, 1.0)
            div_cum = div_cum + p.price * dy * ((1.0 + np.maximum(roe_path * (1.0 - payout), 0.0)) ** (t - 1))
            pv_t = (proj_t + div_cum) / ((1.0 + r_hurdle) ** t)
            cagr_t = ((proj_t + div_cum) / p.price) ** (1.0 / t) - 1.0
            c_q = np.percentile(cagr_t * 100.0, [10, 50, 90])
            yearly.append({
                "year": t,
                "label": f"Year {t}",
                "proj_price": _pcts(proj_t),
                "pv_today": _pcts(pv_t),
                "metric": _pcts(bvps_t),
                "margin_or_roe": float(np.median(roe_path) * 100.0),
                "mult_p50": float(np.median(mult_t)),
                "sales_p50": np.nan,
                "cagr_p10": float(c_q[0]), "cagr_p50": float(c_q[1]), "cagr_p90": float(c_q[2]),
                "hurdle_line": float(p.price * ((1.0 + r_hurdle) ** t)),
            })
        self_funded = round(float(p.roe_pct * (1.0 - payout)), 1)
    else:
        g_base = p.sales_growth_pct / 100.0
        g_sd = max(p.sales_growth_sd_pct / 100.0, 0.005)
        opm_0 = p.opm_0_pct / 100.0
        opm_term_base = p.term_opm_pct / 100.0
        opm_sd = max(p.term_opm_sd_pp / 100.0, 0.002)
        dep_int = p.dep_int_pct / 100.0
        tax = float(np.clip(p.tax_eff_pct / 100.0, 0.10, 0.38))

        # Correlate sales & margin surprises mildly (0.55 on z1 + independent z3)
        z_opm = 0.55 * z1 + np.sqrt(1.0 - 0.55 ** 2) * z3
        g_path = np.clip(g_base + z1 * g_sd + shock_f * (p.shock_sales_hit_pp / 100.0), -0.35, 0.65)
        opm_T = np.clip(opm_term_base + z_opm * opm_sd + shock_f * (p.shock_opm_hit_pp / 100.0), 0.015, 0.78)

        # ROIC quality multiple drift (Damodaran ROIC-vs-baseline spread, bounded +/-25%)
        if p.link_roic_to_mult:
            roic_delta = (p.roic_target_pct - p.roic_base_pct) / max(p.roic_base_pct, 12.0)
            roic_fac = float(np.exp(np.clip(0.55 * roic_delta, -0.25, 0.25)))
        else:
            roic_fac = 1.0

        pe_target = np.maximum(
            p.exit_pe * roic_fac * (1.0 + shock_f * (p.shock_pe_hit_pct / 100.0)) + z_mult * max(p.exit_pe_sd, 0.5),
            3.5,
        )

        yearly.append({
            "year": 0,
            "label": "Today",
            "proj_price": {k: float(p.price) for k in ("p10", "p25", "p50", "p75", "p90")},
            "pv_today": {k: float(p.price) for k in ("p10", "p25", "p50", "p75", "p90")},
            "metric": {k: float(p.eps_0) for k in ("p10", "p25", "p50", "p75", "p90")},
            "margin_or_roe": float(p.opm_0_pct),
            "mult_p50": float(p.spot_pe),
            "sales_p50": float(p.sales_ps_0),
            "cagr_p10": 0.0, "cagr_p50": 0.0, "cagr_p90": 0.0,
            "hurdle_line": float(p.price),
        })

        div_cum = np.zeros(n, dtype=float)
        sales_t = np.full(n, float(p.sales_ps_0), dtype=float)
        proj_t = np.full(n, float(p.price), dtype=float)
        pv_t = np.full(n, float(p.price), dtype=float)
        cagr_t = np.zeros(n, dtype=float)

        for t in range(1, H + 1):
            frac = t / float(H)
            sales_t = sales_t * (1.0 + g_path) / (1.0 + dil)
            opm_t = opm_0 + (opm_T - opm_0) * frac
            nm_t = np.maximum((opm_t - dep_int) * (1.0 - tax), 0.005)
            eps_t = np.maximum(sales_t * nm_t, 0.1)
            mult_t = p.spot_pe + (pe_target - p.spot_pe) * frac
            proj_t = np.maximum(eps_t * mult_t, 1.0)
            div_cum = div_cum + p.price * dy * ((1.0 + np.maximum(g_path, 0.0)) ** (t - 1))
            pv_t = (proj_t + div_cum) / ((1.0 + r_hurdle) ** t)
            cagr_t = ((proj_t + div_cum) / p.price) ** (1.0 / t) - 1.0
            c_q = np.percentile(cagr_t * 100.0, [10, 50, 90])
            yearly.append({
                "year": t,
                "label": f"Year {t}",
                "proj_price": _pcts(proj_t),
                "pv_today": _pcts(pv_t),
                "metric": _pcts(eps_t),
                "margin_or_roe": float(np.median(opm_t) * 100.0),
                "mult_p50": float(np.median(mult_t)),
                "sales_p50": float(np.median(sales_t)),
                "cagr_p10": float(c_q[0]), "cagr_p50": float(c_q[1]), "cagr_p90": float(c_q[2]),
                "hurdle_line": float(p.price * ((1.0 + r_hurdle) ** t)),
            })
        payout = float(np.clip(p.payout_pct / 100.0, 0.0, 0.85))
        self_funded = round(float(p.roic_target_pct * (1.0 - payout)), 1)

    pv_q = _pcts(pv_t)
    px_q = _pcts(proj_t)
    cagr_q = np.percentile(cagr_t * 100.0, [10, 50, 90])

    return {
        "mode": p.mode,
        "horizon_years": H,
        "n_sims": n,
        "yearly": yearly,
        "self_funded_growth_pct": self_funded,
        "terminal": {
            "pv_p10": pv_q["p10"],
            "pv_p25": pv_q["p25"],
            "pv_p50": pv_q["p50"],
            "pv_p75": pv_q["p75"],
            "pv_p90": pv_q["p90"],
            "price_p10": px_q["p10"],
            "price_p50": px_q["p50"],
            "price_p90": px_q["p90"],
            "cagr_p10": float(cagr_q[0]),
            "cagr_p50": float(cagr_q[1]),
            "cagr_p90": float(cagr_q[2]),
            "upside_pv_p50_pct": float((pv_q["p50"] / p.price - 1.0) * 100.0),
            "prob_beat_cmp": float((proj_t > p.price).mean() * 100.0),
            "prob_beat_hurdle": float((pv_t > p.price).mean() * 100.0),
            "prob_crash_20pct": float((proj_t < p.price * 0.80).mean() * 100.0),
            "pv_samples": pv_t,
            "price_samples": proj_t,
            "is_shock": is_shock,
            "shock_rate_actual": float(is_shock.mean() * 100.0),
        },
    }


def compute_tornado_sensitivity(p: MonteCarloParams) -> List[Dict[str, Any]]:
    """Measure exact ₹ impact on P50 Fair Value Today (PV) from perturbing each active lever."""
    p_fast = replace(p, n_sims=min(int(p.n_sims), 4000))
    base_pv = float(run_live_monte_carlo(p_fast)["terminal"]["pv_p50"])

    if p.mode == "BFSI":
        specs = [
            ("Sustainable ROE", "roe_pct", max(p.roe_sd_pp, 2.0), "{:.1f}%", 2.0, 35.0),
            ("Exit P/B Multiple", "exit_pb", max(p.exit_pb_sd, 0.4), "{:.2f}×", 0.4, 12.0),
            ("Credit Shock Prob", "shock_prob_pct", 15.0, "{:.0f}%", 0.0, 80.0),
            ("Hurdle Rate", "hurdle_pct", 1.5, "{:.1f}%", 6.0, 24.0),
        ]
    else:
        specs = [
            ("Sales Growth", "sales_growth_pct", max(p.sales_growth_sd_pct, 3.0), "{:+.1f}%", -20.0, 50.0),
            ("Terminal OPM", "term_opm_pct", max(p.term_opm_sd_pp, 1.5), "{:.1f}%", 2.0, 75.0),
            ("Exit P/E Multiple", "exit_pe", max(p.exit_pe_sd, 2.5), "{:.1f}×", 4.0, 120.0),
            ("Downturn Shock Prob", "shock_prob_pct", 15.0, "{:.0f}%", 0.0, 80.0),
            ("Hurdle Rate", "hurdle_pct", 1.5, "{:.1f}%", 6.0, 24.0),
        ]
        if p.link_roic_to_mult:
            specs.append(("Target ROIC", "roic_target_pct", 4.0, "{:.1f}%", 4.0, 65.0))

    rows: List[Dict[str, Any]] = []
    for name, attr, step, fmt, lo_b, hi_b in specs:
        cur_v = float(getattr(p_fast, attr))
        v_lo = float(np.clip(cur_v - step, lo_b, hi_b))
        v_hi = float(np.clip(cur_v + step, lo_b, hi_b))
        pv_lo = float(run_live_monte_carlo(replace(p_fast, **{attr: v_lo}))["terminal"]["pv_p50"])
        pv_hi = float(run_live_monte_carlo(replace(p_fast, **{attr: v_hi}))["terminal"]["pv_p50"])
        rows.append({
            "lever": name,
            "lo_label": fmt.format(v_lo),
            "hi_label": fmt.format(v_hi),
            "lo_pv": pv_lo,
            "hi_pv": pv_hi,
            "base_pv": base_pv,
            "lo_delta": pv_lo - base_pv,
            "hi_delta": pv_hi - base_pv,
            "span": abs(pv_hi - pv_lo),
        })
    rows.sort(key=lambda r: r["span"], reverse=True)
    return rows
