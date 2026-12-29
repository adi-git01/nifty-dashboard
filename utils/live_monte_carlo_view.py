"""
Interactive Live Monte Carlo Sandbox UI (`utils/live_monte_carlo_view.py`)
==========================================================================
Streamlit interactive sandbox rendered as Tab 2 inside 💰 Valuation Lab.
Lets the user tweak Sales Growth, OPM, Exit P/E (or ROE & P/B for BFSI),
ROIC, Perception Correlation, and Cycle Downturn Shock probability/hits in
real time and watch Fair Value evolve over 2–5 years.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.live_monte_carlo import (
    MonteCarloParams,
    build_preset_params,
    compute_tornado_sensitivity,
    run_live_monte_carlo,
    seed_params_from_valuation,
)


def build_trajectory_chart(
    sim: Dict[str, Any],
    price: float,
    *,
    view_mode: str = "Projected Price",
    cur: str = "₹",
) -> go.Figure:
    """Fan chart of P10–P90 and P25–P75 price or PV evolution from Today to Year N."""
    yearly = sim["yearly"]
    xs = [y["label"] for y in yearly]
    key = "proj_price" if view_mode == "Projected Price" else "pv_today"
    p10 = [y[key]["p10"] for y in yearly]
    p25 = [y[key]["p25"] for y in yearly]
    p50 = [y[key]["p50"] for y in yearly]
    p75 = [y[key]["p75"] for y in yearly]
    p90 = [y[key]["p90"] for y in yearly]
    hurdle = [y["hurdle_line"] for y in yearly]

    fig = go.Figure()
    # P10-P90 outer ribbon
    fig.add_trace(go.Scatter(
        x=xs, y=p90, name="P90 (Bull)", mode="lines+markers+text",
        line=dict(color="#16a34a", width=1.8, dash="dot"), marker=dict(size=5),
        text=[""] + [f"{cur}{v:,.0f}" for v in p90[1:]],
        textposition="top center", textfont=dict(size=10.5, color="#16a34a"),
        hovertemplate="P90 %{x}: " + cur + "%{y:,.0f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=xs, y=p10, name="P10 (Bear)", mode="lines+markers+text",
        line=dict(color="#dc2626", width=1.8, dash="dot"), marker=dict(size=5),
        fill="tonexty", fillcolor="rgba(99,102,241,0.09)",
        text=[""] + [f"{cur}{v:,.0f}" for v in p10[1:]],
        textposition="bottom center", textfont=dict(size=10.5, color="#dc2626"),
        hovertemplate="P10 %{x}: " + cur + "%{y:,.0f}<extra></extra>",
    ))
    # P25-P75 inner interquartile ribbon
    fig.add_trace(go.Scatter(
        x=xs, y=p75, name="P75", mode="lines", line=dict(width=0),
        showlegend=False, hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=xs, y=p25, name="P25–P75 Core Band", mode="lines", line=dict(width=0),
        fill="tonexty", fillcolor="rgba(79,70,229,0.16)",
        hoverinfo="skip",
    ))
    # P50 median curve
    fig.add_trace(go.Scatter(
        x=xs, y=p50, name="P50 (Median)", mode="lines+markers+text",
        line=dict(color="#4f46e5", width=3.2), marker=dict(size=8),
        text=[f"{cur}{p50[0]:,.0f}"] + [f"<b>{cur}{v:,.0f}</b>" for v in p50[1:]],
        textposition="middle right", textfont=dict(size=11.5, color="#312e81"),
        hovertemplate="P50 %{x}: " + cur + "%{y:,.0f}<extra></extra>",
    ))
    if view_mode == "Projected Price":
        fig.add_trace(go.Scatter(
            x=xs, y=hurdle, name="Hurdle Path", mode="lines",
            line=dict(color="#f59e0b", width=1.8, dash="dash"),
            hovertemplate="Hurdle %{x}: " + cur + "%{y:,.0f}<extra></extra>",
        ))
    fig.add_hline(
        y=price, line=dict(color="#0f172a", width=1.4, dash="longdash"),
        annotation_text=f"CMP {cur}{price:,.0f}", annotation_position="top left",
        annotation_font=dict(size=10.5, color="#0f172a"),
    )

    ttl = (
        f"<b>Projected Stock Price Evolution (Today → Year {sim['horizon_years']})</b>"
        if view_mode == "Projected Price"
        else f"<b>Discounted Fair Value Today (PV Evolution · Year 1–{sim['horizon_years']})</b>"
    )
    fig.update_layout(
        height=355,
        margin=dict(l=14, r=36, t=42, b=16),
        title=dict(text=ttl, x=0, font=dict(size=14)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        yaxis=dict(title=f"{cur} / share", gridcolor="rgba(128,128,128,0.15)"),
        xaxis=dict(showgrid=False),
        hovermode="x unified",
    )
    return fig


def build_distribution_chart(
    sim: Dict[str, Any],
    price: float,
    *,
    view_mode: str = "Discounted PV Today",
    cur: str = "₹",
) -> go.Figure:
    """Histogram of simulated terminal outcomes split by Normal vs Cycle-Downturn paths."""
    term = sim["terminal"]
    samples = term["pv_samples"] if view_mode == "Discounted PV Today" else term["price_samples"]
    is_shock = term["is_shock"]
    p10 = term["pv_p10"] if view_mode == "Discounted PV Today" else term["price_p10"]
    p50 = term["pv_p50"] if view_mode == "Discounted PV Today" else term["price_p50"]
    p90 = term["pv_p90"] if view_mode == "Discounted PV Today" else term["price_p90"]

    # Trim extreme 0.5% right tail for clean visual framing
    hi_clip = float(np.percentile(samples, 99.2))
    lo_clip = max(0.0, float(np.percentile(samples, 0.5)) * 0.92)
    mask_vis = samples <= hi_clip
    norm_s = samples[mask_vis & (~is_shock)]
    shock_s = samples[mask_vis & is_shock]

    fig = go.Figure()
    if len(norm_s):
        fig.add_trace(go.Histogram(
            x=norm_s, name="Normal Regime Paths",
            marker_color="rgba(79,70,229,0.68)", nbinsx=55,
            hovertemplate=cur + "%{x:,.0f}: %{y} paths<extra></extra>",
        ))
    if len(shock_s):
        fig.add_trace(go.Histogram(
            x=shock_s, name=f"Downturn Shock Paths ({term['shock_rate_actual']:.0f}%)",
            marker_color="rgba(239,68,68,0.72)", nbinsx=55,
            hovertemplate=cur + "%{x:,.0f}: %{y} shock paths<extra></extra>",
        ))

    for lab, x, col, dash in (
        ("P10", p10, "#dc2626", "dot"),
        ("P50", p50, "#4f46e5", "dash"),
        ("P90", p90, "#16a34a", "dot"),
    ):
        fig.add_vline(
            x=x, line=dict(color=col, dash=dash, width=1.6),
            annotation_text=f"{lab} {cur}{x:,.0f}",
            annotation_position="top right" if lab != "P10" else "top left",
            annotation_font=dict(size=10.5, color=col),
        )
    fig.add_vline(
        x=price, line=dict(color="#0f172a", width=2.8),
        annotation_text=f"<b>CMP {cur}{price:,.0f}</b>",
        annotation_position="bottom right",
        annotation_font=dict(size=11, color="#0f172a"),
    )

    ttl = (
        f"<b>Fair Value Today (PV) Distribution · {sim['n_sims']:,} Paths</b>"
        if view_mode == "Discounted PV Today"
        else f"<b>Year-{sim['horizon_years']} Projected Price Distribution · {sim['n_sims']:,} Paths</b>"
    )
    fig.update_layout(
        barmode="stack",
        height=330,
        margin=dict(l=12, r=16, t=42, b=16),
        title=dict(text=ttl, x=0, font=dict(size=13.5)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis=dict(title=f"{cur} / share", range=[lo_clip, max(hi_clip, price * 1.08)]),
        yaxis=dict(title="Simulated Paths", gridcolor="rgba(128,128,128,0.15)"),
    )
    return fig


def build_tornado_chart(tornado: List[Dict[str, Any]], *, cur: str = "₹") -> go.Figure:
    """Diverging sensitivity bar chart showing ₹ impact on P50 Fair Value Today per lever."""
    rows = list(reversed(tornado))
    labels = [r["lever"] for r in rows]
    lo_d = [r["lo_delta"] for r in rows]
    hi_d = [r["hi_delta"] for r in rows]
    lo_txt = [f"{r['lo_label']} ({r['lo_delta']:+,.0f})" for r in rows]
    hi_txt = [f"{r['hi_label']} ({r['hi_delta']:+,.0f})" for r in rows]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=labels, x=lo_d, name="Lower Setting", orientation="h",
        marker_color="rgba(239,68,68,0.78)", text=lo_txt, textposition="outside",
        hovertemplate="<b>%{y}</b> → %{text}<extra></extra>",
    ))
    fig.add_trace(go.Bar(
        y=labels, x=hi_d, name="Higher Setting", orientation="h",
        marker_color="rgba(22,163,74,0.78)", text=hi_txt, textposition="outside",
        hovertemplate="<b>%{y}</b> → %{text}<extra></extra>",
    ))
    fig.add_vline(x=0.0, line=dict(color="#475569", width=1.4))
    max_abs = max([abs(x) for x in lo_d + hi_d] + [25.0]) * 1.38
    fig.update_layout(
        barmode="overlay",
        height=330,
        margin=dict(l=12, r=24, t=42, b=16),
        title=dict(text=f"<b>Which Lever Moves Fair Value (P50 PV) Most? ({cur}/share)</b>", x=0, font=dict(size=13.5)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis=dict(title=f"Δ P50 Fair Value Today ({cur}/share)", range=[-max_abs, max_abs], gridcolor="rgba(128,128,128,0.15)"),
        yaxis=dict(showgrid=False),
    )
    return fig


def _apply_preset_to_state(prefix: str, p: MonteCarloParams) -> None:
    """Write all slider defaults for `prefix` into `st.session_state`."""
    mapping = {
        "horizon": int(p.horizon_years),
        "hurdle": float(p.hurdle_pct),
        "mult_corr": float(p.mult_corr),
        "shock_prob": float(p.shock_prob_pct),
        "div_yield": float(p.div_yield_pct),
        "dilution": float(p.dilution_pct),
        "n_sims": int(p.n_sims),
        "seed": int(p.seed),
    }
    if p.mode == "BFSI":
        mapping.update({
            "roe": float(p.roe_pct),
            "roe_sd": float(p.roe_sd_pp),
            "payout": float(p.payout_pct),
            "exit_pb": float(p.exit_pb),
            "exit_pb_sd": float(p.exit_pb_sd),
            "shock_roe": float(p.shock_roe_hit_pp),
            "shock_pb": float(p.shock_pb_hit_pct),
        })
    else:
        mapping.update({
            "sales_g": float(p.sales_growth_pct),
            "sales_g_sd": float(p.sales_growth_sd_pct),
            "term_opm": float(p.term_opm_pct),
            "term_opm_sd": float(p.term_opm_sd_pp),
            "exit_pe": float(p.exit_pe),
            "exit_pe_sd": float(p.exit_pe_sd),
            "roic_tgt": float(p.roic_target_pct),
            "link_roic": bool(p.link_roic_to_mult),
            "shock_sales": float(p.shock_sales_hit_pp),
            "shock_opm": float(p.shock_opm_hit_pp),
            "shock_pe": float(p.shock_pe_hit_pct),
        })
    for k, v in mapping.items():
        st.session_state[f"{prefix}_{k}"] = v


def render_live_monte_carlo_tab(
    sym: str,
    res: Dict[str, Any] | None,
    *,
    cur: str = "₹",
    key_prefix: str = "lmc",
) -> None:
    """Render the interactive Live Monte Carlo Sandbox tab for any valued stock."""
    if not res or res.get("status") != "OK":
        reason = (res or {}).get("reason", "stock has insufficient valuation data")
        st.info(f"Live Monte Carlo Sandbox requires an in-scope valuation seed ({reason}).")
        return

    base_p = seed_params_from_valuation(res)
    prefix = f"{key_prefix}_{base_p.symbol}"

    # Initialize fresh defaults whenever a new ticker is opened
    if st.session_state.get(f"{prefix}_init") is not True:
        _apply_preset_to_state(prefix, base_p)
        st.session_state[f"{prefix}_init"] = True

    st.caption(
        f"**Interactive What-If Simulator for `{base_p.symbol}`** — pre-seeded from live Valuation v6.2 "
        f"(CMP {cur}{base_p.price:,.1f}). Move any lever below to test volume growth, OPM resilience, "
        f"ROIC quality, P/E perception, or a cyclical downturn shock in real time."
    )

    # 1-Click Scenario Preset Bar
    pb1, pb2, pb3, pb4 = st.columns(4)
    if pb1.button("🔄 v6.2 Baseline", key=f"{prefix}_btn_base", width="stretch"):
        _apply_preset_to_state(prefix, build_preset_params(base_p, "baseline"))
        st.rerun()
    if pb2.button("🚀 Bull / Sustaining", key=f"{prefix}_btn_bull", width="stretch"):
        _apply_preset_to_state(prefix, build_preset_params(base_p, "bull_sustaining"))
        st.rerun()
    if pb3.button("⚖️ Blended (65/35 Cycle)", key=f"{prefix}_btn_blend", width="stretch"):
        _apply_preset_to_state(prefix, build_preset_params(base_p, "blended_cycle"))
        st.rerun()
    if pb4.button("🐻 Cycle Downturn Stress", key=f"{prefix}_btn_bear", width="stretch"):
        _apply_preset_to_state(prefix, build_preset_params(base_p, "bear_downturn"))
        st.rerun()

    # 3-Column Live Lever Control Panel
    c_biz, c_mult, c_shock = st.columns(3)

    if base_p.mode == "BFSI":
        with c_biz:
            st.markdown("##### 📈 Banking / NBFC Business Levers")
            roe_pct = st.slider("Sustainable ROE (%)", 3.0, 30.0, step=0.5, key=f"{prefix}_roe")
            roe_sd_pp = st.slider("ROE Uncertainty (±σ pp)", 0.5, 6.0, step=0.5, key=f"{prefix}_roe_sd")
            payout_pct = st.slider("Dividend Payout (%)", 0.0, 70.0, step=1.0, key=f"{prefix}_payout")
            st.caption(f"Starting BVPS: **{cur}{base_p.bvps_0:,.1f}** · Retention: **{100 - payout_pct:.0f}%**")
        with c_mult:
            st.markdown("##### 🎭 Perception (Exit P/B) & Horizon")
            pb_max = max(6.0, round(base_p.spot_pb * 2.0, 1))
            exit_pb = st.slider("Base Exit P/B (×)", 0.4, pb_max, step=0.1, key=f"{prefix}_exit_pb",
                                help=f"Spot P/B: {base_p.spot_pb:.2f}× · 5Y Med: {base_p.own_5y_med_mult:.2f}× · Peers: {base_p.peer_med_mult:.2f}×")
            exit_pb_sd = st.slider("Exit P/B Uncertainty (±σ ×)", 0.1, max(1.5, round(exit_pb * 0.5, 1)), step=0.05, key=f"{prefix}_exit_pb_sd")
            mult_corr = st.slider("ROE ↔ P/B Correlation (ρ)", -0.60, 0.50, step=0.05, key=f"{prefix}_mult_corr",
                                  help="Negative = give-back; Positive = pro-cyclical re-rating.")
            h_col1, h_col2 = st.columns(2)
            horizon = h_col1.select_slider("Horizon (Yrs)", options=[2, 3, 5], key=f"{prefix}_horizon")
            hurdle = h_col2.slider("Hurdle (%)", 8.0, 20.0, step=0.5, key=f"{prefix}_hurdle")
        with c_shock:
            st.markdown("##### ⚡ Credit-Cycle Shock")
            shock_prob = st.slider("Credit Shock Probability (%)", 0.0, 70.0, step=5.0, key=f"{prefix}_shock_prob")
            shock_roe = st.slider("ROE Hit in Shock (pp)", -10.0, 0.0, step=0.5, key=f"{prefix}_shock_roe")
            shock_pb = st.slider("P/B Perception Hit (%)", -50.0, 0.0, step=5.0, key=f"{prefix}_shock_pb")
    else:
        with c_biz:
            st.markdown("##### 📈 Business & ROIC Levers")
            sales_g = st.slider("Annual Sales Growth (%)", -10.0, 40.0, step=0.5, key=f"{prefix}_sales_g")
            sales_g_sd = st.slider("Sales Growth Uncertainty (±σ %)", 1.0, 18.0, step=0.5, key=f"{prefix}_sales_g_sd")
            opm_hi = max(35.0, round(base_p.opm_0_pct * 1.6, 0))
            term_opm = st.slider(
                f"Year-N Terminal OPM (%)  [TTM: {base_p.opm_0_pct:.1f}%]",
                2.0, min(opm_hi, 75.0), step=0.5, key=f"{prefix}_term_opm",
            )
            term_opm_sd = st.slider("OPM Uncertainty (±σ pp)", 0.5, 6.0, step=0.25, key=f"{prefix}_term_opm_sd")
            roic_tgt = st.slider(
                f"Target Operating ROIC (%)  [Now: {base_p.roic_base_pct:.1f}%]",
                4.0, max(45.0, round(base_p.roic_base_pct * 1.6, 0)), step=0.5, key=f"{prefix}_roic_tgt",
            )
            link_roic = st.toggle("Link ROIC Δ to Exit P/E quality", key=f"{prefix}_link_roic",
                                  help="Raises/lowers exit P/E smoothly (bounded ±25%) when Target ROIC moves above/below current ROIC.")
        with c_mult:
            st.markdown("##### 🎭 Perception (Exit P/E) & Horizon")
            pe_max = max(50.0, round(max(base_p.spot_pe, base_p.exit_pe) * 2.0, 0))
            exit_pe = st.slider(
                f"Base Exit P/E (×)  [Spot: {base_p.spot_pe:.1f}×]",
                4.0, min(pe_max, 120.0), step=0.5, key=f"{prefix}_exit_pe",
                help=f"Spot P/E: {base_p.spot_pe:.1f}× · 5Y Med: {base_p.own_5y_med_mult:.1f}× · Peers: {base_p.peer_med_mult:.1f}×",
            )
            exit_pe_sd = st.slider("Exit P/E Uncertainty (±σ ×)", 1.0, max(12.0, round(exit_pe * 0.45, 0)), step=0.5, key=f"{prefix}_exit_pe_sd")
            mult_corr = st.slider(
                "EPS ↔ P/E Correlation (ρ)", -0.60, 0.50, step=0.05, key=f"{prefix}_mult_corr",
                help="Negative (−0.35) = v6.2 give-back (strong EPS compresses P/E); Positive (+0.30) = pro-cyclical re-rating.",
            )
            h_col1, h_col2 = st.columns(2)
            horizon = h_col1.select_slider("Horizon (Yrs)", options=[2, 3, 5], key=f"{prefix}_horizon")
            hurdle = h_col2.slider("Hurdle (%)", 8.0, 20.0, step=0.5, key=f"{prefix}_hurdle")
        with c_shock:
            st.markdown("##### ⚡ Cycle Downturn / Stress Shock")
            shock_prob = st.slider("Downturn Probability (%)", 0.0, 70.0, step=5.0, key=f"{prefix}_shock_prob",
                                   help="Probability that a simulated path hits a sector/macro downturn (e.g., 2W slowdown or RM spike).")
            shock_sales = st.slider("Sales Growth Hit (pp)", -30.0, 0.0, step=1.0, key=f"{prefix}_shock_sales")
            shock_opm = st.slider("OPM Hit in Downturn (pp)", -8.0, 0.0, step=0.5, key=f"{prefix}_shock_opm")
            shock_pe = st.slider("Perception / P/E Hit (%)", -50.0, 0.0, step=5.0, key=f"{prefix}_shock_pe")

    with st.expander("⚙️ Advanced Settings (Dividend Yield, Dilution, Simulation Count, Seed)", expanded=False):
        a1, a2, a3, a4 = st.columns(4)
        div_yield = a1.slider("Dividend Yield (%)", 0.0, 8.0, step=0.1, key=f"{prefix}_div_yield")
        dilution = a2.slider("Annual Share Dilution (%)", 0.0, 8.0, step=0.25, key=f"{prefix}_dilution")
        n_sims = a3.select_slider("Simulations", options=[5_000, 10_000, 25_000], key=f"{prefix}_n_sims")
        seed = int(a4.number_input("Random Seed", min_value=1, max_value=99999, step=1, key=f"{prefix}_seed"))

    # Assemble active MonteCarloParams
    if base_p.mode == "BFSI":
        active_p = replace(
            base_p,
            horizon_years=int(horizon),
            hurdle_pct=float(hurdle),
            mult_corr=float(mult_corr),
            div_yield_pct=float(div_yield),
            dilution_pct=float(dilution),
            n_sims=int(n_sims),
            seed=seed,
            roe_pct=float(roe_pct),
            roe_sd_pp=float(roe_sd_pp),
            payout_pct=float(payout_pct),
            exit_pb=float(exit_pb),
            exit_pb_sd=float(exit_pb_sd),
            shock_prob_pct=float(shock_prob),
            shock_roe_hit_pp=float(shock_roe),
            shock_pb_hit_pct=float(shock_pb),
        )
    else:
        active_p = replace(
            base_p,
            horizon_years=int(horizon),
            hurdle_pct=float(hurdle),
            mult_corr=float(mult_corr),
            div_yield_pct=float(div_yield),
            dilution_pct=float(dilution),
            n_sims=int(n_sims),
            seed=seed,
            sales_growth_pct=float(sales_g),
            sales_growth_sd_pct=float(sales_g_sd),
            term_opm_pct=float(term_opm),
            term_opm_sd_pp=float(term_opm_sd),
            exit_pe=float(exit_pe),
            exit_pe_sd=float(exit_pe_sd),
            roic_target_pct=float(roic_tgt),
            link_roic_to_mult=bool(link_roic),
            shock_prob_pct=float(shock_prob),
            shock_sales_hit_pp=float(shock_sales),
            shock_opm_hit_pp=float(shock_opm),
            shock_pe_hit_pct=float(shock_pe),
        )

    sim = run_live_monte_carlo(active_p)
    term = sim["terminal"]
    H = sim["horizon_years"]

    # ROIC self-funded growth reality check (Non-BFSI)
    if base_p.mode != "BFSI" and active_p.sales_growth_pct > sim["self_funded_growth_pct"] + 2.0:
        st.info(
            f"💡 **Capital Efficiency Check:** Target Sales Growth (**{active_p.sales_growth_pct:.1f}%**) exceeds "
            f"internal self-funded ROIC capacity (**{sim['self_funded_growth_pct']:.1f}%** = ROIC × retention) — "
            f"implies debt or equity funding if asset turns stay constant."
        )

    # 4 Spacious KPI Cards (Apples-to-Apples Units)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Simulated Fair Value Today (P50 PV)",
        f"{cur}{term['pv_p50']:,.0f}",
        f"{term['upside_pv_p50_pct']:+.1f}% vs CMP · 80% PV: {cur}{term['pv_p10']:,.0f}–{cur}{term['pv_p90']:,.0f}",
        delta_color="off",
        help=f"Discounted Present Value today across {sim['n_sims']:,} paths at your {active_p.hurdle_pct:.1f}% hurdle rate.",
    )
    k2.metric(
        f"Year-{H} Projected Price (P50)",
        f"{cur}{term['price_p50']:,.0f}",
        f"Bear P10 {cur}{term['price_p10']:,.0f} · Bull P90 {cur}{term['price_p90']:,.0f}",
        delta_color="off",
        help=f"Undiscounted Year-{H} stock price distribution (before dividends).",
    )
    k3.metric(
        f"Simulated {H}Y Total CAGR at CMP",
        f"{term['cagr_p50']:+.1f}%/yr",
        f"P10 {term['cagr_p10']:+.1f}% to P90 {term['cagr_p90']:+.1f}% · Hurdle {active_p.hurdle_pct:.1f}%",
        delta_color="off",
        help=f"Annualized {H}-year total return (price + dividends) if bought at CMP {cur}{active_p.price:,.1f}.",
    )
    k4.metric(
        f"Odds of Beating Hurdle ({active_p.hurdle_pct:.1f}%)",
        f"{term['prob_beat_hurdle']:.0f}%",
        f"Beat CMP: {term['prob_beat_cmp']:.0f}% · Crash <−20%: {term['prob_crash_20pct']:.0f}%",
        delta_color="off",
        help="Share of simulated paths whose discounted PV beats CMP (Beat Hurdle), whose terminal price beats CMP, or falls >20%.",
    )

    # Chart 1: Fair Value & Price Evolution Over Time
    v_mode = st.radio(
        "Evolution Chart View",
        ["Projected Price", "Discounted PV Today"],
        horizontal=True,
        key=f"{prefix}_traj_view",
        label_visibility="collapsed",
    )
    st.plotly_chart(
        build_trajectory_chart(sim, active_p.price, view_mode=v_mode, cur=cur),
        width="stretch",
        config={"displayModeBar": False},
        key=f"{prefix}_traj_ch",
    )

    # Charts 2 & 3 side-by-side: Terminal Distribution + Sensitivity Tornado
    ch_l, ch_r = st.columns([1.15, 1.0])
    with ch_l:
        dist_mode = "Discounted PV Today" if v_mode == "Discounted PV Today" else "Projected Price"
        st.plotly_chart(
            build_distribution_chart(sim, active_p.price, view_mode=dist_mode, cur=cur),
            width="stretch",
            config={"displayModeBar": False},
            key=f"{prefix}_dist_ch",
        )
    with ch_r:
        tornado = compute_tornado_sensitivity(active_p)
        st.plotly_chart(
            build_tornado_chart(tornado, cur=cur),
            width="stretch",
            config={"displayModeBar": False},
            key=f"{prefix}_torn_ch",
        )

    # Year-by-Year Simulation Summary Table
    st.markdown(f"**📋 Year-by-Year Simulated Path (`{active_p.symbol}` · {sim['n_sims']:,} paths)**")
    yr_rows = []
    m_lbl = "BVPS" if base_p.mode == "BFSI" else "EPS"
    op_lbl = "Med ROE %" if base_p.mode == "BFSI" else "Med OPM %"
    mult_lbl = "Med Exit P/B" if base_p.mode == "BFSI" else "Med Exit P/E"
    for y in sim["yearly"][1:]:
        row_d: Dict[str, Any] = {"Year": y["label"]}
        if base_p.mode != "BFSI":
            row_d[f"Med Sales/sh ({cur})"] = round(y["sales_p50"], 1)
        row_d[op_lbl] = round(y["margin_or_roe"], 1)
        row_d[f"{m_lbl} P10 / P50 / P90"] = f"{y['metric']['p10']:,.1f} / {y['metric']['p50']:,.1f} / {y['metric']['p90']:,.1f}"
        row_d[mult_lbl] = round(y["mult_p50"], 2 if base_p.mode == "BFSI" else 1)
        row_d[f"Price P10 / P50 / P90 ({cur})"] = f"{y['proj_price']['p10']:,.0f} / {y['proj_price']['p50']:,.0f} / {y['proj_price']['p90']:,.0f}"
        row_d[f"PV Today P50 ({cur})"] = round(y["pv_today"]["p50"], 0)
        row_d["Total CAGR P50"] = f"{y['cagr_p50']:+.1f}%/yr"
        yr_rows.append(row_d)
    st.dataframe(pd.DataFrame(yr_rows), hide_index=True, width="stretch")
