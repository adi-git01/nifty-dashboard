"""Trend Scanner -> 🏆 TF-MaxAlpha tab (Frozen 10Y-validated Techno-Funda + Dual-MaxAlpha Book)."""
from __future__ import annotations

import json
import os

import pandas as pd
import streamlit as st

from utils import tf_max_alpha as tfm
from utils.ui_components import hero_pnl_card


def _load_snapshot(root: str = ".") -> dict | None:
    p = os.path.join(root, tfm.SNAPSHOT_FILE)
    if not os.path.exists(p):
        return None
    try:
        with open(p, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


def render(df: pd.DataFrame | None = None) -> None:
    snap = _load_snapshot(".")
    if not snap:
        st.info("TF-MaxAlpha forward snapshot not generated yet. Run `python -m utils.tf_max_alpha` or wait for the next EOD run.")
        return

    dual = snap.get("dual_allocation") or {}
    prov = snap.get("backtest_10y_provenance") or {}

    # 1. Hero P&L Card + Provenance Caption
    st.markdown(
        hero_pnl_card(
            portfolio_value=float(snap.get("tf_nav", tfm.INITIAL_CAPITAL)),
            return_pct=float(snap.get("tf_return_pct", 0.0)),
            holdings_count=int(snap.get("holdings_count", 0)),
            as_of=pd.Timestamp(snap["as_of"]).strftime("%d %b %Y") if snap.get("as_of") else None,
            title="TF-MAXALPHA TECHNO-FUNDA MOCK BOOK",
            strategy_label="50% V3B Tech + 50% PIT Fund + Top-5 Sector",
            max_positions_label=f"{tfm.N_SLOTS} equal-weight · 4 staggered tranches",
        ),
        unsafe_allow_html=True,
    )
    st.caption(
        f"Frozen Rule Hash: `{snap.get('rule_hash', '')}` · Inception: `{snap.get('inception_date', '')}` · "
        f"Eligible Universe (≥₹5 Cr/d + PIT S10/P16/R12 + Stage-2): **{snap.get('eligible_count', 0)}** stocks · "
        f"10Y PIT Backtest (`2016–2026`): **Standalone {prov.get('standalone_cagr_pct', 28.2)}% CAGR / {prov.get('standalone_sharpe', 1.00)} Sharpe / {prov.get('standalone_maxdd_pct', -37.9)}% MaxDD** · "
        f"**Dual-MaxAlpha {prov.get('dual_cagr_pct', 28.8)}% CAGR / {prov.get('dual_sharpe', 1.09)} Sharpe / {prov.get('dual_maxdd_pct', -28.8)}% MaxDD ({prov.get('dual_calmar', 1.00)} Calmar, 8/8 starts beat V3-Lean)**."
    )

    # 2. Live Dual-MaxAlpha Allocator Strip (Expert 4: V3-Lean + TF-MaxAlpha + Cash)
    st.markdown("#### 🧭 Live Dual-MaxAlpha Regime Allocator (`V3-Lean` + `TF-MaxAlpha`)")
    d1, d2, d3, d4 = st.columns([1.6, 1.0, 1.0, 1.0])
    d1.metric("Breadth Regime", dual.get("label", "—"), f"{dual.get('b200_pct', 0):.1f}% > 200-DMA", delta_color="off")
    d2.metric("⚡ V3-Lean Target", f"{dual.get('v3_lean_pct', 25)}%")
    d3.metric("🏆 TF-MaxAlpha Target", f"{dual.get('tf_max_alpha_pct', 75)}%")
    d4.metric("💵 Cash (LIQUIDBEES)", f"{dual.get('cash_pct', 0)}%")
    if dual.get("rationale"):
        st.caption(dual["rationale"])

    # 3. Equity Curve (once >= 2 sessions live)
    eq_path = tfm.EQUITY_FILE
    if os.path.exists(eq_path):
        try:
            eq = pd.read_csv(eq_path)
            if len(eq) >= 2:
                import plotly.graph_objects as go
                eq["date"] = pd.to_datetime(eq["date"])
                tf_norm = eq["tf_nav"] / float(snap.get("initial_capital", tfm.INITIAL_CAPITAL)) * 100.0
                n500_norm = eq["nifty500"] / float(eq["nifty500"].iloc[0]) * 100.0
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=eq["date"], y=tf_norm, name="TF-MaxAlpha", mode="lines+markers", line=dict(color="#635BFF", width=3)))
                fig.add_trace(go.Scatter(x=eq["date"], y=n500_norm, name="Nifty 500", mode="lines", line=dict(color="#666", width=2, dash="dot")))
                fig.update_layout(height=250, margin=dict(l=10, r=10, t=10, b=10), template="plotly_white", yaxis_title="Normalized (100=Start)")
                st.plotly_chart(fig, use_container_width=True, key="tf_max_alpha_eq_chart")
        except Exception:
            pass

    # 4. Next-Open Action Queue + Active Holdings
    aq = snap.get("action_queue") or []
    if aq:
        st.markdown(f"#### 📬 Next-Open Action Queue ({len(aq)} order{'s' if len(aq) != 1 else ''} · fills T+1 Open)")
        st.dataframe(pd.DataFrame(aq), hide_index=True, use_container_width=True)

    holds = snap.get("holdings") or []
    if holds:
        st.markdown(f"#### 📦 Active Forward Holdings ({len(holds)})")
        st.dataframe(
            pd.DataFrame(holds),
            hide_index=True,
            use_container_width=True,
            column_config={
                "avg_cost": st.column_config.NumberColumn("Avg Cost", format="₹%.2f"),
                "price": st.column_config.NumberColumn("Close", format="₹%.2f"),
                "value": st.column_config.NumberColumn("Value", format="₹%.0f"),
                "weight_pct": st.column_config.NumberColumn("Weight", format="%.1f%%"),
                "pnl_pct": st.column_config.NumberColumn("P&L", format="%+.1f%%"),
            },
        )

    # 5. Live Top-25 TF-MaxAlpha Ranked Leaderboard
    top_r = snap.get("top_ranked") or []
    if top_r:
        st.markdown(f"#### 🏆 Live Top-{len(top_r)} TF-MaxAlpha Ranked Candidates (as of {snap.get('as_of')})")
        tdf = pd.DataFrame(top_r)
        show_cols = [c for c in (
            "rank", "symbol", "industry", "top5_sector", "tf_score", "close", "dist_dma100_pct",
            "sales_yoy", "pat_yoy", "d_opm", "roce", "ret_12m_10d_pct", "fip_ppos_pct", "med_turn_cr",
        ) if c in tdf.columns]
        st.dataframe(
            tdf[show_cols],
            hide_index=True,
            use_container_width=True,
            height=min(len(tdf) * 35 + 42, 560),
            column_config={
                "rank": st.column_config.NumberColumn("#", format="%d", width="small"),
                "symbol": st.column_config.TextColumn("Stock"),
                "industry": st.column_config.TextColumn("Sub-Industry"),
                "top5_sector": st.column_config.CheckboxColumn("Top-5 Cycle"),
                "tf_score": st.column_config.NumberColumn("TF Score", format="%.2f"),
                "close": st.column_config.NumberColumn("Close", format="₹%.1f"),
                "dist_dma100_pct": st.column_config.NumberColumn("vs 100-DMA", format="%+.1f%%", help="Exit trigger when <= 0% on rebalance"),
                "sales_yoy": st.column_config.NumberColumn("Sales YoY", format="%+.1f%%"),
                "pat_yoy": st.column_config.NumberColumn("PAT YoY", format="%+.1f%%"),
                "d_opm": st.column_config.NumberColumn("OPM Δ", format="%+.1f pp"),
                "roce": st.column_config.NumberColumn("ROCE", format="%.1f%%"),
                "ret_12m_10d_pct": st.column_config.NumberColumn("12M-10d Ret", format="%+.1f%%"),
                "fip_ppos_pct": st.column_config.NumberColumn("FIP %Pos", format="%.1f%%"),
                "med_turn_cr": st.column_config.NumberColumn("Turnover", format="₹%.1fCr"),
            },
        )

    # 6. Tranche Schedule + Frozen Spec Expander
    with st.expander("🗓️ 4-Tranche Stagger Schedule & Frozen Rule Spec", expanded=False):
        if snap.get("tranche_schedule"):
            st.dataframe(pd.DataFrame(snap["tranche_schedule"]), hide_index=True, use_container_width=True)
        st.json(snap.get("frozen_spec") or tfm.FROZEN_SPEC)
