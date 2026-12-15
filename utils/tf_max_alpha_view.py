"""Trend Scanner -> 🏆 TF-MaxAlpha tab (G4c V3-Cycle Shielded & TF-MaxAlpha Full Throttle)."""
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


def _render_leaderboard(rows: list[dict], rank_col: str, score_col: str, title: str) -> None:
    if not rows:
        st.caption("No eligible candidates in this book today.")
        return
    st.markdown(f"#### {title}")
    tdf = pd.DataFrame(rows)
    show_cols = [c for c in (
        rank_col, "symbol", "industry", "v3_state", "top5_sector", score_col, "close", "dist_dma100_pct",
        "sales_yoy", "pat_yoy", "d_opm", "roce", "ret_12m_10d_pct", "fip_ppos_pct", "med_turn_cr",
    ) if c in tdf.columns]
    st.dataframe(
        tdf[show_cols],
        hide_index=True,
        use_container_width=True,
        height=min(len(tdf) * 35 + 42, 540),
        column_config={
            rank_col: st.column_config.NumberColumn("#", format="%d", width="small"),
            "symbol": st.column_config.TextColumn("Stock"),
            "industry": st.column_config.TextColumn("Sub-Industry"),
            "v3_state": st.column_config.TextColumn("Cycle State"),
            "top5_sector": st.column_config.CheckboxColumn("Top-5"),
            score_col: st.column_config.NumberColumn("Score", format="%.2f"),
            "close": st.column_config.NumberColumn("Close", format="₹%.1f"),
            "dist_dma100_pct": st.column_config.NumberColumn("vs 100-DMA", format="%+.1f%%"),
            "sales_yoy": st.column_config.NumberColumn("Sales YoY", format="%+.1f%%"),
            "pat_yoy": st.column_config.NumberColumn("PAT YoY", format="%+.1f%%"),
            "d_opm": st.column_config.NumberColumn("OPM Δ", format="%+.1f pp"),
            "roce": st.column_config.NumberColumn("ROCE", format="%.1f%%"),
            "ret_12m_10d_pct": st.column_config.NumberColumn("12M-10d Ret", format="%+.1f%%"),
            "fip_ppos_pct": st.column_config.NumberColumn("FIP %Pos", format="%.1f%%"),
            "med_turn_cr": st.column_config.NumberColumn("Turnover", format="₹%.1fCr"),
        },
    )


def _render_queue_and_holdings(aq: list[dict], holds: list[dict], label: str) -> None:
    if aq:
        st.markdown(f"#### 📬 {label} — Next-Open Action Queue ({len(aq)} order{'s' if len(aq) != 1 else ''})")
        st.dataframe(pd.DataFrame(aq), hide_index=True, use_container_width=True)
    if holds:
        st.markdown(f"#### 📦 {label} — Active Forward Holdings ({len(holds)})")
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


def render(df: pd.DataFrame | None = None) -> None:
    snap = _load_snapshot(".")
    if not snap:
        st.info("TF-MaxAlpha forward snapshot not generated yet. Run `python -m utils.tf_max_alpha` or wait for the next EOD run.")
        return

    dual = snap.get("dual_allocation") or {}
    prov = snap.get("backtest_10y_provenance") or {}
    as_of_lbl = pd.Timestamp(snap["as_of"]).strftime("%d %b %Y") if snap.get("as_of") else None
    inc_lbl = pd.Timestamp(snap["inception_date"]).strftime("%d %b '%y") if snap.get("inception_date") else "08 Dec '26"

    # 1-Click Mode Switcher: G4c Shielded vs TF-MaxAlpha Full vs NextGen Shadow vs Side-by-Side
    mode_opts = ["G4C", "FULL", "NEXTGEN", "BOTH"]
    mode_labs = {
        "G4C": "🛡️ G4c — V3-Cycle Shielded (Frozen)",
        "FULL": "🚀 TF-MaxAlpha — Full Throttle (Frozen)",
        "NEXTGEN": "🧪 NextGen Shadow (Qtr EI + OPM/CWIP)",
        "BOTH": "⚖️ Side-by-Side Comparison",
    }
    if hasattr(st, "segmented_control"):
        mode = st.segmented_control(
            "Book View", mode_opts, default="G4C", format_func=lambda k: mode_labs[k],
            key="tf_book_mode", label_visibility="collapsed",
        ) or "G4C"
    else:
        mode = st.radio(
            "Book View", mode_opts, format_func=lambda k: mode_labs[k],
            horizontal=True, key="tf_book_mode", label_visibility="collapsed",
        ) or "G4C"

    g4c_sub = (
        f"Invested: <b>{float(snap.get('g4c_equity_pct', 0.0)):.1f}%</b> · "
        f"6% T-Bill cash: <b>{float(snap.get('g4c_cash_pct', 100.0)):.1f}%</b> · "
        f"V3-Cycle throttle: <b>{float(snap.get('g4c_throttle_pct', 50.0)):.0f}%</b>"
    )
    tf_sub = (
        f"Invested: <b>{float(snap.get('equity_pct', 0.0)):.1f}%</b> · "
        f"6% T-Bill ramp cash: <b>{float(snap.get('cash_pct', 100.0)):.1f}%</b> · "
        f"Eligible: <b>{int(snap.get('eligible_count', 0))}</b> stocks"
    )

    # Hero Cards
    if mode == "G4C":
        st.markdown(
            hero_pnl_card(
                portfolio_value=float(snap.get("g4c_nav", tfm.INITIAL_CAPITAL)),
                return_pct=float(snap.get("g4c_return_pct", 0.0)),
                holdings_count=int(snap.get("g4c_holdings_count", 0)),
                strategy_name="🛡️ G4c · V3-Cycle Shielded",
                since=inc_lbl,
                as_of=as_of_lbl,
                strategy_desc=f"All-Clean V3-Cycle × Stage-2 EI · Throttle {float(snap.get('g4c_throttle_pct', 50)):.0f}%",
                max_positions_desc=f"{tfm.N_SLOTS} equal-weight · max 3/sector · 6% T-Bill",
                return_decimals=2,
                sub_note=g4c_sub,
            ),
            unsafe_allow_html=True,
        )
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("V3-Cycle Regime", str(snap.get("g4c_regime", "NORMAL")), f"rot_6m = {snap.get('g4c_rot_6m', 0)}/6", delta_color="off")
        m2.metric("Equity Throttle", f"{float(snap.get('g4c_throttle_pct', 50)):.0f}%", f"{100 - float(snap.get('g4c_throttle_pct', 50)):.0f}% in 6% T-Bill", delta_color="off")
        m3.metric("Clean Eligible Pool", int(snap.get("g4c_eligible_count", 0)), f"of {snap.get('eligible_count', 0)} total EI", delta_color="off")
        m4.metric("10Y Verified Calmar", f"{prov.get('g4c_calmar', 1.21):.2f}", f"{prov.get('g4c_cagr_pct', 26.5)}% CAGR · {prov.get('g4c_maxdd_pct', -21.9)}% DD", delta_color="off")
        st.caption(
            f"Frozen Hash: `{snap.get('g4c_rule_hash', '')}` · Bans `HARD_EXIT` sectors (`{snap.get('clean_sectors_count', 0)}` Clean/Start sectors allowed) & scales exposure via `V3-Cycle` Continuous Throttle · "
            f"`2023–26` PIT Backtest: **+{prov.get('g4c_23_26_cagr_pct', 34.7)}% CAGR · {prov.get('g4c_23_26_sharpe', 1.51)} Sharpe · {prov.get('g4c_23_26_maxdd_pct', -13.1)}% MaxDD**."
        )
    elif mode == "FULL":
        st.markdown(
            hero_pnl_card(
                portfolio_value=float(snap.get("tf_nav", tfm.INITIAL_CAPITAL)),
                return_pct=float(snap.get("tf_return_pct", 0.0)),
                holdings_count=int(snap.get("holdings_count", 0)),
                strategy_name="🚀 TF-MaxAlpha Full-Throttle",
                since=inc_lbl,
                as_of=as_of_lbl,
                strategy_desc="50% V3B Tech + 50% PIT Fund + Top-5 Boost",
                max_positions_desc=f"{tfm.N_SLOTS} equal-weight · 4 staggered tranches",
                return_decimals=2,
                sub_note=tf_sub,
            ),
            unsafe_allow_html=True,
        )
        st.caption(
            f"Frozen Hash: `{snap.get('rule_hash', '')}` · Eligible: **{snap.get('eligible_count', 0)}** stocks · "
            f"10Y PIT Backtest (`2016–2026`): **Standalone {prov.get('standalone_cagr_pct', 28.2)}% CAGR / {prov.get('standalone_sharpe', 1.00)} Sharpe / {prov.get('standalone_maxdd_pct', -37.9)}% MaxDD** · "
            f"**Dual-MaxAlpha {prov.get('dual_cagr_pct', 28.8)}% CAGR / {prov.get('dual_sharpe', 1.09)} Sharpe / {prov.get('dual_maxdd_pct', -28.8)}% MaxDD ({prov.get('dual_calmar', 1.00)} Calmar, 8/8 starts)**."
        )
    elif mode == "NEXTGEN":
        from utils import workflow_v3_shadow as _sh
        sh_path = os.path.join(".", _sh.SNAPSHOT_FILE)
        sh_snap = None
        if os.path.exists(sh_path):
            try:
                with open(sh_path, "r", encoding="utf-8") as fh:
                    sh_snap = json.load(fh)
            except Exception:
                sh_snap = None
        if not sh_snap:
            st.info("Workflow-v3-NextGen Shadow book has not run yet. Click below or wait for the next EOD run.")
            if st.button("🧪 Initialize Shadow Book Now", key="wfv3_init_btn"):
                with st.spinner("Running Workflow-v3-NextGen Shadow Book…"):
                    _sh.update_shadow_book(".")
                st.rerun()
            return
        sh_sub = (
            f"SHADOW PAPER TEST (Session #{sh_snap.get('sessions_live', 0)}/45) · "
            f"Invested: <b>{float(sh_snap.get('equity_pct', 0.0)):.1f}%</b> · "
            f"Throttle: <b>{float(sh_snap.get('throttle_pct', 50.0)):.0f}%</b>"
        )
        st.markdown(
            hero_pnl_card(
                portfolio_value=float(sh_snap.get("nav", _sh.INITIAL_CAPITAL)),
                return_pct=float(sh_snap.get("return_pct", 0.0)),
                holdings_count=int(sh_snap.get("holdings_count", 0)),
                strategy_name="🧪 Workflow-v3-NextGen (Shadow)",
                since=pd.Timestamp(sh_snap["inception_date"]).strftime("%d %b '%y") if sh_snap.get("inception_date") else inc_lbl,
                as_of=pd.Timestamp(sh_snap["as_of"]).strftime("%d %b %Y") if sh_snap.get("as_of") else as_of_lbl,
                strategy_desc="G4c Shielded + Qtr EI (+48d) + OPM/CWIP + Bank Native",
                max_positions_desc="15 equal-weight · Shadow paper-test beside frozen G4c",
                return_decimals=2,
                sub_note=sh_sub,
            ),
            unsafe_allow_html=True,
        )
        st.info(
            "**📘 Plain-English Shadow Mode Note:** This book tests our 10-year & 3-year backtest winners "
            "(**+20.8% 10Y / +25.2% 3Y**, **+2.0% in 2025–26**) live side-by-side against frozen `G4c` for 8–12 weeks "
            "without altering ANY frozen model book (`G4c`, `V3-Lean`, `V3-Cycle`, `DNA3`, `TF-MaxAlpha` stay 100% untouched)."
        )
        _render_queue_and_holdings(sh_snap.get("action_queue") or [], sh_snap.get("holdings") or [], "🧪 NextGen Shadow")
        sh_rows = sh_snap.get("top_ranked") or []
        if sh_rows:
            st.markdown(f"#### 🧪 NextGen Shadow Top-25 Candidates (as of {sh_snap.get('as_of')})")
            st.dataframe(pd.DataFrame(sh_rows), hide_index=True, use_container_width=True, height=min(len(sh_rows) * 35 + 42, 540))
        return
    else:
        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown(
                hero_pnl_card(
                    portfolio_value=float(snap.get("g4c_nav", tfm.INITIAL_CAPITAL)),
                    return_pct=float(snap.get("g4c_return_pct", 0.0)),
                    holdings_count=int(snap.get("g4c_holdings_count", 0)),
                    strategy_name="🛡️ G4c Shielded",
                    since=inc_lbl,
                    as_of=as_of_lbl,
                    strategy_desc=f"Clean Sectors Only · {float(snap.get('g4c_throttle_pct', 50)):.0f}% Throttle",
                    max_positions_desc="10Y: 26.5% · 1.16 Sharpe · -21.9% DD",
                    return_decimals=2,
                    sub_note=g4c_sub,
                ),
                unsafe_allow_html=True,
            )
        with c_right:
            st.markdown(
                hero_pnl_card(
                    portfolio_value=float(snap.get("tf_nav", tfm.INITIAL_CAPITAL)),
                    return_pct=float(snap.get("tf_return_pct", 0.0)),
                    holdings_count=int(snap.get("holdings_count", 0)),
                    strategy_name="🚀 TF-MaxAlpha Full",
                    since=inc_lbl,
                    as_of=as_of_lbl,
                    strategy_desc="All Sectors + Top-5 Boost · 100% Invested",
                    max_positions_desc="10Y: 28.2% · 1.00 Sharpe · -37.9% DD",
                    return_decimals=2,
                    sub_note=tf_sub,
                ),
                unsafe_allow_html=True,
            )

    # Dual-MaxAlpha Allocator Strip
    st.markdown("#### 🧭 Live Dual-MaxAlpha Regime Allocator (`V3-Lean` + `TF-MaxAlpha`)")
    d1, d2, d3, d4 = st.columns([1.6, 1.0, 1.0, 1.0])
    d1.metric("Breadth Regime", dual.get("label", "—"), f"{dual.get('b200_pct', 0):.1f}% > 200-DMA", delta_color="off")
    d2.metric("⚡ V3-Lean Target", f"{dual.get('v3_lean_pct', 25)}%")
    d3.metric("🏆 TF-MaxAlpha Target", f"{dual.get('tf_max_alpha_pct', 75)}%")
    d4.metric("💵 Cash (LIQUIDBEES)", f"{dual.get('cash_pct', 0)}%")
    if dual.get("rationale"):
        st.caption(dual["rationale"])

    # Side-by-Side Equity Curve (once >= 2 sessions live)
    if os.path.exists(tfm.EQUITY_FILE):
        try:
            eq = pd.read_csv(tfm.EQUITY_FILE)
            if len(eq) >= 2:
                import plotly.graph_objects as go
                eq["date"] = pd.to_datetime(eq["date"])
                base_cap = float(snap.get("initial_capital", tfm.INITIAL_CAPITAL))
                fig = go.Figure()
                if "g4c_nav" in eq.columns:
                    fig.add_trace(go.Scatter(x=eq["date"], y=eq["g4c_nav"] / base_cap * 100.0, name="🛡️ G4c Shielded", mode="lines+markers", line=dict(color="#00A389", width=3)))
                fig.add_trace(go.Scatter(x=eq["date"], y=eq["tf_nav"] / base_cap * 100.0, name="🚀 TF-MaxAlpha Full", mode="lines+markers", line=dict(color="#635BFF", width=2.5)))
                if "nifty500" in eq.columns and pd.notna(eq["nifty500"].iloc[0]) and float(eq["nifty500"].iloc[0]) > 0:
                    fig.add_trace(go.Scatter(x=eq["date"], y=eq["nifty500"] / float(eq["nifty500"].iloc[0]) * 100.0, name="Nifty 500", mode="lines", line=dict(color="#666", width=1.8, dash="dot")))
                fig.update_layout(height=260, margin=dict(l=10, r=10, t=10, b=10), template="plotly_white", yaxis_title="Normalized (100=Start)")
                st.plotly_chart(fig, use_container_width=True, key="tf_max_alpha_eq_chart")
        except Exception:
            pass

    # Action Queues, Holdings & Leaderboards by Selected Mode
    if mode == "G4C":
        _render_queue_and_holdings(snap.get("g4c_action_queue") or [], snap.get("g4c_holdings") or [], "🛡️ G4c Shielded")
        _render_leaderboard(snap.get("g4c_top_ranked") or [], "g4c_rank", "g4c_score", f"🛡️ Live G4c Shielded Candidates — Clean/Start Sectors Only (as of {snap.get('as_of')})")
    elif mode == "FULL":
        _render_queue_and_holdings(snap.get("action_queue") or [], snap.get("holdings") or [], "🚀 TF-MaxAlpha Full")
        _render_leaderboard(snap.get("top_ranked") or [], "rank", "tf_score", f"🚀 Live TF-MaxAlpha Top-25 Candidates (as of {snap.get('as_of')})")
    else:
        _render_queue_and_holdings(snap.get("g4c_action_queue") or [], snap.get("g4c_holdings") or [], "🛡️ G4c Shielded")
        _render_queue_and_holdings(snap.get("action_queue") or [], snap.get("holdings") or [], "🚀 TF-MaxAlpha Full")
        _render_leaderboard(snap.get("g4c_top_ranked") or [], "g4c_rank", "g4c_score", f"🛡️ G4c Shielded Top Candidates ({snap.get('g4c_eligible_count', 0)} eligible)")
        _render_leaderboard(snap.get("top_ranked") or [], "rank", "tf_score", f"🚀 TF-MaxAlpha Full Top-25 ({snap.get('eligible_count', 0)} eligible)")

    with st.expander("🗓️ 4-Tranche Stagger Schedules & Frozen Specs", expanded=False):
        s1, s2 = st.columns(2)
        with s1:
            st.markdown("**🛡️ G4c Shielded Tranches**")
            if snap.get("g4c_tranche_schedule"):
                st.dataframe(pd.DataFrame(snap["g4c_tranche_schedule"]), hide_index=True, use_container_width=True)
            st.json(snap.get("g4c_frozen_spec") or tfm.G4C_FROZEN_SPEC)
        with s2:
            st.markdown("**🚀 TF-MaxAlpha Full Tranches**")
            if snap.get("tranche_schedule"):
                st.dataframe(pd.DataFrame(snap["tranche_schedule"]), hide_index=True, use_container_width=True)
            st.json(snap.get("frozen_spec") or tfm.FROZEN_SPEC)
