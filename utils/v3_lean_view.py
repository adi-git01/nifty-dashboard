"""Trend Scanner -> ⚡ V3-Lean tab (frozen forward paper-trading ledger from 2026-12-01)."""
from __future__ import annotations

import json
import os
from typing import Optional

import numpy as np
import pandas as pd
import streamlit as st

from utils.ui_components import hero_pnl_card
from utils import v3_lean as v3


def _load_json(path: str) -> Optional[dict]:
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


def _load_csv(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def render(df: Optional[pd.DataFrame] = None) -> None:
    """Render the 4th Trend Scanner banner tab: ⚡ V3-Lean Frozen Forward Tracker."""
    snap = _load_json(v3.SNAPSHOT_FILE)
    if not snap:
        st.info(
            "⚡ **V3-Lean Forward Ledger** has not been initialized yet. "
            "Run `python -m utils.v3_lean` (or wait for the next EOD Engine run) to generate the Day-0 snapshot."
        )
        return

    ms = snap.get("market_state", {})
    vix_val = ms.get("india_vix", 0.0)
    regime_txt = ms.get("regime", "UNKNOWN")
    reg_icon = "🟢" if "RISK-ON" in regime_txt else ("🔴" if "CRISIS" in regime_txt else "🟠")
    as_of_str = snap.get("as_of", "")
    as_of_fmt = pd.Timestamp(as_of_str).strftime("%d %b %Y") if as_of_str else "—"

    # --- 1-Line Frozen Rule & Regime Strip ---
    tr_sched = snap.get("tranche_schedule", [])
    next_tr = min(tr_sched, key=lambda x: x.get("sessions_until_rebal", 99)) if tr_sched else None
    next_str = (
        f"{next_tr['tranche']} queued for next Open ({next_tr['pending_count']} orders)"
        if (next_tr and next_tr.get("pending_count", 0) > 0)
        else (f"{next_tr['tranche']} in {next_tr['sessions_until_rebal']} sessions" if next_tr else "—")
    )
    st.markdown(
        f"<div style='background:rgba(99,102,241,0.08);border:1px solid rgba(99,102,241,0.28);"
        f"border-radius:10px;padding:10px 14px;margin-bottom:12px;font-size:0.9rem;'>"
        f"<b>⚡ V3-Lean Frozen Forward Ledger</b> &nbsp;|&nbsp; "
        f"Rule Hash: <code>{snap.get('rule_hash', v3.RULE_HASH)}</code> &nbsp;|&nbsp; "
        f"Inception: <b>{snap.get('inception_date', v3.INCEPTION_SIGNAL_DATE)}</b> "
        f"({snap.get('sessions_live', 0)} live sessions) &nbsp;|&nbsp; "
        f"{reg_icon} <b>{regime_txt}</b> (India VIX: <b>{vix_val:.2f}</b>) &nbsp;|&nbsp; "
        f"Next Tranche: <b>{next_str}</b>"
        f"</div>",
        unsafe_allow_html=True,
    )

    # --- Hero Forward P&L Card ---
    inc_str = snap.get("inception_date", v3.INCEPTION_SIGNAL_DATE)
    inc_fmt = pd.Timestamp(inc_str).strftime("%d %b '%y") if inc_str else "30 Nov '26"
    holdings_list = snap.get("holdings", [])
    eq_slice_note = None
    if holdings_list:
        tot_mv = sum(float(h.get("market_val", 0.0)) for h in holdings_list)
        tot_cost = sum(
            float(h.get("market_val", 0.0)) / (1.0 + float(h.get("unrealized_pct", 0.0)) / 100.0)
            for h in holdings_list
            if (1.0 + float(h.get("unrealized_pct", 0.0)) / 100.0) > 1e-6
        )
        if tot_cost > 0:
            eq_slice_ret = (tot_mv / tot_cost - 1.0) * 100.0
            eq_slice_note = (
                f"Deployed equity slice: <b>{eq_slice_ret:+.2f}%</b> (net of 50 bps entry cost) on "
                f"<b>{snap.get('equity_pct', 0.0):.1f}%</b> invested · "
                f"<b>{snap.get('cash_pct', 0.0):.1f}%</b> in 6% T-Bill weekly tranche ramp"
            )
    st.markdown(
        hero_pnl_card(
            portfolio_value=float(snap.get("v3b_nav", v3.INITIAL_CAPITAL)),
            return_pct=float(snap.get("v3b_return_pct", 0.0)),
            holdings_count=int(snap.get("holdings_count", 0)),
            strategy_name="⚡ V3-Lean (V3B)",
            since=inc_fmt,
            as_of=as_of_fmt,
            strategy_desc="50% R12 + 50% RawFIP · 4×5d Stagger",
            max_positions_desc="12 slots / tranche",
            return_decimals=2,
            sub_note=eq_slice_note,
        ),
        unsafe_allow_html=True,
    )

    # --- 4 Compact KPI Pills ---
    eq_df = _load_csv(v3.EQUITY_FILE)
    n50_ret = n500_ret = ew_ret = 0.0
    if len(eq_df) >= 2:
        n50_ret = (float(eq_df["Nifty50"].iloc[-1]) / max(float(eq_df["Nifty50"].iloc[0]), 1e-6) - 1.0) * 100.0
        n500_ret = (float(eq_df["Nifty500"].iloc[-1]) / max(float(eq_df["Nifty500"].iloc[0]), 1e-6) - 1.0) * 100.0
        ew_ret = (float(eq_df["EW_Liquid_NAV"].iloc[-1]) / max(float(eq_df["EW_Liquid_NAV"].iloc[0]), 1e-6) - 1.0) * 100.0
    v3b_ret = float(snap.get("v3b_return_pct", 0.0))
    v3a_ret = float(snap.get("v3a_return_pct", 0.0))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Equity / T-Bill", f"{snap.get('equity_pct', 0.0):.1f}% / {snap.get('cash_pct', 0.0):.1f}%")
    c2.metric("vs Nifty 50 (Fwd)", f"{v3b_ret - n50_ret:+.2f} pp", f"N50 {n50_ret:+.2f}%")
    c3.metric("vs EW Liquid ≥₹2Cr", f"{v3b_ret - ew_ret:+.2f} pp", f"EW {ew_ret:+.2f}%")
    c4.metric("V3A 1F Control", f"{v3a_ret:+.2f}%", f"Spread {v3b_ret - v3a_ret:+.2f} pp")

    # --- Forward Equity Curve (Strictly Forward — Never Backfilled!) ---
    if len(eq_df) >= 2:
        import plotly.graph_objects as go

        eq_df["Date"] = pd.to_datetime(eq_df["Date"])
        eq_df = eq_df.sort_values("Date")
        base_b = float(eq_df["V3B_NAV"].iloc[0])
        base_a = float(eq_df["V3A_NAV"].iloc[0])
        base_50 = float(eq_df["Nifty50"].iloc[0])
        base_ew = float(eq_df["EW_Liquid_NAV"].iloc[0])

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=eq_df["Date"], y=(eq_df["V3B_NAV"] / base_b - 1.0) * 100.0,
                                 name="⚡ V3B (50% R12 + 50% RawFIP)", line=dict(color="#22c55e", width=2.8)))
        fig.add_trace(go.Scatter(x=eq_df["Date"], y=(eq_df["V3A_NAV"] / base_a - 1.0) * 100.0,
                                 name="V3A Control (100% R12)", line=dict(color="#60a5fa", width=1.8, dash="dot")))
        fig.add_trace(go.Scatter(x=eq_df["Date"], y=(eq_df["EW_Liquid_NAV"] / base_ew - 1.0) * 100.0,
                                 name="EW Liquid ≥₹2Cr", line=dict(color="#f59e0b", width=1.6, dash="dash")))
        fig.add_trace(go.Scatter(x=eq_df["Date"], y=(eq_df["Nifty50"] / base_50 - 1.0) * 100.0,
                                 name="Nifty 50", line=dict(color="#94a3b8", width=1.6)))
        fig.update_layout(
            title="True Forward Performance Since Inception (Zero Backfill)",
            yaxis_title="Cumulative Return (%)",
            height=300,
            margin=dict(l=10, r=10, t=40, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            template="plotly_dark",
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.caption(
            f"📅 **Day-0 Initialized ({as_of_fmt}):** Strictly forward tracking — zero backfilled equity curve. "
            "The live comparison chart (V3B vs V3A vs EW Liquid vs Nifty 50) will plot automatically from Session 2 onward."
        )

    # --- Section 1: Pending Next-Open Action Queue ---
    queue = snap.get("action_queue", [])
    st.subheader(f"🎯 Pending Next-Open Action Queue ({len(queue)} orders)")
    if queue:
        q_df = pd.DataFrame(queue)
        q_df["Reserves"] = q_df["reserves"].apply(lambda r: ", ".join(r) if isinstance(r, list) else "")
        disp_q = q_df[["tranche", "action", "symbol", "est_amount", "trim_frac_pct", "surveillance", "reason", "Reserves"]].rename(
            columns={
                "tranche": "Tranche", "action": "Action", "symbol": "Symbol",
                "est_amount": "Est ₹", "trim_frac_pct": "Sell %",
                "surveillance": "ASM/GSM", "reason": "Reason",
            }
        )
        st.dataframe(disp_q, use_container_width=True, hide_index=True)
        st.caption("Orders execute strictly at next-session NSE Open (`100 bps` RT, UC-blocked entries auto-substitute from Reserves, `80%` EPI T+1 settlement).")
    else:
        st.caption("No tranche rebalance queued for tomorrow's Open.")

    # --- Section 2: Active 4-Tranche Consolidated Holdings ---
    holdings = snap.get("holdings", [])
    st.subheader(f"📦 Active 4-Tranche Portfolio ({len(holdings)} stocks)")
    if holdings:
        h_df = pd.DataFrame(holdings)
        h_df["Exit Cushion"] = h_df["exit_buffer_left"].apply(lambda x: f"+{x} ranks" if x >= 0 else f"⚠️ EXIT ({x})")
        h_df["Drift"] = h_df.apply(lambda r: "🔴 >25% TRIM" if r["drift_flag"] else "OK", axis=1)
        disp_h = h_df[[
            "symbol", "weight_pct", "tranches", "close", "avg_cost", "unrealized_pct",
            "v3b_rank", "Exit Cushion", "Drift", "first_entry", "industry", "surveillance"
        ]].rename(columns={
            "symbol": "Symbol", "weight_pct": "Wt %", "tranches": "Tranches",
            "close": "Close ₹", "avg_cost": "Avg Cost ₹", "unrealized_pct": "Unrlzd %",
            "v3b_rank": "V3B Rank", "first_entry": "First Entry", "industry": "Industry",
            "surveillance": "ASM/GSM",
        })
        st.dataframe(disp_h, use_container_width=True, hide_index=True)
    else:
        st.caption("No filled positions yet — Tranche 1 deploys on the next trading session's Open (see Action Queue above).")

    # --- Section 3: Live Top-25 V3B Leaderboard ---
    lb = snap.get("leaderboard_top25", [])
    with st.expander(f"🏆 Live V3B Top-25 Signal Leaderboard ({ms.get('eligible_universe_count', 0)} eligible EQ stocks)", expanded=(len(holdings) == 0)):
        if lb:
            lb_df = pd.DataFrame(lb)
            lb_df["Status"] = lb_df.apply(
                lambda r: "🚫 Blocked (Hard ASM/GSM)" if r["blocked_hard_surv"]
                else (f"✅ Top-12 (#{int(r['elig_rank'])})" if (r["elig_rank"] and r["elig_rank"] <= 12)
                      else f"Reserve (#{int(r['elig_rank'])})"),
                axis=1,
            )
            disp_lb = lb_df[[
                "Status", "symbol", "close", "ret_12m_10d_pct", "fip_ppos_pct",
                "med_turn_20d_cr", "vol_63d_pct", "score", "industry", "surveillance"
            ]].rename(columns={
                "symbol": "Symbol", "close": "Close ₹", "ret_12m_10d_pct": "12M–10d %",
                "fip_ppos_pct": "FIP +% Days", "med_turn_20d_cr": "20d Turn Cr",
                "vol_63d_pct": "63d Vol %", "score": "V3B Z", "industry": "Industry",
                "surveillance": "ASM/GSM",
            })
            st.dataframe(disp_lb, use_container_width=True, hide_index=True)

    # --- Section 4: Append-Only Forward Trade Log ---
    tr_df = _load_csv(v3.TRADE_LOG_FILE)
    with st.expander(f"📜 Append-Only Forward Trade Ledger ({len(tr_df)} fills)", expanded=False):
        if tr_df.empty:
            st.caption("No fills executed yet — fills append permanently starting from Tranche 1 Open.")
        else:
            st.dataframe(tr_df.iloc[::-1], use_container_width=True, hide_index=True)

    # --- Frozen Rules & Scientific Discipline Expander ---
    with st.expander("ℹ️ Frozen V3-Lean Rules & Forward Validation Discipline (Zero Tweaks Allowed)"):
        spec = snap.get("spec", v3.FROZEN_SPEC)
        st.markdown(
            f"- **Rule Hash:** `{snap.get('rule_hash', v3.RULE_HASH)}` (locked `{spec.get('inception_signal_date')}` — no parameter edits for ≥ 6–12 months)\n"
            f"- **Primary Signal (`V3B`):** `{spec.get('V3B_signal')}` (2 equal-weight academic factors; zero EWLS, zero Funnel, zero InvVol, zero tuned weights)\n"
            f"- **1-Factor Control (`V3A`):** `{spec.get('V3A_control')}` (tracked alongside to prove whether `RawFIP_126` adds live value over plain momentum)\n"
            f"- **Entry Filters:** `{spec.get('entry_filters')}`\n"
            f"- **Portfolio & Exits:** `{spec.get('portfolio')}` (exit rank computed unmasked across all valid stocks)\n"
            f"- **Regime & Cash:** `{spec.get('regime')}`\n"
            f"- **Execution Realism:** `{spec.get('execution')}`\n"
            f"- **Why Strictly Forward:** Prior `2016–2026-10` backtests were design-sample development; real proof comes only from un-edited forward fills logged here."
        )
