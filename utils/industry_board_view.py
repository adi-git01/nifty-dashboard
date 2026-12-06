"""Sector Pulse: V3.0 Cycle Pulse + Classic Industry Leadership Board (utils/industry_board.py)."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from utils import cycle_pulse as cp
from utils import industry_board as ib
from utils.ui_search import search_box

STATUS_ICON = {
    "UPTREND": "🟢 Uptrend",
    "TURNING UP": "🟡 Turning up",
    "BASING": "⚪ Basing",
    "WEAKENING": "🟣 Weakening",
    "DOWNTREND": "🔴 Downtrend",
}

V3_STATE_BADGE = {
    "START_v3": "🚀 START v3",
    "CLEAN_STAGE2": "🟢 CLEAN STAGE-2",
    "SOFT_TRIM_50%": "🟠 SOFT TRIM 50%",
    "HARD_EXIT": "🛑 HARD EXIT",
}


def _v3_display_state(row: pd.Series) -> str:
    st_val = str(row.get("v3_state", "") or "")
    badge = V3_STATE_BADGE.get(st_val, st_val or "—")
    if bool(row.get("v3_crash_shield", False)):
        return "🛡️ HARD EXIT (T1/T2 Shield)"
    if st_val == "HARD_EXIT" and str(row.get("v3_tier", "")) == "T3_SECULAR_HOLD":
        return "⏸️ Dip (T3 Secular Hold)"
    return badge


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def _board(key: str, _df: pd.DataFrame) -> pd.DataFrame:
    return ib.board(_df, ib.month_ago_snapshot(current_df=_df))


def get_board(df: pd.DataFrame) -> pd.DataFrame:
    """The board for the loaded snapshot, cached per snapshot."""
    bar = df["bar_date"].iloc[0] if "bar_date" in df.columns and len(df) else "?"
    key = f"{len(df)}|{bar}|{float(pd.to_numeric(df.get('comp_rs'), errors='coerce').sum()):.2f}"
    return _board(key, df)


def render(df: pd.DataFrame):
    st.markdown("### 🧭 Industry Cycle Pulse & Leadership Board")
    B = get_board(df)
    if B.empty:
        st.info("No industry data in the loaded snapshot.")
        return

    pulse_df, meta = cp.load_pulse_cached(df)
    if "v3_state" not in B.columns and pulse_df is not None and not pulse_df.empty:
        keep = [c for c in ["industry", "v3_tier", "v3_tier_label", "v3_state", "v3_rank", "v3_ew4_score", "v3_crash_shield", "throttle_pct", "mkt_regime"] if c in pulse_df.columns]
        B = B.merge(pulse_df[keep].drop_duplicates("industry"), on="industry", how="left")
    th_pct = float(meta.get("throttle_pct", 68.0))
    regime = str(meta.get("regime", "NORMAL"))
    cfg_h = str(meta.get("config_hash", cp.CONFIG_HASH))

    # Top Market Throttle & Regime Banner
    if regime == "CHRONIC_BEAR_CLAMP":
        st.error(f"🛡️ **Market Regime: `{regime}`** · **V3.0 Target Equity Throttle: `{th_pct:.0f}%`** (`{100-th_pct:.0f}%` T-Bill Cash) · Frozen `V3_A Clean56 (NO CRASH RULE)` · Hash `{cfg_h}`")
    elif regime == "BROAD_THRUST":
        st.success(f"🚀 **Market Regime: `{regime}`** · **V3.0 Target Equity Throttle: `{th_pct:.0f}%`** · Frozen `V3_A Clean56 (NO CRASH RULE)` · Hash `{cfg_h}`")
    else:
        st.info(f"⚖️ **Market Regime: `{regime}`** · **V3.0 Target Equity Throttle: `{th_pct:.0f}%`** (`{100-th_pct:.0f}%` T-Bill Cash) · Frozen `V3_A Clean56 (NO CRASH RULE)` · Hash `{cfg_h}`")

    tab_v3, tab_book, tab_classic = st.tabs([
        "🧭 V3.0 Cycle Pulse (Info-Only Overlay)",
        "📘 V3-Cycle Mock Book (Forward)",
        "🏁 Classic Breadth Board",
    ])

    with tab_v3:
        st.caption(
            "Info-only **V3_A Clean56 (NO CRASH RULE)** overlay: **Tier 1–2 `HARD_EXIT` acts as a Crash-Shield Warning**, "
            "while **Tier 3 Secular Compounders** (`Healthcare Services`, `Capital Markets`, `Food Products`, `FMCG`) are never flagged for mechanical cash exits. "
            "Frozen `V3-Lean` stock selection remains 100% untouched."
        )
        has_v3 = "v3_state" in B.columns and B["v3_state"].notna().any()
        if not has_v3:
            st.warning("V3.0 Cycle Pulse columns not yet populated; run EOD engine or refresh cache.")
        else:
            B_v3 = B.copy()
            B_v3["_v3_disp"] = B_v3.apply(_v3_display_state, axis=1)
            k1, k2, k3, k4 = st.columns(4)
            n_start = int((B_v3["v3_state"] == "START_v3").sum())
            n_s2 = int((B_v3["v3_state"] == "CLEAN_STAGE2").sum())
            n_trim = int((B_v3["v3_state"] == "SOFT_TRIM_50%").sum())
            n_shield = int(B_v3["v3_crash_shield"].fillna(False).sum())
            k1.metric("🚀 START v3", n_start)
            k1.caption(", ".join(B_v3[B_v3["v3_state"] == "START_v3"]["industry"].head(3).tolist()) or "—")
            k2.metric("🟢 CLEAN STAGE-2", n_s2)
            k2.caption(", ".join(B_v3[B_v3["v3_state"] == "CLEAN_STAGE2"].sort_values("v3_rank")["industry"].head(3).tolist()) or "—")
            k3.metric("🟠 SOFT TRIM 50%", n_trim)
            k3.caption(", ".join(B_v3[B_v3["v3_state"] == "SOFT_TRIM_50%"]["industry"].head(3).tolist()) or "—")
            k4.metric("🛡️ T1/T2 HARD EXIT", n_shield)
            k4.caption(", ".join(B_v3[B_v3["v3_crash_shield"].fillna(False)]["industry"].head(3).tolist()) or "—")

            f1, f2, f3 = st.columns([2, 2, 2])
            tiers_avail = [t for t in cp.TIER_BADGE.values() if t in B_v3["v3_tier_label"].dropna().unique()]
            pick_t = f1.multiselect("Tier", tiers_avail, default=[], placeholder="All Tiers", key="v3_tiers")
            pick_s = f2.multiselect("V3 State", list(V3_STATE_BADGE.keys()), default=[], placeholder="All States", key="v3_states")
            hide_thin = f3.checkbox("Hide < 4 stocks", value=True, key="v3_hide_thin")

            V3 = B_v3.copy()
            if pick_t:
                V3 = V3[V3["v3_tier_label"].isin(pick_t)]
            if pick_s:
                V3 = V3[V3["v3_state"].isin(pick_s)]
            if hide_thin:
                V3 = V3[V3["members"] >= 4]
            from utils.nifty1000_list import SUB_INDUSTRY_MAP
            _m_df = df.drop_duplicates("ticker")[["ticker"]].copy()
            if "name" in df.columns:
                _m_df["name"] = df.drop_duplicates("ticker")["name"].fillna("")
            else:
                _m_df["name"] = ""
            _m_df["_ind"] = _m_df["ticker"].map(SUB_INDUSTRY_MAP)
            _m_df["_tok"] = _m_df["ticker"].str.replace(".NS", "", regex=False) + " " + _m_df["name"].astype(str)
            _mem_map = _m_df.groupby("_ind")["_tok"].apply(lambda s: " ".join(s)).to_dict()
            V3["_all_members"] = V3["industry"].map(_mem_map).fillna("")
            V3 = search_box(V3, "v3_q", cols=("industry", "leaders", "_all_members"), label="🔎 Search industry or any stock")
            V3 = V3.sort_values(["v3_rank", "score"], ascending=[True, False])

            T3 = pd.DataFrame({
                "V3 Rank": V3["v3_rank"],
                "Industry": V3["industry"],
                "Tier": V3["v3_tier_label"],
                "V3 State": V3["_v3_disp"],
                "EW4": V3["v3_ew4_score"].round(1),
                "1M Δ": V3["change"],
                "3M vs Nifty": V3["rs_3m"],
                "> 50D": V3["above_50"],
                "> 200D": V3["above_200"],
                "Stocks": V3["members"],
                "Strongest": V3["leaders"],
            })
            pc = lambda t, h: st.column_config.NumberColumn(t, format="%.0f%%", help=h)
            st.dataframe(
                T3, hide_index=True, use_container_width=True, height=min(len(T3) * 35 + 40, 720),
                column_config={
                    "V3 Rank": st.column_config.NumberColumn("V3 Rank", format="#%d"),
                    "EW4": st.column_config.ProgressColumn("EW4", min_value=0, max_value=100, format="%.0f"),
                    "1M Δ": st.column_config.NumberColumn("1M Δ", format="%+.0f"),
                    "3M vs Nifty": st.column_config.NumberColumn("3M vs Nifty", format="%+.1f"),
                    "> 50D": pc("> 50D", "Share above 50-DMA"),
                    "> 200D": pc("> 200D", "Share above 200-DMA"),
                    "Strongest": st.column_config.TextColumn("Strongest", width="medium"),
                },
            )

    with tab_book:
        _render_v3_cycle_book()

    with tab_classic:
        st.caption("Which industries lead **and** whether the strength is broad and holding. Score 0–100 ranks each industry on "
                   "3-month strength vs Nifty (35%), share of stocks above the 200-day (25%) and 50-day (20%) averages, and share "
                   "near 52-week highs (20%). Change is against about a month ago.")
        n = B.group.value_counts()
        c = st.columns(4)
        for col, g in zip(c, ("LEADING", "IMPROVING", "WEAKENING", "LAGGING")):
            names = B[B.group == g].industry.head(4).tolist()
            col.metric(ib.GROUP_ICON[g], int(n.get(g, 0)))
            col.caption(", ".join(names) if names else "—")

        f1, f2 = st.columns([2, 3])
        pick = f1.multiselect("Show", list(ib.GROUP_ICON), default=[], placeholder="All groups", key="ib_groups",
                              format_func=lambda g: ib.GROUP_ICON[g])
        hide_small = f2.checkbox(f"Hide industries with fewer than {ib.SMALL_GROUP} stocks (one stock can swing them)",
                                 value=False, key="ib_small")
        V = B[B.group.isin(pick)] if pick else B
        if hide_small:
            V = V[~V.small]
        V = search_box(V, "ib_q", cols=("industry", "leaders"), label="🔎 Search industry or stock")
        T = pd.DataFrame({
            "Industry": V.industry + V.small.map({True: " ⚠︎", False: ""}), "Group": V.group.map(ib.GROUP_ICON),
            "Tier": V.get("v3_tier_label", "—"), "V3 State": V.get("v3_state", "—"),
            "Score": V.score, "1M Δ": V.change, "Trend": V.status.map(STATUS_ICON).fillna(V.status),
            "3M vs Nifty": V.rs_3m, "> 50D": V.above_50, "> 200D": V.above_200, "Near high": V.near_high,
            "On BUY": V.buy_pct, "Stocks": V.members, "Strongest": V.leaders})
        pc = lambda t, h: st.column_config.NumberColumn(t, format="%.0f%%", help=h)
        st.dataframe(T, hide_index=True, use_container_width=True, height=min(len(T) * 35 + 40, 720), column_config={
            "Score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%d"),
            "1M Δ": st.column_config.NumberColumn("1M Δ", format="%+.0f", help="Score now minus score ~21 sessions ago"),
            "Trend": st.column_config.TextColumn("Trend"),
            "3M vs Nifty": st.column_config.NumberColumn("3M vs Nifty", format="%+.1f"),
            "> 50D": pc("> 50D", "Share of members above their 50-day average"),
            "> 200D": pc("> 200D", "Share of members above their 200-day average"),
            "Near high": pc("Near high", "Share of members within 10% of the 52-week high"),
            "On BUY": pc("On BUY", "Share of members with the Trend Scanner BUY signal"),
            "Strongest": st.column_config.TextColumn("Strongest", width="medium")})

    with st.expander("🔎 Stocks inside an industry"):
        g = st.selectbox("Industry", B.industry.tolist(), key="ib_pick")
        from utils.nifty1000_list import SUB_INDUSTRY_MAP
        core_df = df.drop_duplicates("ticker")
        if "extended" in core_df.columns:
            core_df = core_df[core_df["extended"].ne(True)]
        m = core_df[core_df.ticker.map(SUB_INDUSTRY_MAP) == g].copy()
        px = pd.to_numeric(m["currentPrice"], errors="coerce") if "currentPrice" in m.columns else pd.Series(float("nan"), index=m.index)
        if "price" in m.columns:
            px = px.fillna(pd.to_numeric(m["price"], errors="coerce"))
        M = pd.DataFrame({
            "Stock": m.ticker.str.replace(".NS", "", regex=False), "Name": m.get("name"),
            "RS": pd.to_numeric(m.get("comp_rs"), errors="coerce"), "3M vs Nifty": pd.to_numeric(m.get("rs_3m"), errors="coerce"),
            "> 50D": (px > pd.to_numeric(m.get("fiftyDayAverage"), errors="coerce")).map({True: "✅", False: "—"}),
            "> 200D": (px > pd.to_numeric(m.get("twoHundredDayAverage"), errors="coerce")).map({True: "✅", False: "—"}),
            "From high": pd.to_numeric(m.get("dist_52w"), errors="coerce"), "Scanner": m.get("dna_signal"),
            "Technicals": m.get("fx_action")}).sort_values("RS", ascending=False)
        st.dataframe(M, hide_index=True, use_container_width=True, column_config={
            "RS": st.column_config.NumberColumn(format="%+.1f"), "3M vs Nifty": st.column_config.NumberColumn(format="%+.1f"),
            "From high": st.column_config.NumberColumn(format="%.0f%%")})


def _render_v3_cycle_book() -> None:
    """Render the Frozen Forward V3-Cycle Mock Book (Top-5 Cycle Sectors x Top-3 V3B Stocks)."""
    import json
    import os
    from utils.ui_components import hero_pnl_card
    from utils import v3_cycle_book as vc
    from utils import v3_lean as v3

    if not os.path.exists(vc.SNAPSHOT_FILE):
        st.info(
            "📘 **V3-Cycle Forward Mock Book** is not initialized yet. "
            "Run `python -m utils.v3_cycle_book` (or wait for the next EOD Engine run) to generate Day-0 signals."
        )
        return

    with open(vc.SNAPSHOT_FILE, "r", encoding="utf-8") as fh:
        snap = json.load(fh)

    ms = snap.get("market_state", {})
    as_of_str = snap.get("as_of", "")
    as_of_fmt = pd.Timestamp(as_of_str).strftime("%d %b %Y") if as_of_str else "—"
    inc_str = snap.get("inception_date", vc.INCEPTION_SIGNAL_DATE)
    inc_fmt = pd.Timestamp(inc_str).strftime("%d %b '%y") if inc_str else "04 Dec '26"
    th_pct = float(ms.get("throttle_pct", 50.0))
    reg_txt = str(ms.get("regime", "NORMAL"))

    tr_sched = snap.get("tranche_schedule", [])
    next_tr = min(tr_sched, key=lambda x: x.get("sessions_until_rebal", 99)) if tr_sched else None
    next_str = (
        f"{next_tr['tranche']} queued for next Open ({next_tr['pending_count']} orders)"
        if (next_tr and next_tr.get("pending_count", 0) > 0)
        else (f"{next_tr['tranche']} in {next_tr['sessions_until_rebal']} sessions" if next_tr else "—")
    )

    st.markdown(
        f"<div style='background:rgba(16,185,129,0.08);border:1px solid rgba(16,185,129,0.30);"
        f"border-radius:10px;padding:10px 14px;margin-bottom:12px;font-size:0.9rem;'>"
        f"<b>📘 V3-Cycle Frozen Forward Book</b> &nbsp;|&nbsp; "
        f"Rule Hash: <code>{snap.get('rule_hash', vc.RULE_HASH)}</code> &nbsp;|&nbsp; "
        f"Inception: <b>{inc_str}</b> ({snap.get('sessions_live', 0)} live sessions) &nbsp;|&nbsp; "
        f"Regime: <b>{reg_txt}</b> (Throttle <b>{th_pct:.0f}%</b> · 6M Rot: {ms.get('rot_6m', 0)}/6) &nbsp;|&nbsp; "
        f"Next Tranche: <b>{next_str}</b>"
        f"</div>",
        unsafe_allow_html=True,
    )

    holdings = snap.get("holdings", [])
    sub_note = (
        f"Active sectors ({len(snap.get('active_sectors', []))}/5): "
        f"<b>{', '.join(snap.get('active_sectors', [])) or '—'}</b> · "
        f"Equity <b>{snap.get('equity_pct', 0.0):.1f}%</b> / T-Bill Cash <b>{snap.get('cash_pct', 0.0):.1f}%</b>"
    )
    st.markdown(
        hero_pnl_card(
            portfolio_value=float(snap.get("cycle_stock_nav", vc.INITIAL_CAPITAL)),
            return_pct=float(snap.get("cycle_stock_return_pct", 0.0)),
            holdings_count=int(snap.get("holdings_count", 0)),
            strategy_name="📘 V3-Cycle (Top-5 Sectors × Top-3 V3B)",
            since=inc_fmt,
            as_of=as_of_fmt,
            strategy_desc="V3.0 Cycle EW4 + V3B Quality-Mom · 2×10d Stagger",
            max_positions_desc="15 stocks (5 sectors × 3)",
            return_decimals=2,
            sub_note=sub_note,
        ),
        unsafe_allow_html=True,
    )

    eq_df = pd.read_csv(vc.EQUITY_FILE) if os.path.exists(vc.EQUITY_FILE) else pd.DataFrame()
    n50_ret = 0.0
    if len(eq_df) >= 2:
        n50_ret = (float(eq_df["Nifty50"].iloc[-1]) / max(float(eq_df["Nifty50"].iloc[0]), 1e-6) - 1.0) * 100.0
    st_ret = float(snap.get("cycle_stock_return_pct", 0.0))
    ew_ret = float(snap.get("cycle_ew_return_pct", 0.0))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Target Throttle", f"{th_pct:.0f}% Eq / {100.0 - th_pct:.0f}% T-Bill", reg_txt, delta_color="off")
    c2.metric("Sector-EW Control", f"{ew_ret:+.2f}%", f"Stock Alpha {st_ret - ew_ret:+.2f} pp")
    c3.metric("vs Nifty 50 (Fwd)", f"{st_ret - n50_ret:+.2f} pp", f"N50 {n50_ret:+.2f}%")
    c4.metric("Pending Next-Open", f"{len(snap.get('action_queue', []))} orders", next_str, delta_color="off")

    if len(eq_df) >= 2:
        import plotly.graph_objects as go
        eq_df["Date"] = pd.to_datetime(eq_df["Date"])
        eq_df = eq_df.sort_values("Date")
        b_st = float(eq_df["Cycle_Stock_NAV"].iloc[0])
        b_ew = float(eq_df["Cycle_EW_NAV"].iloc[0])
        b_50 = float(eq_df["Nifty50"].iloc[0])

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=eq_df["Date"], y=(eq_df["Cycle_Stock_NAV"] / b_st - 1.0) * 100.0,
                                 name="📘 V3-Cycle Stock Book (Top-5 × Top-3 V3B)", line=dict(color="#10b981", width=2.8)))
        fig.add_trace(go.Scatter(x=eq_df["Date"], y=(eq_df["Cycle_EW_NAV"] / b_ew - 1.0) * 100.0,
                                 name="Cycle-EW Sector Basket Control", line=dict(color="#60a5fa", width=1.8, dash="dot")))
        if os.path.exists(v3.EQUITY_FILE):
            v3_eq = pd.read_csv(v3.EQUITY_FILE)
            v3_eq["Date"] = pd.to_datetime(v3_eq["Date"])
            v3_eq = v3_eq[v3_eq["Date"] >= eq_df["Date"].iloc[0]].sort_values("Date")
            if len(v3_eq) >= 2:
                fig.add_trace(go.Scatter(x=v3_eq["Date"], y=(v3_eq["V3B_NAV"] / float(v3_eq["V3B_NAV"].iloc[0]) - 1.0) * 100.0,
                                         name="⚡ V3-Lean (Same Window)", line=dict(color="#f59e0b", width=1.8, dash="dash")))
        fig.add_trace(go.Scatter(x=eq_df["Date"], y=(eq_df["Nifty50"] / b_50 - 1.0) * 100.0,
                                 name="Nifty 50", line=dict(color="#94a3b8", width=1.6)))
        fig.update_layout(
            title="V3-Cycle True Forward Performance Since Inception (Zero Backfill)",
            yaxis_title="Cumulative Return (%)",
            height=300,
            margin=dict(l=10, r=10, t=40, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            template="plotly_dark",
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.caption(
            f"📅 **Day-0 Initialized ({as_of_fmt}):** Strictly forward tracking — zero backfilled curve. "
            "Tranche 1 deploys at next NSE Open; the live comparison chart vs Cycle-EW, V3-Lean & Nifty 50 plots automatically from Session 2."
        )

    queue = snap.get("action_queue", [])
    st.subheader(f"🎯 Pending Next-Open Action Queue ({len(queue)} orders)")
    if queue:
        q_df = pd.DataFrame(queue)
        q_df["Reserves"] = q_df["reserves"].apply(lambda r: ", ".join(r) if isinstance(r, list) else "")
        disp_q = q_df[["tranche", "action", "sector", "symbol", "est_amount", "trim_frac_pct", "surveillance", "reason", "Reserves"]].rename(
            columns={
                "tranche": "Tranche", "action": "Action", "sector": "Sector", "symbol": "Symbol",
                "est_amount": "Est ₹", "trim_frac_pct": "Sell %", "surveillance": "ASM/GSM", "reason": "Reason",
            }
        )
        st.dataframe(disp_q, use_container_width=True, hide_index=True)
        st.caption("Executes strictly at next-session NSE Open (`100 bps` RT, UC-blocked entries auto-substitute from sector Reserves, `80%` EPI T+1 settlement).")
    else:
        st.caption("No rebalance orders queued for tomorrow's Open.")

    st.subheader(f"📦 Active Holdings ({len(holdings)} stocks across {len(snap.get('active_sectors', []))} sectors)")
    if holdings:
        h_df = pd.DataFrame(holdings).rename(columns={
            "symbol": "Symbol", "sector": "Sector", "weight_pct": "Wt %", "tranches": "Tranches",
            "close": "Close ₹", "avg_cost": "Avg Cost ₹", "unrealized_pct": "P&L %",
            "market_val": "Mkt Val ₹", "v3b_rank": "V3B Rank", "first_entry": "Entry Date", "surveillance": "ASM/GSM",
        })
        st.dataframe(h_df, use_container_width=True, hide_index=True)
    else:
        st.caption("Day-0: 100% cash until Tranche 1 executes at next NSE Open.")

    top_secs = snap.get("top_sectors", [])
    if top_secs:
        with st.expander("🧭 Top-10 Eligible V3-Cycle Sectors (Enter Top-5 · Hold Clean ≤ 10)", expanded=True):
            s_df = pd.DataFrame(top_secs).rename(columns={
                "rank": "Rank", "industry": "Sub-Industry", "state": "V3 State", "tier": "Tier",
                "ew4": "EW4", "b50": ">50D %", "b200": ">200D %", "rs_63": "3M RS",
                "signed_dacc": "Deliv Acc", "in_book": "In Book",
            })
            st.dataframe(s_df, use_container_width=True, hide_index=True)

    tr_df = pd.read_csv(vc.TRADE_LOG_FILE) if os.path.exists(vc.TRADE_LOG_FILE) else pd.DataFrame()
    with st.expander(f"📜 Executed Forward Trade Log ({len(tr_df)} fills)", expanded=False):
        if not tr_df.empty:
            st.dataframe(tr_df.iloc[::-1], use_container_width=True, hide_index=True)
        else:
            st.caption("No fills executed yet — first fills execute at next NSE Open.")

    with st.expander("🔒 Frozen V3-Cycle Rule Specification (Immutable)", expanded=False):
        st.json(snap.get("spec", vc.FROZEN_SPEC))
