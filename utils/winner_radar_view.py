"""Trend Scanner -> 🎯 Winner Radar tab (Tight Spring Coil · Sleeping-Sector #1 · Big Delivery Jump · Self-Learning Ledger)."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import streamlit as st

from utils import winner_radar as WR


@st.cache_data(ttl=1800, show_spinner=False)
def _load_latest(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_csv(path)


def render(df: pd.DataFrame | None = None) -> None:
    st.markdown("### 🎯 Winner Archetype Radar (Early Multi-Bagger Funnel + Self-Learning Log)")
    st.caption(
        "Detects **Tight Spring Coils (`VolComp`)**, **First Leaders in Sleeping Sectors (`Dormant_Leader`)**, "
        "**Big Delivery Jumps (`Ignition_Thrust`)**, and **PIT Earnings/OPM/CWIP Inflections** weeks before traditional breakouts — "
        "and logs every pick nightly so **Signal Lab** grades what works vs. what fails."
    )

    with st.expander("📘 Plain-English Notes — What Every Signal Means (Keep This Guide Handy)", expanded=False):
        for title, note in WR.SIGNAL_NOTES.items():
            st.markdown(f"- **{title}:** {note}")
        st.markdown(
            "- **How Self-Learning Works:** Every evening, qualifying hits (Score ≥ 3/5 or core triggers, excluding Climax Warnings) "
            "are saved to `data/winner_archetype_log.csv` with all 15+ parameters. Every night `Signal Lab` grades them at "
            "**5 / 21 / 63 / 126 sessions** against the market median so you can see in real time which archetype actually beats momentum."
        )

    latest_path = os.path.join(WR.ROOT, WR.RADAR_LATEST)
    c_btn, c_info = st.columns([1.2, 4.8])
    if c_btn.button("🔄 Refresh Radar Now", key="wr_refresh_btn", use_container_width=True):
        with st.spinner("Scanning liquid NSE stocks (Tight Coil · Sleeping-Sector Leader · Delivery Jump · PIT Earnings)…"):
            WR.update_log(today_df=df)
            st.cache_data.clear()
        st.rerun()

    if not os.path.exists(latest_path):
        st.info("No Winner Radar snapshot yet — click **Refresh Radar Now** above (takes ~5 seconds from local NSE data).")
        return

    radar = _load_latest(latest_path, os.path.getmtime(latest_path)).copy()
    if radar.empty:
        st.info("Winner Radar scan is empty.")
        return
    for _bc in ("vol_comp", "dormant_leader", "ignition_thrust", "rs_126h", "qtr_ei_48d", "opm_trough", "cwip_inflect", "bank_native", "fii_dii_accum", "climax_warn"):
        if _bc in radar.columns:
            radar[_bc] = radar[_bc].astype(str).str.lower().isin(["true", "1", "1.0"])
        else:
            radar[_bc] = False
    radar["winner_score"] = pd.to_numeric(radar.get("winner_score"), errors="coerce").fillna(0).astype(int)

    as_of = str(radar["signal_date"].iloc[0]) if "signal_date" in radar.columns else "—"
    c_info.caption(f"As of **{as_of}** · {len(radar):,} liquid NSE equities scanned (≥₹2 Cr/day turnover, zero ASM-IV/GSM/T2T).")

    # Top KPI strip
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("🎯 Score ≥ 3/5 (Clean)", int(((radar["winner_score"] >= 3) & (~radar["climax_warn"])).sum()))
    k2.metric("🌀 Tight Spring Coil", int(radar["vol_comp"].sum()))
    k3.metric("🌅 Sleeping-Sector #1", int(radar["dormant_leader"].sum()))
    k4.metric("🚀 Big Delivery Jump", int(radar["ignition_thrust"].sum()))
    k5.metric("🚨 Climax Warnings", int(radar["climax_warn"].sum()))

    # Filters
    fc1, fc2, fc3, fc4 = st.columns([1.1, 1.6, 1.5, 1.2])
    min_score = fc1.slider("Min Pattern Score", 0, 5, 2, key="wr_min_score")
    sig_pick = fc2.multiselect(
        "Must have signal(s)",
        ["Tight Spring Coil", "Sleeping-Sector Leader", "Big Delivery Jump", "6M RS High", "Qtr Earnings Jump", "OPM / CWIP Jump", "FII+DII Buying"],
        default=[],
        key="wr_sig_pick",
    )
    arch_opts = sorted(radar["predicted_archetype"].dropna().unique().tolist())
    arch_pick = fc3.multiselect("Predicted Archetype", arch_opts, default=arch_opts, key="wr_arch_pick")
    hide_climax = fc4.checkbox("Hide Climax Warnings", value=True, key="wr_hide_climax")

    v = radar[radar["winner_score"] >= min_score].copy()
    if arch_pick:
        v = v[v["predicted_archetype"].isin(arch_pick)]
    if hide_climax:
        v = v[~v["climax_warn"]]
    sig_col_map = {
        "Tight Spring Coil": "vol_comp",
        "Sleeping-Sector Leader": "dormant_leader",
        "Big Delivery Jump": "ignition_thrust",
        "6M RS High": "rs_126h",
        "Qtr Earnings Jump": "qtr_ei_48d",
        "FII+DII Buying": "fii_dii_accum",
    }
    for sp in sig_pick:
        if sp == "OPM / CWIP Jump":
            v = v[v["opm_trough"] | v["cwip_inflect"]]
        elif sp in sig_col_map:
            v = v[v[sig_col_map[sp]]]

    st.markdown(f"#### Today's Candidates ({len(v)} stocks)")
    if v.empty:
        st.info("No stocks match these filters. Try lowering Min Pattern Score.")
    else:
        show = pd.DataFrame({
            "Stock": v["symbol"],
            "Company": v["name"],
            "Score": v["winner_score"].astype(int),
            "Predicted Archetype": v["predicted_archetype"].str.replace("_", " ", regex=False),
            "Active Signals": v["badges"],
            "Price ₹": v["signal_price"],
            "Sub-Industry": v["sub_industry"],
            "Sector State": v["v3_state"],
            "Deliv %": v["deliv_pct"],
            "Coil Ratio": v["vol_comp_ratio"],
            "3M RS %": v["rs63_pct"],
            "PAT YoY %": v["pat_yoy"],
            "Discretionary Exit Watch": v["exit_watch_rule"],
        })
        ev = st.dataframe(
            show,
            hide_index=True,
            width="stretch",
            height=min(42 + 35 * len(show), 540),
            on_select="rerun",
            selection_mode="single-row",
            key="wr_tbl",
            column_config={
                "Score": st.column_config.NumberColumn("Score /5", format="%d / 5", width="small"),
                "Price ₹": st.column_config.NumberColumn(format="₹%.1f"),
                "Deliv %": st.column_config.NumberColumn(format="%.0f%%"),
                "Coil Ratio": st.column_config.NumberColumn(help="≤ 0.85 = Tight Spring Coil", format="%.2f"),
                "3M RS %": st.column_config.NumberColumn(format="%+.1f%%"),
                "PAT YoY %": st.column_config.NumberColumn(format="%+.0f%%"),
            },
        )
        from utils.screener_chart import render_screener_chart, selected_row_indices
        sel_rows = selected_row_indices(ev, len(show))
        picked_sym = str(show.iloc[sel_rows[0]]["Stock"]) if sel_rows else str(show.iloc[0]["Stock"])
        render_screener_chart(picked_sym, context_label="Winner Archetype Radar", key=f"wr_ch_{picked_sym}")

        # 1-click jump to Pattern Lab or Stock Report
        jc1, jc2, jc3 = st.columns([2, 1.3, 1.3])
        pick_sym = jc1.selectbox("Inspect candidate", [""] + show["Stock"].tolist(), key="wr_jump_sym", label_visibility="collapsed")
        target_sym = picked_sym if sel_rows else (pick_sym or picked_sym)
        if jc2.button(f"🧬 Open {target_sym} in Pattern Lab", key="wr_to_pl", width="stretch", disabled=not target_sym):
            st.session_state["pl_story_ticker"] = target_sym
            st.session_state["pl_ticker_input"] = target_sym
            st.session_state["nav_page"] = "🧬 Pattern Lab"
            st.rerun()
        if jc3.button(f"📋 Open {target_sym} Stock Report", key="wr_to_sr", width="stretch", disabled=not target_sym):
            st.session_state["report_ticker"] = f"{target_sym}.NS"
            st.session_state["nav_page"] = "📋 Stock Report"
            st.rerun()

    st.markdown("---")
    st.markdown("#### 🧠 Self-Learning Attribution Ledger (`data/winner_archetype_log.csv`)")
    ls = WR.learning_summary()
    if ls.empty:
        st.caption("Ledger starts accumulating automatically from today's EOD run. Full excess-vs-market grades appear in **🧪 Signal Lab**.")
    else:
        st.dataframe(ls, hide_index=True, use_container_width=True)
        st.caption(
            "Every logged pick stores all 15+ parameters at entry. Once a group reaches 60+ signal days & 100+ outcomes, "
            "**🧪 Signal Lab** automatically grades it `BEATS MOMENTUM / LIKE MOMENTUM / NO EDGE / LAGS MARKET`."
        )
