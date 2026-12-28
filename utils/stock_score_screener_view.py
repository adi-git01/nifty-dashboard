"""
🥇 Stock Score (/100) Screener & Universe Leaderboard (`utils/stock_score_screener_view.py`).
Ranks the entire liquid NSE universe by our 9-Year PIT-backtested `/100` Composite Rating
and all 5 orthogonal pillar sub-scores (max points from `stock_rating.PILLAR_WEIGHTS`)
with 1-Click Quick-Filter Presets, native pillar sliders, Hard-Veto filter, and 1-click Compare / Cockpit handoff.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import streamlit as st

from utils import stock_rating as SR
from utils import positions as POS


@st.cache_data(ttl=1800, max_entries=2, show_spinner=False)
def _cached_universe_scores(_snap_key: str, _df: pd.DataFrame, _mine_tuple: tuple[str, ...]) -> tuple[pd.DataFrame, list[str]]:
    out = SR.score_universe(_df, my_tickers=set(_mine_tuple))
    return out, list(getattr(out, "attrs", {}).get("feed_warnings") or [])


def _feed_mtime_stamp() -> str:
    bits = []
    for p in ("data/valuation_snapshot.csv", "data/business_scores.csv"):
        try:
            bits.append(f"{int(os.path.getmtime(p))}" if os.path.exists(p) else "0")
        except OSError:
            bits.append("0")
    return ":".join(bits)


_PW = SR.PILLAR_WEIGHTS
_SORT_OPTIONS = [
    ("stock_score", "🏆 Overall Score (/100)"),
    ("pts_cycle", f"🌦️ Cycle & Sector (/{_PW['cycle']})"),
    ("pts_trend", f"📈 Trend & RS (/{_PW['trend']})"),
    ("pts_business", f"🏢 Business & Flows (/{_PW['business']})"),
    ("pts_setup", f"🎯 Setup & Timing (/{_PW['setup']})"),
    ("pts_valuation", f"💰 Valuation v5 (/{_PW['valuation']})"),
    ("comp_rs", "⚡ RS vs Nifty"),
    ("val_upside_p50", "💎 Fair-Value Upside %"),
]
_SORT_LABELS = {k: v for k, v in _SORT_OPTIONS}


def _apply_preset_cb(preset: dict) -> None:
    st.session_state["sss_active_preset"] = preset["id"]
    st.session_state["sss_min_score"] = int(preset["min_score"])
    st.session_state["sss_min_cycle"] = int(preset["min_cycle"])
    st.session_state["sss_min_trend"] = int(preset["min_trend"])
    st.session_state["sss_min_business"] = int(preset["min_business"])
    st.session_state["sss_min_setup"] = int(preset["min_setup"])
    st.session_state["sss_min_valuation"] = int(preset["min_valuation"])
    st.session_state["sss_hide_veto"] = bool(preset["hide_veto"])
    st.session_state["sss_only_mine"] = bool(preset["only_mine"])


def render(df: pd.DataFrame) -> None:
    """Render the dedicated 🥇 Stock Score (/100) Screener tab."""
    st.markdown("### 🥇 Stock Score (/100) Screener & Pillar Leaderboard")
    _pw_hdr = SR.PILLAR_WEIGHTS
    st.caption(
        "Ranks every liquid NSE stock using our **Survivorship-Safe PIT-Backtested `/100` Score** "
        f"(**Cycle {_pw_hdr['cycle']}** + **Trend {_pw_hdr['trend']}** + **Business {_pw_hdr['business']}** + "
        f"**Setup {_pw_hdr['setup']}** + **Valuation v5 {_pw_hdr['valuation']}**) "
        "with automatic **Hard-Veto Safety Caps** (`≤49` Exit Watch / Stage-4 / loss-making · `≤58–62` below 200D · `≤64` Hard-Exit sector / Value Trap)."
    )

    if df is None or df.empty:
        st.info("Market snapshot is still loading.")
        return

    # Pull user's active book & watchlist for the 'My Book' preset & indicator
    try:
        all_pos = POS.get_all_positions()
        my_syms = sorted({
            str(p.get("ticker") or "").replace(".NS", "").replace(".BO", "").upper().strip()
            for p in all_pos
            if p.get("status") in ("active", "watching") and p.get("ticker")
        })
    except Exception:
        my_syms = []

    bar_dt = str(df["bar_date"].iloc[0]) if ("bar_date" in df.columns and len(df)) else "live"
    snap_key = f"{bar_dt}|{len(df)}|{_feed_mtime_stamp()}"
    with st.spinner("Scoring NSE universe across all 5 pillars…"):
        scored, feed_warnings = _cached_universe_scores(snap_key, df, tuple(my_syms))

    _fw = SR.feed_warning_text(feed_warnings)
    if scored.empty:
        st.warning("Unable to compute universe scores from current snapshot." + (f" {_fw}" if _fw else ""))
        return
    if _fw:
        st.warning(f"⚠️ {_fw}")

    # Initialize filter defaults on first visit (default: All-Round Leaders? No — Full Universe sorted by Score so user sees Top 1..N immediately, with 1-click presets right on top!)
    defaults = {
        "sss_active_preset": "full",
        "sss_min_score": 0,
        "sss_min_cycle": 0,
        "sss_min_trend": 0,
        "sss_min_business": 0,
        "sss_min_setup": 0,
        "sss_min_valuation": 0,
        "sss_hide_veto": False,
        "sss_only_mine": False,
        "sss_sort_by": "stock_score",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v
    # Clamp stale session slider values if PILLAR_WEIGHTS shrink (prevents StreamlitValueAboveMaxError)
    for _pk, _mx in _PW.items():
        _sk = f"sss_min_{_pk}"
        if _sk in st.session_state and int(st.session_state[_sk]) > int(_mx):
            st.session_state[_sk] = int(_mx)

    # ---- 1-Click Quick-Filter Presets ----
    st.markdown("##### ⚡ 1-Click Quick-Filter Presets")
    p_cols = st.columns(len(SR.SCORE_PRESETS))
    cur_pid = st.session_state.get("sss_active_preset", "full")
    for col, preset in zip(p_cols, SR.SCORE_PRESETS):
        is_active = (cur_pid == preset["id"])
        lbl = preset["label"]
        if preset["id"] == "my_book":
            lbl = f"📒 My Book ({len(my_syms)})"
        col.button(
            lbl,
            key=f"sss_pre_{preset['id']}",
            type=("primary" if is_active else "secondary"),
            use_container_width=True,
            help=preset["desc"],
            on_click=_apply_preset_cb,
            args=(preset,),
        )
    active_meta = next((p for p in SR.SCORE_PRESETS if p["id"] == cur_pid), None)
    if active_meta:
        st.caption(f"**Active preset:** {active_meta['desc']}")

    # ---- Master + Individual Pillar Sliders ----
    with st.expander("🎛️ Score & Individual Pillar Filters", expanded=True):
        r1c1, r1c2, r1c3, r1c4 = st.columns([1.8, 1.5, 1.15, 1.15])
        min_score = r1c1.slider(
            "🏆 Min Overall Stock Score (0–100)", 0, 100, step=1, key="sss_min_score",
            help="Composite score across all 5 pillars after Hard-Veto caps.",
        )
        sort_by = r1c2.selectbox(
            "Sort Leaderboard By",
            [k for k, _ in _SORT_OPTIONS],
            format_func=lambda k: _SORT_LABELS[k],
            key="sss_sort_by",
        )
        r1c3.markdown("<div style='height: 26px;'></div>", unsafe_allow_html=True)
        hide_veto = r1c3.toggle(
            "🛡️ Hide Veto-Capped",
            key="sss_hide_veto",
            help="Hides stocks capped at ≤49 (Exit Watch / Stage-4 / loss-making) or ≤64 (Hard-Exit sector / Value Trap / below 200D).",
        )
        r1c4.markdown("<div style='height: 26px;'></div>", unsafe_allow_html=True)
        only_mine = r1c4.toggle(
            "📒 My Book Only",
            key="sss_only_mine",
            help="Show only stocks currently in your active portfolio or watchlist.",
        )

        # 5 Native Pillar Sub-Score Sliders
        s1, s2, s3, s4, s5 = st.columns(5)
        min_cycle = s1.slider(f"🌦️ Cycle (0–{_PW['cycle']})", 0, _PW["cycle"], step=1, key="sss_min_cycle",
                              help="V3-Cycle sector state, sub-industry rank & breadth.")
        min_trend = s2.slider(f"📈 Trend (0–{_PW['trend']})", 0, _PW["trend"], step=1, key="sss_min_trend",
                              help="Stage-2, 50/200-DMA structure & RS vs Nifty.")
        min_business = s3.slider(f"🏢 Business (0–{_PW['business']})", 0, _PW["business"], step=1, key="sss_min_business",
                                 help="PIT Sales/PAT growth, Business Health & FII/DII flows.")
        min_setup = s4.slider(f"🎯 Setup (0–{_PW['setup']})", 0, _PW["setup"], step=1, key="sss_min_setup",
                              help="Forensics anchor, clean air vs supply, coil & RSI timing.")
        min_valuation = s5.slider(f"💰 Valuation (0–{_PW['valuation']})", 0, _PW["valuation"], step=1, key="sss_min_valuation",
                                  help="Valuation v5 fair-value upside & Expectations Gap.")

        # Industry & Universe Filters
        u1, u2, u3 = st.columns([1.4, 1.4, 1.6])
        q_search = u1.text_input("🔍 Search Ticker / Company / Sub-Industry", placeholder="e.g. KPRMILL, Defence, Pharma…", key="sss_search")
        sel_sec = u2.multiselect(
            "🏭 Industry (Broad Sector)",
            sorted(scored["sector"].dropna().astype(str).unique().tolist()),
            default=[],
            key="sss_sec",
            help="Broad industry group; narrows the Sub-Industry list to the right.",
        )
        sub_pool = scored[scored["sector"].isin(sel_sec)] if sel_sec else scored
        sel_sub = u3.multiselect(
            "🧩 Sub-Industry (Clean56)",
            sorted(sub_pool["sub_industry"].dropna().astype(str).unique().tolist()),
            default=[],
            key="sss_sub",
            help="Exact Clean56 sub-industries ranked by V3-Cycle & Industry Board.",
        )

        u4, u5, u6 = st.columns([1.5, 1.5, 1.4])
        sel_v3 = u4.multiselect(
            "🌦️ Sector Weather (V3-Cycle)",
            ["🟢 Clean", "🟡 Soft Trim", "🔴 Hard Exit"],
            default=[],
            key="sss_v3_state",
            help="Filter by V3-Cycle sub-industry regime (e.g. pick 🟢 Clean for uptrending sectors only).",
        )
        sel_grp = u5.multiselect(
            "📊 Industry Board Quadrant",
            ["LEADING", "IMPROVING", "WEAKENING", "LAGGING"],
            default=[],
            key="sss_ind_grp",
            help="From Industry Board: pick LEADING & IMPROVING to focus on rotating winners.",
        )
        sel_cap = u6.multiselect("📏 Size Tier", ["Large", "Mid", "Small", "Micro"], default=[], key="sss_cap")

    filtered = SR.filter_score_universe(
        scored,
        min_score=int(min_score),
        min_cycle=float(min_cycle),
        min_trend=float(min_trend),
        min_business=float(min_business),
        min_setup=float(min_setup),
        min_valuation=float(min_valuation),
        hide_veto=bool(hide_veto),
        only_mine=bool(only_mine),
        sectors=sel_sec,
        sub_industries=sel_sub,
        v3_states=sel_v3,
        ind_groups=sel_grp,
        size_tiers=sel_cap,
        search=q_search,
        sort_by=sort_by,
    )

    # ---- KPI Strip ----
    clean_75 = int(((scored["stock_score"] >= 75) & (~scored["veto_capped"])).sum())
    clean_65 = int(((scored["stock_score"] >= 65) & (~scored["veto_capped"])).sum())
    veto_n = int(scored["veto_capped"].sum())
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Ranked Universe", f"{len(scored):,} stocks")
    k2.metric("Clean Leaders (≥75)", f"{clean_75}", f"{clean_65} clean ≥65", delta_color="off")
    k3.metric("Matching Filter", f"{len(filtered):,}", f"Sorted by {_SORT_LABELS[sort_by].split(' ', 1)[-1]}", delta_color="off")
    k4.metric("Veto-Capped (Safety)", f"{veto_n:,}", "Protected ≤49 / ≤64", delta_color="off")

    if filtered.empty:
        st.warning("No stocks match the current pillar floors. Try loosening one slider or clicking **🌐 Full Universe (Custom)**.")
        return

    # ---- Top Actions Bar (Compare Top 4 + CSV Export) ----
    ac1, ac2, ac3 = st.columns([2.2, 1.3, 1.1])
    ac1.caption("💡 **Tip:** Tick 1–4 rows in the leaderboard below to jump straight into **Stock Report**, **Single-Stock Cockpit**, **Valuation Lab**, or **Compare Stocks**.")
    if ac2.button("⚖️ Compare Top 4 Shown →", key="sss_cmp_top4", use_container_width=True):
        top4 = filtered["ticker"].head(4).tolist()
        if len(top4) >= 2:
            st.session_state["cmp_next_tickers"] = top4
            st.session_state["nav_page"] = "⚖️ Compare Stocks"
            st.rerun()
        else:
            st.toast("Need at least 2 stocks to compare.", icon="⚠️")
    csv_cols = [
        "rank", "sym", "name", "stock_score", "grade", "pts_cycle", "pts_trend",
        "pts_business", "pts_setup", "pts_valuation", "veto_badge", "v3_state",
        "price", "comp_rs", "pat_yoy", "val_verdict", "val_upside_p50", "sub_industry", "size_tier",
    ]
    ac3.download_button(
        "⬇️ Export CSV",
        filtered[csv_cols].to_csv(index=False).encode("utf-8"),
        file_name="nifty_stock_score_leaderboard.csv",
        mime="text/csv",
        key="sss_dl_csv",
        use_container_width=True,
    )

    # ---- Ranked Leaderboard Table (Multi-Row Selectable) ----
    disp = filtered[[
        "rank", "sym", "name", "stock_score", "grade",
        "pts_cycle", "pts_trend", "pts_business", "pts_setup", "pts_valuation",
        "veto_badge", "v3_state", "price", "comp_rs", "pat_yoy",
        "val_verdict", "val_upside_p50", "sub_industry", "size_tier",
    ]].copy()

    ev = st.dataframe(
        disp,
        width="stretch",
        hide_index=True,
        height=min(620, 44 + 35 * min(len(disp), 18)),
        on_select="rerun",
        selection_mode="multi-row",
        key="sss_table",
        column_config={
            "rank": st.column_config.NumberColumn("#", width="small", format="%d"),
            "sym": st.column_config.TextColumn("Symbol", width="small"),
            "name": st.column_config.TextColumn("Company", width="medium"),
            "stock_score": st.column_config.ProgressColumn("Score /100", min_value=0, max_value=100, format="%d"),
            "grade": st.column_config.TextColumn("Grade", width="small"),
            "pts_cycle": st.column_config.NumberColumn(f"Cyc /{_PW['cycle']}", format="%.1f", width="small"),
            "pts_trend": st.column_config.NumberColumn(f"Trd /{_PW['trend']}", format="%.1f", width="small"),
            "pts_business": st.column_config.NumberColumn(f"Biz /{_PW['business']}", format="%.1f", width="small"),
            "pts_setup": st.column_config.NumberColumn(f"Set /{_PW['setup']}", format="%.1f", width="small"),
            "pts_valuation": st.column_config.NumberColumn(f"Val /{_PW['valuation']}", format="%.1f", width="small"),
            "veto_badge": st.column_config.TextColumn("Veto Guardrail", width="medium"),
            "v3_state": st.column_config.TextColumn("Sector", width="small"),
            "price": st.column_config.NumberColumn("Price ₹", format="₹%.1f", width="small"),
            "comp_rs": st.column_config.NumberColumn("RS vs Nifty", format="%+.1f", width="small"),
            "pat_yoy": st.column_config.NumberColumn("PAT YoY", format="%+.0f%%", width="small"),
            "val_verdict": st.column_config.TextColumn("Val v5", width="small"),
            "val_upside_p50": st.column_config.NumberColumn("P50 Upside", format="%+.0f%%", width="small"),
            "sub_industry": st.column_config.TextColumn("Sub-Industry", width="medium"),
            "size_tier": st.column_config.TextColumn("Cap", width="small"),
        },
    )

    sel_idx = getattr(getattr(ev, "selection", None), "rows", None) or []
    chart_sym = str(filtered.iloc[sel_idx[0]]["sym"]) if sel_idx else (str(filtered.iloc[0]["sym"]) if len(filtered) else "")
    if chart_sym:
        from utils.screener_chart import render_screener_chart
        render_screener_chart(chart_sym, context_label="Stock Score Leaderboard", key=f"sss_ch_{chart_sym}")
    if sel_idx:
        sel_rows = filtered.iloc[sel_idx]
        first_sym = str(sel_rows.iloc[0]["sym"])
        first_tk = str(sel_rows.iloc[0]["ticker"])
        sel_tks = sel_rows["ticker"].tolist()[:4]
        sel_names = ", ".join(sel_rows["sym"].tolist()[:4])

        st.markdown(f"**Selected ({len(sel_idx)}):** `{sel_names}`")
        b1, b2, b3, b4 = st.columns(4)
        if b1.button(f"📋 Stock Report ({first_sym}) →", key="sss_go_sr", type="primary", use_container_width=True):
            st.session_state["report_ticker"] = first_tk
            st.session_state["nav_page"] = "📋 Stock Report"
            st.rerun()
        if b2.button(f"🎛️ Cockpit ({first_sym}) →", key="sss_go_ck", use_container_width=True):
            st.session_state["cockpit_ticker"] = first_sym
            st.session_state["tv_next_view"] = "🎛️ Single-Stock Cockpit"
            st.session_state["nav_page"] = "🔬 Technical & Valuation Cockpit"
            st.rerun()
        if b3.button(f"💰 Valuation Lab ({first_sym}) →", key="sss_go_vl", use_container_width=True):
            st.session_state["val_lab_ticker"] = first_sym
            st.session_state["tv_next_view"] = "💰 Valuation Lab"
            st.session_state["nav_page"] = "🔬 Technical & Valuation Cockpit"
            st.rerun()
        if len(sel_tks) >= 2:
            if b4.button(f"⚖️ Compare Selected ({len(sel_tks)}) →", key="sss_go_cmp", use_container_width=True):
                st.session_state["cmp_next_tickers"] = sel_tks
                st.session_state["nav_page"] = "⚖️ Compare Stocks"
                st.rerun()
        else:
            b4.button("⚖️ Pick 2–4 rows to Compare", disabled=True, key="sss_go_cmp_dis", use_container_width=True)

    # ---- Pillar Readout for Top 5 Filtered Matches ----
    with st.expander("🔍 Pillar-by-Pillar Reason Readout (Top 5 Matches)", expanded=False):
        top5 = filtered.head(5)
        r_tbl = pd.DataFrame([{
            "#": int(r["rank"]),
            "Symbol": r["sym"],
            "Score": f"{int(r['stock_score'])}/100 ({r['grade']})",
            f"Cycle (/{_PW['cycle']})": f"{r['pts_cycle']:.1f} · {r['note_cycle']}",
            f"Trend (/{_PW['trend']})": f"{r['pts_trend']:.1f} · {r['note_trend']}",
            f"Business (/{_PW['business']})": f"{r['pts_business']:.1f} · {r['note_business']}",
            f"Setup (/{_PW['setup']})": f"{r['pts_setup']:.1f} · {r['note_setup']}",
            f"Valuation (/{_PW['valuation']})": f"{r['pts_valuation']:.1f} · {r['note_valuation']}",
            "Guardrail": r["veto_badge"],
        } for _, r in top5.iterrows()])
        st.dataframe(r_tbl, hide_index=True, use_container_width=True)

    with st.expander("ℹ️ Why These Weights? (9-Year Strict PIT Walk-Forward Backtest)", expanded=False):
        st.markdown(
            "- **Backtest Proof (2019–2025, 20,673 stock-quarters, dead stocks included):** Out-of-sample (2023–25) 12-month "
            "rank correlation **IC = +0.227 (t = +6.2)**, top vs bottom quintile spread **+28.9 pp/yr**, and **30%-crash rate cut "
            "from 34.6% (score < 50) to 6.7% (80+)**.\n"
            f"- **5 Orthogonal Pillars (Zero Double-Counting):** **Cycle ({_PW['cycle']})** · **Trend ({_PW['trend']})** · "
            f"**Business & Flows ({_PW['business']})** · **Setup & Microstructure ({_PW['setup']})** · "
            f"**Valuation v5 & Expectations ({_PW['valuation']})**. Setup is kept small: it showed ~0 predictive power at 1–12 months.\n"
            "- **Hard-Veto Guardrails:** High score on one pillar can never override a broken chart or value trap — stocks with broken Exit Watch / Stage-4 / loss-making are capped at **≤49**, and stocks in `HARD_EXIT` sectors, below 200-DMA, or flagged by Valuation v5 Traps are capped at **≤64**. Forensics `VETO` no longer caps Stage-2 leaders (Dec-2026 audit: Gate-1 `VETO` beat `GO`), and stale `VETO` clears to `RECLAIMED` once price recovers ≥ anchor low; explicit warnings fire only for `Stage-4 + Tight Coil ≤0.75 + VETO` and `Super RS >+25 + VETO`."
        )
