"""📋 Stock Report page: 5-Step Institutional Hedge-Fund Workflow (Option A) + Armed Dhan v2 Order Ticket."""
from __future__ import annotations

import os
from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from utils import fund_trends, stock_report as sr
from utils import funnel_view as fv
from utils.industry_board_view import get_board


_SR_TABS = [
    "1 · Industry & Business Levers",
    "2 · Technical Cockpit & Story",
    "3 · PIT Earnings & Flows",
    "4 · Valuation v5 & Scanners",
    "5 · Verdict, Caveats & ⚡ Order Ticket",
]


@st.cache_data(ttl=6 * 3600, max_entries=2, show_spinner="Scoring SIMBA…")
def _simba(key: str, fund_stamp: tuple, reg_name: str, _df: pd.DataFrame) -> pd.DataFrame:
    from utils import simba
    from utils.simba_view import _fundamentals
    try:
        ind = simba.industry_stages(_df)
    except Exception:
        ind = {}
    S = simba.score_table(_df, {"regime": reg_name}, _fundamentals(), ind)
    keep = [c for c in ("ticker", "score", "grade", "gates", "rs_rating", "industry_stage", "pts_topdown", "pts_ghoomega",
                        "pts_machayega", "pts_quality", "pts_float", "pts_mtf") if c in S.columns]
    return S[keep].set_index("ticker") if len(S) else pd.DataFrame()


def _simba_fund_stamp() -> tuple:
    from utils import fund_paths
    files = (fund_paths.QUARTERLY, fund_paths.ANNUAL, fund_paths.EXT_QUARTERLY, fund_paths.EXT_ANNUAL, fund_paths.EXTRA_ANNUAL)
    return tuple(os.path.getmtime(p) if os.path.exists(p) else 0 for p in (fund_paths.resolve(f) for f in files))


def _bars(t: pd.DataFrame, bar: str, line: str, bar_name: str, line_name: str, title: str) -> go.Figure:
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    x = [d.strftime("FY%y") if title.startswith("Year") and d.month == 3 else d.strftime("%b %y") for d in t.index]
    fig.add_bar(x=x, y=t[bar], name=bar_name, marker_color="#4C78A8", opacity=0.75)
    if line in t and t[line].notna().any():
        fig.add_scatter(x=x, y=t[line], name=line_name, mode="lines+markers", line=dict(color="#F58518", width=2), secondary_y=True)
    fig.update_layout(title=title, height=270, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.2),
                      template="plotly_white", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig


def _lines(t: pd.DataFrame, cols: dict, title: str) -> go.Figure:
    fig = go.Figure()
    x = [d.strftime("FY%y") if d.month == 3 and title.startswith("Year") else d.strftime("%b %y") for d in t.index]
    for c, lab in cols.items():
        if c in t and t[c].notna().any():
            fig.add_scatter(x=x, y=t[c], name=lab, mode="lines+markers")
    fig.update_layout(title=title, height=270, margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.2),
                      template="plotly_white", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig


@st.cache_data(ttl=6 * 3600, max_entries=8, show_spinner="Fetching 14 months of prices and computing signals…")
def _extended_rows(key: str, ticker: str) -> pd.DataFrame:
    """Snapshot row for a stock outside the daily snapshot (utils/extended.py). Cached for the session's data day."""
    from utils import extended
    rows = extended.rows_for([ticker])
    if rows.empty:
        raise LookupError(ticker)
    return rows


@st.cache_resource(show_spinner=False)
def _ext_val_ctx(stamp: float):
    from utils import valuation as V
    return V.load_context(extended=True)


def _extended_valuation(ticker: str, row: pd.Series, val: pd.DataFrame) -> pd.DataFrame:
    """Value an extended stock on request and return `val` with its row added (best effort)."""
    from utils import fund_paths, valuation as V
    try:
        paths = [fund_paths.resolve(p) for p in (fund_paths.EXT_ANNUAL, fund_paths.EXT_QUARTERLY, fund_paths.EXTRA_ANNUAL)]
        stamp = max([os.path.getmtime(f) for f in paths if os.path.exists(f)] or [0.0])
        o = V.value_stock(ticker.replace(".NS", ""), _ext_val_ctx(stamp), price=float(row["currentPrice"]),
                          hi52=float(row.get("fiftyTwoWeekHigh")) if pd.notna(row.get("fiftyTwoWeekHigh")) else None,
                          lo52=float(row.get("fiftyTwoWeekLow")) if pd.notna(row.get("fiftyTwoWeekLow")) else None)
        r = V.summary_row(o)
        r["ticker"] = ticker
        return pd.concat([val, pd.DataFrame([r]).set_index("ticker").reindex(columns=val.columns)]) if len(val) else pd.DataFrame([r]).set_index("ticker")
    except Exception:
        return val


@st.cache_data(ttl=3600, show_spinner=False)
def _deal_tally(_mtime: float) -> dict:
    from utils import nse_data
    return nse_data.deal_tally(90)


def _deals_90d() -> dict:
    from utils import nse_data
    p = nse_data.F["deals"]
    return _deal_tally(os.path.getmtime(p) if os.path.exists(p) else 0.0)


@st.cache_data(ttl=1800, max_entries=6, show_spinner="Building Technical Cockpit & 4-Month Story…")
def _cached_cockpit(snap_key: str, sym: str, held_px: Optional[float], held_dt: Optional[str]) -> Optional[dict]:
    from utils import technical_cockpit as tc
    try:
        ck = tc.build_cockpit(sym, lookback_days=120, held_price=held_px, held_date=held_dt)
        return ck if isinstance(ck, dict) and "error" not in ck else None
    except Exception:
        return None


@st.cache_data(ttl=1800, max_entries=6, show_spinner="Synthesizing institutional brief…")
def _institutional_brief(key: str, ticker: str, is_ext: bool, _df: pd.DataFrame, _R: dict) -> dict:
    from utils import stock_report_brief as srb
    return srb.gather_institutional_brief(_R, df=_df, repo=".")


@st.cache_data(ttl=1800, max_entries=4, show_spinner=False)
def _brief_pdf_bytes(key: str, ticker: str, _brief: dict, _R: dict) -> Optional[bytes]:
    from utils import stock_report_brief as srb
    try:
        return srb.render_brief_pdf(_brief, _R)
    except Exception:
        return None


def _render_val_v5_section(sym: str, vc: dict, price: float):
    """Valuation v5.0 Scorecard with 1-click jump to Full Monte Carlo in Valuation Lab."""
    h1, h2 = st.columns([3.3, 1.5])
    h1.markdown("#### 💰 Valuation v5.0 (4 Native Tracks · Damodaran ROIC + Capital Cycle + Expectations)")
    if h2.button(f"💰 Full Monte Carlo ({sym}) →", key=f"sr_open_vallab_{sym}", type="primary", use_container_width=True):
        st.session_state["val_lab_ticker"] = sym
        st.session_state["tv_next_view"] = "💰 Valuation Lab"
        st.session_state["nav_page"] = "🔬 Technical & Valuation Cockpit"
        st.rerun()

    if not vc.get("ok"):
        st.info(f"Valuation v5 does not cover `{sym}` yet ({vc.get('reason', 'not valued')}). Click **Full Monte Carlo** above to run on-demand valuation.")
        return

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(
        "Verdict & Quality",
        str(vc.get("verdict") or "—").split(" (")[0],
        f"{vc.get('confidence', '—')} · {vc.get('q_grade', '—')}",
        delta_color="off",
    )
    p10, p50, p90 = vc.get("p10"), vc.get("p50"), vc.get("p90")
    up50 = vc.get("upside_p50")
    c2.metric(
        "Fair Band (P10–P50–P90)",
        f"₹{p50:,.0f}" if p50 else "—",
        (f"₹{p10:,.0f}–₹{p90:,.0f} ({up50:+.0f}% vs CMP)" if (p10 and p90 and up50 is not None) else None),
        delta_color="normal" if (up50 is not None and up50 >= 10) else ("inverse" if (up50 is not None and up50 <= -15) else "off"),
    )
    imp, deliv, gap = vc.get("implied_metric"), vc.get("delivered_metric"), vc.get("expectations_gap_pp")
    c3.metric(
        "Priced-In vs Delivered",
        f"{imp:.1f}% vs {deliv:.1f}%" if (imp is not None and deliv is not None) else "—",
        f"Gap {gap:+.1f} pp" if gap is not None else "—",
        delta_color="normal" if (gap is not None and gap >= 5) else ("inverse" if (gap is not None and gap <= -8) else "off"),
    )
    roic, wacc = vc.get("roic_op"), vc.get("wacc")
    c4.metric(
        "Operating ROIC vs WACC",
        f"{roic:.1f}% vs {wacc:.1f}%" if (roic is not None and wacc is not None) else "—",
        f"Zero-Rerate {vc['cf_upside_pct']:+.0f}%" if vc.get("cf_upside_pct") is not None else None,
        delta_color="off",
    )
    traps = vc.get("trap_flags") or ""
    c5.metric(
        "Native Track",
        vc.get("track_label") or "—",
        f"🚨 {traps}" if traps else f"✅ Zero Traps · P{vc['cmp_pct']:.0f}" if vc.get("cmp_pct") is not None else "✅ Zero Traps",
        delta_color="inverse" if traps else "off",
    )

    bits = [
        f"Sector Weather: **{vc.get('v3_state', '—')}**",
        f"Capital Cycle: **{vc.get('cap_cycle_state', 'NEUTRAL')}**",
    ]
    if vc.get("cagr_base_pct") is not None:
        bits.append(f"Base 3Y Implied CAGR: **{vc['cagr_base_pct']:+.1f}%**")
    if vc.get("rerate_flags"):
        bits.append(f"Tailwinds: `{vc['rerate_flags']}`")
    if vc.get("q_note"):
        bits.append(vc["q_note"])
    bits.append(f"Snapshot: `{vc.get('as_of') or '—'}`")
    st.caption(" · ".join(bits))


def render(df: pd.DataFrame):
    from utils import expert_council as ec, extended, stock_report_brief as srb
    from utils import positions as _pos
    from utils import stock_report_orders as sro
    from utils import stock_report_xray as xray
    from utils.nifty1000_list import EXTENDED

    core = df["ticker"].dropna().tolist()
    have = set(core)
    ext = [t for t in EXTENDED if t not in have]
    tickers = core + ext
    names = dict(zip(df["ticker"], df.get("name", df["ticker"]).astype(str)))
    names.update({t: f"{EXTENDED[t]['name']}  · extended" for t in ext})

    # Only pre-select a stock when explicitly navigated here (never auto-load alphabetical #1 on tab switch)
    explicit = st.session_state.pop("report_ticker", None)
    if explicit:
        if explicit in tickers:
            st.session_state["sr_pick"] = explicit
            st.session_state["sr_any"] = ""
        else:
            st.session_state["sr_pick"] = None
            st.session_state["sr_any"] = str(explicit).replace(".NS", "").replace(".BO", "").upper()
    elif "sr_pick" in st.session_state and st.session_state["sr_pick"] not in tickers:
        st.session_state["sr_pick"] = None

    a, b = st.columns([3, 1.4])
    _sb_kw = {"index": None} if "sr_pick" not in st.session_state else {}
    t = a.selectbox(
        "Stock",
        tickers,
        key="sr_pick",
        placeholder="Search & select a stock (e.g. HEROMOTOCO, SANSERA, THELEELA)…",
        format_func=lambda x: f"{x.replace('.NS', '')} — {names.get(x, '')}",
        help=f"Type part of the name or ticker. {len(core):,} ranked stocks plus {len(ext):,} extended ones "
             f"(market cap ₹{extended.MIN_MCAP_CR:,} cr and above, analysed on request).",
        **_sb_kw,
    )
    other = b.text_input(
        "…or any other NSE symbol",
        key="sr_any",
        placeholder="e.g. TATACAP",
        help="For a stock in neither list. Type the NSE symbol and press Enter. Clear this box to go back to the list.",
    )
    if other and other.strip():
        t = extended.norm(other)

    if not t:
        st.info(
            f"📋 **Select a stock above to run the full 5-Step Hedge-Fund Stock Report & Order Workflow.**\n\n"
            f"1. **Industry Stage & Business-Chart Levers** → 2. **Technical Cockpit & 4M Story** → "
            f"3. **PIT Earnings & Smart-Money Flows** → 4. **Valuation v5.0 & Complete Scanner X-Ray (Hits + Warnings)** → "
            f"5. **Actionable Verdict, Empirical Caveats & ⚡ Armed Dhan v2 Conditional Order Ticket**."
        )
        return

    sym = t.replace(".NS", "").replace(".BO", "").upper()
    is_ext = t not in have
    val = fv.valuation()
    if is_ext:
        try:
            rows = _extended_rows(fv.snap_key(df), t)
        except Exception:
            rows = pd.DataFrame()
        if rows.empty:
            st.error(f"No price data found for {sym}. Check the NSE symbol; newly listed stocks need about eight months of history.")
            return
        rows = rows.copy()
        for c in ("bar_date", "nifty_close", "nifty_prev_close"):
            if c in df.columns and c not in rows.columns:
                rows[c] = df[c].iloc[0]
        df = pd.concat([df, rows.reindex(columns=list(dict.fromkeys(list(df.columns) + ["extended"])))], ignore_index=True)
        val = _extended_valuation(t, rows.iloc[0], val)
        c1, c2 = st.columns([4, 1.3])
        c1.info("🔭 **Extended coverage.** Computed on request from 14 months of prices and weekly fundamentals.")
        if _pos.get_position(t) is None:
            if c2.button("👀 Add to watchlist", key="sr_watch", use_container_width=True):
                _pos.add_position(t, name=(EXTENDED.get(t) or {}).get("name") or sym, status="watching",
                                  entry_price=float(rows["currentPrice"].iloc[0]))
                st.toast(f"{sym} added to your watchlist.", icon="👀")
                st.rerun()
        else:
            c2.success("In your book")

    reg = fv.regime(df)
    with_simba = "simba_stage" in df.columns and df["simba_stage"].notna().any()
    srow = None
    if with_simba:
        try:
            S = _simba(fv.snap_key(df) + (f"|{t}" if is_ext else ""), _simba_fund_stamp(),
                       fv.simba_regime(df).get("regime", "UNKNOWN"), df)
            srow = S.loc[t].to_dict() if t in S.index else None
        except Exception:
            srow = None

    R = sr.gather(t, df, get_board(df[df["ticker"].isin(have)] if is_ext else df), val, reg, srow)
    if not R["ok"]:
        st.error(R["error"])
        return

    snap_k = fv.snap_key(df)
    brief = _institutional_brief(snap_k, t, is_ext, df, R)
    mine = _pos.get_position(t) or _pos.get_position(sym)
    held_px = float(mine["entry_price"]) if (mine and mine.get("status") == "active" and mine.get("entry_price")) else None
    held_dt = str(mine["entry_date"])[:10] if (mine and mine.get("status") == "active" and mine.get("entry_date")) else None
    ck = _cached_cockpit(snap_k, sym, held_px, held_dt)
    vc = xray.load_valuation_v5_card(sym, R["price"])
    xr = xray.build_scanner_xray(sym, df, R, brief, ck=ck, val_card=vc)
    study_caveats = xray.build_study_caveats(sym, R, brief, ck=ck, val_card=vc)
    from utils import stock_rating as _sr_score
    from utils.ui_components import render_score_banner_html
    score_card = _sr_score.score_from_stock_report(sym, df, R, brief, ck, vc, xr)

    p, tech, tr, ind = R["plan"], R["tech"], R["trends"], R["ind"]
    f = sr._f
    s1 = brief["sec1_business"]
    s2 = brief["sec2_play"]
    s3 = brief["sec3_risk_targets"]
    s4 = brief["sec4_scenarios"]
    cs = brief["cheat_sheet"]

    # ================================================================= STICKY TOP EXECUTIVE STRIP
    h = st.columns([2.2, 0.95, 0.9, 1.15, 1.25, 1.05])
    h[0].markdown(f"### {R['name']}\n{R['industry'] or R['sector']} · `{sym}`")
    h[1].metric("Price", f"₹{R['price']:,.1f}", f"{f(tech['ret']['1m'], '{:+.1f}')}% 1M")
    h[2].metric("RS vs Nifty", f(tech["comp_rs"], "{:+.1f}"))
    _sec_st = str((ck or {}).get("sec_state") or vc.get("v3_state") or "—").upper()
    _sec_lbl = {"CLEAN_STAGE2": "🟢 Clean Stage-2", "SOFT_TRIM_50%": "🟡 Soft Trim", "HARD_EXIT": "🔴 Hard Exit"}.get(_sec_st, _sec_st)
    h[3].metric("Industry Weather", _sec_lbl, f"Rank #{ind['rank']}/{ind['of']}" if ind else None, delta_color="off")
    h[4].metric(
        "Valuation v5",
        str(vc.get("verdict") or "—").split(" (")[0] if vc.get("ok") else "—",
        (f"Fair ₹{vc['p50']:,.0f} ({vc['upside_p50']:+.0f}%)" if (vc.get("ok") and vc.get("p50") and vc.get("upside_p50") is not None) else None),
        delta_color="off",
    )
    h[5].metric(
        "Business",
        f"{tr['verdict'].title()} {tr['score']}" if tr.get("score") is not None else "—",
        tr["direction"].lower() if tr.get("direction") else None,
        delta_color="off",
    )

    # Empirically Backtested /100 Composite Score Banner (5 Orthogonal Pillars + Hard-Veto Caps)
    st.markdown(render_score_banner_html(score_card, xray_badge=xr["summary_badge"]), unsafe_allow_html=True)

    # Sticky Scanner X-Ray Pill Strip (Hits vs Warnings at a glance)
    _hit_chips = " · ".join(f"**{x['Engine / Scanner']}** ({x['Signal']})" for x in xr["bullish"][:4]) or "None"
    _warn_chips = " · ".join(f"**{x['Engine / Scanner']}** ({x['Signal']})" for x in xr["warnings"][:3]) or "None"
    with st.container(border=True):
        xc1, xc2 = st.columns([4.2, 1.2])
        xc1.markdown(
            f"**📡 Scanner & Model-Book X-Ray:** {xr['summary_badge']}  \n"
            f"🟢 **Hits ({xr['n_hits']}):** {_hit_chips}  \n"
            f"🔴 **Warnings ({xr['n_warnings']}):** {_warn_chips}"
        )
        if xc2.button("⚡ Place / Arm Order →", key=f"sr_jump_ord_{sym}", type="primary", use_container_width=True):
            st.session_state["sr_next_tab"] = _SR_TABS[4]
            st.rerun()
        if xc2.button("🔎 Full X-Ray & Val →", key=f"sr_jump_xr_{sym}", use_container_width=True):
            st.session_state["sr_next_tab"] = _SR_TABS[3]
            st.rerun()

    # Action Bar: Markdown, PDF, Optional LLM Memo, Expert Council, Pattern Lab
    md_full = sr.markdown(R, brief=brief)
    pdf_bytes = _brief_pdf_bytes(snap_k, t, brief, R)

    prov_keys = ["opencode_go", "opencode", "deepseek", "gemini", "custom"]
    pref_prov, pref_model = ec.preferred_llm_default()
    seed_prov = st.session_state.get("ec_llm_prov") if st.session_state.get("ec_llm_prov") in prov_keys else (
        pref_prov if pref_prov in prov_keys else prov_keys[0]
    )
    if "sr_llm_prov" not in st.session_state or st.session_state["sr_llm_prov"] not in prov_keys:
        st.session_state["sr_llm_prov"] = seed_prov
    p_sel = st.session_state["sr_llm_prov"]
    _, status_txt = ec.llm_backend_status(provider=p_sel)

    b1, b2, b3, b4, b5, b6 = st.columns([1.1, 0.9, 1.3, 1.2, 1.0, 1.15])
    b1.download_button(
        "⬇️ Report (.md)", md_full, file_name=f"{sym}_institutional_report.md",
        mime="text/markdown", key="sr_dl", use_container_width=True,
    )
    if pdf_bytes:
        b2.download_button(
            "📄 PDF", pdf_bytes, file_name=f"{sym}_institutional_report.pdf",
            mime="application/pdf", key="sr_pdf_dl", use_container_width=True,
        )
    else:
        b2.button("📄 PDF N/A", disabled=True, key="sr_pdf_na", use_container_width=True)
    run_llm_click = b3.button("✨ LLM Executive Memo", key="sr_llm_btn", use_container_width=True)
    if b4.button("🏛️ Expert Council", key="sr_to_ec", use_container_width=True):
        st.session_state["council_ticker"] = t
        st.session_state["nav_page"] = "🏛️ Expert Council"
        st.rerun()
    if b5.button("🧬 Pattern Lab", key="sr_to_pattern_lab", use_container_width=True):
        st.session_state["pl_ticker_input"] = sym
        st.session_state["nav_page"] = "🧬 Pattern Lab"
        st.rerun()
    if b6.button("⚖️ Compare Peers", key="sr_to_compare_peers", use_container_width=True,
                 help="Auto-load this stock + its top 3 sub-industry peers in Compare Stocks"):
        from utils import stock_compare_v2 as _sc2
        st.session_state["cmp_next_tickers"] = _sc2.preset_sector_peers(t, df, max_items=4)
        st.session_state["nav_page"] = "⚖️ Compare Stocks"
        st.rerun()

    llm_provider = p_sel
    llm_model = None
    llm_api_key = None
    llm_base_url = None
    with st.expander(f"🧠 LLM Memo Settings · {status_txt}", expanded=False):
        lc1, lc2, lc3 = st.columns([1.4, 1.5, 1.7])
        llm_provider = lc1.selectbox("Provider", prov_keys, key="sr_llm_prov",
                                     format_func=lambda k: ec.LLM_PROVIDERS[k]["label"])
        pspec = ec.LLM_PROVIDERS[llm_provider]
        live_cache_k = f"sr_live_models_{llm_provider}"
        ec_live_k = f"ec_live_models_{llm_provider}"
        auto_live = ec.get_live_models(llm_provider) if llm_provider in ("opencode_go", "opencode") else list(pspec["models"])
        merged_models = list(dict.fromkeys(
            list(st.session_state.get(live_cache_k) or []) + list(st.session_state.get(ec_live_k) or []) + auto_live + list(pspec["models"])
        ))
        _sr_m_key = f"sr_model_{llm_provider}"
        _sr_m_def = pref_model if llm_provider == pref_prov else pspec["default_model"]
        if _sr_m_key not in st.session_state and _sr_m_def in merged_models:
            st.session_state[_sr_m_key] = _sr_m_def
        picked_m = lc2.selectbox("Model", merged_models + ["Custom model…"], key=_sr_m_key)
        if picked_m == "Custom model…":
            llm_model = lc2.text_input("Custom model ID", value=pspec["default_model"], key=f"sr_custom_m_{llm_provider}").strip()
        else:
            llm_model = picked_m
        _has_saved_key = ec.llm_backend_status(provider=llm_provider)[0] != "none"
        llm_api_key = lc3.text_input(
            f"{pspec['label']} API Key ({'✅ from secrets' if _has_saved_key else 'optional'})",
            type="password", key=f"sr_key_{llm_provider}",
            placeholder=("Loaded from secrets — leave blank" if _has_saved_key else f"Paste key or set {pspec['env_key']}"),
        ).strip() or None
        if llm_provider in ("opencode_go", "opencode", "deepseek", "custom"):
            u1, u2 = st.columns([3.2, 1.4])
            llm_base_url = u1.text_input(
                "Base URL (/v1)", value=ec.resolve_llm_config(provider=llm_provider).get("base_url") or pspec["base_url"],
                key=f"sr_url_{llm_provider}",
            ).strip() or None
            u2.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            if u2.button("🔄 Fetch Live Models", key=f"sr_fetch_m_{llm_provider}", use_container_width=True):
                try:
                    live_ids = ec.list_provider_models(llm_provider, api_key=llm_api_key, base_url=llm_base_url)
                    if live_ids:
                        st.session_state[live_cache_k] = live_ids
                        st.toast(f"Loaded {len(live_ids)} live models", icon="✅")
                        st.rerun()
                    else:
                        st.warning("Endpoint returned an empty model list.")
                except Exception as exc:
                    st.warning(f"Could not fetch live models: {exc}")

        auto_run_sr = st.checkbox(
            "⚡ Auto-run LLM Memo & 6-Lever Mismatch once per day when opening a Stock Report (cached on disk for today)",
            value=True, key="sr_auto_run_daily",
        )
        if llm_provider == "opencode_go":
            st.caption("ℹ️ `gemini-4-neon` is currently on **OpenCode Zen** only — pre-selected **`gemini-4-argon`** (included in OpenCode Go). Switch Provider to OpenCode Zen if you want `gemini-4-neon`.")

    today_key = ec._ist_today_str()
    llm_key = f"sr_llm_memo::{t}::{today_key}::{llm_provider}::{llm_model}"
    llm_fail_key = f"{llm_key}::failed"
    llm_auto_done_key = f"sr_autorun_done::{sym}::{today_key}::stock_memo"
    if llm_key not in st.session_state:
        _disk_memo = ec.load_daily_llm_cache("stock_memo", sym, llm_provider, llm_model, day=today_key)
        if _disk_memo:
            st.session_state[llm_key] = {**_disk_memo, "_from_cache": True}
    _sr_key_ready = (ec.llm_backend_status(provider=llm_provider)[0] != "none") or bool(llm_api_key)
    _should_auto_memo = bool(
        auto_run_sr
        and _sr_key_ready
        and llm_key not in st.session_state
        and llm_fail_key not in st.session_state
        and llm_auto_done_key not in st.session_state
        and llm_provider in ("opencode_go", "opencode")
    )
    if run_llm_click or _should_auto_memo:
        if run_llm_click:
            st.session_state.pop(llm_fail_key, None)
        st.session_state[llm_auto_done_key] = True
        with st.spinner(f"Generating LLM Executive Memo via {ec.LLM_PROVIDERS[llm_provider]['label']} ({llm_model})…"):
            try:
                _memo_res = srb.run_llm_stock_brief(
                    brief, provider=llm_provider, api_key=llm_api_key, model=llm_model, base_url=llm_base_url,
                )
                st.session_state[llm_key] = {**_memo_res, "_from_cache": False}
                ec.save_daily_llm_cache("stock_memo", sym, llm_provider, llm_model, _memo_res, day=today_key)
            except Exception as exc:
                st.session_state[llm_fail_key] = str(exc)
                if run_llm_click:
                    st.error(f"LLM Executive Memo failed ({exc}). Deterministic report below remains 100% live.")
                else:
                    st.warning(f"Auto LLM Memo skipped ({exc}). Deterministic report below remains 100% live.")
    if llm_key in st.session_state:
        llm_res = st.session_state[llm_key]
        el_s = f" · {llm_res['elapsed_sec']}s" if llm_res.get("elapsed_sec") else ""
        _cache_lbl = f"today's cache ({today_key})" if llm_res.get("_from_cache") else f"saved {today_key}"
        with st.expander(f"✨ LLM Executive Memo ({llm_res.get('provider')} · {llm_res.get('model')}{el_s} · {_cache_lbl})", expanded=True):
            st.markdown(llm_res["markdown"])
            st.download_button("⬇️ Download LLM Memo (.md)", llm_res["markdown"],
                               file_name=f"{sym}_llm_memo.md", mime="text/markdown", key="sr_llm_dl")

    # 5-Line Executive Cheat Sheet Banner
    with st.container(border=True):
        st.markdown("##### 📋 Executive Verdict Summary")
        if brief.get("cheat_sheet_tldr"):
            getattr(st, R["verdict"]["tone"])(f"**In One Line:** {brief['cheat_sheet_tldr']}")
        st.markdown(
            f"1. **Verdict:** {cs['Verdict']}  \n"
            f"2. **Best Play:** **{cs['Best Play']}** · **Entry:** {cs['Entry']}  \n"
            f"3. **Hard Stop:** {cs['Hard Stop']} · **Targets:** {cs['Base / CF Target']}"
        )

    # ================================================================= 5-STEP WORKFLOW NAVIGATION
    _nxt = st.session_state.pop("sr_next_tab", None)
    if _nxt in _SR_TABS:
        st.session_state["sr_active_tab"] = _nxt
    if "sr_active_tab" not in st.session_state or st.session_state["sr_active_tab"] not in _SR_TABS:
        st.session_state["sr_active_tab"] = _SR_TABS[0]

    active_tab = st.radio(
        "Workflow Step",
        _SR_TABS,
        horizontal=True,
        label_visibility="collapsed",
        key="sr_active_tab",
    )
    st.divider()

    # ================================================================= TAB 1: INDUSTRY & BUSINESS LEVERS
    if active_tab == _SR_TABS[0]:
        st.markdown("#### 🌦️ Step 1A · Market Weather & Industry Stage")
        g = R["regime"]
        icon = {True: "✅", False: "❌", None: "➖"}
        fc1, fc2 = st.columns([1.35, 1.05])
        with fc1:
            line = (f"**Market Tide:** Nifty **{g.get('regime', 'UNKNOWN').title()}**, breadth **{g.get('breadth_regime', 'UNKNOWN').title()}**"
                    + (f" — {g['guidance'].lower()}" if g.get("guidance") else "") + ".")
            if ind:
                line += (f"  \n**Industry Stage:** **{ind['industry']}** ranks **#{ind['rank']} of {ind['of']}** "
                         f"(score {f(ind['score'], '{:.0f}')}, {f(ind['change'], '{:+.0f}')} in 1M) — "
                         f"**{ind['group'].title()} · {ind['status'].title()}** · V3-Cycle: **{_sec_lbl}**.")
                st.markdown(line)
                m = st.columns(5)
                m[0].metric("Above 50D", f"{f(ind['above_50'], '{:.0f}')}%")
                m[1].metric("Above 200D", f"{f(ind['above_200'], '{:.0f}')}%")
                m[2].metric("Near 52w", f"{f(ind['near_high'], '{:.0f}')}%")
                m[3].metric("3M RS", f"{f(ind['rs_3m'], '{:+.1f}')} pp")
                m[4].metric("Peers", int(ind["members"]))
                st.caption(f"Strongest leaders in **{ind['industry']}**: {ind['leaders'] or '—'}")
            else:
                st.markdown(line + " No sub-industry classification for this stock.")
        with fc2:
            st.markdown("**7-Stage Funnel Checklist**")
            for c in R["checks"]:
                st.markdown(f"{icon[c['ok']]} **{c['stage']}** — {c['why']}")

        st.divider()
        bl = brief.get("business_levers") or {}
        if bl:
            st.markdown(f"#### ⚙️ Step 1B · Business-Chart Mismatch & 6 Native Levers ({bl.get('archetype_label', '')})")
            mm_fn = {"error": st.error, "warning": st.warning, "success": st.success}.get(bl.get("mismatch_tone"), st.info)
            mm_fn(f"**{bl.get('mismatch_tag', '')}** — {bl.get('mismatch_summary', '')}")
            if bl.get("levers"):
                st.dataframe(pd.DataFrame(bl["levers"]), hide_index=True, use_container_width=True)

            # 1-Click Business-Chart Mismatch & 6-Lever Scorecard AI (BSE Concall PDF + Search)
            with st.container(border=True):
                st.markdown("##### 🔎 Live Concall & 6-Lever Forensics (AI + BSE Concall PDF)")
                if "sr_bl_llm_prov" not in st.session_state or st.session_state["sr_bl_llm_prov"] not in prov_keys:
                    st.session_state["sr_bl_llm_prov"] = llm_provider
                bl_c1, bl_c2, bl_c3 = st.columns([1.35, 1.55, 1.35])
                bl_prov = bl_c1.selectbox("LLM Provider", prov_keys, key="sr_bl_llm_prov",
                                          format_func=lambda k: ec.LLM_PROVIDERS[k]["label"])
                bl_pspec = ec.LLM_PROVIDERS[bl_prov]
                bl_live_k = f"sr_live_models_{bl_prov}"
                bl_ec_live_k = f"ec_live_models_{bl_prov}"
                bl_auto_live = ec.get_live_models(bl_prov) if bl_prov in ("opencode_go", "opencode") else list(bl_pspec["models"])
                bl_merged_models = list(dict.fromkeys(
                    list(st.session_state.get(bl_live_k) or []) + list(st.session_state.get(bl_ec_live_k) or []) + bl_auto_live + list(bl_pspec["models"])
                ))
                _bl_m_key = f"sr_bl_model_{bl_prov}"
                _bl_m_def = pref_model if bl_prov == pref_prov else bl_pspec["default_model"]
                if _bl_m_key not in st.session_state and _bl_m_def in bl_merged_models:
                    st.session_state[_bl_m_key] = _bl_m_def
                bl_picked_m = bl_c2.selectbox("Model", bl_merged_models + ["Custom model…"], key=_bl_m_key)
                if bl_picked_m == "Custom model…":
                    _raw_cm = bl_c2.text_input("Custom model ID", value=bl_pspec["default_model"],
                                                key=f"sr_bl_custom_m_{bl_prov}").strip() or bl_pspec["default_model"]
                    bl_model = ec.normalize_model_id(_raw_cm) or bl_pspec["default_model"]
                else:
                    bl_model = bl_picked_m
                bl_c3.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
                use_web = bl_c3.checkbox("📄 BSE Concall PDF + 🌐 Live Search", value=True, key="sr_bl_web_global")

                _bl_has_key = (
                    ec.llm_backend_status(provider=bl_prov)[0] != "none"
                    or bool(st.session_state.get(f"sr_bl_key_{bl_prov}"))
                    or (bl_prov == llm_provider and bool(llm_api_key))
                )
                with st.expander(f"⚙️ {bl_pspec['label']} Key / Base URL / Live Models · {'✅ Ready' if _bl_has_key else '⚠️ Add Key'}", expanded=not _bl_has_key):
                    bk1, bk2 = st.columns([1.8, 2.2])
                    bl_key_in = bk1.text_input(
                        f"{bl_pspec['label']} API Key", type="password", key=f"sr_bl_key_{bl_prov}",
                        placeholder=("Loaded from secrets — leave blank" if _bl_has_key else f"Paste key or set {bl_pspec['env_key']}"),
                    ).strip() or None
                    bl_url_in = None
                    if bl_prov in ("opencode_go", "opencode", "deepseek", "custom"):
                        bu1, bu2 = bk2.columns([2.2, 1.3])
                        bl_url_in = bu1.text_input(
                            "Base URL (/v1)", value=ec.resolve_llm_config(provider=bl_prov).get("base_url") or bl_pspec["base_url"],
                            key=f"sr_bl_url_{bl_prov}",
                        ).strip() or None
                        bu2.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
                        if bu2.button("🔄 Fetch Live Models", key=f"sr_bl_fetch_m_{bl_prov}", use_container_width=True):
                            try:
                                live_ids = ec.get_live_models(bl_prov, api_key=bl_key_in, base_url=bl_url_in, force_refresh=True)
                                if live_ids:
                                    st.session_state[bl_live_k] = live_ids
                                    st.toast(f"Loaded {len(live_ids)} live models from {bl_pspec['label']}", icon="✅")
                                    st.rerun()
                                else:
                                    st.warning("Endpoint returned an empty model list.")
                            except Exception as exc:
                                st.warning(f"Could not fetch live models: {exc}")
                    else:
                        bk2.caption("Gemini uses native Google Search Grounding + official BSE Concall PDF.")

                eff_bl_api_key = bl_key_in or (llm_api_key if bl_prov == llm_provider else None)
                eff_bl_base_url = bl_url_in or (llm_base_url if bl_prov == llm_provider else None)
                run_levers_click = st.button(
                    f"🔎 Generate Operational Levers & Concall Forensics ({bl_pspec['label']} · {bl_model})",
                    key=f"sr_bl_ai_{t}", type="primary", use_container_width=True,
                )

            _bl_task = f"business_levers_{'web' if use_web else 'noweb'}"
            bl_ai_key = f"sr_bl_ai_res::{t}::{today_key}::{bl_prov}::{bl_model}::{use_web}"
            bl_fail_key = f"{bl_ai_key}::failed"
            bl_auto_done_key = f"sr_autorun_done::{sym}::{today_key}::business_levers"
            shared_ai_key = f"bl_ai_shared::{sym}::{today_key}::{bl_prov}::{bl_model}::{bool(use_web)}"
            if bl_ai_key not in st.session_state:
                _disk_bl = ec.load_daily_llm_cache(_bl_task, sym, bl_prov, bl_model, day=today_key)
                if _disk_bl:
                    st.session_state[bl_ai_key] = _disk_bl
                    st.session_state[shared_ai_key] = _disk_bl
            _should_auto_bl = bool(
                auto_run_sr
                and _bl_has_key
                and bl_ai_key not in st.session_state
                and bl_fail_key not in st.session_state
                and bl_auto_done_key not in st.session_state
                and bl_prov in ("opencode_go", "opencode")
            )
            if run_levers_click or _should_auto_bl:
                from utils import business_levers as _bl_mod
                if run_levers_click:
                    st.session_state.pop(bl_fail_key, None)
                st.session_state[bl_auto_done_key] = True
                with st.spinner(f"Mining BSE concall & levers for {R['name']} ({bl_model})…"):
                    try:
                        _res_bl = _bl_mod.run_business_levers_ai(
                            brief, bl, provider=bl_prov, api_key=eff_bl_api_key, model=bl_model,
                            base_url=eff_bl_base_url, enable_web_search=bool(use_web),
                        )
                        st.session_state[bl_ai_key] = _res_bl
                        st.session_state[shared_ai_key] = _res_bl
                        ec.save_daily_llm_cache(_bl_task, sym, bl_prov, bl_model, _res_bl, day=today_key)
                    except Exception as exc:
                        st.session_state[bl_fail_key] = str(exc)
                        if run_levers_click:
                            st.error(f"Business Levers AI failed ({exc}).")
                        else:
                            st.warning(f"Auto 6-Lever Mismatch skipped ({exc}).")
            ai_r = st.session_state.get(bl_ai_key) or st.session_state.get(shared_ai_key)
            if ai_r:
                el_s = f" · {ai_r['elapsed_sec']}s" if ai_r.get("elapsed_sec") else ""
                with st.expander(f"🔎 Operational Levers & Concall Forensics ({ai_r.get('provider')} · {ai_r.get('model')}{el_s})", expanded=True):
                    st.markdown(ai_r["markdown"])
                    srcs = ai_r.get("sources") or []
                    if srcs:
                        st.caption("**Sources:** " + " · ".join(f"[{s['title']}]({s['url']})" for s in srcs[:8]))
                    st.download_button("⬇️ Download Levers Brief (.md)", ai_r["markdown"],
                                       file_name=f"{sym}_business_levers.md", mime="text/markdown", key=f"sr_bl_dl_{t}")

            pr = bl.get("peers") or {}
            if pr.get("rows"):
                st.markdown(f"#### Peer Comparison — {pr.get('industry', '')}")
                rank_bits = [x for x in (
                    f"ROCE Rank **{pr['roce_rank']}**" if pr.get("roce_rank") else None,
                    f"P/E Rank **{pr['pe_rank']}**" if pr.get("pe_rank") else None,
                    f"Peer Median P/E **{pr['peer_median_pe']}×**" if pr.get("peer_median_pe") else None,
                ) if x]
                if rank_bits:
                    st.caption(" · ".join(rank_bits))
                st.dataframe(pd.DataFrame(pr["rows"]), hide_index=True, use_container_width=True)

            if bl.get("bull_bear_tracker"):
                with st.expander("🧭 What Flips This Stock (Bull Confirms vs. Bear Warns)", expanded=False):
                    st.dataframe(pd.DataFrame(bl["bull_bear_tracker"]), hide_index=True, use_container_width=True)

    # ================================================================= TAB 2: TECHNICAL COCKPIT & STORY
    elif active_tab == _SR_TABS[1]:
        st.markdown("#### 🎛️ Step 2 · Unified Technical Cockpit, 3-Pane Chart & 4-Month Story")
        m = st.columns(6)
        for col, (k, x) in zip(m, tech["ret"].items()):
            col.metric(k.upper(), f"{f(x, '{:+.1f}')}%")
        m[5].metric("From 52w high", f"{f(tech['dist_52w'], '{:.0f}')}%")
        stage_lbl = {1: "1 · Base", 2: "2 · Advancing", 3: "3 · Topping", 4: "4 · Declining"}.get(
            int(tech["stage"]) if pd.notna(tech["stage"]) else 0, "—")
        st.caption(
            f"**Stage** {stage_lbl} · **50-DMA** ₹{f(tech['ma50'], '{:,.0f}')} · **200-DMA** ₹{f(tech['ma200'], '{:,.0f}')} · "
            f"**Trend Scanner** {tech['scanner']} (3M RS {f(tech['rs_3m'], '{:+.1f}')}) · "
            f"**Forensics** {p['action']} ({p['state']}; supply: {p['supply']}) · "
            f"**SIMBA** {f(srow.get('score'), '{:.0f}')} ({srow.get('grade', '—')})" if srow else
            f"**Stage** {stage_lbl} · **50-DMA** ₹{f(tech['ma50'], '{:,.0f}')} · **200-DMA** ₹{f(tech['ma200'], '{:,.0f}')} · "
            f"**Trend Scanner** {tech['scanner']} · **Forensics** {p['action']}"
        )
        try:
            from utils import technicals_view as tv
            tv.render_cockpit_inline(sym, df=df, compact=False, key_prefix="sr_ck", precomputed_ck=ck, show_mismatch=False)
        except Exception as e:
            st.warning(f"Technical Cockpit unavailable ({type(e).__name__}: {e}).")

    # ================================================================= TAB 3: PIT EARNINGS & FLOWS
    elif active_tab == _SR_TABS[2]:
        st.markdown(f"#### 📊 Step 3 · PIT Quarterly Earnings, Cash Flows & Institutional Flows — {fund_trends.headline(tr)}")

        # Zero-Lookahead PIT Quarters (from Stock Timeline / Cockpit)
        q_hist = ((ck or {}).get("story") or {}).get("pit_quarters") or []
        if q_hist:
            st.markdown("##### ⚡ Zero-Lookahead Point-in-Time (PIT) Quarterly History")
            st.dataframe(pd.DataFrame(q_hist), hide_index=True, use_container_width=True)

        lq = tr.get("latest")
        if lq:
            st.info(
                f"**Latest Quarter ({lq['quarter']}):** Sales ₹{f(lq['sales'], '{:,.0f}')} cr ({f(lq['sales_yoy'], '{:+.0f}')}% YoY) · "
                f"Net Profit ₹{f(lq['np'], '{:,.0f}')} cr ({f(lq['np_yoy'], '{:+.0f}')}% YoY) · Net Margin {f(lq['npm'])}%"
                + (f" · OPM {f(lq['opm'], '{:.0f}')}%" if pd.notna(lq.get("opm")) else "")
            )
        if tr.get("investing"):
            st.info(f"🏗️ **Investment Phase Detected:** {tr['investing']['text']}.")

        st.markdown("##### 💵 5-Year Cash-Flow & Balance-Sheet Reality Check")
        st.caption(f"**Cash-Flow Audit:** {s1['cashflow_verdict']}")
        if s1["cashflow_rows"]:
            cf_df = pd.DataFrame(s1["cashflow_rows"]).rename(columns={
                "fy": "FY", "sales_cr": "Sales ₹Cr", "opm_pct": "OPM %", "np_cr": "PAT ₹Cr",
                "cfo_cr": "CFO ₹Cr", "capex_cr": "Capex ₹Cr", "cfo_pat": "CFO/PAT ×",
                "fcf_pat": "FCF/PAT ×", "roce_pct": "ROCE %", "de_ratio": "D/E ×",
            })
            st.dataframe(cf_df, hide_index=True, use_container_width=True)

        if tr.get("findings"):
            cols = st.columns(len(tr["pillars"]) or 1)
            arrow = lambda d: "improving" if d > 0.25 else "slipping" if d < -0.25 else "steady"
            for col, (k, pv) in zip(cols, tr["pillars"].items()):
                col.metric(f"{k} ({pv.get('weight', 0) * 100:.0f}%)", f"{pv['score']}/100", arrow(pv["dir"]), delta_color="off")
                col.progress(int(pv["score"]))
                col.markdown("\n".join(
                    f"- {fund_trends.ICON[x['way']]} **{x['metric']}** — {x['text']}" + ("" if x["scored"] else " *(not scored)*")
                    for x in tr["findings"] if x["pillar"] == k
                ))

        # Smart Money, Ownership, Retail Crowding & 90d Bulk/Block Deals
        st.markdown("##### 💼 Smart Money, FII+DII Flows & Governance")
        sm = s1["smart_money"]
        if tr.get("ownership"):
            st.markdown("**Ownership:** " + " · ".join(
                f"{fund_trends.ICON[x['way']]} {x['metric']} {x['text']}" for x in tr["ownership"]
            ))
        try:
            im = fund_trends.inst_map().get(t)
        except Exception:
            im = None
        if im and im.get("label"):
            fq = lambda val_x: "—" if pd.isna(val_x) else f"{val_x:+.1f} pp"
            badge = {"ACCUMULATING": "🟢 **Institutions accumulating**", "DISTRIBUTING": "🔴 **Institutions distributing**",
                     "NEUTRAL": "⚪ **Institutions steady**"}.get(im.get("label"), "⚪ **Institutions steady**")
            st.markdown(
                f"{badge} ({im['period']} filing): FII + DII {fq(im['d_inst_q'])} QoQ "
                f"(FII {fq(im['d_fii_q'])}, DII {fq(im['d_dii_q'])}) · {fq(im['d_inst_y'])} YoY · "
                f"Delivery {f(sm.get('deliv_pct'), '{:.1f}')}% ({f(sm.get('deliv_ratio'), '{:.2f}')}× 20d avg)"
            )
        if sm.get("post_shp_bear_bars"):
            st.warning(
                f"🩸 **Post-SHP Heavy BEAR Liquidation:** {len(sm['post_shp_bear_bars'])} bar(s) totaling "
                f"**₹{sm['post_shp_bear_turn_cr']:,.1f} Cr ({sm['post_shp_bear_turn_mult']:.1f}× daily turnover)** "
                f"with CLV < 0.35 occurred AFTER the {sm.get('shp_period') or 'latest'} SHP filing."
            )
        try:
            from utils import nse_data as _nd
            dl = _deals_90d().get(t)
        except Exception:
            dl = None
        if dl:
            fc = lambda val_x: f"{val_x:+,.1f}"
            parts = " · ".join(f"{k} ₹{fc(dl[k])} cr" for k in ("FII", "MF", "Insurance", "Other") if abs(dl[k]) >= 0.05)
            st.markdown(f"**Bulk / Block Deals** since {dl['since']:%d %b} ({dl['n']} prints, net): {parts or 'flat'}")
            with st.expander("Deal prints"):
                D = _nd.deals_for([t], days=90)
                if not D.empty:
                    D = D.assign(bucket=D.client.map(_nd.deal_kind))
                    st.dataframe(D[["date", "kind", "side", "client", "bucket", "qty", "price", "value_cr"]],
                                 hide_index=True, use_container_width=True)

        # Historical Business Plotly Charts (explicit unique keys!)
        A, Q = R["annual"].tail(8), R["quarterly"].tail(12)
        RT = R.get("roa_tree")
        if RT is not None and not RT.empty:
            st.markdown(f"**ROA Tree** — % of average assets ({tr.get('lender_kind', 'lender').title()})")
            st.dataframe(sr.roa_tree_view(RT), use_container_width=True)
            a_c, b_c = st.columns(2)
            a_c.plotly_chart(_lines(RT.tail(8), {"nii": "NII", "costs": "Costs", "other_income": "Other inc", "roa": "ROA"},
                                    "Yearly ROA tree (% of assets)"), use_container_width=True, key=f"sr_roa_{sym}")
            b_c.plotly_chart(_bars(RT.tail(8), "roe", "leverage", "ROE %", "Leverage ×", "Yearly ROE & leverage"),
                             use_container_width=True, key=f"sr_roe_{sym}")
        elif not A.empty:
            a_c, b_c = st.columns(2)
            a_c.plotly_chart(_bars(A, "sales", "opm", "Sales ₹cr", "OPM %", "Yearly sales & operating margin"),
                             use_container_width=True, key=f"sr_ysales_{sym}")
            b_c.plotly_chart(_lines(A, {"roce": "ROCE %", "roe": "ROE %", "cash_conv_3y": "Cash conv (3y) %"},
                                    "Yearly returns & cash conversion"), use_container_width=True, key=f"sr_yret_{sym}")
            if any(c in A and A[c].notna().any() for c in ("ccc_days", "inventory_days", "debtor_days")):
                st.plotly_chart(_lines(A, {"inventory_days": "Inventory", "debtor_days": "Debtor", "payable_days": "Payable",
                                           "ccc_days": "CCC"}, "Yearly working-capital days"),
                                use_container_width=True, key=f"sr_ywc_{sym}")
        if not Q.empty:
            a_c, b_c = st.columns(2)
            _has_q_opm = "opm" in Q and Q["opm"].notna().any()
            a_c.plotly_chart(_bars(Q, "sales", "opm" if _has_q_opm else "npm", "Sales ₹cr",
                                   "OPM %" if _has_q_opm else "Net margin %", "Quarterly sales & margin"),
                             use_container_width=True, key=f"sr_qsales_{sym}")
            b_c.plotly_chart(_lines(Q, {"promoters": "Promoters %", "fii": "FII %", "dii": "DII %"}, "Ownership by quarter"),
                             use_container_width=True, key=f"sr_qown_{sym}")
        with st.expander("Yearly and quarterly raw tables"):
            st.dataframe(sr.annual_view(R["annual"]), use_container_width=True)
            st.dataframe(sr.quarterly_view(R["quarterly"]), use_container_width=True)

    # ================================================================= TAB 4: VALUATION v5 & SCANNER X-RAY
    elif active_tab == _SR_TABS[3]:
        _render_val_v5_section(sym, vc, R["price"])
        st.divider()
        from utils.price_needs_view import render as _needs_render
        _needs_render(t, R, df)
        st.divider()

        st.markdown(f"#### 📡 Step 4 · Complete Dashboard Scanner & Model-Book X-Ray — {xr['summary_badge']}")
        st.caption("Audits every live Model Book (`G4c`, `TF-MaxAlpha`, `V3-Lean`, `V3-Cycle`, `OptComp-V22`, `WFv3`), "
                   "Setup Radar, Winner Radar, Pattern Lab, Valuation v5 Radar, Forensics v6, and NSE Surveillance for this stock.")
        xc1, xc2 = st.columns(2)
        with xc1:
            st.markdown(f"##### 🟢 Bullish Hits & Model Books ({len(xr['bullish'])})")
            if xr["bullish"]:
                st.dataframe(pd.DataFrame(xr["bullish"]), hide_index=True, use_container_width=True)
            else:
                st.info("No bullish scanner or model-book hits active today.")
        with xc2:
            st.markdown(f"##### 🔴 Warnings, Vetoes & Red Flags ({len(xr['warnings'])})")
            if xr["warnings"]:
                st.dataframe(pd.DataFrame(xr["warnings"]), hide_index=True, use_container_width=True)
            else:
                st.success("✅ Zero scanner warnings, trap guardrails, or exit vetoes active today.")

        with st.expander("📋 Multi-Engine Alignment Table & Neutral Checks", expanded=False):
            if xr["neutral"]:
                st.dataframe(pd.DataFrame(xr["neutral"]), hide_index=True, use_container_width=True)
            if s1.get("multi_engine_table"):
                st.dataframe(pd.DataFrame(s1["multi_engine_table"]), hide_index=True, use_container_width=True)

    # ================================================================= TAB 5: VERDICT, CAVEATS & ORDER TICKET
    elif active_tab == _SR_TABS[4]:
        st.markdown(f"#### 🎯 Step 5A · Actionable Verdict, Entry/Exit Thesis & Stops — **{s2['play_label']}**")
        getattr(st, R["verdict"]["tone"])(
            f"**Strategy Fit:** {s2['strategy_fit']} · **Funnel:** {R['verdict']['tag']} — {R['verdict']['why']}"
        )
        p1, p2 = st.columns(2)
        with p1:
            st.markdown(f"- **Exact Entry Trigger:** {s2['entry_trigger']}")
            st.markdown(f"- **Position Sizing:** {s2['sizing']}")
            st.markdown(f"- **Stop Basis:** {s3['stop_basis']}")
        with p2:
            st.markdown(f"- **Macro Scaling:** {s2['macro_scaling']}")
            st.markdown(f"- **ATR Gap Guard:** `{s2['gap_guard_pct']:.1f}%` (never chase gap-ups beyond this)")
            st.markdown(f"- {s3['v3_exit_rule']}")
        st.markdown(f"- **Fundamental Thesis Break:** {s3['fundamental_invalidation']}")

        k = st.columns(4)
        k[0].metric("Entry Reference", f"₹{s3['entry_ref']:,.1f}")
        k[1].metric("Hard Technical Stop", f"₹{s3['hard_stop']:,.1f}", f"-{s3['risk_pct']:.1f}%", delta_color="inverse")
        k[2].metric("14D ATR", f"₹{s3['atr']:,.1f}", f"{s3['atr_pct']:.1f}% of CMP", delta_color="off")
        k[3].metric("Stop Buffer", f"{(s3['entry_ref'] - s3['hard_stop']) / max(s3['atr'], 1e-6):.1f}× ATR",
                    "Zero-collision OK" if (s3["entry_ref"] - s3["hard_stop"]) >= 1.49 * s3["atr"] else "Tight", delta_color="off")
        if s3.get("stop_collision_note"):
            st.warning(f"🛡️ **Zero-Collision ATR Guard:** {s3['stop_collision_note']}")

        # 3 Falsifiable "I'm Wrong If..." rules from Cockpit Story
        wrong_if = (((ck or {}).get("story") or {}).get("action_plan") or {}).get("wrong_if") or []
        if wrong_if:
            st.markdown("##### 🛑 I'm Wrong If… (3 Clear Exit / Invalidation Rules)")
            for i_w, w_txt in enumerate(wrong_if[:3], 1):
                st.markdown(f"{i_w}. {w_txt}")

        # Tiered Targets & Side-by-Side R:R Check
        tgt_df = pd.DataFrame(s3["targets"]).rename(columns={
            "tier": "Target Tier", "price": "Target (₹)", "upside": "Upside vs Entry",
            "rr": "R:R Ratio", "basis": "Anchor / Quality Caveat",
        })
        st.dataframe(tgt_df, hide_index=True, use_container_width=True)

        # ---- Step 5B: Tailored Empirical Study Caveats & Grounding Audit ----
        st.markdown("#### 🧪 Step 5B · Empirical Study Caveats (Tailored to This Stock)")
        for cav in study_caveats:
            fn = {"error": st.error, "warning": st.warning}.get(cav["severity"], st.info)
            fn(f"**{cav['title']}** — {cav['detail']}")
        if brief["caveats"] or brief["disagreements"]:
            with st.expander(
                f"⚠️ Grounding Audit: {len(brief['caveats'])} Data Caveat(s) · {len(brief['disagreements'])} Engine Disagreement(s)",
                expanded=False,
            ):
                for c in brief["caveats"]:
                    fn = {"error": st.error, "warning": st.warning}.get(c["severity"], st.info)
                    fn(f"**{c['title']}** — {c['detail']}")
                for d_txt in brief["disagreements"]:
                    st.markdown(f"- {d_txt}")

        # ---- Step 5C: Armed Dhan v2 Conditional Order Ticket ----
        st.divider()
        sro.render_order_ticket(t, df, R, brief, ck=ck)

        # ---- Step 5D: Council Synthesis, Split Playbooks & 12-24M Scenarios (Collapsible) ----
        with st.expander("🏛️ 3-Expert Council Synthesis, Split Mandate Playbooks & 12–24M Scenario Tree", expanded=False):
            cn = s1["council"]
            st.markdown(f"**3-Expert Council:** `{cn['chair_verdict']}` ({cn['vote_trajectory']}) — {cn['chair_headline']}")
            cc1, cc2 = st.columns(2)
            with cc1:
                st.markdown("**🟢 Bull Case**")
                for x in cn["bull_pros"]:
                    st.markdown(f"- {x}")
                st.success(f"**Bull Contra:** {cn['bull_contra']}")
            with cc2:
                st.markdown("**🔴 Bear Case**")
                for x in cn["bear_cons"]:
                    st.markdown(f"- {x}")
                st.error(f"**Bear Contra:** {cn['bear_contra']}")
            if cn.get("playbooks"):
                pb_df = pd.DataFrame(cn["playbooks"]).rename(columns={
                    "mandate": "Mandate", "action_today": "Action Today", "triggers": "Triggers / Ladder",
                    "stop_rule": "Stop & Invalidation", "payoff_anchor": "Payoff Anchor",
                })
                st.dataframe(pb_df, hide_index=True, use_container_width=True)

            st.markdown("##### 12–24 Month Future Directions & Monitoring Scorecard")
            sc_cols = st.columns(3)
            for col, p_obj, tone in zip(sc_cols, s4["paths"], ("success", "info", "error")):
                with col:
                    with st.container(border=True):
                        getattr(st, tone)(f"**{p_obj['name']}**\n\n`{p_obj['target_zone']}`")
                        st.markdown(p_obj["catalyst"])
                        for kpi in p_obj["early_kpis"]:
                            st.markdown(f"- {kpi}")
            st.dataframe(pd.DataFrame(s4["scorecard"]), hide_index=True, use_container_width=True)
            if s4.get("diligence_questions"):
                st.markdown("**External / Concall Diligence Checklist:**")
                for dq in s4["diligence_questions"]:
                    st.markdown(f"- {dq}")

    st.caption(
        "Built strictly from stored Nifty Dashboard telemetry (NSE OHLCV, weekly Screener fundamentals, Technical Cockpit v2, "
        "Valuation v5.0, V3-Cycle, V3-Lean, G4c, TF-MaxAlpha, SIMBA, Pattern Lab & 3-Expert Council). Not investment advice."
    )
