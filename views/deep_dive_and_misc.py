"""Compare Stocks, Deep Dive, Notes, and AI Capex page views (extracted from main.py)."""
from __future__ import annotations

from datetime import datetime, timedelta
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

from utils.data_engine import get_stock_history, get_stock_info
from utils.news_engine import fetch_latest_news
from utils.nifty500_list import TICKERS
from utils.scoring import calculate_scores, calculate_trend_metrics
from utils.ui_components import COLORS, page_header
from utils.visuals import chart_gauge, chart_price_history, chart_score_radar


@st.cache_data(ttl=3600)
def _nifty_rs_refs(_nifty_recent_fn):
    try:
        close = _nifty_recent_fn("100d")['Close'].dropna()
        if len(close) < 65:
            return 0.0, 0.0, 0.0
        n_1w = (close.iloc[-1] - close.iloc[-6])  / close.iloc[-6]  * 100
        n_1m = (close.iloc[-1] - close.iloc[-22]) / close.iloc[-22] * 100
        n_3m = (close.iloc[-1] - close.iloc[-64]) / close.iloc[-64] * 100
        return round(n_1w, 2), round(n_1m, 2), round(n_3m, 2)
    except Exception:
        return 0.0, 0.0, 0.0


@st.cache_data(ttl=900, show_spinner=False)
def _cmp_prices_cached(tickers_tup: tuple, days: int):
    from utils import stock_compare_v2 as sc2
    return sc2.fetch_comparison_prices(list(tickers_tup), days=days)


def _style_cmp_matrix(df_m: pd.DataFrame, bares: list[str]):
    """Highlight row-winner cells in soft emerald and veto/trap warning cells in soft crimson."""
    def _row_style(row: pd.Series) -> list[str]:
        edge = str(row.get("🏆 Edge", ""))
        winners = {x.strip() for x in edge.split("/") if x.strip() in bares}
        styles = []
        for col in row.index:
            val = str(row[col])
            if col in bares:
                if any(tok in val for tok in ("🛑", "🚨", "🔴", "HARD_EXIT", "VETO", "Trap")):
                    styles.append("background-color: #FEE4E2; color: #B42318; font-weight: 600;")
                elif col in winners:
                    styles.append("background-color: #E3FBEF; color: #006B58; font-weight: 600;")
                else:
                    styles.append("")
            else:
                styles.append("font-weight: 600; color: #1A1F36;" if col == "Metric" else "")
        return styles
    return df_m.style.apply(_row_style, axis=1)


def render_compare_stocks(df: pd.DataFrame) -> None:
    from plotly.subplots import make_subplots
    from utils import funnel_view, stock_compare_v2 as sc2
    from utils.industry_board_view import get_board
    from utils.nifty1000_list import SUB_INDUSTRY_MAP
    from utils.ui_components import (
        BENCHMARK_COLOR,
        COMPARE_PALETTE,
        render_compare_hero_card_html,
    )

    st.markdown(
        page_header(
            "⚖️ Stock Comparison & Capital Allocation Workbench",
            "Head-to-head 2–4 stock audit across our 9Y-backtested /100 Rating, V3-Cycle Sector Weather, Technical Cockpit, PIT Earnings, Valuation v5.0 & Scanner X-Ray",
        ),
        unsafe_allow_html=True,
    )

    if df is None or df.empty or "ticker" not in df.columns:
        st.warning("No market snapshot loaded.")
        return

    available_tickers = sorted(df["ticker"].dropna().astype(str).unique().tolist())
    if len(available_tickers) < 2:
        st.info("Need at least 2 tickers in the universe to compare.")
        return

    name_map = dict(zip(df["ticker"].astype(str), df.get("name", df["ticker"]).astype(str)))

    def _fmt_tk(x: str) -> str:
        b = x.replace(".NS", "").replace(".BO", "")
        nm = name_map.get(x, "")
        ind = SUB_INDUSTRY_MAP.get(x, "")
        bits = [b]
        if nm and nm != b:
            bits.append(nm[:24])
        if ind:
            bits.append(ind[:22])
        return " — ".join(bits[:2]) + (f" · {bits[2]}" if len(bits) > 2 else "")

    # Pre-widget programmatic ticker handoff (from presets OR Stock Report "Compare Peers")
    _nxt = st.session_state.pop("cmp_next_tickers", None)
    if _nxt is not None:
        st.session_state["cmp_multi_tickers"] = [t for t in _nxt if t in available_tickers][:4]
        st.session_state["compare_tickers"] = list(st.session_state["cmp_multi_tickers"])
    elif "cmp_multi_tickers" not in st.session_state:
        prev = st.session_state.get("compare_tickers") or []
        st.session_state["cmp_multi_tickers"] = [t for t in prev if t in available_tickers][:4]

    # ---- Smart Control Dock ----
    with st.container(border=True):
        c1, c2, c3, c4, c5 = st.columns([1.45, 1.35, 1.35, 1.35, 0.75])
        with c1.popover("🏭 Auto-Compare Sector Peers", use_container_width=True):
            anchor_pick = st.selectbox(
                "Pick any stock to auto-load its top 3 sector peers",
                options=available_tickers,
                index=None,
                placeholder="Type a ticker (e.g. HEROMOTOCO, NITINSPIN)…",
                format_func=_fmt_tk,
                key="cmp_peer_anchor",
            )
            if anchor_pick and st.button("Load Stock + Top 3 Peers →", key="cmp_load_peers", type="primary", use_container_width=True):
                peers = sc2.preset_sector_peers(anchor_pick, df, max_items=4)
                st.session_state["cmp_next_tickers"] = peers
                st.rerun()

        if c2.button("🏆 Top 3 G4c Leaders", key="cmp_pre_g4c", use_container_width=True):
            st.session_state["cmp_next_tickers"] = sc2.preset_top_g4c(df, max_items=3)
            st.rerun()

        if c3.button("📒 My Book Holdings", key="cmp_pre_book", use_container_width=True):
            bk = sc2.preset_my_book(df, max_items=4)
            if len(bk) >= 2:
                st.session_state["cmp_next_tickers"] = bk
                st.rerun()
            else:
                st.toast("Need at least 2 tracked stocks in My Book / Watchlist.", icon="ℹ️")

        if c4.button("🤝 Top Double-Green", key="cmp_pre_dg", use_container_width=True):
            dg = sc2.preset_double_green(df, max_items=4)
            if len(dg) >= 2:
                st.session_state["cmp_next_tickers"] = dg
                st.rerun()
            else:
                st.toast("Fewer than 2 Double-Green matches in today's snapshot.", icon="ℹ️")

        if c5.button("🧹 Clear", key="cmp_pre_clear", use_container_width=True):
            st.session_state["cmp_next_tickers"] = []
            st.rerun()

        selected = st.multiselect(
            "📊 Select 2 to 4 NSE stocks to compare head-to-head",
            options=available_tickers,
            max_selections=4,
            format_func=_fmt_tk,
            placeholder="Search 2–4 NSE stocks (e.g. HEROMOTOCO, BAJAJ-AUTO, TVSMOTOR) or click a preset above…",
            key="cmp_multi_tickers",
        )
        st.session_state["compare_tickers"] = list(selected)

    # Clean empty onboarding state (zero forced demo stocks!)
    if len(selected) < 2:
        st.info(
            "⚖️ **Pick 2 to 4 NSE stocks above — or click a 1-click preset** (`🏭 Sector Peers`, `🏆 Top 3 G4c Leaders`, "
            "`📒 My Book Holdings`, or `🤝 Top Double-Green`) to launch the head-to-head Allocation Workbench."
        )
        return

    with st.spinner("Building unified /100 Rating, Valuation v5 & Scanner X-Ray comparison…"):
        board = get_board(df)
        val = funnel_view.valuation()
        wb = sc2.build_workbench(selected, df, board=board, val=val)

    if not wb.get("ok"):
        st.error(wb.get("error", "Comparison failed."))
        return

    cards = wb["cards"]
    bares = wb["bares"]
    alloc = wb["allocation"]
    crowns = wb["pillar_crowns"]
    badges = wb["card_badges"]

    # ---- Next ₹1L Capital Allocation Winner Banner (with Hard CASH Override) ----
    if alloc["cash_override"]:
        st.error(f"**{alloc['headline']}**  \n{alloc['detail']}")
    else:
        st.success(f"**{alloc['headline']}**  \n{alloc['detail']}")

    # ---- Side-by-Side Hero Scoreboard Cards (2-4 Equal Columns) ----
    cols = st.columns(len(cards))
    for idx, (col, card) in enumerate(zip(cols, cards)):
        color = COMPARE_PALETTE[idx % len(COMPARE_PALETTE)]
        b = card["bare"]
        t = card["ticker"]
        with col:
            st.markdown(
                render_compare_hero_card_html(card, color, badges.get(b, []), crowns.get(b, set())),
                unsafe_allow_html=True,
            )
            a1, a2, a3, a4 = st.columns(4)
            if a1.button("📋", key=f"cmp_rpt_{b}", help=f"Open Stock Report ({b})", use_container_width=True):
                st.session_state["report_ticker"] = t
                st.session_state["nav_page"] = "📋 Stock Report"
                st.rerun()
            if a2.button("🔬", key=f"cmp_ck_{b}", help=f"Open Technical Cockpit ({b})", use_container_width=True):
                st.session_state["cockpit_ticker"] = b
                st.session_state["tv_next_view"] = "🎛️ Single-Stock Cockpit"
                st.session_state["nav_page"] = "🔬 Technical & Valuation Cockpit"
                st.rerun()
            if a3.button("💰", key=f"cmp_vl_{b}", help=f"Open Full Valuation Lab ({b})", use_container_width=True):
                st.session_state["val_lab_ticker"] = b
                st.session_state["tv_next_view"] = "💰 Valuation Lab"
                st.session_state["nav_page"] = "🔬 Technical & Valuation Cockpit"
                st.rerun()
            if a4.button("⚡", key=f"cmp_ord_{b}", help=f"Open Armed Dhan v2 Order Ticket ({b})", use_container_width=True):
                st.session_state["report_ticker"] = t
                st.session_state["sr_next_tab"] = "5 · Verdict, Caveats & ⚡ Order Ticket"
                st.session_state["nav_page"] = "📋 Stock Report"
                st.rerun()

    st.caption("Card buttons: `📋` Stock Report · `🔬` Technical Cockpit · `💰` Full Valuation Monte Carlo · `⚡` Armed Dhan v2 Order Ticket")

    # ---- Interactive Visual Comparison Deck (Fast Local Batch Prices + 5-Pillar Charts) ----
    v_tab1, v_tab2 = st.tabs(["📈 Relative Performance, RS vs Nifty & Drawdown", "🎯 5-Pillar /100 Breakdown (Bar + Spider)"])

    with v_tab1:
        r1, r2, r3 = st.columns([1.2, 1.8, 1.2])
        tf_lbl = r1.radio("Window", ["3M", "6M", "1Y", "2Y"], index=1, horizontal=True, key="cmp_tf")
        mode_lbl = r2.radio("Mode", ["Normalized Price (Base 100)", "Relative Strength vs Nifty"], index=0, horizontal=True, key="cmp_mode")
        show_dd = r3.checkbox("Show Drawdown Pane", value=True, key="cmp_dd")

        tf_days = {"3M": 95, "6M": 185, "1Y": 370, "2Y": 740}[tf_lbl]
        close_df, nifty_s, data_note = _cmp_prices_cached(tuple(wb["tickers"]), tf_days)

        if not close_df.empty:
            n_rows = 2 if show_dd else 1
            fig_p = make_subplots(
                rows=n_rows, cols=1, shared_xaxes=True,
                row_heights=[0.68, 0.32] if show_dd else [1.0],
                vertical_spacing=0.06,
            )
            stats_rows = []
            nifty_ret = float((nifty_s.iloc[-1] / nifty_s.iloc[0] - 1.0) * 100.0) if (nifty_s is not None and len(nifty_s) >= 2 and nifty_s.iloc[0] > 0) else None
            if mode_lbl.startswith("Normalized") and nifty_s is not None and len(nifty_s) >= 2:
                n_norm = (nifty_s / nifty_s.iloc[0]) * 100.0
                fig_p.add_trace(
                    go.Scatter(
                        x=n_norm.index, y=n_norm.values,
                        name=f"Nifty 50 ({nifty_ret:+.1f}%)",
                        line=dict(color=BENCHMARK_COLOR, width=1.6, dash="dot"),
                    ),
                    row=1, col=1,
                )

            for idx, b in enumerate(bares):
                if b not in close_df.columns:
                    continue
                s = close_df[b].dropna()
                if len(s) < 2 or float(s.iloc[0]) <= 0:
                    continue
                color = COMPARE_PALETTE[idx % len(COMPARE_PALETTE)]
                ret_p = float((s.iloc[-1] / s.iloc[0] - 1.0) * 100.0)
                if mode_lbl.startswith("Relative") and nifty_s is not None:
                    n_al = nifty_s.reindex(s.index).ffill().bfill()
                    ratio = s / n_al.replace(0, np.nan)
                    y_s = (ratio / ratio.iloc[0]) * 100.0
                    lbl_s = f"{b} ({(y_s.iloc[-1] - 100.0):+.1f} pp RS)"
                else:
                    y_s = (s / float(s.iloc[0])) * 100.0
                    lbl_s = f"{b} ({ret_p:+.1f}%)"

                fig_p.add_trace(
                    go.Scatter(x=y_s.index, y=y_s.values, name=lbl_s, line=dict(color=color, width=2.3)),
                    row=1, col=1,
                )

                dd = (s / s.cummax() - 1.0) * 100.0
                max_dd = float(dd.min())
                cur_dd = float(dd.iloc[-1])
                if show_dd:
                    fig_p.add_trace(
                        go.Scatter(x=dd.index, y=dd.values, name=f"{b} DD", showlegend=False,
                                   line=dict(color=color, width=1.4), fill="tozeroy", opacity=0.35),
                        row=2, col=1,
                    )
                stats_rows.append({
                    "Stock": b,
                    f"{tf_lbl} Return": f"{ret_p:+.1f}%",
                    "Alpha vs Nifty": f"{ret_p - nifty_ret:+.1f} pp" if nifty_ret is not None else "—",
                    f"{tf_lbl} Max Drawdown": f"{max_dd:.1f}%",
                    "Current Off Peak": f"{cur_dd:.1f}%",
                })

            fig_p.add_hline(y=100, line_dash="dash", line_color="#CBD5E1", row=1, col=1)
            fig_p.update_yaxes(title_text="Base 100", row=1, col=1)
            if show_dd:
                fig_p.update_yaxes(title_text="Drawdown %", row=2, col=1)
            fig_p.update_layout(
                height=440 if show_dd else 340,
                template="plotly_white",
                hovermode="x unified",
                margin=dict(l=10, r=10, t=24, b=10),
                legend=dict(orientation="h", yanchor="bottom", y=1.02),
            )
            st.plotly_chart(fig_p, use_container_width=True, config={"displayModeBar": False},
                            key=f"cmp_perf_{'_'.join(bares)}_{tf_lbl}_{mode_lbl}_{show_dd}")
            st.caption(f"Data: {data_note}")

            if stats_rows:
                st.dataframe(pd.DataFrame(stats_rows), hide_index=True, use_container_width=True)

            # 60-Day Pairwise Correlation Strip
            corr_df, corr_warns = sc2.pairwise_correlation(close_df, window=60)
            if corr_warns:
                for cw in corr_warns:
                    st.warning(cw)
            if not corr_df.empty:
                with st.expander("🔗 60-Day Return Correlation Matrix (Diversification Check)", expanded=bool(corr_warns)):
                    st.dataframe(corr_df, use_container_width=True)
        else:
            st.info("Price history unavailable locally for the selected symbols.")

    with v_tab2:
        from utils.stock_rating import weights_label as _weights_label
        p_keys = ["cycle", "trend", "business", "setup", "valuation"]
        p_labs = ["Sector & Cycle", "Trend & RS", "Quality & PIT", "Tactical Setup", "Valuation v5"]
        ch1, ch2 = st.columns([1.3, 1.0])
        with ch1:
            fig_bar = go.Figure()
            for idx, c in enumerate(cards):
                pm = c["score_card"]["pillar_map"]
                ys = [pm[k]["pct"] for k in p_keys]
                txts = [f"{pm[k]['pts']:.1f}/{pm[k]['max']}" for k in p_keys]
                fig_bar.add_trace(
                    go.Bar(
                        name=f"{c['bare']} ({c['score_card']['total']}/100)",
                        x=p_labs, y=ys, text=txts, textposition="outside",
                        marker_color=COMPARE_PALETTE[idx % len(COMPARE_PALETTE)],
                    )
                )
            fig_bar.update_layout(
                title=f"5-Pillar Strength (% of Max Weight · Backtested {_weights_label()})",
                barmode="group", yaxis=dict(range=[0, 114], title="% of Pillar Max"),
                height=380, template="plotly_white", margin=dict(l=10, r=10, t=42, b=10),
                legend=dict(orientation="h", yanchor="bottom", y=-0.22),
            )
            st.plotly_chart(fig_bar, use_container_width=True, config={"displayModeBar": False},
                            key=f"cmp_pbar_{'_'.join(bares)}")
        with ch2:
            fig_rad = go.Figure()
            for idx, c in enumerate(cards):
                pm = c["score_card"]["pillar_map"]
                vals = [pm[k]["pct"] for k in p_keys]
                fig_rad.add_trace(
                    go.Scatterpolar(
                        r=vals + [vals[0]], theta=p_labs + [p_labs[0]],
                        fill="toself", opacity=0.65,
                        name=c["bare"],
                        line=dict(color=COMPARE_PALETTE[idx % len(COMPARE_PALETTE)], width=2.2),
                    )
                )
            fig_rad.update_layout(
                title="5-Pillar Shape Overlay (0–100%)",
                polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
                height=380, template="plotly_white", margin=dict(l=24, r=24, t=42, b=10),
                legend=dict(orientation="h", yanchor="bottom", y=-0.22),
            )
            st.plotly_chart(fig_rad, use_container_width=True, config={"displayModeBar": False},
                            key=f"cmp_pradar_{'_'.join(bares)}")

    # ---- 5-Tab Winner-Highlighted Comparison Matrix ----
    st.markdown("### 🧭 Side-by-Side Decision Matrix (Winner Highlighted in Green · Vetoes/Traps in Red)")
    grouped = wb["grouped_matrices"]
    m_tabs = st.tabs(list(grouped.keys()))
    for mt, (sec_name, df_m) in zip(m_tabs, grouped.items()):
        with mt:
            st.dataframe(
                _style_cmp_matrix(df_m, bares),
                hide_index=True,
                use_container_width=True,
                height=min(420, 44 + 36 * len(df_m)),
            )

    # ---- Bottom Action Bar (Export + Debate Winner in Expert Council) ----
    b1, b2, _ = st.columns([1.6, 1.8, 2.6])
    b1.download_button(
        "⬇️ Download Full Comparison CSV",
        data=wb["full_matrix"].to_csv(index=False).encode("utf-8"),
        file_name=f"comparison_v2_{'_vs_'.join(bares)}.csv",
        mime="text/csv",
        key=f"cmp_csv_{'_'.join(bares)}",
        use_container_width=True,
    )
    if alloc.get("winner_ticker"):
        if b2.button(f"🏛️ Debate Winner ({alloc['winner']}) in Expert Council →", key=f"cmp_ec_{alloc['winner']}", use_container_width=True):
            st.session_state["council_ticker"] = alloc["winner_ticker"]
            st.session_state["nav_page"] = "🏛️ Expert Council"
            st.rerun()



def render_deep_dive() -> None:

    st.sidebar.markdown("---")

    # Helper for safe number formatting to prevent "cannot convert float NaN to integer"
    def safe_int(val, default=0):
        try:
            if pd.isna(val) or val is None or val == "NaN":
                return default
            return int(float(val))
        except:
            return default

    def safe_float(val, default=0.0):
        try:
            if pd.isna(val) or val is None or val == "NaN":
                return default
            return float(val)
        except:
            return default

    # Check if coming from Trend Scanner
    default_ticker = st.session_state.get('quick_dive_ticker', TICKERS[0])
    try:
        default_index = TICKERS.index(default_ticker)
    except ValueError:
        default_index = 0

    # Selection Logic
    selection_mode = st.sidebar.radio("Selection Mode", ["List Selection", "Custom Ticker"], horizontal=True, label_visibility="collapsed")

    target_ticker = None
    is_custom = False

    if selection_mode == "Custom Ticker":
        custom_input = st.sidebar.text_input("Enter Ticker Symbol (e.g. RELIANCE)")
        if custom_input:
            target_ticker = custom_input.strip().upper()
            if not target_ticker.endswith(".NS") and not target_ticker.endswith(".BO"):
                target_ticker += ".NS"
            is_custom = True
    else:
        target_ticker = st.sidebar.selectbox("Select Company", TICKERS, index=default_index)
        is_custom = False

    st.sidebar.markdown("---")
    from utils import expert_council as _ec_dd
    _dd_provs = ["opencode_go", "opencode", "deepseek", "gemini", "custom"]
    _dd_auto, _ = _ec_dd.llm_backend_status()
    _dd_idx = _dd_provs.index(_dd_auto) if _dd_auto in _dd_provs else 0
    ai_provider = st.sidebar.selectbox(
        "AI Report Provider",
        _dd_provs,
        index=_dd_idx,
        key="dd_ai_prov",
        format_func=lambda k: _ec_dd.LLM_PROVIDERS[k]["label"],
    )
    _dd_spec = _ec_dd.LLM_PROVIDERS[ai_provider]
    ai_model = st.sidebar.selectbox("AI Report Model", _dd_spec["models"], key=f"dd_ai_model_{ai_provider}")
    ai_api_key = st.sidebar.text_input(
        f"{_dd_spec['label']} Key (optional if in secrets)",
        type="password",
        key=f"dd_ai_key_{ai_provider}",
    )
    _dd_code, _dd_st = _ec_dd.llm_backend_status(provider=ai_provider, api_key=(ai_api_key or None), model=ai_model)
    st.sidebar.caption(f"{'🟢' if _dd_code != 'none' else '🔑'} {_dd_st}")

    # Main Content
    if target_ticker:
        try:
            info = None
            scores = None
        
            # =========================================================
            # PATH A: CACHED NIFTY 500 STOCK (Single Source of Truth)
            # =========================================================
            if not is_custom and 'market_data' in st.session_state:
                df_cache = st.session_state['market_data']
                # Fast lookup
                row = df_cache[df_cache['ticker'] == target_ticker]
            
                if not row.empty:
                    # Use the EXACT data record from memory
                    info = row.iloc[0].to_dict()
                
                    # Ensure numeric types for scores to prevent UI crashes
                    scores = {
                        'quality': safe_float(info.get('quality'), 5.0),
                        'value': safe_float(info.get('value'), 5.0),
                        'growth': safe_float(info.get('growth'), 5.0),
                        'momentum': safe_float(info.get('momentum'), 5.0),
                        'overall': safe_float(info.get('overall'), 5.0),
                        'sector_profile': info.get('sector_profile', 'DEFAULT')
                    }
                
                    # Ensure trend metrics exist from cache (or recalculate safely)
                    if 'trend_score' not in info or pd.isna(info.get('trend_score')):
                         trend_res = calculate_trend_metrics(info)
                         info.update(trend_res)

            # =========================================================
            # PATH B: CUSTOM TICKER OR CACHE MISS (Live Fetch)
            # =========================================================
            if info is None:
                with st.spinner(f"Fetching data for {target_ticker}..."):
                    info = get_stock_info(target_ticker)
                
                    if info:
                        # 1. Trend Metrics
                        info.update(calculate_trend_metrics(info))
                    
                        # 2. Score Calculation
                        sector_pe_cache = st.session_state.get('sector_pe_cache', {})
                        sector = info.get('sector', 'Unknown')
                        sector_pe = sector_pe_cache.get(sector, 25.0) # Default PE 25 if unknown
                    
                        scores_raw = calculate_scores(info, sector_pe_median=sector_pe)
                        scores = {k: safe_float(v) if isinstance(v, (int, float)) else v for k,v in scores_raw.items()}

            # =========================================================
            # DISPLAY LOGIC
            # =========================================================
            if not info:
                st.error(f"Could not load data for {target_ticker}. Please check the ticker symbol.")
            else:
                # History is needed for charts - this is always live/cached separately
                hist = get_stock_history(target_ticker)
            
                # News
                news_items = []
                try:
                    news_items = fetch_latest_news(info.get('name', target_ticker))
                except: 
                    pass
            
                view_mode = st.radio("Display Mode", ["Research Report", "Interactive Dashboard"], horizontal=True, key="dd_view_mode")

                # --- HEADER METRICS ---
                st.markdown(f"## {info.get('name', target_ticker)}")
            
                h_col1, h_col2, h_col3, h_col4 = st.columns(4)
            
                price = safe_float(info.get('currentPrice') or info.get('price'))
                chg_52w = safe_float(info.get('52WeekChange')) * 100
                mcap = safe_float(info.get('marketCap')) / 10000000
                pe_ratio = safe_float(info.get('pe'))
            
                h_col1.metric("Price", f"₹{price:,.2f}")
                h_col2.metric("1Y Return", f"{chg_52w:+.1f}%")
                h_col3.metric("Market Cap", f"₹{mcap:,.0f} Cr")
                h_col4.metric("P/E Ratio", f"{pe_ratio:.1f}x")

                from utils.pattern_lab_ui import render_situation_flags
                render_situation_flags(target_ticker)
            
                st.markdown("---")

                if view_mode == "Research Report":
                    from utils.ai_report_engine import build_data_payload, generate_ai_report_markdown, convert_markdown_to_pdf

                
                    rep_col1, rep_col2 = st.columns([3, 1])
                    with rep_col1:
                        st.markdown("### 📊 Standard Report")
                    with rep_col2:
                        # Clear AI session state if ticker changes
                        if st.session_state.get('ai_current_ticker') != target_ticker:
                            st.session_state['ai_report_md'] = None
                            st.session_state['ai_report_pdf'] = None
                            st.session_state['ai_current_ticker'] = target_ticker
                        
                        if st.button("🧠 Generate AI PDF Report", type="primary", use_container_width=True):
                            if _dd_code == "none":
                                st.error(f"Please enter your {_dd_spec['label']} API key in the sidebar (or add {_dd_spec['env_key']} to Streamlit secrets).")
                            else:
                                with st.spinner(f"🤖 AI Analyst ({_dd_spec['label']} · {ai_model}) is writing your report..."):
                                    try:
                                        payload = build_data_payload(target_ticker, info, scores, news_items, hist)
                                        md_report = generate_ai_report_markdown(
                                            ai_api_key, payload, provider=ai_provider, model=ai_model
                                        )
                                    
                                        # Save PDF (sanitize filename stem to prevent path traversal / invalid chars)
                                        import re as _re_pdf
                                        os.makedirs("analysis_2026/reports", exist_ok=True)
                                        _safe_stem = _re_pdf.sub(r"[^A-Z0-9._-]+", "_", target_ticker.replace(".NS", "").replace(".BO", "").upper()).strip("._") or "STOCK"
                                        pdf_path = f"analysis_2026/reports/{_safe_stem}_AI_Report.pdf"
                                        convert_markdown_to_pdf(md_report, pdf_path)
                                    
                                        st.session_state['ai_report_md'] = md_report
                                        st.session_state['ai_report_pdf'] = pdf_path
                                        st.success("Report generated successfully!")
                                    except Exception as e:
                                        st.error(f"Generation failed: {e}")

                    if st.session_state.get('ai_report_md') and st.session_state.get('ai_report_pdf'):
                        st.markdown("---")
                        st.markdown("### 🤖 Institutional AI Research")
                    
                        pdf_file_path = st.session_state['ai_report_pdf']
                        if os.path.exists(pdf_file_path):
                            with open(pdf_file_path, "rb") as pdf_file:
                                st.download_button(
                                    label="📥 Download PDF Report",
                                    data=pdf_file,
                                    file_name=f"{target_ticker.replace('.NS', '')}_Research_Report.pdf",
                                    mime="application/pdf",
                                    type="primary"
                                )
                        with st.expander("👁️ Preview AI Report (Markdown)", expanded=True):
                            st.markdown(st.session_state['ai_report_md'])
                        st.markdown("---")
                
                    if scores:
                        from utils.report_generator import generate_equity_report, generate_pdf_from_md
                        report_content = generate_equity_report(target_ticker, info, scores, news_items, hist)
                        report_pdf = generate_pdf_from_md(report_content)
                    
                        st.download_button(
                            label="📥 Download PDF Report (For LLM Analysis)",
                            data=report_pdf,
                            file_name=f"{target_ticker}_Research_Report.pdf",
                            mime="application/pdf",
                            use_container_width=True,
                            type="primary"
                        )
                        st.markdown(report_content)
                
                    if hist is not None and not hist.empty:
                        st.markdown("### Price Trend")
                        st.plotly_chart(chart_price_history(hist), use_container_width=True)
            
                else:
                    # --- DASHBOARD VIEW ---
                    st.subheader("📊 Investment Scorecard")
                
                    if scores:
                        col_radar, col_gauge, col_details = st.columns([1.5, 1, 1.5])

                        with col_radar:
                            # Assuming sector_history is available for chart_sector_rotation
                            # This line was part of the provided snippet, but its context (sector_history) is missing.
                            # If this is intended for Deep Dive, ensure 'sector_history' is defined.
                            # For now, commenting it out or assuming it's a placeholder.
                            # st.plotly_chart(chart_sector_rotation(sector_history), use_container_width=True)
                            st.plotly_chart(chart_score_radar(scores), use_container_width=True) # Keeping original radar chart
                    
                        with col_gauge:
                            overall = scores.get('overall', 5.0)
                            st.plotly_chart(chart_gauge(overall), use_container_width=True)
                        
                            rec = "BUY" if overall >= 7.5 else "AVOID" if overall < 5.0 else "HOLD"
                            rec_color = "green" if rec == "BUY" else "red" if rec == "AVOID" else "orange"
                            st.markdown(f"<h3 style='text-align: center; color: {rec_color}; margin-top: -20px;'>{rec}</h3>", unsafe_allow_html=True)
                    
                        with col_details:
                            st.markdown("#### Pillar Breakdown")
                            def score_bar(label, val, icon):
                                val = safe_float(val, 5.0)
                                st.progress(min(1.0, max(0.0, val / 10.0)), text=f"{icon} {label}: **{val:.1f}**/10")
                            
                            score_bar("Quality", scores.get('quality'), "💎")
                            score_bar("Value", scores.get('value'), "💰")
                            score_bar("Growth", scores.get('growth'), "📈")
                            score_bar("Momentum", scores.get('momentum'), "🚀")
                
                    # --- FINANCIALS & CHARTS ---
                    st.markdown("---")
                    t1, t2 = st.tabs(["📈 Charts & Technicals", "📋 Key Financials"])
                
                    with t1:
                        if hist is not None and not hist.empty:
                            st.plotly_chart(chart_price_history(hist), use_container_width=True, key="dd_price_chart")
                        else:
                            st.info("Price history unavailable.")
                        
                    with t2:
                        f1, f2, f3 = st.columns(3)
                        f1.metric("ROE", f"{safe_float(info.get('roe'))*100:.1f}%")
                        f2.metric("Profit Margin", f"{safe_float(info.get('profitMargins'))*100:.1f}%")
                        f3.metric("Debt/Equity", f"{safe_float(info.get('debtToEquity')):.2f}")
                    
                        f4, f5, f6 = st.columns(3)
                        f4.metric("PEG Ratio", f"{safe_float(info.get('pegRatio')):.2f}")
                        f5.metric("P/B Ratio", f"{safe_float(info.get('pb')):.2f}")
                        f6.metric("Div Yield", f"{safe_float(info.get('dividendYield'))*100:.2f}%")
                
                    # --- SCORE HISTORY TAB ---
                    st.markdown("---")
                    st.subheader("📈 Score History (Backtesting)")
                    st.caption("See how this stock's scores have evolved over the past 4 quarters.")
                
                    from utils.backtesting import calculate_historical_scores, get_score_trend_insight
                    from utils.visuals import chart_score_history
                
                    with st.spinner("Calculating historical scores..."):
                        hist_scores = calculate_historical_scores(target_ticker, lookback_quarters=4)
                
                    if not hist_scores.empty:
                        # Insight
                        insight = get_score_trend_insight(hist_scores, scores)
                        st.info(insight)
                    
                        # Chart
                        fig_hist = chart_score_history(hist_scores, current_scores=scores)
                        if fig_hist:
                            st.plotly_chart(fig_hist, use_container_width=True)
                    
                        # Data table
                        with st.expander("📊 Raw Historical Scores"):
                            st.dataframe(hist_scores, hide_index=True)
                    else:
                        st.warning("Could not calculate historical scores. Quarterly financial data may be unavailable.")

        except Exception as e:
            st.error(f"Analysis failed: {str(e)}")
            st.code(f"Error details: {e}")


def render_notes() -> None:
    st.title("📝 Trading Journal")
    st.markdown("Use this space to log your daily observations and strategy ideas.")

    if 'trading_notes' not in st.session_state:
        st.session_state['trading_notes'] = ""
    
    notes = st.text_area("Daily Log", value=st.session_state['trading_notes'], height=400, placeholder="- Observed strong volume in IT sector...\n- Planning to enter RELIANCE above 2500...")

    if st.button("💾 Save Journal"):
        st.session_state['trading_notes'] = notes
        st.success("Notes saved successfully! (Session storage)")


def render_ai_capex(*, nifty_recent) -> None:
    st.markdown(page_header(
        "🖥️ AI Capex Play",
        "US AI datacenter buildout — Indian power infra, cables, equipment & software beneficiaries"
    ), unsafe_allow_html=True)

    # ── Universe by sub-theme ─────────────────────────────────────────────────
    AI_CAPEX_UNIVERSE = {
        "⚡ Power Infra":           ["ADANIGREEN.NS", "ADANIENSOL.NS", "NTPC.NS", "POWERGRID.NS",
                                     "TATAPOWER.NS", "TORNTPOWER.NS", "CESC.NS"],
        "🔌 Cables & Connectivity": ["POLYCAB.NS", "KEI.NS", "APARINDS.NS", "STLTECH.NS", "KECL.NS"],
        "⚙️ Electrical Equipment":  ["ABB.NS", "SIEMENS.NS", "HAVELLS.NS", "THERMAX.NS", "BHEL.NS"],
        "❄️ Cooling & HVAC":        ["VOLTAS.NS", "BLUESTAR.NS"],
        "🔧 Electronics Mfg (EMS)": ["DIXON.NS", "KAYNES.NS", "SYRMA.NS"],
        "💻 IT / AI Services":      ["PERSISTENT.NS", "COFORGE.NS", "LTTS.NS", "LTIM.NS",
                                     "MPHASIS.NS", "TATAELXSI.NS", "KPITTECH.NS"],
        "🔋 Storage & Power Elec":  ["AMARARAJA.NS", "EXIDEIND.NS"],
    }
    ALL_AI_TICKERS   = [t for grp in AI_CAPEX_UNIVERSE.values() for t in grp]
    TICKER_THEME_MAP = {t: theme for theme, tickers in AI_CAPEX_UNIVERSE.items() for t in tickers}

    # ── RS weight config ──────────────────────────────────────────────────────
    st.sidebar.markdown("---")
    st.sidebar.markdown("**⚖️ AI Capex RS Weights**")
    st.sidebar.caption("RS63 stays below RS5 & RS21 to front-load theme momentum")
    w5  = st.sidebar.slider("RS5  (1-week)",  0.10, 0.50, 0.30, 0.05, key="ai_w5")
    w21 = st.sidebar.slider("RS21 (1-month)", 0.20, 0.60, 0.50, 0.05, key="ai_w21")
    raw_w63 = round(1.0 - w5 - w21, 2)
    w63 = max(0.05, raw_w63)
    total_w = w5 + w21 + w63
    w5_n, w21_n, w63_n = w5 / total_w, w21 / total_w, w63 / total_w
    st.sidebar.caption(f"RS63 auto-set to **{w63_n:.0%}**")
    if w63_n >= w5_n:
        st.sidebar.warning("⚠️ RS63 ≥ RS5 — slide RS5 up to prioritise recent momentum")

    # ── Nifty period returns (cached 1 h) ─────────────────────────────────────
    n_1w_ref, n_1m_ref, n_3m_ref = _nifty_rs_refs(nifty_recent)

    # ── Load & filter market data ─────────────────────────────────────────────
    md = st.session_state.get('market_data', pd.DataFrame())
    if md is None or (isinstance(md, pd.DataFrame) and md.empty):
        st.warning("Market data not yet loaded. Visit the Trend Scanner first to trigger a data refresh.")
        st.stop()

    ai_df = md[md['ticker'].isin(ALL_AI_TICKERS)].copy()
    if ai_df.empty:
        st.warning("No AI Capex stocks found in current market data. Ensure Nifty 1000 universe is loaded.")
        st.stop()

    # ── Compute AI Comp RS with custom weights ────────────────────────────────
    # Prefer stored rs_1w / rs_1m from data engine (available after cache refresh);
    # fall back to stock absolute return minus Nifty period return.
    if 'rs_1w' in ai_df.columns:
        ai_df['_rs_1w'] = ai_df['rs_1w'].fillna(ai_df['return_1w'].fillna(0) - n_1w_ref)
    else:
        ai_df['_rs_1w'] = ai_df['return_1w'].fillna(0) - n_1w_ref

    if 'rs_1m' in ai_df.columns:
        ai_df['_rs_1m'] = ai_df['rs_1m'].fillna(ai_df['return_1m'].fillna(0) - n_1m_ref)
    else:
        ai_df['_rs_1m'] = ai_df['return_1m'].fillna(0) - n_1m_ref

    if 'rs_3m' in ai_df.columns:
        ai_df['_rs_3m'] = ai_df['rs_3m'].fillna(ai_df['return_3m'].fillna(0) - n_3m_ref)
    else:
        ai_df['_rs_3m'] = ai_df['return_3m'].fillna(0) - n_3m_ref

    ai_df['ai_comp_rs'] = (
        ai_df['_rs_1w'] * w5_n +
        ai_df['_rs_1m'] * w21_n +
        ai_df['_rs_3m'] * w63_n
    ).round(2)
    ai_df['sub_theme'] = ai_df['ticker'].map(TICKER_THEME_MAP)

    # ── Theme-level Pulse metrics ─────────────────────────────────────────────
    n_stocks  = len(ai_df)
    _mean_rs  = ai_df['ai_comp_rs'].mean()
    avg_rs    = round(float(_mean_rs), 2) if pd.notna(_mean_rs) else 0.0
    pct_above = 0.0
    if 'fiftyDayAverage' in ai_df.columns:
        _pa = (ai_df['price'] > ai_df['fiftyDayAverage']).mean()
        pct_above = float(_pa * 100) if pd.notna(_pa) else 0.0
    buy_watch = 0
    if 'dna_signal' in ai_df.columns:
        buy_watch = int(ai_df['dna_signal'].isin(['BUY', 'WATCH']).sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Theme Avg RS vs Nifty", f"{avg_rs:+.2f}%",
        help=f"Average AI Comp RS — weights RS5={w5_n:.0%} / RS21={w21_n:.0%} / RS63={w63_n:.0%}"
    )
    c2.metric("Above MA50", f"{pct_above:.0f}%",
              help="% of AI Capex stocks trading above their 50-day MA")
    c3.metric("BUY / WATCH Signals", f"{buy_watch} / {n_stocks}",
              help="Stocks meeting BUY or WATCH criteria (AI Comp RS > 0 + above MA50)")
    c4.metric("Universe Coverage", f"{n_stocks} / {len(ALL_AI_TICKERS)}",
              help="Stocks from the AI Capex basket found in current market data")

    theme_color = COLORS['positive'] if avg_rs > 0 else COLORS['negative']
    theme_msg   = ("Theme outperforming Nifty — momentum is on." if avg_rs > 0
                   else "Theme underperforming Nifty — wait for RS turn before adding.")
    st.markdown(
        f'<div style="background:{theme_color}18;border-left:4px solid {theme_color};'
        f'padding:10px 16px;border-radius:6px;margin:4px 0 16px 0;'
        f'color:{theme_color};font-weight:500">'
        f'{"🟢" if avg_rs > 0 else "🔴"} {theme_msg}</div>',
        unsafe_allow_html=True
    )

    st.markdown("---")

    # ── Sub-theme Momentum — OptComp theme-rotation detector ─────────────────
    st.markdown("### Sub-theme Momentum")
    st.caption(
        "Which cluster is leading? Identifies intra-theme rotation via AI Comp RS. "
        "Sorted best → worst so you can spot which sub-theme is currently 'in play'."
    )

    _agg: dict = dict(
        avg_rs    = ('ai_comp_rs', 'mean'),
        avg_rs_1w = ('_rs_1w',     'mean'),
        avg_rs_1m = ('_rs_1m',     'mean'),
        avg_rs_3m = ('_rs_3m',     'mean'),
        n         = ('ticker',     'count'),
    )
    if 'dna_signal' in ai_df.columns:
        _agg['pct_sig'] = ('dna_signal', lambda x: x.isin(['BUY', 'WATCH']).mean() * 100)

    theme_stats = (
        ai_df.groupby('sub_theme')
             .agg(**_agg)
             .reset_index()
             .sort_values('avg_rs', ascending=False)
    )
    if 'pct_sig' not in theme_stats.columns:
        theme_stats['pct_sig'] = 0.0

    _max_abs_v = theme_stats['avg_rs'].abs().max()
    max_abs = max(float(_max_abs_v) if pd.notna(_max_abs_v) else 0.0, 0.01)

    for _, row in theme_stats.iterrows():
        rs_val   = float(row['avg_rs']) if pd.notna(row['avg_rs']) else 0.0
        bar_pct  = abs(rs_val) / max_abs * 160   # px width, max 160px
        color    = COLORS['positive'] if rs_val >= 0 else COLORS['negative']
        arrow    = "▲" if rs_val >= 0 else "▼"
        st.markdown(
            f'<div style="display:flex;align-items:center;gap:10px;margin:5px 0;font-size:13px">'
            f'<span style="min-width:210px;color:{COLORS["text_primary"]}">{row["sub_theme"]}</span>'
            f'<div style="width:{bar_pct:.0f}px;min-width:4px;height:14px;'
            f'background:{color}55;border-radius:3px;border-right:2px solid {color}"></div>'
            f'<span style="color:{color};font-weight:700;min-width:72px">{arrow} {abs(rs_val):.2f}%</span>'
            f'<span style="color:{COLORS["text_muted"]};font-size:11px">'
            f'RS5:{row["avg_rs_1w"]:+.1f} &nbsp;RS21:{row["avg_rs_1m"]:+.1f} &nbsp;RS63:{row["avg_rs_3m"]:+.1f}'
            f'&nbsp;|&nbsp;{row["pct_sig"]:.0f}% signals &nbsp;({int(row["n"])} stocks)'
            f'</span></div>',
            unsafe_allow_html=True
        )

    st.markdown("---")

    # ── Stock Screener ────────────────────────────────────────────────────────
    st.markdown("### Stock Screener")

    fc1, fc2, fc3 = st.columns([2, 1, 1])
    theme_filter = fc1.multiselect(
        "Sub-Theme", list(AI_CAPEX_UNIVERSE.keys()),
        default=list(AI_CAPEX_UNIVERSE.keys()), key="ai_theme_filter"
    )
    if 'dna_signal' in ai_df.columns:
        signal_filter = fc2.multiselect(
            "Signal", ["BUY", "WATCH", "HOLD"],
            default=["BUY", "WATCH", "HOLD"], key="ai_sig_filter"
        )
    else:
        signal_filter = ["BUY", "WATCH", "HOLD"]
        fc2.caption("Signal filter n/a")
    min_rs_val = fc3.slider("Min AI Comp RS", -15.0, 10.0, -15.0, 0.5, key="ai_min_rs")

    fdf = ai_df[ai_df['sub_theme'].isin(theme_filter)].copy()
    if 'dna_signal' in fdf.columns:
        fdf = fdf[fdf['dna_signal'].isin(signal_filter)]
    fdf = fdf[fdf['ai_comp_rs'] >= min_rs_val].sort_values('ai_comp_rs', ascending=False)

    disp = fdf.copy()
    disp['screener_link'] = (
        "https://www.screener.in/company/"
        + disp['ticker'].str.replace(r'\.(NS|BO)$', '', regex=True)
        + "/"
    )

    _col_map = [
        ('screener_link', 'Stock'),
        ('name',          'Name'),
        ('sub_theme',     'Sub-Theme'),
        ('price',         'CMP'),
        ('ai_comp_rs',    'AI Comp RS'),
        ('_rs_1w',        'RS5 (1W)'),
        ('_rs_1m',        'RS21 (1M)'),
        ('_rs_3m',        'RS63 (3M)'),
        ('comp_rs',       'Std RS (V22)'),
        ('dna_signal',    'Signal'),
        ('trend_score',   'Trend'),
        ('dist_52w',      '52W Off%'),
    ]
    avail_cols = [(src, dst) for src, dst in _col_map if src in disp.columns]
    disp_show  = disp[[src for src, _ in avail_cols]].rename(columns={src: dst for src, dst in avail_cols})

    _col_cfg = {
        'Stock':        st.column_config.LinkColumn("Stock", display_text="🔗 Screener"),
        'CMP':          st.column_config.NumberColumn("CMP ₹", format="₹%.1f"),
        'AI Comp RS':   st.column_config.NumberColumn(
                            f"AI RS  ({w5_n:.0%}/{w21_n:.0%}/{w63_n:.0%})",
                            format="%+.2f%%",
                            help="Composite RS with AI-Capex weights vs standard OptComp-V22"
                        ),
        'RS5 (1W)':     st.column_config.NumberColumn("RS5",  format="%+.1f%%"),
        'RS21 (1M)':    st.column_config.NumberColumn("RS21", format="%+.1f%%"),
        'RS63 (3M)':    st.column_config.NumberColumn("RS63", format="%+.1f%%"),
        'Std RS (V22)': st.column_config.NumberColumn("Std RS", format="%+.2f%%",
                            help="Standard OptComp-V22: RS5=10% RS21=50% RS63=40%"),
        'Trend':        st.column_config.ProgressColumn("Trend", min_value=0, max_value=100, format="%d"),
        '52W Off%':     st.column_config.NumberColumn("52W Off%", format="%.1f%%"),
    }

    st.dataframe(
        disp_show.reset_index(drop=True),
        column_config={k: v for k, v in _col_cfg.items() if k in disp_show.columns},
        use_container_width=True,
        hide_index=True,
        height=min(len(disp_show) * 38 + 42, 640),
    )

    # ── Why different weights? ────────────────────────────────────────────────
    with st.expander("ℹ️ Why different RS weights for AI Capex?"):
        st.markdown(f"""
    **Standard OptComp-V22:** RS5 = 10%, RS21 = 50%, RS63 = 40%

    **AI Capex (current):** RS5 = {w5_n:.0%}, RS21 = {w21_n:.0%}, RS63 = {w63_n:.0%}

    AI Datacenter is a **fast-rotating, news-driven theme**. The 3-month (RS63) lookback often
    includes time *before* the theme ignited, diluting the breakout signal. Elevating RS5
    catches fresh breakouts earlier; RS21 stays dominant as the medium-term confirmation window.

    **Sub-theme rotation:** Within AI Capex, leadership rotates — Power leads one week,
    Cables the next, then IT Services. The Sub-theme Momentum panel uses AI Comp RS per cluster
    to show which sub-theme is currently "in play", so you can size into the right pocket.

    Use the sidebar sliders to tune weights for current market conditions.
        """)
