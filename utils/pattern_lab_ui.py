"""
🧬 Pattern Lab — Streamlit UI for utils/pattern_engine.py (100% deterministic Python — zero LLM needed).

render_pattern_lab()        full page: Situation Library / Stock Analog Finder / Today's Flags
render_situation_flags(tk)  compact flag + peer-twin box embedded in Deep Dive
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils import pattern_engine as PE


# ------------------------------------------------------------------ cached data access
@st.cache_data(ttl=6 * 3600, show_spinner=False)
def _nifty():
    return PE.fetch_nifty()


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def _analyze(ticker: str, k: int, since: str | None, asof: str | None, include_peers: bool = True):
    return PE.analyze_ticker(ticker, k=k, nifty=_nifty(), since=since, asof=asof, include_peers=include_peers)


@st.cache_data(ttl=3600, show_spinner=False)
def _library():
    return PE.load_library()


@st.cache_data(ttl=3600, show_spinner=False)
def _latest_flags():
    return pd.read_csv(PE.LIB_FLAGS) if os.path.exists(PE.LIB_FLAGS) else pd.DataFrame()


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def _nse_ticker_catalog() -> tuple[list[str], dict[str, str]]:
    """Return (sorted_bare_symbols, {bare_symbol: company_name}) for live autocomplete search."""
    sym_map: dict[str, str] = {}
    try:
        from utils import stock_picker as SP
        for raw_t, nm in SP.names().items():
            t = str(raw_t or "").strip().upper()
            if t.endswith(".BO"):
                continue
            sym = t[:-3] if t.endswith(".NS") else t
            if sym:
                sym_map[sym] = str(nm or "").strip()
    except Exception:
        pass
    # Fallback / supplement from data/nifty1000_list.csv
    n1k = os.path.join(PE.ROOT, "data", "nifty1000_list.csv")
    if os.path.exists(n1k):
        try:
            df_n = pd.read_csv(n1k)
            for t, nm in zip(df_n.get("Ticker", []), df_n.get("Company_Name", [])):
                sym = str(t or "").strip().upper().replace(".NS", "")
                if sym and sym not in sym_map:
                    sym_map[sym] = str(nm or "").strip()
        except Exception:
            pass
    return sorted(sym_map.keys()), sym_map


def _ticker_search_box(container, label: str, key: str) -> str:
    """Searchable NSE ticker autocomplete starting blank (None); shows matching tickers & names as you type."""
    opts, sym_map = _nse_ticker_catalog()
    cur = st.session_state.get(key)
    if cur is not None:
        norm_cur = str(cur).strip().upper().replace(".NS", "")
        if not norm_cur:
            st.session_state[key] = None
        else:
            st.session_state[key] = norm_cur
            if norm_cur not in opts:
                opts = [norm_cur] + opts

    def _fmt(sym: str) -> str:
        nm = sym_map.get(sym, "")
        return f"{sym} — {nm}" if nm and nm.upper() != sym else sym

    kwargs = dict(
        label=label,
        options=opts,
        index=None,
        key=key,
        placeholder="Type ticker or company name (e.g. THELEELA, Hero, Sansera)…",
        format_func=_fmt,
        help="Start typing a symbol or company name to filter NSE stocks, then choose from the list.",
    )
    try:
        picked = container.selectbox(**kwargs, accept_new_options=True)
    except TypeError:
        picked = container.selectbox(**kwargs)
    return str(picked).strip().upper().replace(".NS", "") if picked else ""


def _pct(x, d=1):
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:+.{d}f}%"


def _pct_raw(x, d=1):
    """Format a value already in percentage points (e.g. +36.6 -> '+36.6%')."""
    return "—" if x is None or not np.isfinite(x) else f"{x:+.{d}f}%"


def _prob(x):
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:.0f}%"


def _plain_english_guide():
    with st.expander("📘 Plain-English Guide — What Each Concept Means (Zero Jargon)", expanded=False):
        st.markdown(
            """
- **No AI / LLM needed here:** Everything on this page is calculated directly in Python from real NSE price, delivery, and financial history — instant and repeatable. (And our MCP server exposes these exact numbers to any LLM when you want a written plan!)
- **Price-Only Analog:** Looking *only* at the chart shape (e.g. "5% below the 50-day average") without checking if profits are growing or big funds are buying.
- **This Stock's Own Past (Own-Stock Twins):** Looking back at the **same company's own history** — *"The last 8 times TDPOWERSYS itself had a chart like today, what happened over the next 3 months?"* Great for long-listed companies, risky for newly listed stocks (like `MANORAMA`) or after a massive 10x re-rating.
- **Peer Stocks in the Same Setup (Cross-Sectional Twins):** Looking across **20–30 OTHER NSE stocks** (same industry first) that were in the exact same chart setup in the past — *"When 25 other stocks looked like MANORAMA does today, how many went up vs. dropped?"* Solves small-sample traps!
- **Flows (FII / DII / Delivery %):** Checking *who* is actually buying behind the price — quarterly **FII + DII institutional stake**, real **NSE Delivery %** (people taking shares home vs intraday traders), and **Retail crowd** (warning if small shareholder count jumps sharply).
- **Tight Spring Coil (`VolComp`):** Daily price swings shrink quietly near highs (`VolComp ≤ 0.85`) while 6-month Relative Strength hits a new high — catches squeezes ~2 months earlier than VCP with the lowest crash risk in our 10-year study.
- **Sector-Adaptive Exit Watch (Discretionary):**
  - **Cyclical / Capex Wave** (Metals, Chemicals, Defence, Oil, Capital Goods): watch **5 consecutive closes below the 100-DMA**.
  - **Structural Compounder** (FMCG, Pharma, Tech, Consumer): watch **3 consecutive closes below the 200-DMA**.
  - **Parabolic Climax Warning** (`≥50%` over 200-DMA + high-vol squat): highest crash risk (**43%** drop ≥15% within 3 months) — never chase fresh buys here.
            """
        )


# ------------------------------------------------------------------ flag cards
def _flag_card(fl, compact=False):
    u, o = fl.get("universe"), fl.get("own")
    with st.container(border=True):
        st.markdown(f"**🚩 {fl['name']}**  \n<small>{fl['desc']}</small>", unsafe_allow_html=True)
        if fl.get("note"):
            st.caption(f"💡 **Note:** {fl['note']}")
        cols = st.columns(2)
        with cols[0]:
            if u:
                st.markdown(f"**Universe — {u['bucket']}** (n={int(u['n']):,})")
                lines = [
                    f"3-month median: **{_pct(u['med_fwd63'])}** vs base {_pct(u['base_fwd63'])}",
                    f"Up after 3 months: {_prob(u['hit63'])}",
                    f"≥15% drawdown within 3 months: {_prob(u['p_dd15_63'])}",
                ]
                lines += [f"{PE.EXTRA_LABELS[x]}: **{_prob(u.get(x))}**" for x in fl["extras"] if x in PE.EXTRA_LABELS]
                lines.append(f"Years beating base: {u['years_beat_base']}")
                st.markdown("\n".join(f"- {s}" for s in lines))
            else:
                st.caption("Universe stats will appear after the next library refresh (`python build_pattern_library.py`).")
        with cols[1]:
            if o and o.get("n"):
                st.markdown(f"**This stock's own history** (n={o['n']})")
                lines = [
                    f"3-month median: **{_pct(o['med_fwd63'])}**",
                    f"Up after 3 months: {_prob(o['hit63'])}",
                    f"≥15% drawdown within 3 months: {_prob(o['p_dd15_63'])}",
                ]
                lines += [f"{PE.EXTRA_LABELS[x]}: **{_prob(o.get(x))}**" for x in fl["extras"] if x in PE.EXTRA_LABELS]
                st.markdown("\n".join(f"- {s}" for s in lines))
                if u and np.isfinite(o["med_fwd63"]) and o["med_fwd63"] - u["med_fwd63"] > 0.10:
                    st.caption(
                        "⚠️ Own record far above the universe — often a past re-rating seen in hindsight. "
                        "Weight the universe & peer-stock odds at least as much."
                    )
            else:
                st.caption("No prior occurrence in this stock's own history.")
        if not compact and o and o.get("n"):
            ev = fl["own_events"].sort_values("date", ascending=False).head(10)
            show = pd.DataFrame({
                "Date": ev["date"].dt.date,
                "Dist. 50-DMA": ev["d50"].map(_pct),
                "1m": ev["fwd21"].map(lambda v: _pct(v, 0)),
                "3m": ev["fwd63"].map(lambda v: _pct(v, 0)),
                "6m": ev["fwd126"].map(lambda v: _pct(v, 0)),
                "Worst dip 3m": ev["mae63"].map(lambda v: _pct(v, 0)),
            })
            with st.expander(f"Past occurrences in this stock ({o['n']})"):
                st.dataframe(show, hide_index=True, use_container_width=True)


# ------------------------------------------------------------------ charts
def _analog_chart(res):
    d, an = res["d"], res["analogs"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d.index, y=d["close"], name="Close", line=dict(width=1.3)))
    if "ma100" in d.columns:
        fig.add_trace(go.Scatter(x=d.index, y=d["ma100"], name="100-DMA", line=dict(width=1, dash="dash", color="#f59e0b")))
    fig.add_trace(go.Scatter(x=d.index, y=d["ma200"], name="200-DMA", line=dict(width=1, dash="dot", color="#64748b")))
    if not an.empty:
        fig.add_trace(go.Scatter(
            x=an["date"], y=an["close"], mode="markers", name="Own-Stock Past Twins",
            marker=dict(size=10, symbol="diamond", line=dict(width=1)),
            text=[f"{dt.date()} · 3m {_pct(r, 0)}" for dt, r in zip(an["date"], an["fwd63"])],
            hovertemplate="%{text}<extra></extra>",
        ))
    fig.add_trace(go.Scatter(
        x=[d.index[-1]], y=[d["close"].iloc[-1]], mode="markers", name="Today",
        marker=dict(size=13, symbol="star"),
    ))
    sr = res.get("sr_info") or {}
    if sr.get("nearest_support"):
        sup = sr["nearest_support"]
        fig.add_hline(
            y=sup["level"], line_dash="dash", line_color="#10b981", line_width=1.2,
            annotation_text=f"Floor ₹{sup['level']:,.1f} ({sup['touches']}x)",
            annotation_position="bottom right",
        )
    if sr.get("nearest_resistance"):
        rs = sr["nearest_resistance"]
        _rs_lbl = f"Prior Peak ₹{rs['level']:,.1f}" if rs.get("prior_peak") else f"Ceiling ₹{rs['level']:,.1f} ({rs['touches']}x)"
        fig.add_hline(
            y=rs["level"], line_dash="dash", line_color="#ef4444", line_width=1.2,
            annotation_text=_rs_lbl,
            annotation_position="top right",
        )
    fig.update_layout(
        height=400, yaxis_type="log", margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(orientation="h", y=-0.15), title="Price history with closest past dates & S/R shelves",
    )
    return fig


def _fan_chart(res):
    p = res["paths"] * 100
    fig = go.Figure()
    if not p.empty:
        q25, q75 = p.quantile(0.25, axis=1), p.quantile(0.75, axis=1)
        fig.add_trace(go.Scatter(x=p.index, y=q75, line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(
            x=p.index, y=q25, line=dict(width=0), fill="tonexty", name="Middle half (25–75%)",
            fillcolor="rgba(99,110,250,0.18)", hoverinfo="skip",
        ))
    for c in p.columns:
        fig.add_trace(go.Scatter(
            x=p.index, y=p[c], name=c, mode="lines", line=dict(width=1),
            opacity=0.4, showlegend=False,
        ))
    if not p.empty:
        fig.add_trace(go.Scatter(x=p.index, y=p.median(axis=1), name="Median path", line=dict(width=3)))
        vals = p.values[np.isfinite(p.values)]
        if len(vals):
            lo, hi = np.percentile(vals, 2), np.percentile(vals, 95)
            pad = max((hi - lo) * 0.1, 2.0)
            fig.update_yaxes(range=[min(lo, 0) - pad, max(hi, 0) + pad])
    fig.add_hline(y=0, line_dash="dot")
    fig.update_layout(
        height=400, margin=dict(l=10, r=10, t=40, b=10), title="What happened next (sessions after similar past days)",
        xaxis_title="Trading sessions after match day", yaxis_title="Return %",
        legend=dict(orientation="h", y=-0.2),
    )
    return fig


# ------------------------------------------------------------------ tabs
def _tab_library():
    lib = _library()
    if lib is None:
        st.warning("Library not built yet. Run `python build_pattern_library.py`.")
        return
    st.markdown(
        "How liquid Nifty-1000 stocks behaved after each chart situation, compared with the **base rate** "
        "(every liquid stock-day in the same cap bucket). Use it to calibrate expectations before acting."
    )
    buckets = ["All"] + [n for _, n in PE.CAP_BUCKETS]
    c1, c2 = st.columns([1, 2])
    bucket = c1.selectbox("Market-cap bucket", buckets, index=2, key="pl_bucket")
    groups = sorted(lib["group"].unique())
    sel = c2.multiselect("Groups", groups, default=groups, key="pl_groups")
    t = lib[(lib["bucket"] == bucket) & (lib["group"].isin(sel))].copy()
    if t.empty:
        st.info("No situations for this selection.")
        return
    view = pd.DataFrame({
        "Group": t["group"],
        "Situation": t["situation"],
        "n": t["n"].astype(int),
        "Stocks": t["n_stocks"].astype(int),
        "3m median": t["med_fwd63"].map(_pct),
        "vs base": t["excess63"].map(_pct),
        "Up after 3m": t["hit63"].map(_prob),
        "≥15% DD in 3m": t["p_dd15_63"].map(_prob),
        "Reclaim 50-DMA ≤20d": t.get("x_reclaim50_20", pd.Series(np.nan, index=t.index)).map(_prob),
        "Held Floor ≥21d": t.get("x_hold_sup_21", pd.Series(np.nan, index=t.index)).map(_prob),
        "Lose 200-DMA ≤63d": t.get("x_lose200_63", pd.Series(np.nan, index=t.index)).map(_prob),
        "Fell ≥10% ≤21d": t.get("x_dd10_21", pd.Series(np.nan, index=t.index)).map(_prob),
        "Years beating base": t["years_beat_base"],
    })
    st.dataframe(view, hide_index=True, use_container_width=True, height=min(40 + 36 * len(view), 620))

    pause = lib[(lib["bucket"] == bucket) & lib["sit_id"].str.startswith("pause50")]
    if not pause.empty:
        st.markdown("#### 📌 How deep is a 'normal' 50-DMA pause?")
        lines = [
            f"- **{r.situation}** — reclaimed 50-DMA ≤20d **{_prob(r.x_reclaim50_20)}**; "
            f"closed below 200-DMA within 3m **{_prob(r.x_lose200_63)}**; 3m median {_pct(r.med_fwd63)} (n={int(r.n):,})"
            for r in pause.itertuples()
        ]
        st.markdown("\n".join(lines))
    with st.expander("📖 Plain-English Notes for Every Situation"):
        for s in PE.SITUATIONS:
            st.markdown(f"- **{s['name']}** _({s['group']})_: {s['desc']}  \n  *Note:* {s.get('note', '')}")


def _tab_analogs():
    st.markdown(
        "Pick any NSE stock (even outside Nifty-1000). The engine finds similar past moments in **both this stock's own history "
        "and peer stocks in the same setup**, enriched with **real PIT earnings, FII+DII shareholding, Delivery %, and V3-Cycle sector state** — zero LLM needed."
    )
    c1, c2, c3, c4 = st.columns([1.8, 1, 1.1, 1.1])
    ticker = _ticker_search_box(c1, "NSE stock", key="pl_ticker_input")
    k = c2.slider("Own-stock matches", 4, 15, 8, key="pl_k")
    use_since = c3.checkbox(
        "Only since…", key="pl_use_since",
        help="Use after a major business re-rating (e.g. TDPOWERSYS since 2021) so older, different-business years don't dominate.",
    )
    since = c3.date_input("Since", value=pd.Timestamp("2021-01-01"), key="pl_since", label_visibility="collapsed") if use_since else None
    use_asof = c4.checkbox("Replay as of…", key="pl_use_asof", help="Strict point-in-time replay: drops everything after this date.")
    asof = c4.date_input("As of", value=pd.Timestamp.today() - pd.Timedelta(days=365), key="pl_asof", label_visibility="collapsed") if use_asof else None
    if not ticker:
        st.info("👆 Start typing a ticker or company name above and pick a stock to run the Stock Analog Finder.")
        return

    with st.spinner(f"Analysing {ticker} (own past + peer stocks + PIT fundamentals + flows)…"):
        res = _analyze(ticker, k, str(since) if since else None, str(asof) if asof else None, True)
    if "error" in res:
        st.error(res["error"])
        return

    d, s = res["d"], res["summary"]
    sec = res.get("sector_info") or {}
    pit = res.get("today_pit") or {}
    peers = res.get("peer_twins") or {}
    mc = res["mcap_cr"]

    st.markdown(
        f"### {res['ticker']} · as of {res['asof'].date()} · {res['bucket']}"
        + (f" · ₹{mc:,.0f} cr" if np.isfinite(mc) else "")
        + f" · **{sec.get('sub_industry', 'Unknown')}** (`{sec.get('v3_state', 'Unknown')}`)"
    )

    today = d.iloc[-1]
    m = st.columns(7)
    m[0].metric("vs 50-DMA", _pct(today["d50"]))
    m[1].metric("vs 100-DMA", _pct(today.get("d100")))
    m[2].metric("vs 200-DMA", _pct(today["d200"]))
    m[3].metric("Off 52W High", _pct(today["dd"]))
    m[4].metric("Delivery %", f"{today['deliv_pct']:.0f}%" if pd.notna(today.get("deliv_pct")) else "—")
    m[5].metric(
        "FII + DII",
        f"{pit['fii_dii_pct']:.1f}%" if pd.notna(pit.get("fii_dii_pct")) else "—",
        delta=f"{pit['fii_dii_chg_q']:+.2f} pp QoQ" if pd.notna(pit.get("fii_dii_chg_q")) else None,
    )
    m[6].metric("PIT PAT YoY", _pct_raw(pit.get("pit_pat_yoy"), 0))

    # Sector-Adaptive Discretionary Exit Watch Box
    eg = sec.get("exit_guide") or {}
    if eg:
        b100 = int(today.get("consec_below_100", 0) or 0)
        b200 = int(today.get("consec_below_200", 0) or 0)
        climax = bool(today.get("climax_squat", False))
        exit_status = (
            "🚨 CLIMAX / SQUAT WARNING — stretched ≥50% over 200-DMA; tighten trail, do not chase!"
            if climax else
            f"🔴 EXIT WATCH TRIGGERED ({b100}d below 100-DMA)" if (eg["dma"] == "100-DMA" and b100 >= 5) else
            f"🔴 EXIT WATCH TRIGGERED ({b200}d below 200-DMA)" if (eg["dma"] == "200-DMA" and b200 >= 3) else
            f"🟢 Holding trend ({b100}d < 100-DMA · {b200}d < 200-DMA)"
        )
        st.info(
            f"**🛡️ Discretionary Exit Watch ({eg['archetype']}):** Rule = **{eg['rule']}** · Status: **{exit_status}**  \n"
            f"*Note:* {eg['note']} (Frozen model portfolios are untouched; this guide is for your own discretionary positions.)"
        )

    # Horizontal Support & Resistance ("Price-Memory Shelves") & Respect Rate
    sr = res.get("sr_info") or {}
    if sr:
        st.markdown("#### 🧱 Horizontal Support & Resistance Shelves & Respect Rate")
        cs1, cs2 = st.columns(2)
        with cs1:
            with st.container(border=True):
                sup = sr.get("nearest_support")
                res_s = sr.get("nearest_resistance")
                st.markdown("**Key Price-Memory Shelves (Last ~2.5 Years, Zero Lookahead)**")
                if sup:
                    tag = " · 🟢 **TESTING FLOOR NOW**" if sr.get("at_support_now") else ""
                    st.markdown(
                        f"- **Nearest Floor:** **₹{sup['level']:,.2f}** _(zone ₹{sup['zone_low']:,.1f}–₹{sup['zone_high']:,.1f}; "
                        f"{sup['dist_pct']:+.1f}% from close · {sup['touches']} touches · {sup['label']})_ {tag}\n"
                        f"  - *Prior touches:* {', '.join(sup['touch_dates'][-4:])}"
                    )
                else:
                    st.markdown("- **Nearest Floor:** None confirmed within lookback (open air below).")
                if res_s:
                    tag = " · 🔴 **TESTING CEILING NOW**" if sr.get("at_resistance_now") else ""
                    _t_lbl = "prior 52W peak" if res_s.get("prior_peak") else f"{res_s['touches']} touches · {res_s['label']}"
                    st.markdown(
                        f"- **Nearest Ceiling:** **₹{res_s['level']:,.2f}** _(zone ₹{res_s['zone_low']:,.1f}–₹{res_s['zone_high']:,.1f}; "
                        f"{res_s['dist_pct']:+.1f}% overhead · {_t_lbl})_ {tag}\n"
                        f"  - *Prior touches:* {', '.join(res_s['touch_dates'][-4:])}"
                    )
                else:
                    st.markdown("- **Nearest Ceiling:** None overhead (blue-sky zone).")
        with cs2:
            with st.container(border=True):
                sc = sr.get("respect_scorecard") or {}
                sa = sc.get("support_above_200d") or {}
                sb = sc.get("support_below_200d") or {}
                ra = sc.get("resistance_all") or {}
                st.markdown(f"**{sr.get('respect_badge', 'How Often This Stock Actually Respected Its Shelves')}**")
                if sr.get("respect_note"):
                    st.caption(sr["respect_note"])
                _p0 = lambda v: "—" if v is None or not np.isfinite(v) else f"{float(v):.0f}%"
                if sa.get("n"):
                    st.markdown(
                        f"- **Floor tested ABOVE 200-DMA** _(n={sa['n']})_: held ≥21d **{_p0(sa.get('held_21d_pct'))}** · "
                        f"3m median **{_pct_raw(sa.get('med_3m_pct'))}** · up {_p0(sa.get('up_3m_pct'))}"
                    )
                if sb.get("n"):
                    st.markdown(
                        f"- **Floor tested BELOW 200-DMA** _(n={sb['n']})_: held ≥21d **{_p0(sb.get('held_21d_pct'))}** · "
                        f"3m median **{_pct_raw(sb.get('med_3m_pct'))}** · up {_p0(sb.get('up_3m_pct'))}"
                    )
                if ra.get("n"):
                    st.markdown(
                        f"- **Overhead ceiling tested** _(n={ra['n']})_: broke out **{_p0(ra.get('broke_out_21d_pct'))}** vs. "
                        f"rejected **{_p0(ra.get('rejected_21d_pct'))}** · 3m median {_pct_raw(ra.get('med_3m_pct'))}"
                    )
                if not sa.get("n") and not sb.get("n") and not ra.get("n"):
                    st.caption("Not enough past shelf tests yet.")

    st.markdown("#### 🚩 Active situation flags")
    if not res["flags"]:
        st.info("No library situation is active on the latest bar.")
    for fl in res["flags"]:
        _flag_card(fl)

    # Side-by-side: Own-Stock Past vs Peer-Stock Past
    st.markdown("#### 🔁 Own-Stock Past vs. Peer Stocks in the Same Setup")
    c_own, c_peer = st.columns(2)
    with c_own:
        with st.container(border=True):
            st.markdown(f"**1. This Stock's Own Past** _(n={s.get('n', 0)} closest days)_")
            if s:
                base_lbl = f"since {res['since']}" if res.get("since") else "all history"
                st.markdown(
                    f"- **3-month median:** {_pct(s['med_fwd63'])} *(stock's own norm {base_lbl}: {_pct(s['stock_base_fwd63'])})*\n"
                    f"- **Up after 3 months:** {_prob(s['hit63'])} · **6-month median:** {_pct(s['med_fwd126'])}\n"
                    f"- **Median worst dip in 3m:** {_pct(s['med_mae63'])} *(worst: {_pct(s['worst_mae63'])})*"
                )
                if s["n"] < 6:
                    st.caption("⚠️ Small sample (<6 close matches ≥60 similarity in same trend & market regime). Lean heavily on Peer Stocks on the right!")
            else:
                st.caption("No close matches in this stock's own history (≥60 similarity in the same 200-DMA trend & Nifty bull/bear regime). Uncharted territory — rely on Peer Stocks on the right!")
    with c_peer:
        with st.container(border=True):
            n_p = peers.get("n_twins", 0)
            p_win = f" · {peers['peer_window']}" if peers.get("peer_window") else ""
            st.markdown(f"**2. Peer Stocks in Same Setup — {peers.get('pool', 'NSE')}** _(n={n_p}{p_win})_")
            if n_p:
                st.markdown(
                    f"- **3-month median:** {_pct(peers.get('med_fwd63'))} · **6-month median:** {_pct(peers.get('med_fwd126'))}\n"
                    f"- **Up after 3 months:** {_prob(peers.get('hit63'))} · **Big winners (≥+15%):** {_prob(peers.get('big_win_gt15'))}\n"
                    f"- **Failed (≤-10% in 3m):** **{_prob(peers.get('fail_lt_neg10'))}** · **≥15% dip risk:** {_prob(peers.get('p_dd15_63'))}"
                )
                if s and np.isfinite(s.get("med_fwd63", np.nan)) and np.isfinite(peers.get("med_fwd63", np.nan)):
                    gap = s["med_fwd63"] - peers["med_fwd63"]
                    if gap > 0.12:
                        st.caption("⚠️ Own past looks much rosier than peer stocks in the same setup — watch for hindsight bias!")
            else:
                st.caption("Peer twins unavailable (requires local NSE price parquets).")

    an = res["analogs"]
    if not an.empty:
        g1, g2 = st.columns(2)
        g1.plotly_chart(_analog_chart(res), use_container_width=True, key="pl_hist_chart")
        g2.plotly_chart(_fan_chart(res), use_container_width=True, key="pl_fan_chart")

        tbl = pd.DataFrame({
            "Date": an["date"].dt.date,
            "Match": an["similarity"].round(0).astype(int),
            "vs 50D": an["d50"].map(_pct),
            "Deliv %": an["deliv_pct"].map(lambda v: f"{v:.0f}%" if pd.notna(v) else "—"),
            "PIT PAT YoY": an["pit_pat_yoy"].map(lambda v: _pct_raw(v, 0)),
            "FII+DII %": an["fii_dii_pct"].map(lambda v: f"{v:.1f}%" if pd.notna(v) else "—"),
            "1m after": an["fwd21"].map(lambda v: _pct(v, 0)),
            "3m after": an["fwd63"].map(lambda v: _pct(v, 0)),
            "6m after": an["fwd126"].map(lambda v: _pct(v, 0)),
            "Worst dip 3m": an["mae63"].map(lambda v: _pct(v, 0)),
        })
        st.markdown("##### Own-Stock Past Matches (with PIT Fundamentals & Flows at Each Date)")
        st.dataframe(tbl, hide_index=True, use_container_width=True)
        with st.expander("How today differs from each past match (Chart + Earnings + Flows)"):
            st.markdown("\n".join(
                f"- **{r.date.date()}** (3m after {_pct(r.fwd63, 0)}): " + "; ".join(r.key_differences.split(" | "))
                for r in an.itertuples()
            ))

    if peers.get("examples"):
        with st.expander(f"👥 Closest Peer Stock Examples ({len(peers['examples'])} shown of {peers.get('n_twins', 0)})", expanded=False):
            ptbl = pd.DataFrame(peers["examples"])
            pshow = pd.DataFrame({
                "Peer Stock": ptbl["symbol"],
                "Date": ptbl["date"],
                "Match": ptbl["similarity"].round(0).astype(int),
                "vs 50D": ptbl["d50"].map(_pct),
                "Deliv %": ptbl["deliv_pct"].map(lambda v: f"{v:.0f}%" if pd.notna(v) else "—"),
                "PIT PAT YoY": ptbl["pit_pat_yoy"].map(lambda v: _pct_raw(v, 0)),
                "1m after": ptbl["fwd21"].map(lambda v: _pct(v, 0)),
                "3m after": ptbl["fwd63"].map(lambda v: _pct(v, 0)),
                "6m after": ptbl["fwd126"].map(lambda v: _pct(v, 0)),
                "Worst dip 3m": ptbl["mae63"].map(lambda v: _pct(v, 0)),
            })
            st.dataframe(pshow, hide_index=True, use_container_width=True)

    with st.expander("📋 Local PIT Fundamentals & Shareholding Flows (8–10Y Annual + Quarterly)"):
        fu = PE.fundamentals_snapshot(res["ticker"])
        q_loc = fu.get("quarters_local")
        a_loc = fu.get("annual_local")
        # Strictly respect `asof` replay cutoff so future quarters/annuals never leak into blind replays
        if asof is not None:
            cutoff_ts = pd.Timestamp(asof).normalize()
            if q_loc is not None and not q_loc.empty and "avail_date" in q_loc.columns:
                q_loc = q_loc[pd.to_datetime(q_loc["avail_date"], errors="coerce") <= cutoff_ts]
            elif q_loc is not None and not q_loc.empty:
                q_loc = q_loc[pd.to_datetime(q_loc.index, errors="coerce") <= cutoff_ts - pd.Timedelta(days=48)]
            if a_loc is not None and not a_loc.empty and "avail_date" in a_loc.columns:
                a_loc = a_loc[pd.to_datetime(a_loc["avail_date"], errors="coerce") <= cutoff_ts]
            elif a_loc is not None and not a_loc.empty:
                a_loc = a_loc[pd.to_datetime(a_loc.index, errors="coerce") <= cutoff_ts - pd.Timedelta(days=92)]
        if q_loc is not None and not q_loc.empty:
            st.markdown("**Quarterly Results & Institutional Flows (Local Screener PIT)**")
            st.dataframe(q_loc.round(1), use_container_width=True)
        if a_loc is not None and not a_loc.empty:
            st.markdown("**Annual Trajectory (8–10Y Local PIT)**")
            st.dataframe(a_loc.round(1), use_container_width=True)
        if (q_loc is None or q_loc.empty) and (a_loc is None or a_loc.empty):
            st.info("No local PIT fundamentals found for this ticker.")

    try:
        from pattern_cli import render as _render_md
        st.download_button(
            "📥 Download as Markdown (paste into any AI or notes)",
            _render_md(res),
            file_name=f"{res['symbol']}_patterns.md",
            mime="text/markdown",
        )
    except Exception:
        pass


def _tab_today():
    fl = _latest_flags()
    lib = _library()
    if fl.empty:
        st.info("No flags file yet — run `python build_pattern_library.py`.")
        return
    st.markdown(
        f"Situations active on **{fl['date'].iloc[0]}** across the liquid Nifty-1000 "
        f"({fl['ticker'].nunique()} stocks, {len(fl)} flags)."
    )
    c1, c2 = st.columns(2)
    sits = sorted(fl["situation"].unique())
    pick = c1.multiselect("Situations", sits, default=[x for x in sits if "50-DMA" in x or "Coil" in x or "Support Floor" in x] or sits, key="pl_today_sits")
    buckets = sorted(fl["bucket"].dropna().unique())
    bpick = c2.multiselect("Cap buckets", buckets, default=buckets, key="pl_today_buckets")
    v = fl[fl["situation"].isin(pick) & fl["bucket"].isin(bpick)].copy()
    if lib is not None and not v.empty:
        merge_cols = [c for c in ("sit_id", "bucket", "med_fwd63", "x_reclaim50_20", "x_hold_sup_21", "years_beat_base") if c in lib.columns]
        v = v.merge(lib[merge_cols], on=["sit_id", "bucket"], how="left")
    show = pd.DataFrame({
        "Ticker": v["ticker"].str.replace(".NS", "", regex=False),
        "Sub-industry": v["sub_industry"],
        "Bucket": v["bucket"],
        "Situation": v["situation"],
        "vs 50-DMA %": v["d50"],
        "vs 200-DMA %": v["d200"],
        "3m ret %": v["ret63"],
        "Hist. 3m median": v.get("med_fwd63", pd.Series(np.nan, index=v.index)).map(_pct),
        "Hist. reclaim 50D ≤20d": v.get("x_reclaim50_20", pd.Series(np.nan, index=v.index)).map(_prob),
        "Hist. held floor ≥21d": v.get("x_hold_sup_21", pd.Series(np.nan, index=v.index)).map(_prob),
    })
    st.dataframe(show, hide_index=True, use_container_width=True, height=520)

    def _send():
        picked = st.session_state.get("pl_today_pick")
        if picked:
            st.session_state["pl_ticker_input"] = picked
            st.session_state["pl_story_ticker"] = picked

    tk = st.selectbox(
        "Open a stock in 4-Month Story & Analog Finder",
        sorted(show["Ticker"].unique()),
        index=None,
        placeholder="Pick a flagged stock to inspect…",
        key="pl_today_pick",
        on_change=_send,
    )
    if tk:
        st.success(f"{tk} loaded — switch to the 🎞️ 4-Month Story or 🔎 Stock Analog Finder tab.")


@st.cache_data(ttl=1800, show_spinner=False)
def _timeline(ticker: str, lookback_days: int, asof: Optional[str]):
    from utils import stock_timeline as ST
    return ST.build_stock_timeline(ticker, lookback_days=lookback_days, asof=asof)


def _tab_story():
    from utils import stock_timeline as ST
    st.markdown(
        "Enter **any NSE stock** to get the complete **3–6 Month Story-of-the-Tape & Action Playbook** "
        "(Market & Sector Weather + PIT Earnings & Flows + Big Institutional Anchor Bars + Last 12-Day Delivery Tape + "
        "S/R Shelves & 9Y Peers + Exact ₹ Action Plan — zero LLM needed)."
    )
    c1, c2, c3 = st.columns([2.0, 1.0, 1.2])
    ticker = _ticker_search_box(c1, "NSE stock", key="pl_story_ticker")
    days = c2.selectbox("Lookback window", [90, 110, 150, 180], index=1, format_func=lambda d: f"Last ~{d} days ({round(d/30)}M)", key="pl_story_days")
    use_blind = c3.checkbox("Blind Replay as of…", key="pl_story_use_asof", help="Zero-lookahead replay: hides everything after this date.")
    asof = c3.date_input("Replay cutoff", value=pd.Timestamp("2026-05-10"), key="pl_story_asof", label_visibility="collapsed") if use_blind else None
    if not ticker:
        st.info("👆 Start typing a ticker or company name above and pick a stock to generate its 4-Month Story & Action Playbook.")
        return

    with st.spinner(f"Building multi-tool story & playbook for {ticker}…"):
        tl = _timeline(ticker, int(days), str(asof) if asof else None)
    if "error" in tl:
        st.error(tl["error"])
        return

    ws = tl["window_summary"]
    ap = tl["action_plan"]
    lv = ap["levels"]
    sr = tl["latest_sr"]
    eg = tl["exit_guide"]
    reg = tl["latest_regime"]
    lp = tl["latest_peers"]

    badge_mode = "🕵️ STRICT BLIND REPLAY" if tl["blind_replay"] else "🟢 LIVE"
    st.markdown(
        f"### {tl['symbol']} · {tl['window_start']} → {tl['as_of']} ({badge_mode}) · "
        f"**{tl['sub_industry']}** (`{reg['sec_state']}`) · {tl['cap_bucket']}"
    )

    # Top Action Posture Banner
    posture = ap["posture"]
    if posture.startswith(("🔴", "🚨")):
        st.error(f"**{posture}**  \n- **If NOT holding:** {ap['if_not_holding']}  \n- **If HOLDING:** {ap['if_holding']}")
    elif posture.startswith(("🟢", "🚀")):
        st.success(f"**{posture}**  \n- **If NOT holding:** {ap['if_not_holding']}  \n- **If HOLDING:** {ap['if_holding']}")
    else:
        st.warning(f"**{posture}**  \n- **If NOT holding:** {ap['if_not_holding']}  \n- **If HOLDING:** {ap['if_holding']}")

    # Exact ₹ Levels Strip
    k = st.columns(6)
    k[0].metric("Close", f"₹{lv['close']:,.2f}", delta=f"{ws['period_return_pct']:+.1f}% in window")
    k[1].metric("Breakout Trigger", f"₹{lv['breakout_trigger']:,.1f}")
    k[2].metric("Nearest Floor", f"₹{lv['nearest_floor']:,.1f}" if lv["nearest_floor"] else "None")
    k[3].metric("Swing Stop", f"₹{lv['swing_stop']:,.1f}")
    k[4].metric("Disaster GTT", f"₹{lv['disaster_gtt']:,.1f}")
    k[5].metric(
        "9Y Peers (3M)",
        f"{lp['med_3m_pct']:+.1f}%" if lp.get("med_3m_pct") is not None else "—",
        delta=f"{lp['hit_3m_pct']:.0f}% up (n={lp.get('n_twins', 0)})" if lp.get("hit_3m_pct") is not None else None,
    )

    st.info(
        f"**🧱 {sr.get('respect_badge', '—')}** — *{sr.get('respect_note', '')}*  \n"
        f"**🛡️ Discretionary Exit Watch ({eg['archetype']}):** {eg['rule']} · **Retest Zone:** {lv['retest_zone']}"
    )

    # 1. Phase-by-Phase Evolution Table
    st.markdown("#### 1. Phase-by-Phase Evolution (Market + Sector + S/R + 9Y Peers)")
    ph_rows = []
    for p in tl["phases"]:
        d50_s = f"{p['d50_pct']:+.1f}%" if p.get("d50_pct") is not None else "—"
        d200_s = f"{p['d200_pct']:+.1f}%" if p.get("d200_pct") is not None else "—"
        ph_rows.append({
            "Date": p["date"],
            "Close ₹": p["close"],
            "vs 50D / 200D": f"{d50_s} / {d200_s}",
            "Sector (b50)": f"{p['sec_state']} ({p['sec_b50_pct']:.0f}%)" if p["sec_b50_pct"] is not None else p["sec_state"],
            "Floor": p["floor"],
            "Ceiling": p["ceiling"],
            "9Y Peers 3M": f"{p['peer_3m_pct']:+.1f}% ({p['peer_hit_pct']:.0f}% up)" if p["peer_3m_pct"] is not None else "—",
            "Phase Action": p["action_read"],
        })
    st.dataframe(pd.DataFrame(ph_rows), hide_index=True, use_container_width=True)

    # 2. Big Volume / Anchor Bars + 3. Last 12-Session Microstructure Tape
    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown("#### 2. Big Institutional Volume Bars (≥1.8×)")
        if tl["big_volume_bars"]:
            bdf = pd.DataFrame(tl["big_volume_bars"])
            st.dataframe(
                pd.DataFrame({
                    "Date": bdf["date"],
                    "Close ₹": bdf["close"],
                    "% Chg": bdf["chg_pct"].map(lambda v: f"{v:+.1f}%"),
                    "Vol ×": bdf["vol_x"].map(lambda v: f"{v:.1f}×"),
                    "CLV": bdf["clv"].map(lambda v: f"{v:.2f}"),
                    "Deliv %": bdf["deliv_pct"].map(lambda v: f"{v:.0f}%" if pd.notna(v) else "—"),
                    "Signal": bdf["tag"],
                }),
                hide_index=True,
                use_container_width=True,
            )
        else:
            st.caption("No ≥1.8× volume anchor bars in this window.")
    with c_right:
        st.markdown("#### 3. Last 12-Session Delivery & Coil Tape")
        tdf = pd.DataFrame(tl["last_12_sessions"])
        if not tdf.empty:
            st.dataframe(
                pd.DataFrame({
                    "Date": tdf["date"],
                    "Close ₹": tdf["close"],
                    "% Chg": tdf["chg_pct"].map(lambda v: f"{v:+.1f}%" if pd.notna(v) else "—"),
                    "vs 50D": tdf["d50_pct"].map(lambda v: f"{v:+.1f}%" if pd.notna(v) else "—"),
                    "Vol ×": tdf["vol_x"].map(lambda v: f"{v:.2f}×" if pd.notna(v) else "—"),
                    "CLV": tdf["clv"].map(lambda v: f"{v:.2f}" if pd.notna(v) else "—"),
                    "Deliv %": tdf["deliv_pct"].map(lambda v: f"{v:.0f}%" if pd.notna(v) else "—"),
                    "Coil": tdf["coil"].map(lambda v: f"{v:.2f}" if pd.notna(v) else "—"),
                }),
                hide_index=True,
                use_container_width=True,
            )

    # 4. PIT Quarterly Trajectory + "I'm Wrong If..."
    if tl["pit_quarters"]:
        st.markdown("#### 4. Strict PIT Quarterly Earnings & Institutional Flows")
        st.dataframe(pd.DataFrame(tl["pit_quarters"]), hide_index=True, use_container_width=True)

    st.markdown("#### 🛑 I'm Wrong If… (Falsifiable Exit / Invalidation Rules)")
    for i, w in enumerate(ap["wrong_if"], 1):
        st.markdown(f"{i}. {w}")

    md_story = ST.render_markdown(tl)
    st.download_button(
        "⬇️ Download Story & Playbook (Markdown)",
        data=md_story,
        file_name=f"{tl['symbol']}_story_{tl['as_of']}.md",
        mime="text/markdown",
        key="pl_story_dl",
    )


def render_pattern_lab():
    st.markdown("## 🧬 Pattern Lab")
    st.caption("100% Python (no LLM needed): 4-Month Story-of-the-Tape & Action Playbook + Statistical Chart Situations + Own-Stock & 9Y Peer-Stock Twins + PIT Earnings & FII/DII/Delivery Flows.")
    _plain_english_guide()
    t0, t1, t2, t3 = st.tabs(["🎞️ 4-Month Story & Playbook", "🔎 Stock Analog Finder", "📚 Situation Library", "🚩 Today's Flags"])
    with t0:
        _tab_story()
    with t1:
        _tab_analogs()
    with t2:
        _tab_library()
    with t3:
        _tab_today()


def render_situation_flags(ticker: str):
    """Compact flag + peer-twin + exit-watch box for Deep Dive. Never raises."""
    try:
        res = _analyze(ticker, 6, None, None, True)
        if "error" in res:
            return
        flags = res["flags"]
        sec = res.get("sector_info") or {}
        peers = res.get("peer_twins") or {}
        title = f"🧬 Pattern Flags & Historical Twins ({len(flags)} active · {sec.get('v3_state', '—')})"
        with st.expander(title, expanded=bool(flags)):
            for fl in flags:
                _flag_card(fl, compact=True)
            s = res.get("summary") or {}
            lines = []
            if s:
                lines.append(
                    f"**Own past (n={s['n']}):** 3m median {_pct(s['med_fwd63'])} "
                    f"(norm {_pct(s['stock_base_fwd63'])}; up {_prob(s['hit63'])})"
                )
            if peers.get("n_twins"):
                lines.append(
                    f"**Peer stocks ({peers['pool']}, n={peers['n_twins']}):** 3m median {_pct(peers.get('med_fwd63'))} "
                    f"(up {_prob(peers.get('hit63'))}; failed ≤-10%: {_prob(peers.get('fail_lt_neg10'))})"
                )
            eg = sec.get("exit_guide") or {}
            if eg:
                lines.append(f"**Discretionary Exit Watch ({eg['archetype']}):** {eg['rule']}")
            sr = res.get("sr_info") or {}
            sup = sr.get("nearest_support")
            res_s = sr.get("nearest_resistance")
            if sup or res_s:
                sr_parts = []
                if sr.get("respect_badge"):
                    sr_parts.append(sr["respect_badge"])
                if sup:
                    sr_parts.append(f"Floor ₹{sup['level']:,.1f} ({sup['touches']}x, {sup['dist_pct']:+.1f}%)")
                if res_s:
                    _ce_t = "prior peak" if res_s.get("prior_peak") else f"{res_s['touches']}x"
                    sr_parts.append(f"Ceiling ₹{res_s['level']:,.1f} ({_ce_t}, {res_s['dist_pct']:+.1f}%)")
                lines.append(f"**Key S/R Shelves:** {' · '.join(sr_parts)}")
            if lines:
                st.markdown(" · ".join(lines))
            st.caption("Open **Analysis Lab → 🧬 Pattern Lab** for the full fan chart, PIT earnings, and FII/DII/Delivery comparison.")
    except Exception as e:
        st.caption(f"Pattern flags unavailable: {e}")
