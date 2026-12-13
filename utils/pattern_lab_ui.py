"""
🧬 Pattern Lab — Streamlit UI for utils/pattern_engine.py.

render_pattern_lab()        full page: Situation Library / Stock Analog Finder / Today's Flags
render_situation_flags(tk)  compact flag box embedded in Deep Dive
"""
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
def _analyze(ticker, k, since, asof):
    return PE.analyze_ticker(ticker, k=k, nifty=_nifty(), since=since, asof=asof)


@st.cache_data(ttl=3600, show_spinner=False)
def _library():
    return PE.load_library()


@st.cache_data(ttl=3600, show_spinner=False)
def _latest_flags():
    return pd.read_csv(PE.LIB_FLAGS) if os.path.exists(PE.LIB_FLAGS) else pd.DataFrame()


def _pct(x, d=1):
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:+.{d}f}%"


def _prob(x):
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:.0f}%"


# ------------------------------------------------------------------ flag cards
def _flag_card(fl, compact=False):
    u, o = fl.get("universe"), fl.get("own")
    with st.container(border=True):
        st.markdown(f"**🚩 {fl['name']}**  \n<small>{fl['desc']}</small>", unsafe_allow_html=True)
        cols = st.columns(2)
        with cols[0]:
            if u:
                st.markdown(f"**Universe — {u['bucket']}** (n={int(u['n']):,})")
                lines = [f"3-month median: **{_pct(u['med_fwd63'])}** vs base {_pct(u['base_fwd63'])}",
                         f"Up after 3 months: {_prob(u['hit63'])}",
                         f"≥15% drawdown within 3 months: {_prob(u['p_dd15_63'])}"]
                lines += [f"{PE.EXTRA_LABELS[x]}: **{_prob(u.get(x))}**" for x in fl["extras"]]
                lines.append(f"Years beating base: {u['years_beat_base']}")
                st.markdown("\n".join(f"- {s}" for s in lines))
            else:
                st.caption("Universe stats unavailable — run `python build_pattern_library.py`.")
        with cols[1]:
            if o and o.get("n"):
                st.markdown(f"**This stock's own history** (n={o['n']})")
                lines = [f"3-month median: **{_pct(o['med_fwd63'])}**",
                         f"Up after 3 months: {_prob(o['hit63'])}",
                         f"≥15% drawdown within 3 months: {_prob(o['p_dd15_63'])}"]
                lines += [f"{PE.EXTRA_LABELS[x]}: **{_prob(o.get(x))}**" for x in fl["extras"]]
                st.markdown("\n".join(f"- {s}" for s in lines))
                if u and np.isfinite(o["med_fwd63"]) and o["med_fwd63"] - u["med_fwd63"] > 0.10:
                    st.caption("⚠️ Own record far above the universe — often a past re-rating seen in hindsight. "
                               "Weight the universe odds at least as much.")
            else:
                st.caption("No prior occurrence in this stock's own history.")
        if not compact and o and o.get("n"):
            ev = fl["own_events"].sort_values("date", ascending=False).head(10)
            show = pd.DataFrame({
                "Date": ev["date"].dt.date, "Dist. 50-DMA": ev["d50"].map(_pct),
                "1m": ev["fwd21"].map(lambda v: _pct(v, 0)), "3m": ev["fwd63"].map(lambda v: _pct(v, 0)),
                "6m": ev["fwd126"].map(lambda v: _pct(v, 0)), "Worst dip 3m": ev["mae63"].map(lambda v: _pct(v, 0)),
            })
            with st.expander(f"Past occurrences in this stock ({o['n']})"):
                st.dataframe(show, hide_index=True, use_container_width=True)


# ------------------------------------------------------------------ charts
def _analog_chart(res):
    d, an = res["d"], res["analogs"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d.index, y=d["close"], name="Close", line=dict(width=1.3)))
    fig.add_trace(go.Scatter(x=d.index, y=d["ma200"], name="200-DMA", line=dict(width=1, dash="dot")))
    if not an.empty:
        fig.add_trace(go.Scatter(x=an["date"], y=an["close"], mode="markers", name="Analogs",
                                 marker=dict(size=10, symbol="diamond", line=dict(width=1)),
                                 text=[f"{dt.date()} · 3m {_pct(r, 0)}" for dt, r in zip(an["date"], an["fwd63"])],
                                 hovertemplate="%{text}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[d.index[-1]], y=[d["close"].iloc[-1]], mode="markers", name="Today",
                             marker=dict(size=13, symbol="star")))
    fig.update_layout(height=400, yaxis_type="log", margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(orientation="h", y=-0.12), title="Price history with analog dates")
    return fig


def _fan_chart(res):
    p = res["paths"] * 100
    fig = go.Figure()
    if not p.empty:
        q25, q75 = p.quantile(0.25, axis=1), p.quantile(0.75, axis=1)
        fig.add_trace(go.Scatter(x=p.index, y=q75, line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=p.index, y=q25, line=dict(width=0), fill="tonexty", name="25–75% of analogs",
                                 fillcolor="rgba(99,110,250,0.18)", hoverinfo="skip"))
    for c in p.columns:
        fig.add_trace(go.Scatter(x=p.index, y=p[c], name=c, mode="lines", line=dict(width=1),
                                 opacity=0.4, showlegend=False))
    if not p.empty:
        fig.add_trace(go.Scatter(x=p.index, y=p.median(axis=1), name="Median path", line=dict(width=3)))
        # robust y-range so one extreme analog (e.g. +270%) doesn't flatten the rest
        vals = p.values[np.isfinite(p.values)]
        lo, hi = np.percentile(vals, 2), np.percentile(vals, 95)
        pad = (hi - lo) * 0.1
        fig.update_yaxes(range=[min(lo, 0) - pad, max(hi, 0) + pad])
    fig.add_hline(y=0, line_dash="dot")
    fig.update_layout(height=400, margin=dict(l=10, r=10, t=40, b=10), title="What happened next (sessions after analog)",
                      xaxis_title="Sessions after analog day", yaxis_title="Return %",
                      legend=dict(orientation="h", y=-0.2))
    return fig


# ------------------------------------------------------------------ tabs
def _tab_library():
    lib = _library()
    if lib is None:
        st.warning("Library not built yet. Run `python build_pattern_library.py` (≈1 min with the research price cache).")
        return
    st.markdown("How liquid Nifty-1000 stocks behaved after each chart situation (2019–2026), compared with the "
                "**base rate** — every liquid stock-day in the same cap bucket. Use it to calibrate expectations, "
                "not as a buy/sell signal on its own.")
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
        "Group": t["group"], "Situation": t["situation"], "n": t["n"].astype(int),
        "Stocks": t["n_stocks"].astype(int),
        "3m median": t["med_fwd63"].map(_pct), "vs base": t["excess63"].map(_pct),
        "Up after 3m": t["hit63"].map(_prob), "≥15% DD in 3m": t["p_dd15_63"].map(_prob),
        "Reclaim 50-DMA ≤20d": t.get("x_reclaim50_20", pd.Series(np.nan, index=t.index)).map(_prob),
        "Lose 200-DMA ≤63d": t.get("x_lose200_63", pd.Series(np.nan, index=t.index)).map(_prob),
        "Fell ≥10% ≤21d": t.get("x_dd10_21", pd.Series(np.nan, index=t.index)).map(_prob),
        "Gap filled ≤20d": t.get("x_gapfill_20", pd.Series(np.nan, index=t.index)).map(_prob),
        "Years beating base": t["years_beat_base"],
    })
    st.dataframe(view, hide_index=True, use_container_width=True, height=min(40 + 36 * len(view), 620))

    pause = lib[(lib["bucket"] == bucket) & lib["sit_id"].str.startswith("pause50")]
    if not pause.empty:
        st.markdown("#### 📌 How deep is a 'normal' 50-DMA pause?")
        lines = [f"- **{r.situation}** — reclaimed the 50-DMA within 20 sessions **{_prob(r.x_reclaim50_20)}** of the time; "
                 f"closed below the 200-DMA within 3 months **{_prob(r.x_lose200_63)}**; 3-month median {_pct(r.med_fwd63)} "
                 f"(n={int(r.n):,})" for r in pause.itertuples()]
        st.markdown("\n".join(lines))
        dl = lib[(lib["bucket"] == bucket) & lib["sit_id"].isin(["deliv_held_pause", "deliv_dryup_pause"])]
        if len(dl) == 2:
            hi = dl[dl["sit_id"] == "deliv_held_pause"].iloc[0]
            lo = dl[dl["sit_id"] == "deliv_dryup_pause"].iloc[0]
            st.markdown(f"**Delivery matters more than depth for follow-through** (NSE bhavcopy, 2020+): pauses where "
                        f"delivery held up returned {_pct(hi.med_fwd63)} median over 3 months with a ≥15% drawdown "
                        f"{_prob(hi.p_dd15_63)} of the time (n={int(hi.n):,}), vs {_pct(lo.med_fwd63)} and "
                        f"{_prob(lo.p_dd15_63)} when delivery dried up (n={int(lo.n):,}). A quiet, low-delivery dip is "
                        "*not* the healthier one.")
        st.caption("Uptrend filter: 50-DMA above 200-DMA, +15% over 6 months, above the 50-DMA on ≥40 of the prior 60 sessions. "
                   "Deeper dips still resolve upward on median, but the odds of a quick reclaim fall and the odds of "
                   "losing the 200-DMA rise with depth.")
    with st.expander("Situation definitions"):
        for s in PE.SITUATIONS:
            st.markdown(f"- **{s['name']}** ({s['group']}): {s['desc']}")
    st.caption("Forward returns are close-to-close from the signal day, 15-session cooldown per stock, liquidity ≥₹1 cr/day. "
               "Cap buckets use today's market cap (approximate for past years). 'Years beating base' counts signal-years "
               "where the situation's median 3-month return beat that year's base median — the most honest robustness check.")


def _tab_analogs():
    st.markdown("Pick a stock. The engine finds the days in **its own chart history** whose state (trend, momentum, "
                "drawdown, volume, volatility, RS and market regime) looks most like today, shows what happened next, and "
                "lists how today differs from each analog.")
    st.session_state.setdefault("pl_ticker_input", "SAREGAMA")
    c1, c2, c3, c4 = st.columns([1.4, 1, 1.2, 1.2])
    ticker = c1.text_input("NSE ticker", key="pl_ticker_input").strip().upper()
    k = c2.slider("Analogs", 4, 15, 8, key="pl_k")
    use_since = c3.checkbox("Only analogs since…", key="pl_use_since",
                            help="Use after a business re-rating so old, different-business periods don't dominate.")
    since = c3.date_input("Since", value=pd.Timestamp("2020-01-01"), key="pl_since",
                          label_visibility="collapsed") if use_since else None
    use_asof = c4.checkbox("Replay as of…", key="pl_use_asof", help="Point-in-time replay: everything after this date is dropped.")
    asof = c4.date_input("As of", value=pd.Timestamp.today() - pd.Timedelta(days=365), key="pl_asof",
                         label_visibility="collapsed") if use_asof else None
    if not ticker:
        return
    with st.spinner(f"Analysing {ticker}…"):
        res = _analyze(ticker, k, str(since) if since else None, str(asof) if asof else None)
    if "error" in res:
        st.error(res["error"])
        return

    d, s = res["d"], res["summary"]
    mc = res["mcap_cr"]
    st.markdown(f"### {res['ticker']} · as of {res['asof'].date()} · {res['bucket']}"
                + (f" · ₹{mc:,.0f} cr" if np.isfinite(mc) else ""))
    today = d.iloc[-1]
    m = st.columns(6)
    m[0].metric("vs 50-DMA", _pct(today["d50"]))
    m[1].metric("vs 200-DMA", _pct(today["d200"]))
    m[2].metric("3-month return", _pct(today["ret63"]))
    m[3].metric("Off 52w high", _pct(today["dd"]))
    m[4].metric("Volume 20d/63d", f"{today['vratio']:.2f}×" if np.isfinite(today["vratio"]) else "—")
    m[5].metric("RS vs Nifty (3m)", _pct(today["rs63"]))
    if np.isfinite(today.get("deliv20", np.nan)):
        m2 = st.columns(6)
        m2[0].metric("Delivery % (20d)", PE.fmt_feature("deliv20", today["deliv20"]))
        m2[1].metric("Delivery vs norm", PE.fmt_feature("deliv_rel", today["deliv_rel"]))
        m2[2].metric("Delivered qty 20d/63d", PE.fmt_feature("dqty_ratio", today["dqty_ratio"]))
        m2[3].metric("Ticket size vs norm", PE.fmt_feature("ticket_rel", today["ticket_rel"]))
    else:
        st.caption("Delivery data not loaded — run `python -m utils.bhavcopy` to add NSE delivery % and delivered quantity.")

    st.markdown("#### 🚩 Active situation flags")
    if not res["flags"]:
        st.info("No library situation is active on the latest bar.")
    for fl in res["flags"]:
        _flag_card(fl)

    st.markdown("#### 🔁 Chart-history analogs")
    an = res["analogs"]
    if an.empty:
        st.info("Not enough history to find analogs.")
    else:
        base_lbl = f"since {res['since']}" if res.get("since") else "all history"
        mc_ = st.columns(5)
        mc_[0].metric("Analogs", s["n"])
        mc_[1].metric("Median 3m after", _pct(s["med_fwd63"]),
                      delta=f"{(s['med_fwd63'] - s['stock_base_fwd63']) * 100:+.1f} pts vs stock's norm")
        mc_[2].metric("Up after 3m", _prob(s["hit63"]))
        mc_[3].metric("Median 6m after", _pct(s["med_fwd126"]))
        mc_[4].metric("Worst dip in 3m", _pct(s["worst_mae63"]))
        st.caption(f"Stock's norm = median of every 3-month window ({base_lbl}): {_pct(s['stock_base_fwd63'])}, "
                   f"up {_prob(s['stock_base_hit63'])} of the time. Median worst dip across analogs: {_pct(s['med_mae63'])}. "
                   "Fan chart y-axis clips extreme outliers; hover lines for exact values.")
        g1, g2 = st.columns(2)
        g1.plotly_chart(_analog_chart(res), use_container_width=True, key="pl_hist_chart")
        g2.plotly_chart(_fan_chart(res), use_container_width=True, key="pl_fan_chart")
        tbl = pd.DataFrame({
            "Date": an["date"].dt.date, "Match": an["similarity"].round(0).astype(int),
            "vs 50-DMA then": an["d50"].map(_pct), "3m ret then": an["ret63"].map(_pct),
            "1m after": an["fwd21"].map(lambda v: _pct(v, 0)), "3m after": an["fwd63"].map(lambda v: _pct(v, 0)),
            "6m after": an["fwd126"].map(lambda v: _pct(v, 0)), "Worst dip 3m": an["mae63"].map(lambda v: _pct(v, 0)),
            "Biggest difference vs today": an["key_differences"].str.split(" | ", regex=False).str[0],
        })
        st.dataframe(tbl, hide_index=True, use_container_width=True)
        with st.expander("How today differs from each analog (top 3 features)"):
            st.markdown("\n".join(
                f"- **{r.date.date()}** (3m after {_pct(r.fwd63, 0)}): " + "; ".join(r.key_differences.split(" | "))
                for r in an.itertuples()))

    with st.expander("📋 Fundamentals (recent quarters only)"):
        fu = PE.fundamentals_snapshot(res["ticker"])
        snap, q = fu.get("snapshot"), fu.get("quarters")
        if snap:
            st.markdown(f"P/E **{snap.get('pe', np.nan):.1f}** · ROE {_pct(snap.get('roe'))} · revenue growth "
                        f"{_pct(snap.get('revenueGrowth'))} · earnings growth {_pct(snap.get('earningsGrowth'))} · "
                        f"cache updated {snap.get('fund_last_updated')}")
        if q is not None and len(q):
            st.dataframe(q.tail(6).round(0), use_container_width=True)
        if not snap and (q is None or not len(q)):
            st.info("No fundamentals available from the local cache or yfinance.")
        st.caption("Point-in-time fundamentals exist only for ~6 recent quarters, so older analogs are compared on "
                   "price, volume, delivery and market regime. Delivery data is NSE bhavcopy from 2020; "
                   "per-stock FII/DII holdings aren't in the data.")

    try:
        from pattern_cli import render as _render_md
        st.download_button("📥 Download as Markdown (for AI / notes)", _render_md(res),
                           file_name=f"{res['ticker'].replace('.NS', '')}_patterns.md", mime="text/markdown")
    except Exception:
        pass


def _tab_today():
    fl = _latest_flags()
    lib = _library()
    if fl.empty:
        st.info("No flags file yet — run `python build_pattern_library.py`.")
        return
    st.markdown(f"Situations active on **{fl['date'].iloc[0]}** across the liquid Nifty-1000 "
                f"({fl['ticker'].nunique()} stocks, {len(fl)} flags). Re-run the library builder to refresh.")
    c1, c2 = st.columns(2)
    sits = sorted(fl["situation"].unique())
    pick = c1.multiselect("Situations", sits, default=[x for x in sits if "50-DMA" in x] or sits, key="pl_today_sits")
    buckets = sorted(fl["bucket"].dropna().unique())
    bpick = c2.multiselect("Cap buckets", buckets, default=buckets, key="pl_today_buckets")
    v = fl[fl["situation"].isin(pick) & fl["bucket"].isin(bpick)].copy()
    if lib is not None and not v.empty:
        v = v.merge(lib[["sit_id", "bucket", "med_fwd63", "x_reclaim50_20", "years_beat_base"]],
                    on=["sit_id", "bucket"], how="left")
    show = pd.DataFrame({
        "Ticker": v["ticker"].str.replace(".NS", "", regex=False), "Sub-industry": v["sub_industry"],
        "Bucket": v["bucket"], "Situation": v["situation"], "vs 50-DMA %": v["d50"], "vs 200-DMA %": v["d200"],
        "3m ret %": v["ret63"],
        "Hist. 3m median": v.get("med_fwd63", pd.Series(np.nan, index=v.index)).map(_pct),
        "Hist. reclaim 50-DMA ≤20d": v.get("x_reclaim50_20", pd.Series(np.nan, index=v.index)).map(_prob),
    })
    st.dataframe(show, hide_index=True, use_container_width=True, height=520)
    def _send():
        if st.session_state.get("pl_today_pick"):
            st.session_state["pl_ticker_input"] = st.session_state["pl_today_pick"]

    tk = st.selectbox("Open a stock in the Analog Finder", [""] + sorted(show["Ticker"].unique()),
                      key="pl_today_pick", on_change=_send)
    if tk:
        st.success(f"{tk} loaded — switch to the 🔎 Stock Analog Finder tab.")


def render_pattern_lab():
    st.markdown("## 🧬 Pattern Lab")
    st.caption("Statistical chart situations across the Nifty-1000 + stock-specific chart-history analogs.")
    t1, t2, t3 = st.tabs(["📚 Situation Library", "🔎 Stock Analog Finder", "🚩 Today's Flags"])
    with t1:
        _tab_library()
    with t2:
        _tab_analogs()
    with t3:
        _tab_today()


def render_situation_flags(ticker: str):
    """Compact flag box for Deep Dive. Never raises."""
    try:
        res = _analyze(ticker, 6, None, None)
        if "error" in res:
            return
        flags = res["flags"]
        title = f"🧬 Pattern flags ({len(flags)} active)" if flags else "🧬 Pattern flags (none active)"
        with st.expander(title, expanded=bool(flags)):
            for fl in flags:
                _flag_card(fl, compact=True)
            s = res["summary"]
            if s:
                st.caption(f"Chart-history analogs (n={s['n']}): median 3m after {_pct(s['med_fwd63'])} vs stock's norm "
                           f"{_pct(s['stock_base_fwd63'])}; up after 3m {_prob(s['hit63'])}. "
                           "Full detail in Analysis Lab → 🧬 Pattern Lab.")
    except Exception as e:  # pragma: no cover - never break Deep Dive
        st.caption(f"Pattern flags unavailable: {e}")
