"""📋 Stock Report page: the one-shot report (utils/stock_report.py)."""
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


@st.cache_data(ttl=6 * 3600, show_spinner="Scoring SIMBA…")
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


@st.cache_data(ttl=6 * 3600, show_spinner="Fetching 14 months of prices and computing signals…")
def _extended_rows(key: str, ticker: str) -> pd.DataFrame:
    """Snapshot row for a stock outside the daily snapshot (utils/extended.py). Cached for the session's data day."""
    from utils import extended
    rows = extended.rows_for([ticker])
    if rows.empty:
        raise LookupError(ticker)               # not cached, so a temporary data failure is retried next time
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


def _chart_analysis(t: str):
    """Technicals' structural chart read (forensics.plan, chart-prompt v6) for the selected stock, inline."""
    try:
        from utils import technicals_view as tv
        from utils.forensics import SUPPLY_LABEL, _p, plan
        from utils.forensics_chart import levels_ladder, price_chart
        h = tv._history(t)
        P = plan(h, None, None, 10_000.0) if h is not None and len(h) else None
    except Exception as e:
        st.caption(f"Chart analysis unavailable ({type(e).__name__}).")
        return
    if not P:
        st.caption("Chart analysis needs at least 60 closed sessions.")
        return
    r, cfg = P["r"], {"displayModeBar": False}
    st.markdown("**Chart analysis** (Technicals structural read: event, supply shelves, anchored levels)")
    k = st.columns(4)
    k[0].metric("Action", P["action"])
    k[1].metric("Event", r["state"], f"day {r['days']}" if "days" in r else None, delta_color="off")
    k[2].metric("Supply", SUPPLY_LABEL.get(r["supply"], r["supply"]))
    if P["trigger"]:
        k[3].metric("Trigger (close >)", f"₹{P['trigger']:,.2f}", f"{(P['trigger'] / r['close'] - 1) * 100:+.1f}%", delta_color="off")
    else:
        k[3].metric("Trend (Gate 1)", "PASS" if r["gate1"] else "FAIL", f"{r['dist_ma50']:+.1f}% vs MA50", delta_color="off")
    st.plotly_chart(price_chart(P, t), use_container_width=True, config=cfg)
    c1, c2 = st.columns([1, 1])
    with c1:
        st.plotly_chart(levels_ladder(P), use_container_width=True, config=cfg)
    with c2:
        notes = []
        if P.get("trig_a"):
            notes.append(f"**Trigger A** · {P['trig_a']}")
        if P.get("trig_b"):
            notes.append(f"**Trigger B** · {P['trig_b']}")
        sig = r.get("signature")
        if sig:
            notes.append(f"**Pullback** · {sig.lower()}: down days {_p(r.get('dn_vs_med'), 2)}× median volume"
                         + (" ⭐ best backtested cell with GO" if sig == "ABSORPTION" else ""))
        if r.get("shakeout"):
            _sd = pd.to_datetime(r.get("shakeout_date"), errors="coerce")
            _sd_txt = f"{_sd:%d %b}" if pd.notna(_sd) else "recent"
            notes.append(f"**🪤 Shakeout** · {_sd_txt}: broke ₹{_p(r['shakeout_level'])} intraday, "
                         f"closed back above on {_p(r['shakeout_volx'], 2)}× volume")
        if np.isfinite(r.get("stop", np.nan)) and 0 < r["stop"] < r["close"]:
            notes.append(f"**Stop** · ₹{r['stop']:,.2f} ({-r['stop_pct']:.1f}%)" + (" · half size" if r.get("half_size") else ""))
        notes.append(f"**Lens** · RSI {_p(r.get('rsi'), 0)} · ADX {_p(r.get('adx'), 0)} (+DI {_p(r.get('pdi'), 0)} / −DI {_p(r.get('ndi'), 0)})")
        st.markdown("\n\n".join(notes))
        src = h.attrs.get("source", "")
        st.caption((f"{src} to {pd.Timestamp(h.index[-1]):%d %b %Y}. " if src else "")
                   + "Held-position exits, valuation and the full report: **Technicals → Stock report**.")


@st.cache_data(ttl=1800, show_spinner="Synthesizing 4-pillar institutional brief…")
def _institutional_brief(key: str, ticker: str, is_ext: bool, _df: pd.DataFrame, _R: dict) -> dict:
    from utils import stock_report_brief as srb
    return srb.gather_institutional_brief(_R, df=_df, repo=".")


@st.cache_data(ttl=1800, show_spinner=False)
def _brief_pdf_bytes(key: str, ticker: str, _brief: dict, _R: dict) -> Optional[bytes]:
    from utils import stock_report_brief as srb
    try:
        return srb.render_brief_pdf(_brief, _R)
    except Exception:
        return None


def render(df: pd.DataFrame):
    from utils import expert_council as ec, extended, stock_report_brief as srb
    from utils.nifty1000_list import EXTENDED
    core = df["ticker"].dropna().tolist()
    have = set(core)
    ext = [t for t in EXTENDED if t not in have]
    tickers = core + ext
    names = dict(zip(df["ticker"], df.get("name", df["ticker"]).astype(str)))
    names.update({t: f"{EXTENDED[t]['name']}  · extended" for t in ext})

    # Only pre-select a stock when explicitly navigated here (never auto-load alphabetical #1 on tab switch)
    explicit = st.session_state.pop("report_ticker", None)
    if explicit in tickers:
        st.session_state["sr_pick"] = explicit
    elif "sr_pick" in st.session_state and st.session_state["sr_pick"] not in tickers:
        st.session_state["sr_pick"] = None

    a, b = st.columns([3, 1.4])
    _sb_kw = {"index": None} if "sr_pick" not in st.session_state else {}
    t = a.selectbox(
        "Stock",
        tickers,
        key="sr_pick",
        placeholder="Search & select a stock (e.g. COFORGE, MEDANTA, HDFCBANK)…",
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
            f"📋 **Select a stock above to generate its 4-pillar Institutional Stock Report.**\n\n"
            f"- Search across **{len(core):,} ranked NSE stocks** and **{len(ext):,} extended stocks** (or type any NSE symbol on the right).\n"
            f"- Nothing is pre-loaded on tab switch so switching tabs stays instant."
        )
        return

    is_ext = t not in have
    val = fv.valuation()
    if is_ext:
        try:
            rows = _extended_rows(fv.snap_key(df), t)
        except Exception:
            rows = pd.DataFrame()
        if rows.empty:
            st.error(f"No price data found for {t.replace('.NS', '')}. Check the NSE symbol; newly listed stocks need about "
                     "eight months of history.")
            return
        rows = rows.copy()
        for c in ("bar_date", "nifty_close", "nifty_prev_close"):
            if c in df.columns and c not in rows.columns:
                rows[c] = df[c].iloc[0]
        df = pd.concat([df, rows.reindex(columns=list(dict.fromkeys(list(df.columns) + ["extended"])))], ignore_index=True)
        val = _extended_valuation(t, rows.iloc[0], val)
        c1, c2 = st.columns([4, 1.3])
        c1.info("🔭 **Extended coverage.** This stock is outside the ranked universe, so its report was computed just now "
                "from 14 months of prices and the weekly fundamentals. It is not ranked against other stocks and does not "
                "appear in the funnel list, industry board or scanners. Add it to your watchlist and it joins the nightly "
                "run, so alerts, exit levels and the daily brief cover it.")
        from utils import positions as _pos
        if _pos.get_position(t) is None:
            if c2.button("👀 Add to watchlist", key="sr_watch", use_container_width=True):
                _pos.add_position(t, name=(EXTENDED.get(t) or {}).get("name") or t.replace(".NS", ""), status="watching",
                                  entry_price=float(rows["currentPrice"].iloc[0]))
                st.toast(f"{t.replace('.NS', '')} added to your watchlist; tracked nightly from the next run.", icon="👀")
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
    p, tech, tr, v, ind = R["plan"], R["tech"], R["trends"], R["val"], R["ind"]
    f = sr._f
    s1 = brief["sec1_business"]
    s2 = brief["sec2_play"]
    s3 = brief["sec3_risk_targets"]
    s4 = brief["sec4_scenarios"]
    cs = brief["cheat_sheet"]
    v3 = brief.get("v3_lean") or {}

    # Header KPI Strip
    h = st.columns([2.2, 1, 0.9, 1, 1, 1.2])
    h[0].markdown(f"### {R['name']}\n{R['industry'] or R['sector']} · `{t.replace('.NS', '')}`")
    h[1].metric("Price", f"₹{R['price']:,.1f}", f"{f(tech['ret']['1m'], '{:+.1f}')}% 1M")
    h[2].metric("RS vs Nifty", f(tech["comp_rs"], "{:+.1f}"))
    h[3].metric("SIMBA", f"{f(srow.get('score'), '{:.0f}')} · {srow.get('grade', '—')}" if srow else "—")
    v3_rk = v3.get("v3b_rank")
    h[4].metric(
        "⚡ V3-Lean",
        f"#{int(v3_rk)}" if v3_rk is not None else "—",
        "Top-54" if (v3_rk is not None and v3_rk <= 54) else ("Outside #54" if v3_rk is not None else "Unranked"),
        delta_color="normal" if (v3_rk is not None and v3_rk <= 54) else "off",
    )
    h[5].metric(
        "Business",
        f"{tr['verdict'].title()} {tr['score']}" if tr.get("score") is not None else "—",
        tr["direction"].lower() + (" · investing" if tr.get("investing") else "") if tr.get("direction") else None,
        delta_color="off",
    )

    # Winner Pattern Fingerprint & Discretionary Exit Watch Strip
    _wfp = brief.get("winner_fingerprint") or {}
    if _wfp:
        _ew = _wfp.get("exit_watch") or {}
        _wf_c1, _wf_c2 = st.columns([4.2, 1.3])
        with _wf_c1:
            if _wfp.get("found"):
                _clx = " · 🚨 **CLIMAX WARNING (≥50% over 200D — do NOT chase)**" if _wfp.get("climax_warn") else ""
                st.info(
                    f"🎯 **Winner Pattern Fingerprint:** **{int(_wfp.get('winner_score', 0))}/5** "
                    f"(`{str(_wfp.get('predicted_archetype', '—')).replace('_', ' ')}`) · "
                    f"{_wfp.get('badges') or 'No active ignition badge'}{_clx}  \n"
                    f"🛡️ **Discretionary Exit Watch ({_ew.get('archetype', '—')}):** {_ew.get('rule', '—')}"
                )
            elif _ew.get("rule"):
                st.caption(f"🛡️ **Discretionary Exit Watch ({_ew['archetype']}):** {_ew['rule']} — *{_ew.get('note', '')}*")
        with _wf_c2:
            if st.button("🧬 Pattern Lab", key="sr_to_pattern_lab", use_container_width=True, help="Check this stock's own past & peer stocks in the same chart setup"):
                st.session_state["pl_ticker_input"] = t.replace(".NS", "")
                st.session_state["nav_page"] = "🧬 Pattern Lab"
                st.rerun()

    # Action Bar: Markdown, PDF, Optional LLM Memo, Jump to Expert Council
    md_full = sr.markdown(R, brief=brief)
    pdf_bytes = _brief_pdf_bytes(snap_k, t, brief, R)

    # Provider & Model selector (matches 🏛️ Expert Council LLM Backend selector)
    prov_keys = ["opencode_go", "opencode", "deepseek", "gemini", "custom"]
    auto_prov, _ = ec.llm_backend_status()
    seed_prov = st.session_state.get("ec_llm_prov") if st.session_state.get("ec_llm_prov") in prov_keys else (
        auto_prov if auto_prov in prov_keys else prov_keys[0]
    )
    if "sr_llm_prov" not in st.session_state or st.session_state["sr_llm_prov"] not in prov_keys:
        st.session_state["sr_llm_prov"] = seed_prov
    p_sel = st.session_state["sr_llm_prov"]
    active_code, status_txt = ec.llm_backend_status(provider=p_sel)

    b1, b2, b3, b4 = st.columns([1.3, 1.15, 1.45, 1.3])
    b1.download_button(
        "⬇️ Download Report (.md)",
        md_full,
        file_name=f"{t.replace('.NS', '')}_institutional_report.md",
        mime="text/markdown",
        key="sr_dl",
        use_container_width=True,
    )
    if pdf_bytes:
        b2.download_button(
            "📄 Download PDF",
            pdf_bytes,
            file_name=f"{t.replace('.NS', '')}_institutional_report.pdf",
            mime="application/pdf",
            key="sr_pdf_dl",
            use_container_width=True,
        )
    else:
        b2.button("📄 PDF Unavailable", disabled=True, key="sr_pdf_na", use_container_width=True)
    run_llm_click = b3.button(
        "✨ Generate LLM Memo",
        key="sr_llm_btn",
        use_container_width=True,
        help="Generate a strictly grounded LLM Executive Memo using the provider & model selected below.",
    )
    if b4.button("🏛️ Convene Expert Council", key="sr_to_ec", use_container_width=True):
        st.session_state["council_ticker"] = t
        st.session_state["nav_page"] = "🏛️ Expert Council"
        st.rerun()

    llm_provider = p_sel
    llm_model = None
    llm_api_key = None
    llm_base_url = None
    with st.expander(f"🧠 LLM Memo Settings · {status_txt}", expanded=False):
        lc1, lc2, lc3 = st.columns([1.4, 1.5, 1.7])
        llm_provider = lc1.selectbox(
            "Provider",
            prov_keys,
            key="sr_llm_prov",
            format_func=lambda k: ec.LLM_PROVIDERS[k]["label"],
        )
        pspec = ec.LLM_PROVIDERS[llm_provider]
        live_cache_k = f"sr_live_models_{llm_provider}"
        ec_live_k = f"ec_live_models_{llm_provider}"
        merged_models = list(dict.fromkeys(
            list(pspec["models"])
            + list(st.session_state.get(live_cache_k) or [])
            + list(st.session_state.get(ec_live_k) or [])
        ))
        model_opts = merged_models + ["Custom model…"]
        picked_m = lc2.selectbox("Model", model_opts, key=f"sr_model_{llm_provider}")
        if picked_m == "Custom model…":
            llm_model = lc2.text_input(
                "Custom model ID",
                value=pspec["default_model"],
                key=f"sr_custom_m_{llm_provider}",
            ).strip()
        else:
            llm_model = picked_m

        _has_saved_key = ec.llm_backend_status(provider=llm_provider)[0] != "none"
        llm_api_key = lc3.text_input(
            f"{pspec['label']} API Key ({'✅ loaded from secrets' if _has_saved_key else 'optional if in secrets/env'})",
            type="password",
            key=f"sr_key_{llm_provider}",
            placeholder=("Loaded from Streamlit secrets — leave blank" if _has_saved_key else f"Paste key or add {pspec['env_key']} in Secrets"),
            help="Stored only in this browser session. Leave blank when already configured in Streamlit secrets or environment variables.",
        ).strip() or None

        if llm_provider in ("opencode_go", "opencode", "deepseek", "custom"):
            u1, u2 = st.columns([3.2, 1.4])
            llm_base_url = u1.text_input(
                "Base URL (OpenAI-compatible /v1)",
                value=ec.resolve_llm_config(provider=llm_provider).get("base_url") or pspec["base_url"],
                key=f"sr_url_{llm_provider}",
                help="OpenCode Go: https://opencode.ai/zen/go/v1 · OpenCode Zen: https://opencode.ai/zen/v1 · DeepSeek: https://api.deepseek.com/v1 · Local: http://localhost:4096/v1",
            ).strip() or None
            u2.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            if u2.button("🔄 Fetch Live Models", key=f"sr_fetch_m_{llm_provider}", use_container_width=True):
                try:
                    live_ids = ec.list_provider_models(llm_provider, api_key=llm_api_key, base_url=llm_base_url)
                    if live_ids:
                        st.session_state[live_cache_k] = live_ids
                        st.toast(f"Loaded {len(live_ids)} live models from {pspec['label']}", icon="✅")
                        st.rerun()
                    else:
                        st.warning("Endpoint returned an empty model list.")
                except Exception as exc:
                    st.warning(f"Could not fetch live models: {exc}")

    # Optional LLM Executive Memo execution
    llm_key = f"sr_llm_memo::{t}::{snap_k}::{llm_provider}::{llm_model}"
    if run_llm_click:
        with st.spinner(f"Generating LLM Executive Memo via {ec.LLM_PROVIDERS[llm_provider]['label']} ({llm_model})…"):
            try:
                res_llm = srb.run_llm_stock_brief(
                    brief,
                    provider=llm_provider,
                    api_key=llm_api_key,
                    model=llm_model,
                    base_url=llm_base_url,
                )
                st.session_state[llm_key] = res_llm
            except Exception as exc:
                st.error(
                    f"LLM Executive Memo failed ({exc}). Open **🧠 LLM Memo Settings** above to switch provider/model or verify API key. "
                    "The deterministic 4-pillar report below remains 100% live and grounded."
                )
    if llm_key in st.session_state:
        llm_res = st.session_state[llm_key]
        el_s = f" · {llm_res['elapsed_sec']}s" if llm_res.get("elapsed_sec") else ""
        with st.expander(f"✨ LLM Executive Memo ({llm_res.get('provider')} · {llm_res.get('model')}{el_s})", expanded=True):
            st.markdown(llm_res["markdown"])
            st.download_button(
                "⬇️ Download LLM Memo (.md)",
                llm_res["markdown"],
                file_name=f"{t.replace('.NS', '')}_llm_memo.md",
                mime="text/markdown",
                key="sr_llm_dl",
            )

    # 5-Line ELI12 Executive Cheat Sheet Banner
    with st.container(border=True):
        st.markdown("##### 📋 5-Line Executive Cheat Sheet")
        if brief.get("cheat_sheet_tldr"):
            getattr(st, R["verdict"]["tone"])(f"**In One Line:** {brief['cheat_sheet_tldr']}")
        st.markdown(
            f"1. **Verdict:** {cs['Verdict']}\n"
            f"2. **Best Play:** **{cs['Best Play']}**\n"
            f"3. **Entry:** {cs['Entry']}\n"
            f"4. **Hard Stop:** {cs['Hard Stop']}\n"
            f"5. **Targets:** {cs['Base / CF Target']}"
        )
        cs_rows = brief.get("cheat_sheet_rows") or []
        if cs_rows:
            st.caption("Side-by-side price & Risk:Reward check (why waiting for an edge matters):")
            st.dataframe(pd.DataFrame(cs_rows), hide_index=True, use_container_width=True)

    # Strict Grounding Caveats & Engine Disagreements Banner
    if brief["caveats"] or brief["disagreements"]:
        with st.expander(
            f"⚠️ Grounding Audit: {len(brief['caveats'])} Data/Quality Caveat(s) · {len(brief['disagreements'])} Engine Disagreement(s)",
            expanded=any(c["severity"] == "error" for c in brief["caveats"]) or bool(brief["disagreements"]),
        ):
            for c in brief["caveats"]:
                fn = {"error": st.error, "warning": st.warning}.get(c["severity"], st.info)
                fn(f"**{c['title']}** — {c['detail']}")
            if brief["disagreements"]:
                st.markdown("**Engine Disagreements & Cross-Model Tensions:**")
                for d_txt in brief["disagreements"]:
                    st.markdown(f"- {d_txt}")

    # 4-Pillar Institutional Tabs (with all existing charts & widgets preserved inside!)
    tab1, tab2, tab3, tab4 = st.tabs([
        "1 · Business Levers & Quality",
        "2 · Best Play & Chart",
        "3 · Stops, Invalidation & Targets",
        "4 · Future Directions & Scorecard",
    ])

    # ================================================================= TAB 1
    with tab1:
        bl = brief.get("business_levers") or {}
        if bl:
            st.markdown(f"#### ⚙️ Business Levers & Fundamental-Chart Mismatch ({bl.get('archetype_label', '')})")
            mm_fn = {"error": st.error, "warning": st.warning, "success": st.success}.get(bl.get("mismatch_tone"), st.info)
            mm_fn(f"**{bl.get('mismatch_tag', '')}** — {bl.get('mismatch_summary', '')}")
            if bl.get("levers"):
                st.dataframe(pd.DataFrame(bl["levers"]), hide_index=True, use_container_width=True)

            # Layer 2: 1-Click Business-Chart Mismatch & 6-Lever Scorecard AI (choose any LLM inline)
            with st.container(border=True):
                st.markdown("##### 🔎 Business-Chart Mismatch & 6-Lever Scorecard (AI)")
                if "sr_bl_llm_prov" not in st.session_state or st.session_state["sr_bl_llm_prov"] not in prov_keys:
                    st.session_state["sr_bl_llm_prov"] = llm_provider

                bl_c1, bl_c2, bl_c3 = st.columns([1.35, 1.55, 1.35])
                bl_prov = bl_c1.selectbox(
                    "LLM Provider",
                    prov_keys,
                    key="sr_bl_llm_prov",
                    format_func=lambda k: ec.LLM_PROVIDERS[k]["label"],
                )
                bl_pspec = ec.LLM_PROVIDERS[bl_prov]
                bl_live_k = f"sr_live_models_{bl_prov}"
                bl_ec_live_k = f"ec_live_models_{bl_prov}"
                bl_merged_models = list(dict.fromkeys(
                    list(bl_pspec["models"])
                    + list(st.session_state.get(bl_live_k) or [])
                    + list(st.session_state.get(bl_ec_live_k) or [])
                ))
                bl_model_opts = bl_merged_models + ["Custom model…"]
                bl_picked_m = bl_c2.selectbox("Model", bl_model_opts, key=f"sr_bl_model_{bl_prov}")
                if bl_picked_m == "Custom model…":
                    bl_model = bl_c2.text_input(
                        "Custom model ID",
                        value=bl_pspec["default_model"],
                        key=f"sr_bl_custom_m_{bl_prov}",
                    ).strip() or bl_pspec["default_model"]
                else:
                    bl_model = bl_picked_m

                bl_c3.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
                use_web = bl_c3.checkbox(
                    "📄 BSE Concall PDF + 🌐 Live Search",
                    value=True,
                    key="sr_bl_web_global",
                    help=(
                        "Downloads the latest official BSE Concall Transcript / PPT PDF + spam-filtered India equity news "
                        "& RBI macro context for ALL models. Gemini additionally runs live Google Search Grounding."
                    ),
                )
                st.caption(
                    "Recommended models for concall synthesis: **Gemini API** → `gemini-2.5-pro` / `gemini-2.5-flash` · "
                    "**OpenCode Go** → `kimi-k3` / `kimi-k2.6` (best long-context narrative) or `deepseek-v4-pro` / `glm-5.3` (deep accounting/M&A forensics). Avoid `-code`/`-flash` for concalls."
                )

                _bl_has_key = (
                    ec.llm_backend_status(provider=bl_prov)[0] != "none"
                    or bool(st.session_state.get(f"sr_bl_key_{bl_prov}"))
                    or (bl_prov == llm_provider and bool(llm_api_key))
                )
                _search_note = (
                    "Official BSE Concall PDF + Native Google Search" if (bl_prov == "gemini" and use_web)
                    else ("Official BSE Concall PDF + India Equity News & RBI Macro" if use_web else "Telemetry-only (concall/news off)")
                )
                _key_badge = "✅ Ready" if _bl_has_key else f"⚠️ Add {bl_pspec['env_key']}"
                with st.expander(f"⚙️ {bl_pspec['label']} Key / Base URL / Fetch Models · {_key_badge} · {_search_note}", expanded=not _bl_has_key):
                    bk1, bk2 = st.columns([1.8, 2.2])
                    bl_key_in = bk1.text_input(
                        f"{bl_pspec['label']} API Key",
                        type="password",
                        key=f"sr_bl_key_{bl_prov}",
                        placeholder=("Loaded from secrets / settings — leave blank" if _bl_has_key else f"Paste key or set {bl_pspec['env_key']} in Secrets"),
                        help="Session-only override. Leave blank when configured in Streamlit secrets or LLM Memo Settings.",
                    ).strip() or None
                    bl_url_in = None
                    if bl_prov in ("opencode_go", "opencode", "deepseek", "custom"):
                        bu1, bu2 = bk2.columns([2.1, 1.1])
                        bl_url_in = bu1.text_input(
                            "Base URL (/v1)",
                            value=ec.resolve_llm_config(provider=bl_prov).get("base_url") or bl_pspec["base_url"],
                            key=f"sr_bl_url_{bl_prov}",
                        ).strip() or None
                        bu2.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
                        if bu2.button("🔄 Live Models", key=f"sr_bl_fetch_m_{bl_prov}", use_container_width=True):
                            try:
                                _eff_k = bl_key_in or (llm_api_key if bl_prov == llm_provider else None)
                                live_ids = ec.list_provider_models(bl_prov, api_key=_eff_k, base_url=bl_url_in)
                                if live_ids:
                                    st.session_state[bl_live_k] = live_ids
                                    st.toast(f"Loaded {len(live_ids)} live models from {bl_pspec['label']}", icon="✅")
                                    st.rerun()
                                else:
                                    st.warning("Endpoint returned an empty model list.")
                            except Exception as exc:
                                st.warning(f"Could not fetch live models: {exc}")
                    else:
                        bk2.caption("Gemini uses Google's v1beta REST endpoint directly with native `google_search` grounding + official BSE Concall PDF — no Base URL needed.")

                eff_bl_api_key = bl_key_in or (llm_api_key if bl_prov == llm_provider else None)
                eff_bl_base_url = bl_url_in or (llm_base_url if bl_prov == llm_provider else None)

                run_levers_click = st.button(
                    f"🔎 Generate Operational Levers & Concall Forensics ({bl_pspec['label']} · {bl_model})",
                    key=f"sr_bl_ai_{t}",
                    type="primary",
                    use_container_width=True,
                    help="Locks all local dashboard telemetry and enriches it with the latest official BSE concall PDF, India equity news, and RBI macro context using the LLM selected above.",
                )

            bl_ai_key = f"sr_bl_ai_res::{t}::{snap_k}::{bl_prov}::{bl_model}::{use_web}"
            if run_levers_click:
                from utils import business_levers as _bl_mod
                with st.spinner(
                    f"Mining BSE concall transcript & operational levers for {R['name']} via {bl_pspec['label']} ({bl_model})"
                    + (" + Google Search…" if (bl_prov == "gemini" and use_web) else (" + India news…" if use_web else "…"))
                ):
                    try:
                        st.session_state[bl_ai_key] = _bl_mod.run_business_levers_ai(
                            brief, bl,
                            provider=bl_prov, api_key=eff_bl_api_key, model=bl_model,
                            base_url=eff_bl_base_url, enable_web_search=bool(use_web),
                        )
                    except Exception as exc:
                        st.error(f"Business Levers AI failed ({exc}). Open the ⚙️ settings row above to switch LLM provider/model or check API key.")
            if bl_ai_key in st.session_state:
                ai_r = st.session_state[bl_ai_key]
                g_mode = ai_r.get("grounding_mode")
                if g_mode == "google_search+concall_pdf":
                    badge = "🌐 Google Search + 📄 BSE Concall PDF"
                elif g_mode == "concall_pdf+news":
                    badge = f"📄 BSE Concall PDF + 🌐 News ({len(ai_r.get('sources') or [])} sources)"
                elif g_mode == "google_search":
                    badge = "🌐 Google Search Grounded"
                elif ai_r.get("web_grounded"):
                    badge = f"🌐 Web-Grounded ({len(ai_r.get('sources') or [])} sources)"
                else:
                    badge = "📊 Telemetry-Only"
                el_s = f" · {ai_r['elapsed_sec']}s" if ai_r.get("elapsed_sec") else ""
                with st.expander(f"🔎 Operational Levers & Concall Forensics ({badge} · {ai_r.get('provider')} · {ai_r.get('model')}{el_s})", expanded=True):
                    st.markdown(ai_r["markdown"])
                    srcs = ai_r.get("sources") or []
                    if srcs:
                        st.caption("**Primary Filings & Grounded Sources:** " + " · ".join(f"[{s['title']}]({s['url']})" for s in srcs[:8]))
                    st.download_button(
                        "⬇️ Download Business Levers Brief (.md)",
                        ai_r["markdown"],
                        file_name=f"{t.replace('.NS', '')}_business_levers.md",
                        mime="text/markdown",
                        key=f"sr_bl_dl_{t}",
                    )

            # Auto Top-5 Sub-Industry Peer Comparison Matrix
            pr = bl.get("peers") or {}
            if pr.get("rows"):
                rank_bits = []
                if pr.get("roce_rank"):
                    rank_bits.append(f"ROCE Rank **{pr['roce_rank']}**")
                if pr.get("pe_rank"):
                    rank_bits.append(f"P/E Rank **{pr['pe_rank']}**")
                if pr.get("peer_median_pe"):
                    rank_bits.append(f"Peer Median P/E **{pr['peer_median_pe']}×**")
                st.markdown(f"#### Peer Comparison — {pr.get('industry', '')}")
                if rank_bits:
                    st.caption(" · ".join(rank_bits))
                st.dataframe(pd.DataFrame(pr["rows"]), hide_index=True, use_container_width=True)

            if bl.get("bull_bear_tracker"):
                with st.expander("🧭 What Flips This Stock (Bull Confirms vs. Bear Warns)", expanded=False):
                    st.dataframe(pd.DataFrame(bl["bull_bear_tracker"]), hide_index=True, use_container_width=True)

        st.markdown("#### Multi-Engine Alignment Table")
        st.dataframe(pd.DataFrame(s1["multi_engine_table"]), hide_index=True, use_container_width=True)

        cn = s1["council"]
        st.markdown(f"#### 3-Expert Council Synthesis — `{cn['chair_verdict']}` ({cn['vote_trajectory']})")
        st.caption(cn["chair_headline"])
        cc1, cc2 = st.columns(2)
        with cc1:
            st.markdown("**🟢 Bull Case (Pros)**")
            for x in cn["bull_pros"]:
                st.markdown(f"- {x}")
            st.success(f"**🟢 Bull / Opportunity-Cost Contra:** {cn['bull_contra']}")
        with cc2:
            st.markdown("**🔴 Bear Case (Cons)**")
            for x in cn["bear_cons"]:
                st.markdown(f"- {x}")
            st.error(f"**🔴 Bear / Thesis-Killer Contra:** {cn['bear_contra']}")

        st.markdown("#### Funnel Checklist & Market / Industry Cycle")
        icon = {True: "✅", False: "❌", None: "➖"}
        fc1, fc2 = st.columns([1.1, 1.3])
        with fc1:
            for c in R["checks"]:
                st.markdown(f"{icon[c['ok']]} **{c['stage']}** — {c['why']}")
        with fc2:
            g = R["regime"]
            line = (f"Market: Nifty **{g.get('regime', 'UNKNOWN').title()}**, breadth **{g.get('breadth_regime', 'UNKNOWN').title()}**"
                    + (f" — {g['guidance'].lower()}" if g.get("guidance") else "") + ".")
            if ind:
                line += (f" **{ind['industry']}** ranks **{ind['rank']} of {ind['of']}** industries (score {f(ind['score'], '{:.0f}')}, "
                         f"{f(ind['change'], '{:+.0f}')} in a month) — {ind['group'].title()}, {ind['status'].title()}.")
                st.markdown(line)
                m = st.columns(5)
                m[0].metric("Above 50D", f"{f(ind['above_50'], '{:.0f}')}%")
                m[1].metric("Above 200D", f"{f(ind['above_200'], '{:.0f}')}%")
                m[2].metric("Near 52w", f"{f(ind['near_high'], '{:.0f}')}%")
                m[3].metric("3M RS", f"{f(ind['rs_3m'], '{:+.1f}')} pp")
                m[4].metric("Stocks", int(ind["members"]))
                st.caption(f"Strongest in industry: {ind['leaders'] or '—'}")
            else:
                st.markdown(line + " No industry classification for this stock.")

        st.markdown(f"#### Business Quality & 5-Year Cash-Flow Reality Check — {fund_trends.headline(tr)}")
        st.info(f"**Cash-Flow Audit:** {s1['cashflow_verdict']}")
        if s1["cashflow_rows"]:
            cf_df = pd.DataFrame(s1["cashflow_rows"]).rename(columns={
                "fy": "FY", "sales_cr": "Sales ₹Cr", "opm_pct": "OPM %", "np_cr": "PAT ₹Cr",
                "cfo_cr": "CFO ₹Cr", "capex_cr": "Capex ₹Cr", "cfo_pat": "CFO/PAT ×",
                "fcf_pat": "FCF/PAT ×", "roce_pct": "ROCE %", "de_ratio": "D/E ×",
            })
            st.dataframe(cf_df, hide_index=True, use_container_width=True)

        if not tr["findings"]:
            st.info("No fundamentals on file for this stock.")
        else:
            lq = tr["latest"]
            if lq:
                st.markdown(f"**Latest quarter ({lq['quarter']}):** sales ₹{f(lq['sales'], '{:,.0f}')} cr ({f(lq['sales_yoy'], '{:+.0f}')}% YoY), "
                            f"net profit ₹{f(lq['np'], '{:,.0f}')} cr ({f(lq['np_yoy'], '{:+.0f}')}% YoY), net margin {f(lq['npm'])}%"
                            + (f", OPM {f(lq['opm'], '{:.0f}')}%" if pd.notna(lq.get("opm")) else ""))
            if tr.get("investing"):
                st.info(f"🏗️ **Investment phase** — {tr['investing']['text']}. The fall in ROCE, net margin and asset turnover that a "
                        "larger capital base causes is shown but not counted against the business; watch whether returns recover as new assets earn.")
            cols = st.columns(len(tr["pillars"]) or 1)
            arrow = lambda d: "improving" if d > 0.25 else "slipping" if d < -0.25 else "steady"
            for col, (k, pv) in zip(cols, tr["pillars"].items()):
                col.metric(f"{k} ({pv.get('weight', 0) * 100:.0f}%)", f"{pv['score']}/100", arrow(pv["dir"]), delta_color="off")
                col.progress(int(pv["score"]))
                col.markdown("\n".join(f"- {fund_trends.ICON[x['way']]} **{x['metric']}** — {x['text']}" + ("" if x["scored"] else " *(not scored)*")
                                       for x in tr["findings"] if x["pillar"] == k))

            # Smart Money, Ownership, 90d Bulk/Block Deals & Post-SHP Bear Bar Audit
            st.markdown("#### Smart Money & Governance")
            sm = s1["smart_money"]
            if tr.get("ownership"):
                st.markdown("**Ownership:** " + " · ".join(
                    f"{fund_trends.ICON[x['way']]} {x['metric']} {x['text']}" for x in tr["ownership"]))
            try:
                im = fund_trends.inst_map().get(t)
            except Exception:
                im = None
            if im and im.get("label"):
                fq = lambda val_x: "—" if pd.isna(val_x) else f"{val_x:+.1f} pp"
                badge = {"ACCUMULATING": "🟢 **Institutions accumulating**", "DISTRIBUTING": "🔴 **Institutions distributing**",
                         "NEUTRAL": "⚪ **Institutions steady**"}[im["label"]]
                st.markdown(f"{badge} ({im['period']} filing): FII + DII {fq(im['d_inst_q'])} QoQ "
                            f"(FII {fq(im['d_fii_q'])}, DII {fq(im['d_dii_q'])}) · {fq(im['d_inst_y'])} YoY · "
                            f"Delivery {f(sm.get('deliv_pct'), '{:.1f}')}% ({f(sm.get('deliv_ratio'), '{:.2f}')}× 20d avg)")
            if sm.get("post_shp_bear_bars"):
                st.warning(
                    f"**Post-SHP Heavy BEAR Liquidation:** {len(sm['post_shp_bear_bars'])} bar(s) totaling "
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
                st.markdown(f"**Bulk / block deals** since {dl['since']:%d %b} ({dl['n']} prints, net buy − sell): {parts or 'flat'}")
                with st.expander("Deal prints"):
                    D = _nd.deals_for([t], days=90)
                    if not D.empty:
                        D = D.assign(bucket=D.client.map(_nd.deal_kind))
                        st.dataframe(D[["date", "kind", "side", "client", "bucket", "qty", "price", "value_cr"]], hide_index=True,
                                     use_container_width=True, column_config={
                                         "date": st.column_config.DateColumn("Date", format="DD MMM YY"),
                                         "value_cr": st.column_config.NumberColumn("₹ cr", format="%.2f"),
                                         "price": st.column_config.NumberColumn("Price", format="%.2f")})

            # Existing Plotly Business Charts & Tables
            A, Q = R["annual"].tail(8), R["quarterly"].tail(12)
            RT = R.get("roa_tree")
            if RT is not None and not RT.empty:
                st.markdown(f"**ROA tree** — every line as % of average assets ({tr.get('lender_kind', 'lender').title()})")
                st.dataframe(sr.roa_tree_view(RT), use_container_width=True)
                a_c, b_c = st.columns(2)
                a_c.plotly_chart(_lines(RT.tail(8), {"nii": "Net interest income", "costs": "Costs (opex + provisions)", "other_income": "Other income",
                                                     "roa": "ROA"}, "Yearly ROA tree, % of assets"), use_container_width=True)
                b_c.plotly_chart(_bars(RT.tail(8), "roe", "leverage", "ROE %", "Leverage x", "Yearly ROE and leverage"), use_container_width=True)
            elif not A.empty:
                a_c, b_c = st.columns(2)
                a_c.plotly_chart(_bars(A, "sales", "opm", "Sales ₹cr", "OPM %", "Yearly sales and operating margin"), use_container_width=True)
                b_c.plotly_chart(_lines(A, {"roce": "ROCE %", "roe": "ROE %", "cash_conv_3y": "Cash conversion (3-yr) %"},
                                        "Yearly returns and cash conversion"), use_container_width=True)
                if any(c in A and A[c].notna().any() for c in ("ccc_days", "inventory_days", "debtor_days")):
                    st.plotly_chart(_lines(A, {"inventory_days": "Inventory days", "debtor_days": "Debtor days", "payable_days": "Payable days",
                                               "ccc_days": "Cash conversion cycle"}, "Yearly working-capital days"), use_container_width=True)
            if not Q.empty:
                a_c, b_c = st.columns(2)
                a_c.plotly_chart(_bars(Q, "sales", "opm" if Q["opm"].notna().any() else "npm", "Sales ₹cr",
                                       "OPM %" if Q["opm"].notna().any() else "Net margin %", "Quarterly sales and margin"), use_container_width=True)
                b_c.plotly_chart(_lines(Q, {"promoters": "Promoters %", "fii": "FII %", "dii": "DII %"}, "Ownership by quarter"),
                                 use_container_width=True)
            with st.expander("Yearly and quarterly raw tables"):
                st.dataframe(sr.annual_view(R["annual"]), use_container_width=True)
                st.dataframe(sr.quarterly_view(R["quarterly"]), use_container_width=True)
            missing = [x for x, ok in (("inventory / debtor / working-capital days", tr["has_wc_days"] or tr["financial"]),
                                       ("quarterly operating margin", tr["has_q_opm"])) if not ok]
            if missing:
                st.caption("Not on file yet: " + " and ".join(missing) + ". Collected on the next weekly Screener refresh.")

    # ================================================================= TAB 2
    with tab2:
        st.markdown(f"#### Best Potential Play: **{s2['play_label']}**")
        getattr(st, R["verdict"]["tone"])(
            f"**Strategy Fit:** {s2['strategy_fit']} · **Funnel:** {R['verdict']['tag']} — {R['verdict']['why']}"
        )
        p1, p2 = st.columns(2)
        with p1:
            st.markdown(f"- **Exact Entry Trigger:** {s2['entry_trigger']}")
            st.markdown(f"- **Position Sizing:** {s2['sizing']}")
        with p2:
            st.markdown(f"- **Macro Scaling Condition:** {s2['macro_scaling']}")
            st.markdown(f"- **ATR Gap Guard:** `{s2['gap_guard_pct']:.1f}%` (max `5%` or `1.5× ATR%` — never chase gap-ups beyond this cap)")

        if s1["council"].get("playbooks"):
            st.markdown("##### Split Mandate Playbooks (Momentum · Macro-Hybrid · Core GARP)")
            pb_df = pd.DataFrame(s1["council"]["playbooks"]).rename(columns={
                "mandate": "Mandate", "action_today": "Action Today", "triggers": "Triggers / Ladder",
                "stop_rule": "Stop & Invalidation", "payoff_anchor": "Payoff Anchor",
            })
            st.dataframe(pb_df, hide_index=True, use_container_width=True)

        st.markdown("#### Trend, Relative Strength & Forensics v6 Chart")
        m = st.columns(6)
        for col, (k, x) in zip(m, tech["ret"].items()):
            col.metric(k.upper(), f"{f(x, '{:+.1f}')}%")
        m[5].metric("From 52w high", f"{f(tech['dist_52w'], '{:.0f}')}%")
        stage_lbl = {1: "1 · base", 2: "2 · advancing", 3: "3 · topping", 4: "4 · declining"}.get(
            int(tech["stage"]) if pd.notna(tech["stage"]) else 0, "—")
        st.markdown(
            f"- **Chart stage** {stage_lbl}; price vs 50-day ₹{f(tech['ma50'], '{:,.0f}')} / 200-day ₹{f(tech['ma200'], '{:,.0f}')}\n"
            f"- **Trend Scanner** {tech['scanner']} · trend score {f(tech['trend_score'], '{:.0f}')} · 3-month RS {f(tech['rs_3m'], '{:+.1f}')}\n"
            f"- **Technicals** {p['action']} (state: {p['state']}; overhead supply: {p['supply']}) · RSI {f(tech['rsi'], '{:.0f}')} · ADX {f(tech['adx'], '{:.0f}')}\n"
            f"- **SIMBA** Ghoomega {tech['g_bits'].count('1')}/7 · Machayega {tech['m_bits'].count('1')}/5 · timeframes aligned {f(tech['mtf'], '{:.0f}')}/3"
            + (f" · caution level {f(tech['caution'], '{:.0f}')}" if pd.notna(tech["caution"]) and tech["caution"] > 0 else "")
        )
        _chart_analysis(t)

    # ================================================================= TAB 3
    with tab3:
        st.markdown("#### Exact Stoploss & Zero-Collision Risk Architecture")
        k = st.columns(4)
        k[0].metric("Entry Reference", f"₹{s3['entry_ref']:,.1f}")
        k[1].metric("Hard Technical Stop", f"₹{s3['hard_stop']:,.1f}", f"-{s3['risk_pct']:.1f}%", delta_color="inverse")
        k[2].metric("14D ATR", f"₹{s3['atr']:,.1f}", f"{s3['atr_pct']:.1f}% of CMP", delta_color="off")
        k[3].metric("Stop Buffer", f"{(s3['entry_ref'] - s3['hard_stop']) / max(s3['atr'], 1e-6):.1f}× ATR",
                    "Zero-collision OK" if (s3["entry_ref"] - s3["hard_stop"]) >= 1.49 * s3["atr"] else "Tight", delta_color="off")

        st.markdown(f"- **Stop Basis:** {s3['stop_basis']}")
        if s3.get("stop_collision_note"):
            st.warning(f"🛡️ **Zero-Collision ATR Guard:** {s3['stop_collision_note']}")
        st.markdown(f"- {s3['v3_exit_rule']}")
        st.markdown(f"- {s3['fundamental_invalidation']}")

        st.markdown("#### Tiered Targets & Risk:Reward Ratios")
        tgt_df = pd.DataFrame(s3["targets"]).rename(columns={
            "tier": "Target Tier", "price": "Target (₹)", "upside": "Upside vs Entry",
            "rr": "R:R Ratio", "basis": "Anchor / Quality Caveat",
        })
        st.dataframe(tgt_df, hide_index=True, use_container_width=True)

        st.markdown("#### Valuation v4.1 Snapshot & Funnel Reference")
        if v and v.get("status") == "OK":
            m = st.columns(5)
            m[0].metric("Low (P10)", f"₹{f(v['p10'], '{:,.0f}')}")
            m[1].metric("Mid (P50)", f"₹{f(v['p50'], '{:,.0f}')}", f"{(float(v['p50']) / R['price'] - 1) * 100:+.0f}% vs price")
            m[2].metric("High (P90)", f"₹{f(v['p90'], '{:,.0f}')}")
            m[3].metric("Price percentile", f(v["cmp_pct"], "{:.0f}"))
            m[4].metric("Rating", str(v.get("rating") or "—").split(" (")[0])
            st.caption(f"Confidence {v.get('confidence')}; quality {v.get('q_grade')}. {v.get('q_note') or ''} "
                       f"Valued {str(v.get('as_of'))[:10]}. Full workings: **Technicals → Valuation**.")
        else:
            st.info(f"The valuation model does not cover this stock ({(v or {}).get('status', 'no row')}"
                    + (f": {v['reason']}" if v and isinstance(v.get("reason"), str) and v["reason"] else "") + ").")

    # ================================================================= TAB 4
    with tab4:
        st.markdown("#### 12–24 Month Future Business Directions (Scenario Tree)")
        sc_cols = st.columns(3)
        tones = ("success", "info", "error")
        for col, p_obj, tone in zip(sc_cols, s4["paths"], tones):
            with col:
                with st.container(border=True):
                    getattr(st, tone)(f"**{p_obj['name']}**\n\n`{p_obj['target_zone']}`")
                    st.markdown(p_obj["catalyst"])
                    st.markdown("**Early Proof / Invalidation KPIs:**")
                    for kpi in p_obj["early_kpis"]:
                        st.markdown(f"- {kpi}")

        st.markdown("#### Quarterly Monitoring Scorecard (Next 2 Quarters)")
        st.dataframe(pd.DataFrame(s4["scorecard"]), hide_index=True, use_container_width=True)

        if s4.get("diligence_questions"):
            st.markdown("##### External / Concall Diligence Checklist (Not in Dashboard Numbers)")
            for dq in s4["diligence_questions"]:
                st.markdown(f"- {dq}")

    st.caption("Built strictly from stored Nifty Dashboard telemetry (NSE OHLCV, weekly Screener fundamentals, Forensics v6, "
               "Valuation v4.1, V3-Lean, Agreement, SIMBA, and 3-Expert Council). Not investment advice.")
