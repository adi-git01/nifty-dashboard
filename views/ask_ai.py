"""Built-in Streamlit Desk AI Chat (`views/ask_ai.py`) powered by shared `utils/agent_tools.py`."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from utils import agent_tools as at
from utils import llm_client
from utils.ui_components import page_header

SYSTEM_PROMPT = """You are the Nifty Dashboard Quantitative Research Copilot for an Indian NSE equity investor.
You have 12 strictly deterministic, read-only tools backed by live EOD market caches:
- screen_stocks: filter NSE stocks by Stage (1-4), PIT Earnings Inflection, G4c/TF/V3-Lean eligibility, chart setups ('50dma_bounce', 'near_breakout', 'fresh_breakout', 'vcp_dryup', 'breakout_or_50dma_bounce'), DMA distances, V3-Cycle sector state ('CLEAN', 'TOP5', 'START_v3', 'HARD_EXIT'), liquidity, growth, and /100 Stock Score (sort_by='stock_score', min_stock_score, hide_veto).
- get_stock_dossier: complete cross-engine dossier for one ticker.
- get_market_regime: Dual-MaxAlpha breadth (b200 & V3-Lean/TF split), G4c V3-Cycle Continuous Throttle & rot_6m, India VIX, Top-5 & HARD_EXIT sectors.
- get_model_books: live holdings, NAV, queues, and top-15 candidates for G4c Shielded, TF-MaxAlpha, V3-Lean, V3-Cycle, OptComp-V22.
- get_sub_industry_cycle: Clean56 sector states, breadth, RS, EW4 rank, and leaders.
- get_scans_and_breakouts: Breakouts, Consensus Agreement, Earnings Inflection, SIMBA VCP.
- audit_portfolio: grade any list of NSE tickers against Stage-2, 50/200-DMA, EI, V3-Cycle HARD_EXIT, and G4c.
- get_journal_insights: closed trade journal stats.
- get_pattern_analogs: active statistical situations, Own-Stock past matches vs Peer Stocks in same setup, PIT earnings & flows.
- get_winner_radar: Tight Spring Coil (VolComp), Sleeping-Sector #1 Leader, Big Delivery Jump (Ignition), Climax/Retail Crowding flags.
- get_stock_story: 3-6 month phase-by-phase story, ≥1.8× institutional anchor bars, 12-session delivery/coil tape & invalidation rules.
- get_technical_cockpit: reconciled Verdict, 4-Level Execution Ladder (Trigger, Pullback, Swing Stop, Disaster GTT), Position Sizer & Valuation v5 summary.

STRICT RULES:
1. ALWAYS call the appropriate deterministic tool(s) BEFORE answering. Never invent prices, DMA distances, earnings growth, or ranks from memory.
2. When the user asks for stock ideas (e.g., "Stage 2 earnings inflection bouncing off 50-DMA" or "about to breakout"), call `screen_stocks` with exact parameters, and optionally `get_market_regime` if macro context helps.
3. Highlight the top verified picks in a crisp, scannable Markdown table with exact numbers from tool outputs, call out any `HARD_EXIT` sector risks or extended distance from 50-DMA, and note the `as_of` EOD date.
4. Keep replies tight, high-signal, and actionable — no fluff or generic disclaimers.
"""

QUICK_PROMPTS = [
    ("🎯 50-DMA Bounce + EI", "Find Stage 2 earnings inflection stocks bouncing off their 50-DMA in clean V3-Cycle sectors (min ₹5 Cr turnover). Show exact distance to 50-DMA, PAT YoY, and stop/setup tags."),
    ("🚀 About to Breakout + EI", "Find Stage 2 earnings inflection stocks about to breakout or in a tight VCP/dryup near 52-week highs in clean sectors."),
    ("🧭 Live Regime & Throttle", "Give me today's unified market regime: Dual-MaxAlpha breadth split, G4c V3-Cycle throttle, rot_6m, VIX, Top-5 sectors, and sectors in HARD_EXIT."),
    ("🏆 G4c vs TF-MaxAlpha", "Compare live G4c Shielded vs TF-MaxAlpha Full Throttle books — holdings, throttle, and Top-10 ranked candidates."),
    ("🔄 Top-5 Sectors & Leaders", "Show the Top-5 V3-Cycle sub-industries right now and highlight their strongest Stage-2 earnings inflection leaders."),
]


def _render_trace_tables(traces: list[dict], key_prefix: str) -> None:
    """Surface clean interactive DataFrames for tabular tool results right beneath the AI response."""
    for idx, tr in enumerate(traces):
        res = tr.get("result") or {}
        name = tr.get("name", "")
        rows = None
        label = ""
        if name == "screen_stocks" and res.get("results"):
            rows = res["results"]
            label = f"📊 Verified Screener Matches ({res.get('returned_count', len(rows))} of {res.get('matched_count', len(rows))} · as of {res.get('as_of', '')})"
        elif name == "audit_portfolio" and res.get("holdings_audit"):
            rows = res["holdings_audit"]
            label = f"🩺 Verified Portfolio Audit ({len(rows)} stocks · as of {res.get('as_of', '')})"
        elif name == "get_sub_industry_cycle" and res.get("sectors"):
            rows = res["sectors"]
            label = f"🔄 V3-Cycle Sub-Industry Pulse ({len(rows)} sectors)"

        if rows:
            df_t = pd.DataFrame(rows)
            if "setup_tags" in df_t.columns:
                df_t["setup_tags"] = df_t["setup_tags"].apply(lambda x: ", ".join(x) if isinstance(x, list) else str(x or ""))
            pref = [c for c in (
                "symbol", "audit_grade", "industry", "v3_sector_state", "close", "dist_50dma_pct",
                "dist_52wh_pct", "rs_3m", "ei_grade", "sales_yoy_pct", "pat_yoy_pct", "roce_pct",
                "g4c_rank", "fx_action", "setup_tags",
                "v3_rank", "v3_state", "b50", "b200", "rs_63", "v3_ew4_score",
            ) if c in df_t.columns]
            st.caption(label)
            st.dataframe(
                df_t[pref] if pref else df_t,
                hide_index=True,
                use_container_width=True,
                height=min(len(df_t) * 35 + 42, 360),
                key=f"{key_prefix}_tbl_{idx}",
            )


def _render_local_quick_screener() -> None:
    """Zero-API-key fallback deterministic screener backed by the exact same `agent_tools.screen_stocks`."""
    with st.expander("⚡ Instant Local Tool Screener (Works Even Without an LLM API Key)", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        setup_choice = c1.selectbox(
            "Chart Setup",
            ["breakout_or_50dma_bounce", "50dma_bounce", "near_breakout", "fresh_breakout", "vcp_dryup", "any"],
            key="ask_ai_loc_setup",
        )
        sec_choice = c2.selectbox("V3-Cycle Sector", ["CLEAN", "TOP5", "START_v3", "ANY"], key="ask_ai_loc_sec")
        ei_only = c3.checkbox("Earnings Inflection Only", value=True, key="ask_ai_loc_ei")
        min_turn = c4.number_input("Min Turnover (₹ Cr/d)", min_value=1.0, max_value=100.0, value=5.0, step=1.0, key="ask_ai_loc_turn")

        res = at.screen_stocks(
            stage=2,
            earnings_inflection=ei_only,
            setup=None if setup_choice == "any" else setup_choice,
            sector_state=None if sec_choice == "ANY" else sec_choice,
            min_turn_cr=float(min_turn),
            limit=20,
        )
        rows = res.get("results") or []
        if rows:
            df_l = pd.DataFrame(rows)
            df_l["setup_tags"] = df_l["setup_tags"].apply(lambda x: ", ".join(x) if isinstance(x, list) else "")
            cols = [c for c in ("symbol", "industry", "v3_sector_state", "close", "dist_50dma_pct", "dist_52wh_pct", "rs_3m", "ei_grade", "sales_yoy_pct", "pat_yoy_pct", "roce_pct", "g4c_rank", "setup_tags") if c in df_l.columns]
            st.caption(f"Matched **{res.get('matched_count', 0)}** stocks (showing top {len(rows)} as of `{res.get('as_of', '')}`)")
            st.dataframe(df_l[cols], hide_index=True, use_container_width=True, key="ask_ai_local_df")
        else:
            st.info("No stocks matched those exact criteria today. Try relaxing sector state to ANY or lowering Min Turnover.")


def render(df: pd.DataFrame | None = None) -> None:
    st.markdown(
        page_header(
            "🤖 Ask Desk AI",
            "Query every dashboard engine in plain English — deterministic Stage-2, Earnings Inflection, 50-DMA Bounce, Breakouts, V3-Cycle & G4c tools",
        ),
        unsafe_allow_html=True,
    )

    # Top status bar + Live OpenCode Model Picker
    from utils import expert_council as ec
    reg = at.get_market_regime()
    dual = reg.get("dual_max_alpha") or {}
    g4 = reg.get("g4c_v3_cycle_shield") or {}

    prov_keys = ["opencode_go", "opencode", "deepseek", "custom"]
    try:
        _def_ep = llm_client.resolve("judgment")
        _def_prov = _def_ep.provider if _def_ep.provider in prov_keys else "opencode_go"
        _def_model = _def_ep.model
    except Exception:
        _def_prov = "opencode_go"
        _def_model = ec.LLM_PROVIDERS["opencode_go"]["default_model"]

    if "ask_ai_prov" not in st.session_state or st.session_state["ask_ai_prov"] not in prov_keys:
        st.session_state["ask_ai_prov"] = _def_prov

    mc1, mc2, mc3 = st.columns([1.3, 2.0, 0.9])
    sel_prov = mc1.selectbox(
        "LLM Provider",
        prov_keys,
        key="ask_ai_prov",
        format_func=lambda k: ec.LLM_PROVIDERS[k]["label"],
    )
    pspec = ec.LLM_PROVIDERS[sel_prov]
    live_k = f"sr_live_models_{sel_prov}"
    auto_live = ec.get_live_models(sel_prov) if sel_prov in ("opencode_go", "opencode") else list(pspec["models"])
    merged_models = list(dict.fromkeys(
        list(st.session_state.get(live_k) or []) + auto_live + list(pspec["models"])
    ))
    m_key = f"ask_ai_model_{sel_prov}"
    if m_key not in st.session_state and _def_prov == sel_prov and _def_model in merged_models:
        st.session_state[m_key] = _def_model
    picked_m = mc2.selectbox("OpenCode / LLM Model", merged_models + ["Custom model…"], key=m_key)
    if picked_m == "Custom model…":
        _raw_cm = mc2.text_input("Custom model ID", value=pspec["default_model"], key=f"ask_ai_custom_m_{sel_prov}").strip()
        sel_model = ec.normalize_model_id(_raw_cm) or pspec["default_model"]
    else:
        sel_model = picked_m
    mc3.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
    if mc3.button("🔄 Fetch Live", key=f"ask_ai_fetch_{sel_prov}", use_container_width=True, help="Refresh live model list from OpenCode"):
        try:
            _lids = ec.get_live_models(sel_prov, force_refresh=True)
            if _lids:
                st.session_state[live_k] = _lids
                st.toast(f"Loaded {len(_lids)} live models from {pspec['label']}", icon="✅")
                st.rerun()
            else:
                st.warning("Endpoint returned an empty model list.")
        except Exception as _fe:
            st.warning(f"Could not fetch live models: {_fe}")

    # Check connectivity for selected provider
    try:
        _ep_chk = llm_client.resolve("judgment", model=sel_model, provider=sel_prov)
        llm_ok = bool((_ep_chk.api_key and _ep_chk.api_key != "not-needed") or "localhost" in _ep_chk.base_url)
    except Exception:
        llm_ok = False

    s1, s2, s3, s4 = st.columns([1.6, 1.0, 1.0, 0.8])
    s1.metric("LLM Engine", "🟢 Connected" if llm_ok else "🟡 Local-Only", f"{sel_model} via {sel_prov}"[:48], delta_color="off")
    s2.metric("Dual-MaxAlpha", f"{dual.get('v3_lean_pct', 25)}% V3L / {dual.get('tf_max_alpha_pct', 75)}% TF", f"b200 = {dual.get('b200_pct', 0)}%", delta_color="off")
    s3.metric("G4c V3-Cycle Shield", f"{g4.get('throttle_pct', 50):.0f}% Throttle", str(g4.get("regime", "NORMAL")), delta_color="off")
    with s4:
        st.write("")
        if st.button("🗑️ Clear Chat", use_container_width=True, key="ask_ai_clear"):
            st.session_state["ask_ai_messages"] = []
            st.rerun()

    if not llm_ok:
        st.warning(
            "**No LLM API key configured in Streamlit Secrets yet** (`OPENCODE_GO_API_KEY` / `[llm]` block). "
            "You can still use the **Instant Local Tool Screener** below right now, or connect any external LLM via `dashboard_mcp.py`."
        )

    _render_local_quick_screener()

    # 1-Click Starter Prompt Buttons
    st.markdown("##### ⚡ Quick Research Prompts")
    qcols = st.columns(len(QUICK_PROMPTS))
    queued_prompt = None
    for idx, (lbl, prompt_txt) in enumerate(QUICK_PROMPTS):
        if qcols[idx].button(lbl, use_container_width=True, key=f"ask_ai_qp_{idx}"):
            queued_prompt = prompt_txt

    if "ask_ai_messages" not in st.session_state:
        st.session_state["ask_ai_messages"] = []

    # Render conversation history
    for m_idx, msg in enumerate(st.session_state["ask_ai_messages"]):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            traces = msg.get("traces") or []
            if traces:
                _render_trace_tables(traces, key_prefix=f"hist_{m_idx}")
                with st.expander(f"🔧 Verified Tool Calls ({len(traces)}) · {msg.get('meta', '')}", expanded=False):
                    for t in traces:
                        st.markdown(f"**`{t['name']}`** `{t['arguments']}`")
                        st.json(t["result"])

    # Chat input
    user_input = st.chat_input(
        "Ask anything: e.g. 'Stage 2 earnings inflection stocks bouncing off 50-DMA or about to breakout'",
        key="ask_ai_chat_input",
    )
    active_query = queued_prompt or user_input

    if active_query:
        st.session_state["ask_ai_messages"].append({"role": "user", "content": active_query})
        with st.chat_message("user"):
            st.markdown(active_query)

        with st.chat_message("assistant"):
            if not llm_ok:
                # Deterministic smart fallback even without LLM key
                res = at.screen_stocks(stage=2, earnings_inflection=True, setup="breakout_or_50dma_bounce", sector_state="CLEAN", limit=12)
                fallback_msg = (
                    "LLM API key is not configured, so I ran the deterministic **`screen_stocks(stage=2, earnings_inflection=True, setup='breakout_or_50dma_bounce', sector_state='CLEAN')`** tool directly. "
                    f"Found **{res.get('matched_count', 0)}** matching NSE stocks as of `{res.get('as_of', '')}`:"
                )
                traces = [{"name": "screen_stocks", "arguments": {"stage": 2, "earnings_inflection": True, "setup": "breakout_or_50dma_bounce", "sector_state": "CLEAN"}, "result": res}]
                st.markdown(fallback_msg)
                _render_trace_tables(traces, key_prefix="live_fb")
                st.session_state["ask_ai_messages"].append({"role": "assistant", "content": fallback_msg, "traces": traces, "meta": "Deterministic Fallback"})
            else:
                with st.spinner("Running deterministic dashboard tools & synthesizing..."):
                    try:
                        # Keep last 8 turns of conversation for compact context
                        hist = [
                            {"role": m["role"], "content": m["content"]}
                            for m in st.session_state["ask_ai_messages"][-8:]
                        ]
                        out = llm_client.chat_with_tools(
                            hist,
                            tools=at.OPENAI_TOOLS_SCHEMA,
                            dispatch_fn=lambda n, a: at.dispatch_tool(n, a, root="."),
                            role="judgment",
                            model=sel_model,
                            provider=sel_prov,
                            system=SYSTEM_PROMPT,
                            max_rounds=4,
                        )
                        reply = out["reply"] or "Done."
                        traces = out.get("tool_traces") or []
                        meta = f"{out.get('model', '')} via {out.get('provider', '')}"
                        st.markdown(reply)
                        if traces:
                            _render_trace_tables(traces, key_prefix=f"live_{len(st.session_state['ask_ai_messages'])}")
                            with st.expander(f"🔧 Verified Tool Calls ({len(traces)}) · {meta}", expanded=False):
                                for t in traces:
                                    st.markdown(f"**`{t['name']}`** `{t['arguments']}`")
                                    st.json(t["result"])
                        st.session_state["ask_ai_messages"].append({
                            "role": "assistant",
                            "content": reply,
                            "traces": traces,
                            "meta": meta,
                        })
                    except Exception as exc:
                        err_txt = f"Desk AI call failed: `{type(exc).__name__}: {exc}`"
                        st.error(err_txt)
                        st.session_state["ask_ai_messages"].append({"role": "assistant", "content": err_txt, "traces": []})

    with st.expander("🔌 Connect Any External LLM (Claude / ChatGPT / Antigravity / OpenCode) via MCP", expanded=False):
        st.markdown(
            "All 12 deterministic tools above are also exposed via **`dashboard_mcp.py`** (FastMCP Streamable HTTP + stdio). "
            "Deploy on your Oracle Cloud Always Free Ubuntu VM in 1 command:\n"
            "```bash\n"
            "curl -fsSL https://raw.githubusercontent.com/adi-git01/nifty-dashboard/main/deploy/mcp-server/setup.sh | sudo bash\n"
            "```\n"
            "See `deploy/mcp-server/README.md` for full client configs and Cloudflare HTTPS Tunnel setup."
        )
