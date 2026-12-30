"""Unit & integration tests for Phase 1 (agent_tools + MCP server) and Phase 2 (Ask Desk AI)."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from utils import agent_tools as at
from utils import llm_client


def test_all_eight_agent_tools_return_strict_json():
    """Verify all 8 deterministic read-only tools execute cleanly on live EOD caches with zero NaN/Inf."""
    r1 = at.screen_stocks(stage=2, earnings_inflection=True, setup="breakout_or_50dma_bounce", sector_state="CLEAN", limit=10)
    assert r1["matched_count"] >= 1
    assert len(r1["results"]) >= 1
    for row in r1["results"]:
        assert row["stage"] == 2
        assert row["v3_sector_state"] in ("CLEAN_STAGE2", "START_v3")

    r2 = at.get_stock_dossier(r1["results"][0]["symbol"])
    assert "price_and_trend" in r2 and "fundamentals_pit" in r2 and "model_books" in r2

    r3 = at.get_market_regime()
    assert "dual_max_alpha" in r3 and "g4c_v3_cycle_shield" in r3

    r4 = at.get_model_books("all")
    assert "g4c_shielded" in r4 and "tf_max_alpha" in r4 and "v3_lean" in r4

    r5 = at.get_sub_industry_cycle(state="CLEAN", top_n=10)
    assert r5["matched_sectors"] >= 1

    r6 = at.get_scans_and_breakouts(scan_type="all", limit=5)
    assert isinstance(r6, dict) and len(r6) >= 1

    r7 = at.audit_portfolio(["ACUTAAS", "MANORAMA", "AXISCADES", "LAURUSLABS"])
    assert r7["audited_count"] >= 3
    assert "portfolio_health_summary" in r7

    r8 = at.get_journal_insights()
    assert isinstance(r8, dict)

    # Multibagger MCP tool & enrichments
    r_mb_all = at.get_multibagger_screen(pattern="all", limit=5)
    assert r_mb_all["counts"]["steady"] >= 1 and len(r_mb_all["results"]) >= 1
    assert "live_record_summary" in r_mb_all
    r_mb_cs = at.get_multibagger_screen(pattern="cash_snap", limit=5)
    assert r_mb_cs["pattern_filter"] == "cash_snap" and isinstance(r_mb_cs["results"], list)
    r_mb_syms = at.get_multibagger_screen(symbols=["AARTIDRUGS", "CHALET", "TDPOWERSYS"])
    assert r_mb_syms["matched_count"] == 3 and r_mb_syms["not_found"] == []
    r_scans_mb = at.get_scans_and_breakouts(scan_type="multibagger", limit=5)
    assert "multibagger" in r_scans_mb and "results" in r_scans_mb["multibagger"]
    r_dos_mb = at.get_stock_dossier("AARTIDRUGS")
    assert r_dos_mb["multibagger_and_price_needs"]["available"] is True
    r_aud_mb = at.audit_portfolio(["AARTIDRUGS", "CHALET", "TDPOWERSYS"])
    assert r_aud_mb["portfolio_health_summary"]["multibagger_steady"] >= 1
    assert r_aud_mb["portfolio_health_summary"]["multibagger_hidden"] >= 1
    assert "multibagger_patterns" in r_aud_mb["holdings_audit"][0]
    assert "need_5y_cagr_pct" in r_aud_mb["holdings_audit"][0]

    # Strict RFC-8259 JSON check (rejects NaN / Infinity)
    for obj in (r1, r2, r3, r4, r5, r6, r7, r8, r_mb_all, r_mb_cs, r_mb_syms, r_scans_mb, r_dos_mb, r_aud_mb):
        json.dumps(obj, allow_nan=False)


def test_dispatch_tool_filters_unknown_args_and_handles_invalid_name():
    res = at.dispatch_tool("get_market_regime", {"bogus_param": 123})
    assert "dual_max_alpha" in res
    err = at.dispatch_tool("nonexistent_tool", {})
    assert "error" in err


def test_mcp_server_registers_8_tools_and_enforces_bearer_auth():
    import dashboard_mcp

    mcp = dashboard_mcp.build_mcp_server(root=".")
    tools = asyncio.run(mcp.list_tools())
    names = {t.name for t in tools}
    expected = {
        "screen_stocks",
        "get_stock_dossier",
        "get_market_regime",
        "get_model_books",
        "get_sub_industry_cycle",
        "get_scans_and_breakouts",
        "audit_portfolio",
        "get_journal_insights",
        "get_multibagger_screen",
    }
    assert expected.issubset(names)
    assert "get_multibagger_screen" in at._DISPATCH_MAP

    # Verify ASGI /health (200) and Bearer auth enforcement on /mcp (401 without token)
    app = dashboard_mcp.build_http_app(root=".", auth_token="super-secret-test-token")

    async def _call(method: str, path: str, headers: list[tuple[bytes, bytes]]):
        sent = []

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(msg):
            sent.append(msg)

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": method,
            "scheme": "http",
            "path": path,
            "raw_path": path.encode("ascii"),
            "query_string": b"",
            "headers": headers,
        }
        await app(scope, receive, send)
        status = next(m["status"] for m in sent if m["type"] == "http.response.start")
        body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
        return status, body

    st_h, body_h = asyncio.run(_call("GET", "/health", []))
    assert st_h == 200
    payload_h = json.loads(body_h.decode("utf-8"))
    assert payload_h["status"] == "ok" and payload_h["tools"] >= 8

    st_unauth, _ = asyncio.run(_call("POST", "/mcp", []))
    assert st_unauth == 401

    st_wrong, _ = asyncio.run(_call("POST", "/mcp", [(b"authorization", b"Bearer wrong-token")]))
    assert st_wrong == 401

    st_wrong_path, _ = asyncio.run(_call("POST", "/s/wrong-token/mcp", []))
    assert st_wrong_path == 401


def test_chat_with_tools_executes_tool_loop(monkeypatch):
    """Verify llm_client.chat_with_tools runs tool_calls through dispatch_fn and synthesizes final reply."""
    calls_made = []

    class _FakeCompletions:
        def create(self, **kwargs):
            calls_made.append(kwargs)
            if len(calls_made) == 1:
                tc = SimpleNamespace(
                    id="call_1",
                    function=SimpleNamespace(name="get_market_regime", arguments="{}"),
                )
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[tc]))])
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="Live breadth is NARROW_QUALITY.", tool_calls=[]))]
            )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    monkeypatch.setattr(llm_client, "resolve", lambda *a, **k: llm_client.Endpoint("mock", "mock-m", "http://localhost", "k"))
    monkeypatch.setattr(llm_client, "_client", lambda ep: fake_client)

    out = llm_client.chat_with_tools(
        [{"role": "user", "content": "What is today's regime?"}],
        tools=at.OPENAI_TOOLS_SCHEMA,
        dispatch_fn=lambda n, a: at.dispatch_tool(n, a, root="."),
    )
    assert "NARROW_QUALITY" in out["reply"]
    assert len(out["tool_traces"]) == 1
    assert out["tool_traces"][0]["name"] == "get_market_regime"


def test_ask_ai_view_renders_cleanly_in_apptest_and_wired_in_main():
    from streamlit.testing.v1 import AppTest

    with open("main.py", "r", encoding="utf-8") as fh:
        main_src = fh.read()
    assert "🤖 Ask Desk AI" in main_src
    assert "views.ask_ai" in main_src

    at_app = AppTest.from_string("from views.ask_ai import render\nrender()\n", default_timeout=30)
    at_app.run()
    assert not at_app.exception, f"views.ask_ai raised: {[str(e.value) for e in at_app.exception]}"
    assert len(at_app.metric) >= 3
