"""
Nifty Dashboard Read-Only MCP Server (`mcp_server.py`)
======================================================
Exposes all 12 deterministic dashboard tools from `utils/agent_tools.py` over the
Model Context Protocol (MCP) for ANY MCP-capable LLM client:
  - Antigravity / Claude Desktop / Claude Mobile / ChatGPT / Cursor / OpenCode

Transports:
  1. Local stdio (desktop / local agent):
       python mcp_server.py --transport stdio
  2. Remote Streamable HTTP (Oracle Cloud Always Free VM + Cloudflare Tunnel / Caddy):
       MCP_AUTH_TOKEN=<secret> python mcp_server.py --transport streamable-http --host 127.0.0.1 --port 8765

Strictly read-only: zero broker credentials, zero order execution, zero mutation.
Data refreshes automatically whenever `git pull --ff-only` updates `data/` (mtime-cached).
"""
from __future__ import annotations

import argparse
import hmac
import json
import os
import sys
from typing import List, Optional

# Ensure repo root is importable regardless of working directory
REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from utils import agent_tools as at


def build_mcp_server(root: str = REPO_ROOT):
    """Create and configure the MCP server (supports both mcp 2.x MCPServer and mcp 1.x FastMCP)."""
    instructions = (
        "Read-only NSE equity intelligence & systematic model portfolio tools from Nifty Dashboard "
        "(TF-MaxAlpha, G4c V3-Cycle Shielded, Dual-MaxAlpha, V3-Lean, V3-Cycle Clean56, SIMBA, "
        "Breakout Radar, PIT Earnings Inflection, and Valuation). Always call the deterministic "
        "tools rather than guessing prices, DMAs, ranks, or earnings figures."
    )
    try:
        from mcp.server.mcpserver import MCPServer
        mcp = MCPServer(name="nifty-dashboard", instructions=instructions)
    except ImportError:
        try:
            from mcp.server.fastmcp import FastMCP
            mcp = FastMCP(name="nifty-dashboard", instructions=instructions, stateless_http=True, json_response=True)
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "The `mcp` Python package is required to run dashboard_mcp.py. "
                "Install it with: pip install 'mcp>=1.6.0' uvicorn"
            ) from exc

    @mcp.tool()
    def screen_stocks(
        stage: Optional[int] = None,
        earnings_inflection: bool = False,
        include_unlagged_grade_b: bool = False,
        min_ei_grade: Optional[str] = None,
        book_eligible: Optional[str] = None,
        setup: Optional[str] = None,
        dist_50dma_min: Optional[float] = None,
        dist_50dma_max: Optional[float] = None,
        dist_200dma_min: Optional[float] = None,
        dist_200dma_max: Optional[float] = None,
        max_dist_52wh_pct: Optional[float] = None,
        sector_state: Optional[str] = None,
        industry: Optional[str] = None,
        min_turn_cr: float = 5.0,
        min_rs_3m: Optional[float] = None,
        min_sales_yoy: Optional[float] = None,
        min_pat_yoy: Optional[float] = None,
        min_roce: Optional[float] = None,
        min_stock_score: Optional[int] = None,
        hide_veto: bool = False,
        sort_by: str = "composite",
        limit: int = 15,
    ) -> dict:
        """Screen NSE stocks by Weinstein Stage (1-4), strict +92d PIT Earnings Inflection (optional unlagged Grade B),
        G4c/TF/V3-Lean eligibility, chart setups ('50dma_bounce', 'near_breakout', 'fresh_breakout', 'vcp_dryup',
        'breakout_or_50dma_bounce'), exact DMA distances, V3-Cycle sector state ('CLEAN', 'TOP5', 'START_v3', 'HARD_EXIT'),
        liquidity, and growth."""
        return at.screen_stocks(
            stage=stage,
            earnings_inflection=earnings_inflection,
            include_unlagged_grade_b=include_unlagged_grade_b,
            min_ei_grade=min_ei_grade,
            book_eligible=book_eligible,
            setup=setup,
            dist_50dma_min=dist_50dma_min,
            dist_50dma_max=dist_50dma_max,
            dist_200dma_min=dist_200dma_min,
            dist_200dma_max=dist_200dma_max,
            max_dist_52wh_pct=max_dist_52wh_pct,
            sector_state=sector_state,
            industry=industry,
            min_turn_cr=min_turn_cr,
            min_rs_3m=min_rs_3m,
            min_sales_yoy=min_sales_yoy,
            min_pat_yoy=min_pat_yoy,
            min_roce=min_roce,
            min_stock_score=min_stock_score,
            hide_veto=hide_veto,
            sort_by=sort_by,
            limit=limit,
            root=root,
        )

    @mcp.tool()
    def get_stock_dossier(symbol: str) -> dict:
        """Get full cross-engine telemetry for a single NSE stock (price/MAs/stage/SIMBA, technicals/stops,
        PIT annual & quarterly fundamentals, valuation, V3-Cycle sector state, model book ranks, recent breakouts)."""
        return at.get_stock_dossier(symbol=symbol, root=root)

    @mcp.tool()
    def get_market_regime() -> dict:
        """Get live unified macro regime: Dual-MaxAlpha breadth (b200 & V3-Lean/TF split), G4c V3-Cycle
        Continuous Throttle & rot_6m, V3-Lean India VIX, Market Mood, Top-5 & HARD_EXIT sub-industries."""
        return at.get_market_regime(root=root)

    @mcp.tool()
    def get_model_books(book: str = "all") -> dict:
        """Inspect live NAV, holdings, next-open queues, and top-15 candidates for model books:
        'all', 'g4c', 'tf_max_alpha', 'v3_lean', 'v3_cycle', 'optcomp_v22', 'wfv3_nextgen', 'simba_v2', 'simba_v1', or 'simba'."""
        return at.get_model_books(book=book, root=root)

    @mcp.tool()
    def get_sub_industry_cycle(
        industry: Optional[str] = None,
        state: Optional[str] = None,
        top_n: int = 20,
    ) -> dict:
        """Inspect V3_A Clean56 sub-industry cycle states (CLEAN_STAGE2, START_v3, SOFT_TRIM_50%, HARD_EXIT),
        breadth, 3M RS, EW4 rank, and top liquid leaders inside a matching sub-industry."""
        return at.get_sub_industry_cycle(industry=industry, state=state, top_n=top_n, root=root)

    @mcp.tool()
    def get_scans_and_breakouts(
        scan_type: str = "all",
        max_sessions_ago: int = 10,
        limit: int = 15,
    ) -> dict:
        """Fetch latest Breakout Log hits, Consensus Agreement hits, Earnings Inflection leaders, SIMBA v1/v2 setups, 50-DMA Base Huggers, Smooth-Leader Core, Back-to-Back Volume, and Multibagger screen ('all', 'breakouts', 'consensus', 'earnings_inflection', 'simba', 'simba_v2', 'dma50_huggers', 'smooth_core', 'b2b_volume', 'multibagger')."""
        return at.get_scans_and_breakouts(scan_type=scan_type, max_sessions_ago=max_sessions_ago, limit=limit, root=root)

    @mcp.tool()
    def audit_portfolio(symbols: List[str]) -> dict:
        """Audit a list of NSE stock symbols (e.g. from Kite MCP or Dhan) against Stage-2, 50/200-DMA,
        Earnings Inflection, V3-Cycle sector state (HARD_EXIT warnings), G4c eligibility, Multibagger patterns,
        and 'What must be true' 5Y EPS expectations."""
        return at.audit_portfolio(symbols=symbols, root=root)

    @mcp.tool()
    def get_journal_insights() -> dict:
        """Summarize live trade journal performance from alert-state:trade_journal.json, splitting LEGACY vs LIVE
        cohorts, enforcing N<100 ANECDOTAL guard, 15-code reason attribution, override audit, and add discipline."""
        return at.get_journal_insights(root=root)

    @mcp.tool()
    def get_pattern_analogs(
        symbol: str,
        k: int = 8,
        since: Optional[str] = None,
        asof: Optional[str] = None,
        include_peers: bool = True,
    ) -> dict:
        """Run deterministic Pattern Lab on any NSE stock (including outside Nifty-1000 like SAREGAMA, MANORAMA,
        TDPOWERSYS): active statistical situations, This Stock's Own Past matches, Peer Stocks in the Same Setup,
        PIT earnings, FII+DII & Delivery flows, V3-Cycle sector state, and Sector-Adaptive Discretionary Exit Watch."""
        return at.get_pattern_analogs(symbol=symbol, k=k, since=since, asof=asof, include_peers=include_peers, root=root)

    @mcp.tool()
    def get_winner_radar(
        min_score: int = 2,
        archetype: Optional[str] = None,
        signal: Optional[str] = None,
        hide_climax: bool = True,
        limit: int = 20,
    ) -> dict:
        """Query the self-learning Winner Archetype Radar funnel: Tight Spring Coil (VolComp), First Leader in
        Sleeping Sector (Dormant_Leader), Big Delivery Jump (Ignition_Thrust), 6M RS High, Qtr Earnings Jump (+48d PIT),
        OPM/CWIP Jump, Bank Native, FII+DII buying, plus live self-learning win-rate stats."""
        return at.get_winner_radar(
            min_score=min_score, archetype=archetype, signal=signal, hide_climax=hide_climax, limit=limit, root=root
        )

    @mcp.tool()
    def get_stock_story(
        symbol: str,
        lookback_days: int = 110,
        asof: Optional[str] = None,
    ) -> dict:
        """Run the full 3-6 Month Story-of-the-Tape & Action Playbook on ANY NSE stock (live or strictly blind `asof`
        replay): phase-by-phase Market/V3-Cycle/S&R/9Y-Peer evolution, Big Institutional Volume Anchor Bars, last
        12-session Delivery % & Coil tape, strict PIT quarterly earnings/flows, and exact ₹ Action Plan + invalidation rules."""
        return at.get_stock_story(symbol=symbol, lookback_days=lookback_days, asof=asof, root=root)

    @mcp.tool()
    def get_technical_cockpit(
        symbol: str,
        lookback_days: int = 120,
        asof: Optional[str] = None,
        capital: float = 1_000_000.0,
        risk_pct: float = 1.0,
    ) -> dict:
        """Run the Unified Institutional Technical Cockpit on any NSE stock: Reconciled Verdict Card + Conflict Resolver,
        4-Level Execution Ladder (Trigger, Pullback Zone, Respect-Calibrated Swing Stop, Disaster GTT & Core Exit Watch),
        Position Sizer, Regime-Adaptive RSI(14), ADX Lifecycle, Tight Coil, NSE Delivery Conviction, RS Lead,
        Unified Dual-Layer S/R, and Valuation v6.2 summary."""
        return at.get_technical_cockpit(
            symbol=symbol, lookback_days=lookback_days, asof=asof,
            capital=capital, risk_pct=risk_pct, root=root,
        )

    @mcp.tool()
    def get_multibagger_screen(
        pattern: str = "all",
        symbols: Optional[List[str]] = None,
        above_200dma: bool = False,
        min_turn_cr: float = 2.0,
        max_mcap_cr: Optional[float] = None,
        industry: Optional[str] = None,
        limit: int = 25,
    ) -> dict:
        """Query the cached Multibagger screen (Steady Climber, Hidden Margin, Watch patterns including Cash & WC snap)
        and 'What must be true' 5Y EPS CAGR expectations, or score a specific list of portfolio symbols."""
        return at.get_multibagger_screen(
            pattern=pattern, symbols=symbols, above_200dma=above_200dma,
            min_turn_cr=min_turn_cr, max_mcap_cr=max_mcap_cr, industry=industry,
            limit=limit, root=root,
        )

    return mcp


def build_http_app(root: str = REPO_ROOT, auth_token: str = "", allow_query_token: bool = False):
    """Wrap MCP's Streamable HTTP ASGI app with Bearer-token auth + unauthenticated /health check."""
    import inspect
    mcp = build_mcp_server(root=root)
    sig = inspect.signature(mcp.streamable_http_app)
    kw = {}
    if "stateless_http" in sig.parameters:
        kw["stateless_http"] = True
    if "json_response" in sig.parameters:
        kw["json_response"] = True
    if "streamable_http_path" in sig.parameters:
        kw["streamable_http_path"] = "/mcp"
    if "transport_security" in sig.parameters:
        try:
            from mcp.server.transport_security import TransportSecuritySettings
            # Allow Cloudflare Tunnel / custom domain Host headers while Bearer auth guards /mcp
            kw["transport_security"] = TransportSecuritySettings(enable_dns_rebinding_protection=False)
        except Exception:
            pass
    inner_app = mcp.streamable_http_app(**kw)

    async def app(scope, receive, send):
        if scope["type"] == "http":
            path = scope.get("path", "")
            # Lightweight unauthenticated health probe
            if path == "/health" and scope.get("method", "GET") == "GET":
                reg = at.get_market_regime(root=root)
                body = json.dumps({
                    "status": "ok",
                    "service": "nifty-dashboard-mcp",
                    "as_of": reg.get("as_of", ""),
                    "tools": len(at.OPENAI_TOOLS_SCHEMA),
                }).encode("utf-8")
                await send({
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [
                        (b"content-type", b"application/json"),
                        (b"content-length", str(len(body)).encode("ascii")),
                    ],
                })
                await send({"type": "http.response.body", "body": body})
                return

            # Enforce constant-time Bearer token auth when MCP_AUTH_TOKEN is configured.
            # Supports BOTH:
            #   1) Authorization: Bearer <token> on /mcp (Antigravity, Gemini CLI, Claude Desktop, OpenCode)
            #   2) Secret path /s/<token>/mcp (rewritten internally to /mcp for web/mobile clients without header boxes)
            if auth_token:
                provided = ""
                if path.startswith("/s/") and path.endswith("/mcp"):
                    parts = path.split("/")
                    # Expect ['', 's', '<token>', 'mcp']
                    if len(parts) == 4:
                        provided = parts[2]
                        scope = dict(scope, path="/mcp", raw_path=b"/mcp")
                if not provided:
                    headers = {k.lower(): v for k, v in (scope.get("headers") or [])}
                    auth_hdr = headers.get(b"authorization", b"").decode("latin-1").strip()
                    if auth_hdr.lower().startswith("bearer "):
                        provided = auth_hdr[7:].strip()
                    elif allow_query_token:
                        from urllib.parse import parse_qs
                        qs = parse_qs(scope.get("query_string", b"").decode("latin-1"))
                        provided = (qs.get("token") or [""])[0].strip()

                if not provided or not hmac.compare_digest(provided, auth_token):
                    err = json.dumps({"error": "Unauthorized. Supply Authorization: Bearer <MCP_AUTH_TOKEN> or use /s/<MCP_AUTH_TOKEN>/mcp"}).encode("utf-8")
                    await send({
                        "type": "http.response.start",
                        "status": 401,
                        "headers": [
                            (b"content-type", b"application/json"),
                            (b"www-authenticate", b'Bearer realm="nifty-dashboard-mcp"'),
                            (b"content-length", str(len(err)).encode("ascii")),
                        ],
                    })
                    await send({"type": "http.response.body", "body": err})
                    return

        await inner_app(scope, receive, send)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Nifty Dashboard Read-Only MCP Server")
    parser.add_argument("--transport", choices=["stdio", "streamable-http"], default=os.environ.get("MCP_TRANSPORT", "streamable-http"))
    parser.add_argument("--host", default=os.environ.get("MCP_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("MCP_PORT", "8765")))
    parser.add_argument("--root", default=os.environ.get("DASHBOARD_ROOT", REPO_ROOT))
    args = parser.parse_args()

    if args.transport == "stdio":
        mcp = build_mcp_server(root=args.root)
        mcp.run(transport="stdio")
    else:
        import threading
        import uvicorn

        def _warm_mcp_caches() -> None:
            """Pre-warm lean float32 peer & breadth caches in background so first MCP story call never times out."""
            try:
                from utils import pattern_engine as PE, stock_timeline as ST
                PE.fetch_nifty("max", root=args.root)
                PE._load_peer_sym_index(root=args.root)
                ST._cached_price_and_turn_matrices(root=args.root)
            except Exception:
                pass

        threading.Thread(target=_warm_mcp_caches, daemon=True, name="mcp-cache-warmer").start()
        token = os.environ.get("MCP_AUTH_TOKEN", "").strip()
        allow_q = os.environ.get("MCP_ALLOW_QUERY_TOKEN", "0").strip() == "1"
        asgi = build_http_app(root=args.root, auth_token=token, allow_query_token=allow_q)
        # Disable access_log so secret-path tokens are never written to systemd logs
        uvicorn.run(asgi, host=args.host, port=args.port, log_level="info", access_log=False)


if __name__ == "__main__":
    main()
