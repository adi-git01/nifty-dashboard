"""Unit & integration tests for the upgraded 4-pillar 📋 Stock Report & Expert Council bugfix."""
from __future__ import annotations

import copy
import glob
import os
import py_compile

import pandas as pd

from utils import (
    expert_council as ec,
    funnel,
    industry_board as ib,
    stock_report as sr,
    stock_report_brief as srb,
    v3_lean,
)

REPO = os.path.dirname(os.path.abspath(__file__))


def _load_snapshot():
    files = sorted(glob.glob(os.path.join(REPO, "data", "cache", "market_master_*.parquet")))
    assert files, "Expected at least one market_master snapshot parquet"
    df = pd.read_parquet(files[-1])
    board = ib.board(df)
    val_path = os.path.join(REPO, "data", "valuation_snapshot.csv")
    val = funnel.load_valuation(val_path) if os.path.exists(val_path) else pd.DataFrame()
    return df, board, val


def test_expert_council_zero_promoter_none_format_regression():
    """Regression test: COFORGE, CUB, ICICIBANK (None d_prom_q / zero-promoter) must never throw TypeError."""
    for sym in ("COFORGE", "CUB", "ICICIBANK"):
        d = ec.build_dossier(sym, repo=REPO)
        res = ec.run_quant_council(d)
        assert res["chair_verdict"] in {
            "BUY NOW",
            "STAGED BUY / ACCUMULATE",
            "WAIT FOR TRIGGER (WATCHLIST)",
            "AVOID / SELL",
        }
        assert len(res["playbooks"]) == 3
        assert len(res["bear_contra_statement"]) > 20
        assert len(res["bull_contra_statement"]) > 20


def test_v3_lean_lookup_symbol_ranks_cache():
    """Verify fast O(1) V3-Lean rank lookup works across live NSE symbols."""
    assert os.path.exists(os.path.join(REPO, v3_lean.RANKS_FILE))
    for sym in ("COFORGE", "MEDANTA", "ACUTAAS"):
        info = v3_lean.lookup_symbol(sym, root=REPO)
        assert info["available"] is True
        assert info["v3b_rank"] is not None and info["v3b_rank"] >= 1
        assert info["v3a_rank"] is not None and info["v3a_rank"] >= 1
        assert isinstance(info["failed_filters"], list)


def test_institutional_brief_all_four_pillars_and_exports():
    """End-to-end test of 4-pillar brief, Markdown (new + legacy), PDF export, and LLM prompt on COFORGE & MEDANTA."""
    df, board, val = _load_snapshot()
    for ticker in ("COFORGE.NS", "MEDANTA.NS"):
        R = sr.gather(ticker, df, board, val, {"regime": "CAUTION", "breadth_regime": "WEAK"})
        assert R["ok"] is True

        # Legacy sr.markdown(R) without brief must remain backward-compatible
        md_legacy = sr.markdown(R)
        assert "## Funnel checklist" in md_legacy

        brief = srb.gather_institutional_brief(R, df=df, repo=REPO)
        assert brief["ok"] is True
        assert len(brief["sec1_business"]["multi_engine_table"]) == 7
        assert len(brief["sec3_risk_targets"]["targets"]) == 3
        assert len(brief["sec4_scenarios"]["paths"]) == 3
        assert len(brief["sec4_scenarios"]["scorecard"]) == 5
        assert set(brief["cheat_sheet"].keys()) == {"Verdict", "Best Play", "Entry", "Hard Stop", "Base / CF Target"}

        # Upgraded 4-pillar Markdown
        md_full = sr.markdown(R, brief=brief)
        for heading in (
            "## Executive Cheat Sheet",
            "## 1. Comprehensive Business Understanding",
            "### Multi-Engine Alignment Table",
            "### 3-Expert Council Synthesis",
            "## 2. Best Potential Play",
            "## 3. Exact Stoploss, Invalidation & Tiered Targets",
            "## 4. Future Business Directions",
            "### Quarterly Monitoring Scorecard",
            "### 5-Line Executive Cheat Sheet",
        ):
            assert heading in md_full, f"Missing heading {heading!r} for {ticker}"

        # Pure-Python PDF export (fpdf2)
        pdf_bytes = srb.render_brief_pdf(brief, R)
        assert isinstance(pdf_bytes, bytes) and pdf_bytes.startswith(b"%PDF-") and len(pdf_bytes) > 2500

        # Grounded LLM prompt builder
        sys_p, usr_p = srb.build_llm_master_prompt(brief)
        assert "NEVER invent external financial numbers" in sys_p
        assert ticker in usr_p


def test_zero_collision_atr_stop_guard_and_disagreement_detector():
    """Verify <1.5x ATR stop triggers zero-collision widening and Stage-2 vs negative CFO/PAT triggers conflict."""
    df, board, val = _load_snapshot()
    R = sr.gather("MEDANTA.NS", df, board, val, {"regime": "CAUTION", "breadth_regime": "WEAK"})
    dossier = ec.build_dossier("MEDANTA.NS", df=df, repo=REPO)

    # Inject a tight stop (< 0.5x ATR) + Stage-2 + negative CFO/PAT
    d_mod = copy.deepcopy(dossier)
    px = float(d_mod["price_and_trend"]["close"])
    atr = float(d_mod["forensics_v6"]["atr"] or px * 0.03)
    d_mod["price_and_trend"]["stage"] = 2
    d_mod["forensics_v6"]["gate1"] = True
    d_mod["forensics_v6"]["action"] = "BUY NOW"
    d_mod["forensics_v6"]["stop"] = round(px - 0.4 * atr, 2)
    if d_mod["fundamentals_and_flows"]["annual_cash_history"]:
        d_mod["fundamentals_and_flows"]["annual_cash_history"][-1]["cfo_pat"] = -0.35
        d_mod["fundamentals_and_flows"]["annual_cash_history"][-1]["cfo_cr"] = -120.0

    R_mod = copy.deepcopy(R)
    R_mod["plan"]["entry"] = px
    R_mod["plan"]["stop"] = round(px - 0.4 * atr, 2)

    council = ec.run_quant_council(d_mod)
    brief = srb.gather_institutional_brief(R_mod, df=df, dossier=d_mod, council=council, repo=REPO)
    s3 = brief["sec3_risk_targets"]

    assert s3["stop_collision_note"], "Expected zero-collision ATR stop warning when raw stop < 1.5x ATR"
    assert (s3["entry_ref"] - s3["hard_stop"]) >= 1.48 * s3["atr"]
    assert any("Chart vs Cash-Flow Conflict" in d for d in brief["disagreements"])
    assert any("Cash-Flow Quality Gate Failed" in c["title"] for c in brief["caveats"])


def test_manorama_post_shp_bear_and_valuation_caveat_flagged():
    """Verify Manorama surfaces post-SHP BEAR bars, ELI12 plain-English cheat sheet, and separate Path A/B/CMP rows."""
    df, board, val = _load_snapshot()
    R = sr.gather("MANORAMA.NS", df, board, val, {"regime": "CAUTION", "breadth_regime": "WEAK"})
    brief = srb.gather_institutional_brief(R, df=df, repo=REPO)
    # Inject a deterministic post-SHP heavy BEAR bar so the test stays stable as historical bars roll past 30 days
    d_bear = copy.deepcopy(brief["dossier"])
    _asof = str(d_bear.get("as_of") or "2026-12-18")
    d_bear["forensics_v6"]["post_shp_bear_bars"] = [
        {"date": _asof, "clv": 0.15, "turn_cr": 120.0, "state": "BEAR", "dir": "-1", "close": float(d_bear["price_and_trend"]["close"])}
    ]
    d_bear["forensics_v6"]["post_shp_bear_turn_cr"] = 120.0
    d_bear["forensics_v6"]["post_shp_bear_turn_mult"] = 4.2
    brief = srb.gather_institutional_brief(R, df=df, dossier=d_bear, council=brief["council_raw"], repo=REPO)
    titles = [c["title"] for c in brief["caveats"]]
    assert any("Post-SHP Heavy BEAR" in t for t in titles)

    # ELI12 Cheat Sheet checks: zero ATR/CLV jargon in top-line Entry/Stop; verify Path A/B rows when Watchlist dual-wait applies
    cs = brief["cheat_sheet"]
    assert brief["cheat_sheet_tldr"]
    assert "ATR" not in cs["Entry"] and "CLV" not in cs["Entry"]
    assert "ATR" not in cs["Hard Stop"] and "CLV" not in cs["Hard Stop"]
    if brief["sec2_play"]["play_label"] == "Watchlist — Wait for Trigger":
        assert "Path A" in cs["Hard Stop"] and "Path B" in cs["Hard Stop"]
        rows = brief["cheat_sheet_rows"]
        assert len(rows) == 3
        assert [r["Scenario"] for r in rows] == ["Buy Now (Impatient)", "Path A · Dip Buy", "Path B · Breakout"]
    else:
        assert "Structural floor" in cs["Hard Stop"] or "Stop" in cs["Hard Stop"]
        assert isinstance(brief["cheat_sheet_rows"], list)

    # Synthetic check: broken Anchor Low above CMP must appear as overhead resistance, NOT inside stop_basis
    d_over = copy.deepcopy(brief["dossier"])
    d_over["forensics_v6"]["anchor_low"] = round(float(d_over["price_and_trend"]["close"]) * 1.06, 1)
    b_over = srb.gather_institutional_brief(R, df=df, dossier=d_over, council=brief["council_raw"], repo=REPO)
    assert b_over["overhead_anchor_note"]
    assert "overhead" in b_over["cheat_sheet"]["Hard Stop"].lower()
    assert "Anchor Low" not in b_over["sec3_risk_targets"]["stop_basis"]

    # PDF renders cleanly with the new ELI12 comparison table
    pdf_bytes = srb.render_brief_pdf(brief, R)
    assert pdf_bytes.startswith(b"%PDF-") and len(pdf_bytes) > 2500


def test_run_llm_stock_brief_opencode_headers_and_think_strip(monkeypatch):
    """Verify run_llm_stock_brief sends OpenCode routing headers, respects custom model, and strips <think> tags."""
    captured = {}

    class _DummyMsg:
        content = "<think>internal chain of thought</think>\n# Institutional Memo\n- Verdict: **BUY**"
        reasoning_content = None

    class _DummyChoice:
        message = _DummyMsg()

    class _DummyResp:
        choices = [_DummyChoice()]

    class _DummyCompletions:
        def create(self, **kwargs):
            captured["create_kwargs"] = kwargs
            return _DummyResp()

    class _DummyChat:
        completions = _DummyCompletions()

    class _DummyOpenAI:
        def __init__(self, **kwargs):
            captured["client_kwargs"] = kwargs
            self.chat = _DummyChat()

    import openai
    monkeypatch.setattr(openai, "OpenAI", _DummyOpenAI)

    df, board, val = _load_snapshot()
    R = sr.gather("COFORGE.NS", df, board, val, {"regime": "CAUTION", "breadth_regime": "WEAK"})
    brief = srb.gather_institutional_brief(R, df=df, repo=REPO)
    out = srb.run_llm_stock_brief(
        brief,
        provider="opencode_go",
        api_key="test-key-123",
        model="kimi-k2.6",
        base_url="https://opencode.ai/zen/go/v1",
    )
    assert out["model"] == "kimi-k2.6"
    assert "<think>" not in out["markdown"]
    assert "# Institutional Memo" in out["markdown"]
    hdrs = captured["client_kwargs"].get("default_headers") or {}
    assert hdrs.get("x-opencode-session", "").startswith("stock-report-coforge-")
    assert hdrs.get("User-Agent") == "nifty-dashboard/1.0"
    assert captured["create_kwargs"]["model"] == "kimi-k2.6"


def test_syntax_compile_stock_report_modules():
    for rel in (
        "utils/expert_council.py",
        "utils/v3_lean.py",
        "utils/stock_report.py",
        "utils/stock_report_brief.py",
        "utils/stock_report_view.py",
    ):
        py_compile.compile(os.path.join(REPO, rel), doraise=True)
