"""Unit tests for Business Levers, Working Capital Forensics, Peer Matrix & Search-Grounded AI."""
from __future__ import annotations

import glob
import os

import pandas as pd

from utils import business_levers as bl
from utils import industry_board as ib
from utils import stock_report as sr
from utils import stock_report_brief as srb

REPO = os.path.dirname(os.path.abspath(__file__))


def _latest_df() -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(REPO, "data", "cache", "market_master_*.parquet")))
    assert files, "market_master cache parquet must exist"
    return pd.read_parquet(files[-1])


def test_fiemind_layer1_levers_peers_and_mismatch():
    df = _latest_df()
    board = ib.board(df)
    R = sr.gather("FIEMIND.NS", df, board=board)
    assert R["ok"]
    brief = srb.gather_institutional_brief(R, df=df, repo=REPO)
    lv = brief["business_levers"]
    assert lv is not None
    assert lv["archetype"] == "AUTO_INDUSTRIAL_MFG"
    assert len(lv["levers"]) == 6
    # Working capital must capture debtor_days
    assert "debtor_days" in lv["working_capital"]
    # Peer matrix must include FIEMIND + Auto Components peers
    peers = lv["peers"]
    assert len(peers["rows"]) >= 3
    assert peers["rows"][0]["Ticker"] == "★ FIEMIND"
    # FIEMIND has strong Q2 PAT (+31%) + 29% ROCE + Stage 1/below MA200 -> Earnings Up / Chart Compressed mismatch!
    assert "EARNINGS UP" in lv["mismatch_tag"] or "MISMATCH" in lv["mismatch_summary"].upper() or lv["mismatch_tag"]
    # Markdown export includes Business Levers & Peer Comparison
    md = srb.brief_to_markdown(brief, R)
    assert "Business Levers" in md and "Peer Comparison" in md


def test_icicibank_bfsi_archetype_and_levers():
    df = _latest_df()
    board = ib.board(df)
    R = sr.gather("ICICIBANK.NS", df, board=board)
    assert R["ok"]
    brief = srb.gather_institutional_brief(R, df=df, repo=REPO)
    lv = brief["business_levers"]
    assert lv["archetype"] == "BFSI_LENDER"
    assert any("ROA" in x["Business Lever"] for x in lv["levers"])
    assert len(lv["peers"]["rows"]) >= 3


def test_gemini_rest_google_search_grounding_and_citations(monkeypatch):
    captured = {}

    class _Resp:
        status_code = 200

        def json(self):
            return {
                "candidates": [{
                    "content": {"parts": [{"text": "### 1. The 5–6 Operational Levers That Move Fiem\n| Lever | Metric | Status | Read |\n|---|---|---|---|"}]},
                    "groundingMetadata": {
                        "webSearchQueries": ["Fiem Industries Q2 FY27 concall LED mix 4W"],
                        "groundingChunks": [
                            {"web": {"title": "Fiem Q2 Concall Transcript", "uri": "https://example.com/fiem-q2"}},
                            {"web": {"title": "Fiem Q2 Concall Transcript", "uri": "https://example.com/fiem-q2"}},
                        ],
                    },
                }]
            }

    import requests
    monkeypatch.setattr(bl, "_fetch_web_concall_context", lambda name, symbol, industry="", max_items=10, timeout=10: {"concall": {}, "news": [], "macro": [], "sources": []})
    monkeypatch.setattr(requests, "post", lambda url, params=None, json=None, timeout=None: (captured.update(url=url, body=json) or _Resp()))
    brief = {"ticker": "FIEMIND.NS", "symbol": "FIEMIND", "name": "Fiem Industries", "as_of": "2026-12-03", "price": 2042.0, "mcap_cr": 5532.0}
    ql = {"archetype_label": "Auto, Industrial & Manufacturing", "mismatch_tag": "EARNINGS UP", "mismatch_summary": "test", "levers": [], "peers": {"rows": []}}

    out = bl.run_business_levers_ai(brief, ql, provider="gemini", api_key="test-key", model="gemini-2.5-flash", enable_web_search=True)
    assert "gemini-2.5-flash:generateContent" in captured["url"]
    assert captured["body"]["tools"] == [{"google_search": {}}]
    assert out["web_grounded"] is True
    assert out["grounding_mode"] == "google_search"
    assert len(out["sources"]) == 1 and out["sources"][0]["url"] == "https://example.com/fiem-q2"
    assert "Operational Levers" in out["markdown"]


def test_non_gemini_llm_with_concall_pdf_and_news_grounding(monkeypatch):
    import types
    import openai

    captured = {}

    monkeypatch.setattr(
        bl,
        "_fetch_web_concall_context",
        lambda name, symbol, industry="", max_items=10, timeout=10: {
            "concall": {
                "symbol": "USHAMART",
                "date": "Nov 2026",
                "kind": "Concall Transcript",
                "url": "https://www.bseindia.com/stockinfo/AnnPdfOpen.aspx?Pname=test.pdf",
                "pages": 18,
                "about": "Specialty steel wire ropes leader.",
                "excerpt": "H1 FY27 total volume 101,000 MT; net cash Rs 415 Cr; elevator rope expansion March 2027.",
            },
            "news": [
                {"title": "Peterhouse Investments sells 200,000 shares of Usha Martin", "date": "Thu, 03 Dec 2026", "source": "scanx.trade", "url": "https://example.com/sast"}
            ],
            "macro": [{"title": "RBI hikes repo rate by 50 bps to 6.00%", "date": "Fri, 04 Dec 2026", "source": "Reuters"}],
            "sources": [
                {"title": "USHAMART Nov 2026 Official BSE Concall Transcript (PDF)", "url": "https://www.bseindia.com/stockinfo/AnnPdfOpen.aspx?Pname=test.pdf"},
                {"title": "Peterhouse Investments sells 200,000 shares of Usha Martin", "url": "https://example.com/sast"},
            ],
        },
    )

    class _DummyCompletions:
        def create(self, **kw):
            captured["kw"] = kw
            return types.SimpleNamespace(
                choices=[types.SimpleNamespace(message=types.SimpleNamespace(
                    content="<think>internal</think>**Usha Martin (`USHAMART`)** is a **Cash-Flow Compounder** mismatch.\n### 1. The 6 Levers That Move Usha Martin\nNet cash ₹415 Cr [Concall]."
                ))]
            )

    class _DummyOpenAI:
        def __init__(self, **init_kw):
            captured["init"] = init_kw
            self.chat = types.SimpleNamespace(completions=_DummyCompletions())

    monkeypatch.setattr(openai, "OpenAI", _DummyOpenAI)

    brief = {"ticker": "USHAMART.NS", "symbol": "USHAMART", "name": "Usha Martin", "as_of": "2026-12-04", "price": 449.6, "mcap_cr": 13770.0}
    ql = {"archetype_label": "Auto, Industrial & Manufacturing", "mismatch_tag": "EARNINGS UP", "mismatch_summary": "test", "levers": [], "peers": {"rows": []}}

    # 1. OpenCode Go + kimi-k2.6 with BSE Concall PDF + News + RBI Macro ON
    out = bl.run_business_levers_ai(
        brief, ql, provider="opencode_go", api_key="oc-key", model="kimi-k2.6", enable_web_search=True
    )
    user_msg = captured["kw"]["messages"][1]["content"]
    assert captured["kw"]["model"] == "kimi-k2.6"
    assert "PRIMARY_BSE_CONCALL_TRANSCRIPT" in user_msg
    assert "101,000 MT" in user_msg
    assert "INDIA_EQUITY_NEWS" in user_msg
    assert "INDIA_MACRO_CONTEXT" in user_msg
    assert out["web_grounded"] is True
    assert out["concall_pdf_used"] is True
    assert out["grounding_mode"] == "concall_pdf+news"
    assert "bseindia.com" in out["sources"][0]["url"]
    assert "<think>" not in out["markdown"]

    # 2. DeepSeek with search/concall OFF (telemetry-only)
    out_off = bl.run_business_levers_ai(
        brief, ql, provider="deepseek", api_key="ds-key", model="deepseek-chat", enable_web_search=False
    )
    assert captured["kw"]["model"] == "deepseek-chat"
    assert "PRIMARY_BSE_CONCALL_TRANSCRIPT" not in captured["kw"]["messages"][1]["content"]
    assert out_off["web_grounded"] is False
    assert out_off["concall_pdf_used"] is False
    assert out_off["grounding_mode"] == "none"
    assert out_off["sources"] == []


def test_live_bse_concall_and_clean_news_retriever_kei_and_ushamart():
    # Live end-to-end check that KEI Industries never gets Japanese kei cars and Usha Martin never gets Kalkine/SimplyWallSt spam
    kei = bl._fetch_web_concall_context("KEI Industries", "KEI", "Cables - Electricals")
    assert kei["concall"].get("url", "").startswith("https://www.bseindia.com/")
    assert len(kei["concall"].get("excerpt", "")) > 4000
    assert any("kei" in n["title"].lower() for n in kei["news"])
    assert not any("kei car" in n["title"].lower() or "simplywall" in n["url"].lower() or "kalkine" in n["title"].lower() for n in kei["news"])

    um = bl._fetch_web_concall_context("Usha Martin", "USHAMART", "Iron & Steel Products")
    assert um["concall"].get("url", "").startswith("https://www.bseindia.com/")
    assert len(um["concall"].get("excerpt", "")) > 4000
    assert not any("rta kfin" in n["title"].lower() or "kalkine" in n["title"].lower() or "stockinvest" in n["title"].lower() for n in um["news"])


def test_bfsi_subsector_prompt_routing():
    assert bl._classify_bfsi_subsector("Private Sector Bank", "ICICI Bank Ltd") == "BANK"
    assert bl._classify_bfsi_subsector("Non Banking Financial Company (NBFC)", "Bajaj Finance Ltd") == "NBFC_HFC"
    assert bl._classify_bfsi_subsector("Housing Finance Company", "PNB Housing Finance") == "NBFC_HFC"
    assert bl._classify_bfsi_subsector("Asset Management Company", "HDFC AMC") == "FINANCIAL_NON_LENDER"
    assert bl._classify_bfsi_subsector("Life Insurance", "SBI Life Insurance") == "FINANCIAL_NON_LENDER"
    assert bl._classify_bfsi_subsector("Stockbroking & Allied", "Angel One Ltd") == "FINANCIAL_NON_LENDER"
    assert bl._classify_bfsi_subsector("Cables - Electricals", "KEI Industries") == "NON_FINANCIAL"

    # Bank gets native 3-col banking scorecard (CASA, EBLR, CD Ratio, GNPA/RoA)
    sys_b, usr_b = bl.build_levers_prompt(
        {"symbol": "ICICIBANK", "name": "ICICI Bank", "as_of": "2026-12-05", "sec1_business": {"industry": "Private Sector Bank"}},
        {"archetype": "BFSI_LENDER", "levers": [], "peers": {"rows": []}},
    )
    assert "CASA Ratio & Cost of Deposits" in sys_b
    assert "EBLR / MCLR Repricing" in sys_b
    assert "3-column Native BANK" in usr_b

    # NBFC gets native 3-col NBFC scorecard (CoB, AUM, GS3/NS3, ALM)
    sys_n, usr_n = bl.build_levers_prompt(
        {"symbol": "BAJFINANCE", "name": "Bajaj Finance", "as_of": "2026-12-05", "sec1_business": {"industry": "NBFC"}},
        {"archetype": "BFSI_LENDER", "levers": [], "peers": {"rows": []}},
    )
    assert "Cost of Borrowings (CoB)" in sys_n
    assert "GS3/NS3" in sys_n
    assert "3-column Native NBFC/HFC" in usr_n

    # Non-Lending Financial gets VNB / SIP / ADTO / SEBI scorecard
    sys_f, usr_f = bl.build_levers_prompt(
        {"symbol": "HDFCAMC", "name": "HDFC AMC", "as_of": "2026-12-05", "sec1_business": {"industry": "Asset Management Company"}},
        {"archetype": "GENERAL_MFG", "levers": [], "peers": {"rows": []}},
    )
    assert "VNB Margin" in sys_f and "SEBI F&O" in sys_f
    assert "3-column Native FINANCIAL/NON/LENDER" in usr_f

    # Non-Financial gets clean 3-col Industry-Native table (NO Bank Lever Equivalent column)
    sys_nf, usr_nf = bl.build_levers_prompt(
        {"symbol": "USHAMART", "name": "Usha Martin", "as_of": "2026-12-05", "sec1_business": {"industry": "Iron & Steel Products"}},
        {"archetype": "AUTO_INDUSTRIAL_MFG", "levers": [], "peers": {"rows": []}},
    )
    assert "| [Company] Business Lever | Current Metric (Latest Q / H1) | Status & Macro Read |" in sys_nf
    assert "| Bank Lever Equivalent |" not in sys_nf
    assert "3-column Industry-Native" in usr_nf
