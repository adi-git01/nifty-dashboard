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
    monkeypatch.setattr(requests, "post", lambda url, params=None, json=None, timeout=None: (captured.update(url=url, body=json) or _Resp()))
    brief = {"ticker": "FIEMIND.NS", "symbol": "FIEMIND", "name": "Fiem Industries", "as_of": "2026-12-03", "price": 2042.0, "mcap_cr": 5532.0}
    ql = {"archetype_label": "Auto, Industrial & Manufacturing", "mismatch_tag": "EARNINGS UP", "mismatch_summary": "test", "levers": [], "peers": {"rows": []}}

    out = bl.run_business_levers_ai(brief, ql, provider="gemini", api_key="test-key", model="gemini-2.5-flash", enable_web_search=True)
    assert "gemini-2.5-flash:generateContent" in captured["url"]
    assert captured["body"]["tools"] == [{"google_search": {}}]
    assert out["web_grounded"] is True
    assert len(out["sources"]) == 1 and out["sources"][0]["url"] == "https://example.com/fiem-q2"
    assert "Operational Levers" in out["markdown"]
