"""Institutional 4-Pillar Investment & Business Report synthesizer for 📋 Stock Report.

Reuses existing dashboard telemetry with zero duplicated engine logic:
  - `utils.expert_council.build_dossier` + `run_quant_council` (5Y cash-flow, 6Q YoY,
    post-SHP heavy BEAR liquidation audit, Valuation v4.1 Counterfactual/caveats, 3-Expert Council)
  - `utils.v3_lean.lookup_symbol` (V3B/V3A full-universe rank, Ret_12M_10d, RawFIP_126,
    8 entry hygiene filters, NSE ASM/GSM surveillance, live holdings/queue)
  - `data/consensus_log.csv` (Agreement votes) + `data/dna3_portfolio_snapshot.json` (DNA3)
  - `utils.stock_report.gather` (Funnel checklist, SIMBA, Industry Board, Business Trends)

Outputs:
  1. `gather_institutional_brief(...)` -> structured 4-pillar brief + 5-line cheat sheet
  2. `brief_to_markdown(brief, R)`     -> executive Markdown report
  3. `render_brief_pdf(brief, R)`      -> pure-Python fpdf2 PDF bytes (Streamlit Cloud safe)
  4. `run_llm_stock_brief(brief, R)`   -> optional LLM polish strictly grounded in the dossier
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------
def _num(v: Any, default: Optional[float] = None) -> Optional[float]:
    if v is None:
        return default
    try:
        x = float(v)
        return x if np.isfinite(x) else default
    except Exception:
        return default


def _fmt(v: Any, spec: str = ".1f", na: str = "—") -> str:
    x = _num(v)
    return na if x is None else format(x, spec)


def _inr(v: Any, decimals: int = 0, na: str = "—") -> str:
    x = _num(v)
    return na if x is None else f"₹{x:,.{decimals}f}"


def _pct(v: Any, signed: bool = True, decimals: int = 1, na: str = "—") -> str:
    x = _num(v)
    if x is None:
        return na
    spec = f"+.{decimals}f" if signed else f".{decimals}f"
    return f"{format(x, spec)}%"


def _pdf_safe(text: Any) -> str:
    """Convert Unicode symbols to clean Latin-1 / ASCII for fpdf2 built-in fonts."""
    s = str(text or "")
    reps = {
        "₹": "Rs ",
        "—": "-",
        "–": "-",
        "→": "->",
        "←": "<-",
        "×": "x",
        "≥": ">=",
        "≤": "<=",
        "·": "|",
        "•": "-",
        "⭐": "*",
        "✅": "[PASS]",
        "❌": "[FAIL]",
        "➖": "[-]",
        "🔴": "[BEAR]",
        "🟢": "[BULL]",
        "🟡": "[WARN]",
        "⚪": "[NEUT]",
        "⚡": "",
        "🏛️": "",
        "📋": "",
        "🏗️": "",
        "🪤": "",
        "✨": "",
        "“": '"',
        "”": '"',
        "‘": "'",
        "’": "'",
        "\u00a0": " ",
    }
    for k, val in reps.items():
        s = s.replace(k, val)
    return s.encode("latin-1", "ignore").decode("latin-1")


# ---------------------------------------------------------------------------
# Auxiliary Dashboard Lookups (Agreement, DNA3, V3-Lean)
# ---------------------------------------------------------------------------
def lookup_agreement(ticker: str, root: str = ".") -> Dict[str, Any]:
    """Read latest Agreement status for `ticker` from data/consensus_log.csv."""
    out: Dict[str, Any] = {
        "found": False,
        "active": False,
        "votes": 0,
        "max_votes": 0,
        "engines": [],
        "last_agree": None,
        "return_pct": None,
        "excess_pct": None,
    }
    path = os.path.join(root, "data", "consensus_log.csv")
    if not os.path.exists(path):
        return out
    try:
        cdf = pd.read_csv(path)
        if cdf.empty or "ticker" not in cdf.columns:
            return out
        hit = cdf[cdf["ticker"].astype(str).str.upper() == str(ticker).upper()]
        if hit.empty:
            return out
        row = hit.iloc[-1]
        engs = [
            lbl
            for col, lbl in (("simba", "SIMBA"), ("scanner", "Scanner"), ("technicals", "Technicals"))
            if str(row.get(col, "")).strip().lower() in ("true", "1", "yes")
        ]
        out.update({
            "found": True,
            "active": str(row.get("active", "")).strip().lower() in ("true", "1", "yes"),
            "votes": int(_num(row.get("votes"), 0) or 0),
            "max_votes": int(_num(row.get("max_votes"), 0) or 0),
            "engines": engs,
            "last_agree": str(row.get("last_agree") or "")[:10] or None,
            "return_pct": _num(row.get("return_pct")),
            "excess_pct": _num(row.get("excess_pct")),
        })
    except Exception:
        pass
    return out


def lookup_dna3(ticker: str, root: str = ".") -> Dict[str, Any]:
    """Check whether `ticker` is held or top-ranked in data/dna3_portfolio_snapshot.json."""
    out: Dict[str, Any] = {"held": False, "weight_pct": None, "return_pct": None, "as_of": None}
    path = os.path.join(root, "data", "dna3_portfolio_snapshot.json")
    if not os.path.exists(path):
        return out
    try:
        with open(path, "r", encoding="utf-8") as fh:
            snap = json.load(fh)
        out["as_of"] = snap.get("as_of") or snap.get("date")
        sym = str(ticker).upper().replace(".NS", "")
        for h in snap.get("holdings") or snap.get("positions") or []:
            ht = str(h.get("ticker") or h.get("symbol") or "").upper().replace(".NS", "")
            if ht == sym:
                out["held"] = True
                out["weight_pct"] = _num(h.get("weight_pct") or h.get("weight"))
                out["return_pct"] = _num(h.get("return_pct") or h.get("pnl_pct"))
                break
    except Exception:
        pass
    return out


def lookup_v3_lean(ticker: str, root: str = ".") -> Dict[str, Any]:
    """Fast O(1) V3-Lean rank/filter/surveillance lookup via utils.v3_lean.lookup_symbol."""
    try:
        from utils import v3_lean
        return v3_lean.lookup_symbol(ticker, root=root)
    except Exception:
        return {"symbol": str(ticker).replace(".NS", ""), "available": False}


# ---------------------------------------------------------------------------
# Core 4-Pillar Synthesis Engine
# ---------------------------------------------------------------------------
def _cashflow_verdict(cash_hist: List[Dict[str, Any]]) -> Tuple[str, Optional[float], Optional[float], int]:
    valid = [r for r in cash_hist if _num(r.get("cfo_pat")) is not None]
    if not valid:
        return "No annual CFO/PAT history on file (verify Screener cash-flow statement).", None, None, 0
    latest = valid[-1]
    prior = valid[:-1]
    cfo_p = _num(latest.get("cfo_pat"))
    fcf_p = _num(latest.get("fcf_pat"))
    neg_prior = sum(1 for r in prior if (_num(r.get("cfo_cr"), 0.0) or 0.0) < 0)
    prev_ok = bool(prior and (_num(prior[-1].get("cfo_pat"), -9.0) or -9.0) >= 0.80)
    fy = latest.get("fy", "latest FY")
    if cfo_p is not None and cfo_p >= 0.80 and prev_ok:
        msg = f"Proven multi-year cash converter ({fy} CFO/PAT {cfo_p:.2f}×, FCF/PAT {_fmt(fcf_p, '.2f')}×; passes >=0.80× gate)."
    elif cfo_p is not None and cfo_p >= 0.80 and neg_prior >= 1:
        msg = (
            f"Single-year cash inflection ({fy} CFO/PAT {cfo_p:.2f}×, FCF/PAT {_fmt(fcf_p, '.2f')}×) "
            f"after {neg_prior} prior negative-CFO year(s) — requires H1/next-FY confirmation."
        )
    elif cfo_p is not None and cfo_p >= 0.80:
        msg = f"Healthy latest-year cash conversion ({fy} CFO/PAT {cfo_p:.2f}×, FCF/PAT {_fmt(fcf_p, '.2f')}×)."
    else:
        msg = f"Cash-flow warning: {fy} CFO/PAT is {_fmt(cfo_p, '.2f')}× (< 0.80× GARP gate — HFCL risk)."
    return msg, cfo_p, fcf_p, neg_prior


def _classify_play(
    *,
    stage: int,
    gate1: bool,
    fx_action: str,
    fx_state: str,
    comp_rs: Optional[float],
    bbp: Optional[float],
    v3_rank: Optional[int],
    v3_eligible: Optional[bool],
    val_ok: bool,
    val_rating: str,
    cmp_vs_bear: Optional[float],
    cmp_pct: Optional[float],
    cfo_pat: Optional[float],
    q_np_yoy: Optional[float],
    has_post_shp_dump: bool,
    risk_pct: Optional[float],
    chair_verdict: str,
) -> Tuple[str, str]:
    """Classify the single highest-probability play and primary strategy fit."""
    is_val_buy = val_ok and ("BUY" in val_rating.upper())
    is_val_over = val_ok and ("SELL" in val_rating.upper() or (cmp_pct is not None and cmp_pct >= 75))
    cash_ok = cfo_pat is None or cfo_pat >= 0.80
    earn_ok = q_np_yoy is None or q_np_yoy > 0.0
    v3_top54 = v3_rank is not None and v3_rank <= 54
    v3_top25 = v3_rank is not None and v3_rank <= 25

    if stage == 2 and gate1 and fx_action == "BUY NOW" and not has_post_shp_dump:
        if bbp is not None and bbp < 25 and (comp_rs or 0) > 5:
            return "Tight-Squeeze Breakout", "Momentum / V3-Lean + Technicals"
        if risk_pct is not None and risk_pct > 15.0:
            return "Hold & Trail Existing Winner (Extended for Fresh Entry)", "⚡ V3-Lean Momentum / Trailing Winner"
        return "Stage-2 Momentum Ride", "⚡ V3-Lean Momentum + Technicals"

    if stage == 2 and v3_top54 and (is_val_over or (risk_pct is not None and risk_pct > 15.0)):
        return "Hold & Trail Existing Winner", "⚡ V3-Lean Momentum (Uncapped Drift)"

    if stage == 2 and (v3_top25 and v3_eligible) and not has_post_shp_dump:
        return "Stage-2 Momentum Ride", "⚡ V3-Lean Momentum"

    if is_val_buy and cash_ok and earn_ok and stage != 4 and cmp_vs_bear is not None and cmp_vs_bear <= 15.0:
        if cmp_vs_bear <= 0.0:
            return "GARP Mean-Reversion Below Bear Blend", "Core GARP Valuation-Ladder"
        if chair_verdict in ("BUY NOW", "STAGED BUY / ACCUMULATE"):
            return "Staged GARP Accumulation Near Bear Blend", "Core GARP + Macro-Hybrid"

    if (
        chair_verdict == "AVOID / SELL"
        or (stage == 4 and (not is_val_buy or not earn_ok or not cash_ok))
        or (cfo_pat is not None and cfo_pat < 0.0 and not gate1)
    ):
        return "Avoid / Rotate Out", "Capital Preservation → Rotate to Stage-2 / V3-Lean Top-25 Leaders"

    return "Watchlist — Wait for Trigger", "Macro-Hybrid Sniper (Dual Triggers: Bear Blend or Stage-2 Reclaim)"


def gather_institutional_brief(
    R: Dict[str, Any],
    *,
    df: Optional[pd.DataFrame] = None,
    dossier: Optional[Dict[str, Any]] = None,
    council: Optional[Dict[str, Any]] = None,
    repo: str = ".",
) -> Dict[str, Any]:
    """Assemble the complete 4-pillar institutional brief by reusing existing dashboard engines."""
    from utils import expert_council as ec

    ticker = R["ticker"]
    sym = ticker.replace(".NS", "").replace(".BO", "")
    px = float(R["price"])

    # 1. Reuse Expert Council dossier + deterministic 2-round quant council
    council_err: Optional[str] = None
    if dossier is None:
        try:
            dossier = ec.build_dossier(ticker, df=df, repo=repo)
        except Exception as exc:
            council_err = f"Full dossier fallback ({type(exc).__name__}: {exc})"
            dossier = None
    if council is None and dossier is not None:
        try:
            council = ec.run_quant_council(dossier)
        except Exception as exc:
            council_err = f"Quant council fallback ({type(exc).__name__}: {exc})"
            council = None

    # 2. Reuse V3-Lean, Agreement, DNA3 lookups
    v3 = lookup_v3_lean(ticker, root=repo)
    agr = lookup_agreement(ticker, root=repo)
    dna3 = lookup_dna3(ticker, root=repo)

    # Pull normalized sub-dicts (gracefully falling back to R if dossier unavailable)
    pt = (dossier or {}).get("price_and_trend") or {}
    fx = (dossier or {}).get("forensics_v6") or {}
    mr = (dossier or {}).get("market_regime") or {}
    ind_d = (dossier or {}).get("industry_and_funnel") or {}
    ff = (dossier or {}).get("fundamentals_and_flows") or {}
    val_d = (dossier or {}).get("valuation_v41") or {}

    tech = R.get("tech") or {}
    plan = R.get("plan") or {}
    tr = R.get("trends") or {}
    val_r = R.get("val") or {}
    ind_r = R.get("ind") or {}
    simba_r = R.get("simba") or {}
    reg_r = R.get("regime") or {}

    as_of = (dossier or {}).get("as_of") or (str(tech.get("bar_date"))[:10] if tech.get("bar_date") is not None else "latest")
    stage = int(_num(pt.get("stage") if pt.get("stage") is not None else tech.get("stage"), 0) or 0)
    ma20 = _num(pt.get("ma20"))
    ma50 = _num(pt.get("ma50") if pt.get("ma50") is not None else tech.get("ma50"))
    ma200 = _num(pt.get("ma200") if pt.get("ma200") is not None else tech.get("ma200"))
    hi52 = _num(pt.get("hi52"))
    lo52 = _num(pt.get("lo52"))
    comp_rs = _num(pt.get("comp_rs") if pt.get("comp_rs") is not None else tech.get("comp_rs"))
    rs_3m = _num(pt.get("rs_3m") if pt.get("rs_3m") is not None else tech.get("rs_3m"))
    liq_cr = _num(pt.get("liq_20d_med_cr"))
    mcap_cr = _num(pt.get("mcap_cr"))
    if mcap_cr is None and _num(R.get("mcap")) is not None:
        mcap_cr = round(float(R["mcap"]) / 1e7, 0)

    gate1 = bool(fx.get("gate1", False)) if fx else (stage == 2)
    fx_state = str(fx.get("state") or plan.get("state") or "—")
    fx_action = str(fx.get("action") or plan.get("action") or "—")
    bbp = _num(fx.get("bbp"))
    rsi = _num(fx.get("rsi") if fx.get("rsi") is not None else tech.get("rsi"))
    adx = _num(fx.get("adx") if fx.get("adx") is not None else tech.get("adx"))
    atr = _num(fx.get("atr"))
    if atr is None:
        atr = round(px * 0.03, 2)
    atr_pct = _num(fx.get("atr_pct"), round(atr / max(px, 1e-6) * 100.0, 2)) or 3.0
    gap_guard_pct = _num(fx.get("atr_gap_guard_pct"), round(max(5.0, 1.5 * atr_pct), 1)) or 5.0
    anchor_low = _num(fx.get("anchor_low"))
    anchor_date = fx.get("anchor_date")
    bear_bars = fx.get("post_shp_bear_bars") or []
    bear_turn_cr = _num(fx.get("post_shp_bear_turn_cr"), 0.0) or 0.0
    bear_turn_mult = _num(fx.get("post_shp_bear_turn_mult"), 0.0) or 0.0
    has_post_shp_dump = len(bear_bars) >= 1 and bear_turn_mult >= 2.5

    # Valuation fields (prefer live Valuation v4.1 from dossier, fallback to snapshot R["val"])
    val_ok = val_d.get("status") == "OK" or (val_r.get("status") == "OK")
    val_rating = str(val_d.get("rating") or val_r.get("rating") or "N/A")
    val_conf = str(val_d.get("confidence") or val_r.get("confidence") or "—")
    p10 = _num(val_d.get("p10") if val_d.get("p10") is not None else val_r.get("p10"))
    p50 = _num(val_d.get("p50") if val_d.get("p50") is not None else val_r.get("p50"))
    p90 = _num(val_d.get("p90") if val_d.get("p90") is not None else val_r.get("p90"))
    bear_blend = _num(val_d.get("bear_blend")) or p10
    cf_px = _num(val_d.get("counterfactual_px"))
    cmp_pct = _num(val_d.get("cmp_pct") if val_d.get("cmp_pct") is not None else val_r.get("cmp_pct"))
    cmp_vs_bear = _num(val_d.get("cmp_vs_bear_pct"))
    if cmp_vs_bear is None and bear_blend and bear_blend > 0:
        cmp_vs_bear = round((px / bear_blend - 1.0) * 100.0, 1)
    q_grade = str(val_d.get("quality_grade") or val_r.get("q_grade") or "")
    q_note = str(val_d.get("quality_note") or val_r.get("q_note") or "")
    failed_gates = list(val_d.get("failed_gates") or [])
    spot_mult = _num(val_d.get("spot_mult") if val_d.get("spot_mult") is not None else val_r.get("spot_mult"))
    base_mult = _num(val_d.get("base_mult") if val_d.get("base_mult") is not None else val_r.get("base_mult"))
    peer_mult = _num(val_d.get("peer_median_mult"))
    mult_kind = str(val_d.get("mult_kind") or val_r.get("mult_kind") or "Multiple")
    mult_caution = q_grade.lower() in ("caution", "low") or "multiple recovery" in q_note.lower()

    # Macro Regime fields
    nifty_reg = (mr.get("nifty_regime") or {}).get("regime") or reg_r.get("regime") or "UNKNOWN"
    breadth_info = mr.get("breadth_regime") or {}
    breadth_reg = breadth_info.get("regime") or reg_r.get("breadth_regime") or "UNKNOWN"
    breadth_pct = _num(breadth_info.get("pct"))
    engine_mode = str(mr.get("engine_mode") or "UNKNOWN").upper()
    vix_info = mr.get("vix") or {}
    vix_close = _num(vix_info.get("close")) or _num(v3.get("vix"))
    vix_pctile = _num(vix_info.get("pctile_252"))
    rec_active = bool((mr.get("recovery_signals") or {}).get("active"))
    fii_net = _num(mr.get("fii_net_cash"))
    dii_net = _num(mr.get("dii_net_cash"))

    # Fundamentals & Cash-flow
    cash_hist = ff.get("annual_cash_history") or []
    q_hist = ff.get("quarterly_history") or []
    cf_verdict, latest_cfo_pat, latest_fcf_pat, neg_cfo_yrs = _cashflow_verdict(cash_hist)
    latest_q = q_hist[-1] if q_hist else {}
    prev_q = q_hist[-2] if len(q_hist) >= 2 else {}
    q_np_yoy = _num(latest_q.get("np_yoy"))
    q_sales_yoy = _num(latest_q.get("sales_yoy"))
    q_opm = _num(latest_q.get("opm_pct"))
    prev_opm = _num(prev_q.get("opm_pct"))
    latest_fy = cash_hist[-1] if cash_hist else {}
    latest_roce = _num(latest_fy.get("roce_pct"))
    latest_de = _num(latest_fy.get("de_ratio"))
    biz_score = _num(ff.get("biz_score") if ff.get("biz_score") is not None else tr.get("score"))
    biz_verdict = str(ff.get("biz_verdict") or tr.get("verdict") or "—")
    investing_phase = ff.get("investing_phase") or tr.get("investing")

    # Ownership & Smart Money
    shp = ff.get("institutional_shp") or {}
    deliv = ff.get("delivery_and_flags") or {}
    deals_tally = ff.get("deals_90d_tally") or {}
    nse_flags = str(deliv.get("nse_flags") or v3.get("surveillance") or "").strip()
    d_prom_q = _num(shp.get("d_prom_q"))
    d_fii_q = _num(shp.get("d_fii_q"))
    d_dii_q = _num(shp.get("d_dii_q"))
    d_inst_q = _num(shp.get("d_inst_q"))
    prom_pct = _num(shp.get("promoters"))
    deliv_pct = _num(deliv.get("deliv_pct"))
    deliv_ratio = _num(deliv.get("deliv_ratio"))

    # V3-Lean metrics
    v3b_rank = _num(v3.get("v3b_rank"))
    v3a_rank = _num(v3.get("v3a_rank"))
    v3b_rank_int = int(v3b_rank) if v3b_rank is not None else None
    v3a_rank_int = int(v3a_rank) if v3a_rank is not None else None
    v3_uni = _num(v3.get("universe_ranked_count"))
    v3_ret12 = _num(v3.get("ret_12m_10d_pct"))
    v3_fip = _num(v3.get("fip_ppos_pct"))
    v3_elig = v3.get("eligible")
    v3_fails = list(v3.get("failed_filters") or [])
    v3_surv = str(v3.get("surveillance") or nse_flags or "").strip()

    # ------------------------------------------------------------------
    # Anti-Hallucination Caveats & Data-Gap Flags
    # ------------------------------------------------------------------
    caveats: List[Dict[str, str]] = []
    if not val_ok:
        caveats.append({
            "severity": "info",
            "title": "Valuation v4.1 Unavailable",
            "detail": f"Model does not cover {sym} ({val_d.get('reason') or val_r.get('reason') or val_d.get('status') or 'no row'}). Anchor targets strictly to price structure / 2× risk.",
        })
    else:
        if mult_caution:
            caveats.append({
                "severity": "warning",
                "title": f"Valuation Quality '{q_grade or 'Caution'}' — Multiple-Recovery Reliance",
                "detail": (
                    f"{q_note or 'Fair value P50 leans on multiple re-rating'} "
                    f"(spot {_fmt(spot_mult)}× vs base {_fmt(base_mult)}× {mult_kind}). "
                    f"Anchor conservative expectations on zero-rerating Counterfactual {_inr(cf_px)}."
                ),
            })
        if failed_gates:
            caveats.append({
                "severity": "warning",
                "title": f"Valuation v4.1 Failed Gates: {', '.join(failed_gates)}",
                "detail": f"Model gates {', '.join(failed_gates)} failed (confidence: {val_conf}); treat P50 ({_inr(p50)}) with wider margin of safety.",
            })
    if has_post_shp_dump:
        dates_str = ", ".join(b["date"] for b in bear_bars[:4])
        caveats.append({
            "severity": "error",
            "title": f"Lagging SHP vs Post-SHP Heavy BEAR Liquidation ({len(bear_bars)} bar(s))",
            "detail": (
                f"Latest quarterly SHP is {shp.get('period') or 'lagging'}, but {len(bear_bars)} heavy BEAR bar(s) "
                f"({dates_str}) printed ₹{bear_turn_cr:,.1f} Cr ({bear_turn_mult:.1f}× normal daily turnover) with CLV < 0.35 AFTER the filing."
            ),
        })
    if v3_surv:
        blk = " (BLOCKS V3-Lean new entries!)" if v3.get("blocked_hard_surv") else " (soft surveillance watch)"
        caveats.append({
            "severity": "error" if v3.get("blocked_hard_surv") else "warning",
            "title": f"NSE Surveillance Active: {v3_surv}",
            "detail": f"Stock carries NSE surveillance tag '{v3_surv}'{blk}. Check margin/circuit rules before sizing.",
        })
    if latest_cfo_pat is not None and latest_cfo_pat < 0.80:
        caveats.append({
            "severity": "error",
            "title": f"Cash-Flow Quality Gate Failed (CFO/PAT {latest_cfo_pat:.2f}× < 0.80×)",
            "detail": f"{latest_fy.get('fy', 'Latest FY')} operating cash flow does not cover 80% of reported PAT (HFCL red flag).",
        })
    elif neg_cfo_yrs >= 1 and latest_cfo_pat is not None and latest_cfo_pat >= 0.80:
        caveats.append({
            "severity": "warning",
            "title": "Single-Year Cash-Flow Inflection Only",
            "detail": f"{latest_fy.get('fy', 'Latest FY')} CFO/PAT ({latest_cfo_pat:.2f}×) followed {neg_cfo_yrs} prior negative-CFO year(s); confirm H1/next-FY sustainability.",
        })
    if not cash_hist:
        caveats.append({
            "severity": "info",
            "title": "Annual Cash-Flow Table Missing",
            "detail": "No multi-year annual cash-flow history on file in Screener cache — verify CFO/PAT and FCF manually before deploying GARP capital.",
        })
    if council_err:
        caveats.append({"severity": "info", "title": "Partial Telemetry Note", "detail": council_err})

    # ------------------------------------------------------------------
    # Explicit Engine Disagreements Detector
    # ------------------------------------------------------------------
    disagreements: List[str] = []
    is_val_buy = val_ok and ("BUY" in val_rating.upper())
    is_val_over = val_ok and ("SELL" in val_rating.upper() or (cmp_pct is not None and cmp_pct >= 75))
    if is_val_buy and ((v3b_rank_int is not None and v3b_rank_int > 54) or stage in (3, 4)):
        disagreements.append(
            f"**GARP Valuation vs Momentum Split:** Valuation v4.1 rates **{val_rating}** (P{_fmt(cmp_pct, '.0f')}, Bear {_inr(bear_blend)}), "
            f"but chart is **Stage {stage}**"
            + (f" and **V3-Lean V3B Rank is #{v3b_rank_int}** (> #54 exit threshold)." if v3b_rank_int is not None else ".")
        )
    if stage == 2 and (latest_cfo_pat is not None and latest_cfo_pat < 0.80):
        disagreements.append(
            f"**Chart vs Cash-Flow Conflict:** Price is in a **Stage-2 uptrend**, but latest annual **CFO/PAT is {latest_cfo_pat:.2f}× (< 0.80×)** — earnings quality lags the tape."
        )
    if stage == 2 and (q_np_yoy is not None and q_np_yoy <= 0):
        disagreements.append(
            f"**Price vs Quarterly Earnings Conflict:** Stage-2 chart conflicts with shrinking latest quarterly PAT (**{q_np_yoy:+.1f}% YoY**)."
        )
    if v3b_rank_int is not None and v3b_rank_int <= 54 and is_val_over:
        disagreements.append(
            f"**V3-Lean Momentum vs Valuation Stretch:** Stock is a **V3-Lean Top-54 leader (#{v3b_rank_int})**, "
            f"while Valuation v4.1 flags **{val_rating}** (P{_fmt(cmp_pct, '.0f')} vs P50 {_inr(p50)}) — treat as a momentum trail, NOT a value buy."
        )
    _veto_is_risky = (
        fx_state == "VETO"
        and (
            stage != 2
            or (ma50 is not None and px < ma50)
            or (rs_3m is not None and rs_3m > 25.0)
        )
    )
    if (R["verdict"]["tag"].startswith("ACTIONABLE") or (simba_r and (_num(simba_r.get("score")) or 0) >= 65)) and (_veto_is_risky or has_post_shp_dump):
        _fx_rsn = (
            f"Forensics v6 is **{fx_state}**"
            + (" (Super RS > +25 exhaustion crack)" if (fx_state == "VETO" and rs_3m is not None and rs_3m > 25.0) else "")
        )
        disagreements.append(
            f"**Funnel/SIMBA vs Forensics Microstructure:** Surface screens look constructive, but {_fx_rsn}"
            + (f" with **₹{bear_turn_cr:,.1f} Cr ({bear_turn_mult:.1f}× daily)** post-SHP heavy selling overhead." if has_post_shp_dump else ".")
        )
    if (fx_action == "BUY NOW" or is_val_buy) and (engine_mode in ("CAUTION", "DEFENSIVE") or (vix_close is not None and vix_close >= 20)):
        disagreements.append(
            f"**Stock Setup vs Macro Regime Headwind:** Individual setup shows opportunity, but Macro Engine is **{engine_mode}** "
            f"(Nifty {nifty_reg}, Breadth {breadth_reg}"
            + (f" {breadth_pct:.0f}%" if breadth_pct is not None else "")
            + (f", VIX {vix_close:.1f}" if vix_close is not None else "")
            + ") — enforce regime-scaled sizing."
        )
    if investing_phase:
        disagreements.append(
            f"**Capex Investing-Phase Distortion:** Active capex phase ({investing_phase.get('text', 'elevated asset growth')}) temporarily depresses headline ROCE/margins — separate capex gestation from structural moat decay."
        )

    # ------------------------------------------------------------------
    # Multi-Engine Alignment Table (Section 1)
    # ------------------------------------------------------------------
    fn_score = ind_d.get("funnel_score")
    fn_grade = ind_d.get("funnel_grade")
    pass_cnt = sum(1 for v_ok in (R.get("passes") or {}).values() if v_ok is True)
    tot_cnt = sum(1 for v_ok in (R.get("passes") or {}).values() if v_ok is not None)

    v3_status = "Not in V3-Lean cache"
    v3_sig = "NEUTRAL"
    if v3.get("available"):
        rk_txt = f"V3B #{v3b_rank_int}" if v3b_rank_int is not None else "Unranked"
        if v3_uni:
            rk_txt += f"/{int(v3_uni)}"
        if v3a_rank_int is not None:
            rk_txt += f" (V3A #{v3a_rank_int})"
        filt_txt = "All 8 filters PASS" if v3_elig else (f"Fails: {', '.join(v3_fails)}" if v3_fails else "Filter fail")
        hold_txt = " · HELD in V3B" if v3.get("in_holdings") else (" · Top-25 Candidate" if v3.get("in_top25") else "")
        v3_status = (
            f"{rk_txt} · Ret12M-10d {_pct(v3_ret12)} · RawFIP {_pct(v3_fip, signed=False)} · {filt_txt}"
            + (f" · Surv: {v3_surv}" if v3_surv else "")
            + hold_txt
        )
        if v3b_rank_int is not None and v3b_rank_int <= 25 and v3_elig:
            v3_sig = "BULLISH"
        elif v3b_rank_int is not None and v3b_rank_int <= 54:
            v3_sig = "HOLD / TRAIL"
        else:
            v3_sig = "EXIT / OUTSIDE"

    agr_txt = (
        f"{'ACTIVE' if agr['active'] else 'Inactive'} ({agr['votes']}/{agr['max_votes']} votes: {', '.join(agr['engines']) or 'none'}; last {agr['last_agree'] or '—'})"
        if agr["found"]
        else "No recent Agreement trigger"
    )
    if dna3["held"]:
        agr_txt += f" · DNA3 Held ({_fmt(dna3['weight_pct'])}% wt)"

    simba_txt = (
        f"Score {_fmt(simba_r.get('score'), '.0f')}/100 (Grade {simba_r.get('grade', '—')})"
        + (f" · Gates: {simba_r['gates']}" if simba_r.get("gates") else " · No gates hit")
        + (f" · Caution {int(tech['caution'])}" if _num(tech.get("caution"), 0) else "")
        if simba_r
        else f"Stage {stage} · Ghoomega {str(tech.get('g_bits', '')).count('1')}/7 · Machayega {str(tech.get('m_bits', '')).count('1')}/5"
    )

    val_txt = (
        f"{val_rating} (P{_fmt(cmp_pct, '.0f')}) · Bear {_inr(bear_blend)} ({_pct(cmp_vs_bear)}) · "
        f"P10 {_inr(p10)} · P50 {_inr(p50)} · CF {_inr(cf_px)}"
        + (f" · Quality: {q_grade}" if q_grade else "")
        + (f" · Failed: {','.join(failed_gates)}" if failed_gates else "")
        if val_ok
        else f"Unavailable ({val_d.get('reason') or val_r.get('reason') or 'not covered'})"
    )

    macro_txt = (
        f"Nifty {nifty_reg} · Breadth {breadth_reg}"
        + (f" ({breadth_pct:.1f}% >200D)" if breadth_pct is not None else "")
        + f" · Engine {engine_mode}"
        + (f" · VIX {vix_close:.1f}" + (f" (P{vix_pctile:.0f})" if vix_pctile is not None else "") if vix_close is not None else "")
        + (f" · FII+DII {fii_net + dii_net:+,.0f} Cr" if (fii_net is not None and dii_net is not None) else "")
    )

    multi_engine_table = [
        {
            "Engine": "Trend Scanner / Funnel",
            "Signal": R["verdict"]["tag"],
            "Reading": (
                f"Scanner {tech.get('scanner', '—')} · Funnel {pass_cnt}/{tot_cnt} pass"
                + (f" (Score {_fmt(fn_score, '.0f')}/{fn_grade})" if fn_score is not None else "")
                + (f" · Industry {ind_r.get('industry')} #{ind_r.get('rank')}/{ind_r.get('of')} ({str(ind_r.get('group', '')).upper()})" if ind_r else "")
            ),
        },
        {
            "Engine": "SIMBA",
            "Signal": (f"Grade {simba_r.get('grade', '—')}" if simba_r else f"Stage {stage}"),
            "Reading": simba_txt,
        },
        {
            "Engine": "Agreement / DNA3",
            "Signal": ("ACTIVE" if agr["active"] else ("DNA3 HELD" if dna3["held"] else "NONE")),
            "Reading": agr_txt,
        },
        {
            "Engine": "⚡ V3-Lean (30CAGR)",
            "Signal": v3_sig,
            "Reading": v3_status,
        },
        {
            "Engine": "Technicals / Stage",
            "Signal": f"Stage {stage} · {fx_action}",
            "Reading": (
                f"Gate-1={gate1} · State={fx_state} · CompRS {_fmt(comp_rs, '+.1f')} · 3M RS {_fmt(rs_3m, '+.1f')} · "
                f"RSI {_fmt(rsi, '.0f')} · ADX {_fmt(adx, '.0f')} · BBP {_fmt(bbp, '.0f')} · ATR {atr_pct:.1f}%"
            ),
        },
        {
            "Engine": "Valuation v4.1",
            "Signal": val_rating if val_ok else "N/A",
            "Reading": val_txt,
        },
        {
            "Engine": "Macro Regime",
            "Signal": engine_mode,
            "Reading": macro_txt,
        },
    ]

    # ------------------------------------------------------------------
    # 3-Expert Council Synthesis (Reusing run_quant_council!)
    # ------------------------------------------------------------------
    chair_verdict = (council or {}).get("chair_verdict") or R["verdict"]["tag"]
    vote_traj = (council or {}).get("vote_trajectory") or "N/A"
    vote_flipped = bool((council or {}).get("vote_flipped", False))
    chair_headline = (council or {}).get("chair_headline") or R["verdict"]["why"]

    bull_pros: List[str] = []
    bear_cons: List[str] = []
    if council:
        r1 = council.get("round1") or {}
        for m in ("mom_trader", "garp_investor", "hybrid_pm"):
            for ev in (r1.get(m) or {}).get("key_evidence") or []:
                if ev and ev not in bull_pros:
                    bull_pros.append(ev)
            for rf in (r1.get(m) or {}).get("key_red_flags") or []:
                if rf and rf not in bear_cons:
                    bear_cons.append(rf)
    for ch in (ind_d.get("chips_pros") or []):
        if ch and ch not in bull_pros:
            bull_pros.append(ch)
    for ch in (ind_d.get("chips_cons") or []):
        if ch and ch not in bear_cons:
            bear_cons.append(ch)
    if not bull_pros:
        bull_pros.append(f"Business score {_fmt(biz_score, '.0f')} ({biz_verdict}); price ₹{px:,.1f}.")
    if not bear_cons:
        bear_cons.append(R["verdict"]["why"])

    bear_contra = (council or {}).get("bear_contra_statement") or "Verify cash-flow sustainability and overhead supply before sizing."
    bull_contra = (council or {}).get("bull_contra_statement") or "Staying 0% risks gap-up opportunity cost if macro breadth shifts to RECOVERY."

    # ------------------------------------------------------------------
    # Section 2 — Best Potential Play
    # ------------------------------------------------------------------
    raw_risk_pct = _num(plan.get("risk_pct"))
    play_label, strategy_fit = _classify_play(
        stage=stage,
        gate1=gate1,
        fx_action=fx_action,
        fx_state=fx_state,
        comp_rs=comp_rs,
        bbp=bbp,
        v3_rank=v3b_rank_int,
        v3_eligible=v3_elig if isinstance(v3_elig, bool) else None,
        val_ok=val_ok,
        val_rating=val_rating,
        cmp_vs_bear=cmp_vs_bear,
        cmp_pct=cmp_pct,
        cfo_pat=latest_cfo_pat,
        q_np_yoy=q_np_yoy,
        has_post_shp_dump=has_post_shp_dump,
        risk_pct=raw_risk_pct,
        chair_verdict=chair_verdict,
    )

    # Extract concrete sizing & trigger from Council playbooks + Forensics
    vol_req = "1.8×" if (liq_cr or 0) >= 150.0 else "3.0×"
    ma50_reclaim = round(max(ma50 or px, ma20 or px) * 1.002, 1)
    max_bear_close = max((_num(b.get("close"), 0.0) or 0.0) for b in bear_bars) if bear_bars else 0.0
    bear_clear_px = round(max(max_bear_close, ma50_reclaim) + 1.0, 1) if max_bear_close > 0 else round(ma50_reclaim * 1.02, 1)

    if play_label in ("Stage-2 Momentum Ride", "Tight-Squeeze Breakout"):
        entry_ref = _num(plan.get("entry"), px) or px
        gap_cap = round(entry_ref * (1.0 + gap_guard_pct / 100.0), 1)
        entry_trigger = (
            f"Enter near {_inr(entry_ref, 1)} on {vol_req}+ volume & CLV >= 0.50 (Gate-1=True); "
            f"enforce **{gap_guard_pct:.1f}% ATR gap guard** (do not chase > {_inr(gap_cap, 1)})."
        )
        size_base = _num(plan.get("size_pct"))
        sizing_txt = (
            f"Starter **3%–5%** (funnel risk-sized: {_fmt(size_base, '.0f')}%{' — halved' if plan.get('half') else ''}); "
            f"V3-Lean equal-weight slot = **8.33%** per tranche (max 25% drift cap)."
        )
    elif "GARP" in play_label:
        entry_ref = min(px, bear_blend) if (bear_blend and px > bear_blend * 1.05) else px
        entry_trigger = (
            f"Staged Valuation Ladder: **Starter 1%–2%** near CMP {_inr(px, 1)}, **+2%** at P10 {_inr(p10)}, "
            f"**+2%–3%** at Bear Blend {_inr(bear_blend)} (require CLV >= 0.55 absorption; do not chase > Counterfactual {_inr(cf_px)})."
        )
        sizing_txt = (
            f"Starter **1%–2%** now, max **6%–8%** blended (strict **<= 10% cap** for unconfirmed Stage-3/4 entries; "
            f"halve immediate tranche if VIX >= 17 or post-SHP bear supply is active)."
        )
    elif "Hold & Trail" in play_label:
        entry_ref = px
        entry_trigger = (
            f"No fresh chase at CMP {_inr(px, 1)}; **hold existing shares** and add only on low-volume pullback to MA20 ({_inr(ma20, 1)}) / MA50 ({_inr(ma50, 1)}) with CLV >= 0.55."
        )
        sizing_txt = "Hold existing weight; **V3-Lean Uncapped Winner Drift Rule** — let run up to **25% MV**, trim back to **20%** only if > 25%."
    elif "Avoid" in play_label:
        entry_ref = ma50_reclaim
        entry_trigger = (
            f"**0% allocation today.** Revisit ONLY after Stage-2 reclaim above MA50 ({_inr(ma50, 1)}) & MA200 ({_inr(ma200, 1)}) "
            f"with {vol_req}+ bull anchor and verified Q PAT YoY > 0% + CFO/PAT >= 0.80×."
        )
        sizing_txt = "**0.0% weight** (rotate capital to Stage-2 / V3-Lean Top-25 leaders)."
    else:
        entry_ref = bear_blend if (is_val_buy and bear_blend and bear_blend < px) else ma50_reclaim
        gap_cap = round(ma50_reclaim * (1.0 + gap_guard_pct / 100.0), 1)
        entry_trigger = (
            f"**Path A (Value Sniper):** Flush into Bear Blend {_inr(bear_blend)} with CLV >= 0.55 absorption bar. "
            f"**Path B (Momentum Reclaim):** Daily close > {_inr(ma50_reclaim, 1)}"
            + (f" (full supply clear > {_inr(bear_clear_px, 1)})" if has_post_shp_dump else "")
            + f" on {vol_req}+ vol & CLV >= 0.60 within {gap_guard_pct:.1f}% gap guard (<= {_inr(gap_cap, 1)})."
        )
        sizing_txt = (
            f"**0% today** (watchlist); deploy **2%–3%** pilot on Path A or Path B trigger, scaling to **5%–6%** max once Stage-2 + Gate-1 confirm."
        )

    macro_scaling = (
        f"Current Macro: **{engine_mode}** (Nifty {nifty_reg}, Breadth {breadth_reg}"
        + (f" {breadth_pct:.0f}%" if breadth_pct is not None else "")
        + (f", VIX {vix_close:.1f}" if vix_close is not None else "")
        + "). "
        + (
            "V3-Lean VIX Shield is **RISK-ON** (VIX <= 25); full slot sizing allowed on valid triggers, scale aggressively if Breadth > 55% or RECOVERY=True."
            if (vix_close is None or vix_close <= 25.0)
            else "V3-Lean VIX Shield **PAUSES NEW BUYS** (VIX > 25); hold cash in 6% LIQUIDBEES until VIX < 25 and cut pro-rata if VIX > 30.25."
        )
    )

    # ------------------------------------------------------------------
    # Section 3 — Zero-Collision Hard Stoploss, Invalidation & Tiered Targets
    # ------------------------------------------------------------------
    raw_stop = _num(plan.get("stop")) or _num(fx.get("stop"))
    min_atr_buf = round(1.5 * atr, 2)
    two_atr_buf = round(2.0 * atr, 2)
    stop_collision_note = ""

    # Determine clean non-overlapping hard technical stop (>= 1.5x ATR from entry_ref)
    if "GARP" in play_label and bear_blend and bear_blend > 0:
        tech_stop = round(bear_blend - two_atr_buf, 1)
        stop_basis = f"2.0×ATR below Bear Blend ({_inr(bear_blend)} − ₹{two_atr_buf:,.1f})"
        if ma200 and abs(bear_blend - ma200) < min_atr_buf:
            stop_collision_note = (
                f"Stop-collision avoided: Bear Blend ({_inr(bear_blend)}) sits < 1.5×ATR from MA200 ({_inr(ma200)}); "
                f"widened structural stop to 2.0×ATR below Bear Blend ({_inr(tech_stop, 1)}) to prevent noise whipsaw."
            )
    else:
        cand_stop = raw_stop if (raw_stop and 0 < raw_stop < entry_ref) else round(entry_ref - two_atr_buf, 1)
        dist_from_ent = entry_ref - cand_stop
        if dist_from_ent < min_atr_buf:
            widened = round(entry_ref - min_atr_buf, 1)
            stop_collision_note = (
                f"Zero-collision ATR guard triggered: raw Forensics/MA stop ({_inr(cand_stop, 1)}) is only "
                f"{dist_from_ent / max(atr, 1e-6):.2f}× ATR (< 1.5× ATR) below entry ({_inr(entry_ref, 1)}). "
                f"Widened hard stop to **{_inr(widened, 1)}** (1.5× ATR = ₹{min_atr_buf:,.1f} buffer)."
            )
            tech_stop = widened
            stop_basis = f"1.5×ATR zero-collision floor (widened from raw {_inr(cand_stop, 1)})"
        else:
            tech_stop = round(cand_stop, 1)
            anchor_support_txt = (
                f"; Anchor Low floor {_inr(anchor_low, 1)}"
                if (anchor_low and anchor_low < entry_ref)
                else ""
            )
            stop_basis = (
                f"Structural stop ({dist_from_ent / max(atr, 1e-6):.1f}× ATR below entry{anchor_support_txt})"
            )

    overhead_anchor_note = (
        f"Broken prior buyer floor at {_inr(anchor_low, 1)} ({(anchor_low / px - 1.0) * 100.0:+.1f}% above CMP) now sits overhead as resistance."
        if (anchor_low and anchor_low >= px)
        else ""
    )

    risk_rupees = max(entry_ref - tech_stop, 0.01)
    risk_pct_eff = round(risk_rupees / max(entry_ref, 1e-6) * 100.0, 1)

    v3_exit_rule = (
        f"**V3-Lean / Systematic Exit:** Exit on next tranche rebalance if full-universe **V3B Rank drops > #54** "
        + (f"(currently **#{v3b_rank_int}** -> {'buffer ' + str(54 - v3b_rank_int) + ' slots' if v3b_rank_int <= 54 else 'ALREADY OUTSIDE #54'}). " if v3b_rank_int is not None else "(unranked in cache). ")
        + f"Pause new buys if **India VIX > 25.0**; pro-rata crisis cut if **India VIX > 30.25**. "
        + f"Trend-following exit: weekly close below MA50 ({_inr(ma50, 1)}) / Stage-3 breakdown or {15 if engine_mode == 'BULL' else (10 if engine_mode == 'DEFENSIVE' else 12)}% regime trail."
    )

    fund_invalidation = (
        f"**Fundamental Thesis Invalidation (Immediate Review/Exit):** "
        f"(1) Latest **Q PAT YoY <= 0%** (value-trap floor), "
        f"(2) Annual/H1 **CFO/PAT < 0.80×** (HFCL cash-flow rule), "
        f"(3) **D/E > 0.80×** or 2 consecutive quarters of **OPM compression > 300 bps**, "
        f"(4) Unabsorbed promoter stake cut (`dProm <= -1.0 pp` QoQ), or "
        f"(5) **-25% catastrophe circuit breaker** (~{_inr(entry_ref * 0.75)}) with mandatory 60-day cooldown."
    )

    # Tiered Targets with explicit R:R ratios
    def _rr(tgt: Optional[float]) -> Tuple[str, str]:
        if tgt is None or tgt <= entry_ref:
            if tgt is None:
                return "—", "—"
            return f"{(tgt / entry_ref - 1.0) * 100.0:+.1f}%", "< 0 (below entry)"
        up = (tgt / entry_ref - 1.0) * 100.0
        rr = (tgt - entry_ref) / risk_rupees
        return f"{up:+.1f}%", f"{rr:.1f} : 1"

    cons_px = cf_px if (cf_px and cf_px > entry_ref) else round(entry_ref + 2.0 * risk_rupees, 1)
    cons_basis = (
        "Zero-rerating Counterfactual (Valuation v4.1)"
        if (cf_px and cf_px > entry_ref)
        else (f"2.0× Risk Reference (Counterfactual {_inr(cf_px)} is below entry)" if cf_px else "2.0× Risk Reference (Valuation N/A)")
    )
    cons_up, cons_rr = _rr(cons_px)

    base_px = p50 if (p50 and p50 > entry_ref) else (hi52 if (hi52 and hi52 > entry_ref) else round(entry_ref + 3.0 * risk_rupees, 1))
    base_caveat = f" [Caveat: Quality '{q_grade}' — multiple-recovery driven]" if (p50 and mult_caution) else ""
    base_basis = (
        f"Valuation v4.1 P50 Fair Value{base_caveat}"
        if (p50 and p50 > entry_ref)
        else (f"52W High Reclaim (Valuation P50 {_inr(p50)} below entry)" if p50 else "3.0× Risk / Prior High Reference")
    )
    base_up, base_rr = _rr(base_px)

    stretch_px = max(x for x in (p90 or 0.0, hi52 or 0.0, round(entry_ref * 1.35, 1)) if x > 0)
    stretch_up, stretch_rr = _rr(stretch_px)
    stretch_basis = (
        "Uncapped Winner Drift Rule (P90 / 52W Breakout — hold until V3-Lean #54 or regime trail; trim only > 25% MV -> 20%)"
    )

    targets = [
        {"tier": "Conservative Target", "price": round(cons_px, 1), "upside": cons_up, "rr": cons_rr, "basis": cons_basis},
        {"tier": "Base Target", "price": round(base_px, 1), "upside": base_up, "rr": base_rr, "basis": base_basis},
        {"tier": "Stretch / Trailing Target", "price": round(stretch_px, 1), "upside": stretch_up, "rr": stretch_rr, "basis": stretch_basis},
    ]

    # ------------------------------------------------------------------
    # Section 4 — Future Business Directions (3 Scenarios + 5-Row Scorecard)
    # ------------------------------------------------------------------
    ind_name = (ind_r or {}).get("industry") or R.get("industry") or R.get("sector") or "its sector"
    downside_floor = bear_blend or p10 or round(px * 0.80, 1)
    floor_dd = round((downside_floor / px - 1.0) * 100.0, 1)

    path_a = {
        "name": "Path A — Bull / Re-Rating Compounder (12–24M)",
        "catalyst": (
            f"{R['name']} sustains >20% earnings compounding with intact/expanding OPM (currently {_fmt(q_opm)}%)"
            + (f" as active capex assets commission and ROCE rebounds above {_fmt(latest_roce, '.0f')}%" if investing_phase else f" while defending {_fmt(latest_roce, '.0f')}% ROCE")
            + f", pulling {ind_name} back into leadership and restoring institutional accumulation."
        ),
        "early_kpis": [
            f"Quarterly Sales YoY >= 15% and PAT YoY >= 20% for 2 straight quarters (latest: Sales {_pct(q_sales_yoy)}, PAT {_pct(q_np_yoy)}).",
            f"Verified H1/FY operating cash flow maintaining CFO/PAT >= 0.85× and FCF/PAT >= 0.50× (latest: {_fmt(latest_cfo_pat, '.2f')}×).",
            f"Price reclaims/holds Stage-2 (Close > MA50 {_inr(ma50, 1)} > MA200 {_inr(ma200, 1)}) with V3-Lean V3B Rank climbing into Top-54.",
        ],
        "target_zone": f"Zero-rerating {_inr(cons_px)} → Re-rating {_inr(base_px)}–{_inr(stretch_px)}",
    }

    path_b = {
        "name": "Path B — Base / Time-Correction Grind (12–24M)",
        "catalyst": (
            f"Decent 10%–18% profit growth gets offset by valuation multiple digestion "
            + (f"(spot {_fmt(spot_mult)}× vs peer {_fmt(peer_mult)}× {mult_kind}) " if spot_mult else "")
            + f"and sideways base churn while {ind_name} digests macro volatility ({engine_mode}) and overhead supply."
        ),
        "early_kpis": [
            f"**Hold Patience Signal:** Quarterly PAT stays positive (10%–18% YoY), OPM holds within ±150 bps of {_fmt(q_opm)}%, and price holds above Bear Blend {_inr(bear_blend)}.",
            f"**Opportunity-Cost Exit Signal:** 2+ quarters of negative CompRS (< 0) and V3-Lean Rank stuck > #150 while Nifty Breadth shifts to BULL/RECOVERY — rotate idle momentum slots to Top-25 leaders.",
        ],
        "target_zone": f"Range-bound {_inr(p10 or bear_blend)} – {_inr(cons_px)}",
    }

    path_c = {
        "name": "Path C — Bear / Thesis-Break Downside (12–24M)",
        "catalyst": (
            "Earnings deceleration or margin compression (> 300 bps OPM drop), working-capital/capex cash drain (CFO/PAT < 0.80×), "
            + (f"continued post-SHP institutional liquidation (₹{bear_turn_cr:,.1f} Cr already printed), " if has_post_shp_dump else "promoter/FII distribution, ")
            + f"or {ind_name} cyclical slowdown triggers simultaneous EPS cuts and multiple de-rating."
        ),
        "early_kpis": [
            f"Latest Q PAT YoY turns <= 0% or OPM breaks > 300 bps below {_fmt(q_opm)}%.",
            f"CFO/PAT slips < 0.80× or D/E rises > 0.80× (currently {_fmt(latest_de, '.2f')}×).",
            f"Weekly breakdown below hard stop {_inr(tech_stop, 1)} / MA200 ({_inr(ma200, 1)}) into Stage-4 distribution.",
        ],
        "target_zone": f"Downside Floor: Bear Blend / P10 {_inr(downside_floor)} ({floor_dd:+.1f}% vs CMP) · Catastrophe -25% {_inr(px * 0.75)}",
    }

    diligence_qs = list((council or {}).get("diligence_questions") or [])
    ext_diligence_metric = (
        diligence_qs[0]
        if diligence_qs
        else f"Concall order-book / capacity utilization, pricing power, and management guidance for {ind_name}."
    )

    scorecard = [
        {
            "Dimension": "1. Financial (Earnings & Margins)",
            "Current Telemetry": f"Qtr ({latest_q.get('qtr', '—')}): Sales {_pct(q_sales_yoy)}, PAT {_pct(q_np_yoy)}, OPM {_fmt(q_opm)}% · Biz {_fmt(biz_score, '.0f')}",
            "Green Threshold (Next 2Q)": f"Sales YoY >= 12%, PAT YoY >= 15%, OPM stable within 100 bps of {_fmt(q_opm)}%",
            "Red Threshold (Exit / Downgrade)": "Q PAT YoY <= 0% OR 2Q consecutive OPM drop > 300 bps",
        },
        {
            "Dimension": "2. Cash-Flow & Balance Sheet",
            "Current Telemetry": f"{latest_fy.get('fy', 'Latest FY')}: CFO/PAT {_fmt(latest_cfo_pat, '.2f')}×, FCF/PAT {_fmt(latest_fcf_pat, '.2f')}×, D/E {_fmt(latest_de, '.2f')}×, ROCE {_fmt(latest_roce, '.0f')}%",
            "Green Threshold (Next 2Q)": "H1/FY CFO/PAT >= 0.85×, FCF positive (ex-growth capex), D/E <= 0.60×",
            "Red Threshold (Exit / Downgrade)": "CFO/PAT < 0.80× (HFCL rule), receivable/inventory days spike, or D/E > 0.80×",
        },
        {
            "Dimension": "3. Ownership & Governance",
            "Current Telemetry": (
                f"{shp.get('period', 'SHP')}: Prom {_fmt(prom_pct, '.1f')}% ({_fmt(d_prom_q, '+.2f')}pp), Inst {_fmt(d_inst_q, '+.2f')}pp"
                + (f" · Post-SHP BEAR ₹{bear_turn_cr:,.0f}Cr" if has_post_shp_dump else f" · Deliv {_fmt(deliv_pct, '.0f')}%")
            ),
            "Green Threshold (Next 2Q)": "Promoter steady (>= 0pp), FII+DII accumulating (+1pp QoQ), zero unabsorbed block dumps",
            "Red Threshold (Exit / Downgrade)": "Promoter dump <= -1.0pp QoQ, rising pledge, or repeated >2.5× heavy BEAR CLV<0.35 bars",
        },
        {
            "Dimension": "4. Technical & V3-Lean",
            "Current Telemetry": (
                f"Stage {stage}, Gate-1={gate1}, CompRS {_fmt(comp_rs, '+.1f')}, "
                + (f"V3B #{v3b_rank_int}" if v3b_rank_int is not None else "V3B unranked")
                + (f", Surv: {v3_surv}" if v3_surv else "")
            ),
            "Green Threshold (Next 2Q)": f"Stage-2 above MA50 ({_inr(ma50, 1)}) & MA200 ({_inr(ma200, 1)}), CompRS > +5, V3B Rank <= #54",
            "Red Threshold (Exit / Downgrade)": f"Close < Hard Stop {_inr(tech_stop, 1)}, Stage-4 breakdown, V3B > #54, or Hard ASM/GSM",
        },
        {
            "Dimension": "5. External / Concall Diligence",
            "Current Telemetry": "Not captured in automated dashboard numbers — verify via earnings call / exchange filings",
            "Green Threshold (Next 2Q)": f"Management confirms: {ext_diligence_metric}",
            "Red Threshold (Exit / Downgrade)": "Guidance cut, delayed capex commissioning, regulatory/client concentration shock, or auditor remark",
        },
    ]

    # ------------------------------------------------------------------
    # 5-Line ELI12 Executive Cheat Sheet + Scenario Math Table (Pure ₹ & %, Zero ATR Jargon)
    # ------------------------------------------------------------------
    base_vs_cf_pct = (
        round((base_px / cons_px - 1.0) * 100.0, 1)
        if (cons_px and cons_px > 0 and base_px and base_px > cons_px)
        else None
    )
    rerating_warn = bool(base_vs_cf_pct is not None and base_vs_cf_pct >= 25.0)
    rerating_tag = (
        f" (⚠️ +{base_vs_cf_pct:.0f}% above Realistic — relies on P/E expansion)"
        if rerating_warn
        else ""
    )

    def _rr_pair(ent_p: float, stp_p: float, tgt_p: float) -> Tuple[str, str, str]:
        rk_pct = max((1.0 - stp_p / max(ent_p, 1e-6)) * 100.0, 0.1)
        up_pct = (tgt_p / max(ent_p, 1e-6) - 1.0) * 100.0
        rr_val = (tgt_p - ent_p) / max(ent_p - stp_p, 0.01)
        qual = "Strong edge" if rr_val >= 3.0 else ("Clean swing" if rr_val >= 2.0 else ("Modest" if rr_val >= 1.5 else "Poor / Coin flip"))
        return f"-{rk_pct:.1f}%", f"{up_pct:+.1f}%", f"{rr_val:.1f} : 1 ({qual})"

    is_dual_wait = play_label == "Watchlist — Wait for Trigger"
    cheat_sheet_rows: List[Dict[str, str]] = []

    if is_dual_wait:
        pa_px = bear_blend if (bear_blend and bear_blend < px) else round(px * 0.92, 1)
        pa_vs_cmp = (pa_px / px - 1.0) * 100.0
        pa_stop = round(pa_px - two_atr_buf, 1)
        pa_rk, pa_up, pa_rr = _rr_pair(pa_px, pa_stop, cons_px)

        pb_px = ma50_reclaim
        pb_vs_cmp = (pb_px / px - 1.0) * 100.0
        pb_full = bear_clear_px if has_post_shp_dump else None
        pb_max = round(pb_px * (1.0 + gap_guard_pct / 100.0), 1)
        pb_max_vs_cmp = (pb_max / px - 1.0) * 100.0
        pb_stop = round(pb_px - two_atr_buf, 1)
        pb_rk, pb_up, pb_rr = _rr_pair(pb_px, pb_stop, cons_px)

        now_stop = pa_stop if pa_stop < px else tech_stop
        now_rk, now_up, now_rr = _rr_pair(px, now_stop, cons_px)

        if (biz_score or 0) >= 65 and (stage != 2 or not gate1):
            cs_tldr = (
                f"Strong business ({_fmt(biz_score, '.0f')}/100), weak chart — {_inr(px, 1)} is no-man's-land. "
                f"Wait for either a panic dip to {_inr(pa_px)} ({pa_vs_cmp:+.1f}%) or a high-volume breakout above {_inr(pb_px, 1)} ({pb_vs_cmp:+.1f}%)."
            )
        else:
            cs_tldr = (
                f"Stock is stuck in the middle at {_inr(px, 1)}. "
                f"Wait for either a dip to {_inr(pa_px)} ({pa_vs_cmp:+.1f}%) or a high-volume breakout above {_inr(pb_px, 1)} ({pb_vs_cmp:+.1f}%)."
            )

        cs_verdict = (
            f"{chair_verdict} — "
            + (f"Council flipped to WAIT ({vote_traj}) because chart damage beat fundamentals" if vote_flipped else f"Council {vote_traj}")
            + f" · Funnel: {R['verdict']['tag']}"
        )
        cs_play = f"Wait for one of two clear edges — don't buy in the middle at {_inr(px, 1)}"
        cs_entry = (
            f"**Path A (Dip Buy):** {_inr(pa_px)} ({pa_vs_cmp:+.1f}% below today) on a strong bounce closing in the day's upper half. "
            f"**Path B (Breakout):** Close > {_inr(pb_px, 1)} ({pb_vs_cmp:+.1f}%)"
            + (f", full resistance clears > {_inr(pb_full, 1)} ({(pb_full / px - 1.0) * 100.0:+.1f}%)" if pb_full else "")
            + f" on {vol_req}+ normal volume; don't chase > {_inr(pb_max, 1)} ({pb_max_vs_cmp:+.1f}%)."
        )
        cs_stop = (
            f"**If Path A ({_inr(pa_px)}):** Stop {_inr(pa_stop, 1)} ({pa_rk} risk) | "
            f"**If Path B ({_inr(pb_px, 1)}):** Stop {_inr(pb_stop, 1)} ({pb_rk} risk)"
            + (f" · ⚠️ {overhead_anchor_note}" if overhead_anchor_note else "")
        )
        cs_target = (
            f"**Realistic Target** (earnings only, no P/E hype): **{_inr(cons_px)}** "
            f"({pa_up} / {pa_rr.split(' (')[0]} on Path A · {pb_up} / {pb_rr.split(' (')[0]} on Path B) | "
            f"**Base:** {_inr(base_px)}{rerating_tag} | **Stretch:** {_inr(stretch_px)}"
        )
        cheat_sheet_rows = [
            {
                "Scenario": "Buy Now (Impatient)",
                "Entry Price": f"{_inr(px, 1)} (Today)",
                "Stop Loss (% Risk)": f"{_inr(now_stop, 1)} ({now_rk})",
                f"To Realistic ({_inr(cons_px)})": now_up,
                "Risk : Reward": now_rr,
                "What to Look For": (
                    f"No confirmation — stuck under {_inr(anchor_low, 1)} broken supply"
                    if overhead_anchor_note
                    else "No confirmation — paying mid-range price"
                ),
            },
            {
                "Scenario": "Path A · Dip Buy",
                "Entry Price": f"{_inr(pa_px)} ({pa_vs_cmp:+.1f}%)",
                "Stop Loss (% Risk)": f"{_inr(pa_stop, 1)} ({pa_rk})",
                f"To Realistic ({_inr(cons_px)})": pa_up,
                "Risk : Reward": pa_rr,
                "What to Look For": "Strong bounce closing in upper half of day's range (buyers defending floor)",
            },
            {
                "Scenario": "Path B · Breakout",
                "Entry Price": f"> {_inr(pb_px, 1)} ({pb_vs_cmp:+.1f}%)",
                "Stop Loss (% Risk)": f"{_inr(pb_stop, 1)} ({pb_rk})",
                f"To Realistic ({_inr(cons_px)})": pb_up,
                "Risk : Reward": pb_rr,
                "What to Look For": f"{vol_req}+ volume strong close; don't chase > {_inr(pb_max, 1)} ({pb_max_vs_cmp:+.1f}%)",
            },
        ]
    elif play_label in ("Stage-2 Momentum Ride", "Tight-Squeeze Breakout"):
        gap_cap = round(entry_ref * (1.0 + gap_guard_pct / 100.0), 1)
        ent_rk, ent_up, ent_rr = _rr_pair(entry_ref, tech_stop, cons_px)
        cs_tldr = (
            f"Chart and setup aligned — actionable near {_inr(entry_ref, 1)} with a {ent_rk} stop at {_inr(tech_stop, 1)} "
            f"(Realistic Target {_inr(cons_px)} -> {ent_rr.split(' (')[0]} R:R)."
        )
        cs_verdict = f"{chair_verdict} ({vote_traj}) · Funnel: {R['verdict']['tag']}"
        cs_play = f"{play_label} — ride institutional trend with a clear hard stop"
        cs_entry = (
            f"Buy near {_inr(entry_ref, 1)} ({(entry_ref / px - 1.0) * 100.0:+.1f}% vs today) on {vol_req}+ volume & strong close; "
            f"do not chase above {_inr(gap_cap, 1)} ({(gap_cap / px - 1.0) * 100.0:+.1f}%)."
        )
        cs_stop = f"{_inr(tech_stop, 1)} ({ent_rk} below entry — structural floor with normal volatility room)"
        cs_target = (
            f"**Realistic Target** (earnings only): **{_inr(cons_px)}** ({ent_up}, {ent_rr.split(' (')[0]}) | "
            f"**Base:** {_inr(base_px)}{rerating_tag} | **Stretch:** {_inr(stretch_px)} (trail winners)"
        )
        cheat_sheet_rows = [
            {
                "Scenario": play_label,
                "Entry Price": f"{_inr(entry_ref, 1)} ({(entry_ref / px - 1.0) * 100.0:+.1f}%)",
                "Stop Loss (% Risk)": f"{_inr(tech_stop, 1)} ({ent_rk})",
                f"To Realistic ({_inr(cons_px)})": ent_up,
                "Risk : Reward": ent_rr,
                "What to Look For": f"Keep entry <= {_inr(gap_cap, 1)} chase ceiling; trail once profitable",
            }
        ]
    elif "GARP" in play_label:
        ent_rk, ent_up, ent_rr = _rr_pair(entry_ref, tech_stop, cons_px)
        cs_tldr = (
            f"Quality compounder trading near/below its Bear floor ({_inr(bear_blend)}) — accumulate slowly in tranches, "
            f"never all at once."
        )
        cs_verdict = f"{chair_verdict} ({vote_traj}) · Funnel: {R['verdict']['tag']}"
        cs_play = f"{play_label} — stagger buys into value support"
        cs_entry = (
            f"Starter 1%–2% near today's {_inr(px, 1)}, add at P10 {_inr(p10)} ({((p10 or px) / px - 1.0) * 100.0:+.1f}%) "
            f"and Bear floor {_inr(bear_blend)} ({((bear_blend or px) / px - 1.0) * 100.0:+.1f}%); stop adding above {_inr(cons_px)}."
        )
        cs_stop = (
            f"Structural floor {_inr(tech_stop, 1)} ({ent_rk} below {_inr(entry_ref, 1)}) + fundamental exit if Q profit turns negative or cash flow drops < 80% of profit"
            + (f" · ⚠️ {overhead_anchor_note}" if overhead_anchor_note else "")
        )
        cs_target = (
            f"**Realistic Target** (earnings only): **{_inr(cons_px)}** ({ent_up}, {ent_rr.split(' (')[0]}) | "
            f"**Base:** {_inr(base_px)}{rerating_tag} | **Stretch:** {_inr(stretch_px)}"
        )
        cheat_sheet_rows = [
            {
                "Scenario": "GARP Staged Buy",
                "Entry Price": f"{_inr(entry_ref, 1)} (Ladder to {_inr(bear_blend)})",
                "Stop Loss (% Risk)": f"{_inr(tech_stop, 1)} ({ent_rk})",
                f"To Realistic ({_inr(cons_px)})": ent_up,
                "Risk : Reward": ent_rr,
                "What to Look For": "Verify Q profit YoY > 0% and cash flow >= 80% of profit; max <= 10% weight",
            }
        ]
    elif "Hold & Trail" in play_label:
        ent_rk, ent_up, ent_rr = _rr_pair(px, tech_stop, cons_px)
        cs_tldr = (
            f"Strong winner already extended at {_inr(px, 1)} — hold existing shares with a trailing stop, don't chase fresh buys here."
        )
        cs_verdict = f"{chair_verdict} ({vote_traj}) · Funnel: {R['verdict']['tag']}"
        cs_play = "Hold & Trail existing winner — wait for a calm pullback before adding"
        cs_entry = (
            f"No fresh chase today at {_inr(px, 1)}; add only on a calm pullback toward {_inr(ma20, 1)} ({((ma20 or px) / px - 1.0) * 100.0:+.1f}%) "
            f"or {_inr(ma50, 1)} ({((ma50 or px) / px - 1.0) * 100.0:+.1f}%)."
        )
        cs_stop = f"Trailing floor {_inr(tech_stop, 1)} ({ent_rk} below today) or exit if V3-Lean rank drops past #54"
        cs_target = (
            f"**Realistic:** {_inr(cons_px)} | **Base:** {_inr(base_px)}{rerating_tag} | **Stretch:** {_inr(stretch_px)} (uncapped drift; trim only if > 25% of portfolio)"
        )
    else:
        # Avoid / Rotate Out
        pb_px = ma50_reclaim
        pb_vs_cmp = (pb_px / px - 1.0) * 100.0
        cs_tldr = (
            f"Broken trend / weak setup at {_inr(px, 1)} — keep 0% here and rotate capital into stronger uptrending leaders."
        )
        cs_verdict = f"{chair_verdict} ({vote_traj}) · Funnel: {R['verdict']['tag']}"
        cs_play = "Avoid / Rotate Out — preserve capital until trend & earnings repair"
        cs_entry = (
            f"0% today. Only revisit if price reclaims {_inr(pb_px, 1)} ({pb_vs_cmp:+.1f}%) & 200-day avg ({_inr(ma200, 1)}) "
            f"on {vol_req}+ volume with positive profit growth."
        )
        cs_stop = (
            f"If already holding, protect below {_inr(tech_stop, 1)} ({(tech_stop / px - 1.0) * 100.0:+.1f}% vs today)"
            + (f" · ⚠️ {overhead_anchor_note}" if overhead_anchor_note else "")
        )
        cs_target = (
            f"Downside floor to watch: {_inr(downside_floor)} ({floor_dd:+.1f}% vs today) | Upside Realistic {_inr(cons_px)} only after trend repair"
        )

    cheat_sheet = {
        "Verdict": cs_verdict,
        "Best Play": cs_play,
        "Entry": cs_entry,
        "Hard Stop": cs_stop,
        "Base / CF Target": cs_target,
    }

    out_brief = {
        "ok": True,
        "ticker": ticker,
        "symbol": sym,
        "name": R["name"],
        "as_of": as_of,
        "price": px,
        "mcap_cr": mcap_cr,
        "caveats": caveats,
        "disagreements": disagreements,
        "cheat_sheet_tldr": cs_tldr,
        "cheat_sheet": cheat_sheet,
        "cheat_sheet_rows": cheat_sheet_rows,
        "overhead_anchor_note": overhead_anchor_note,
        "base_vs_cf_pct": base_vs_cf_pct,
        "sec1_business": {
            "industry": ind_name,
            "ind_rank": f"{ind_r.get('rank')}/{ind_r.get('of')}" if ind_r and ind_r.get("rank") else None,
            "ind_group": str((ind_r or {}).get("group") or ind_d.get("ind_group") or "—").upper(),
            "ind_status": str((ind_r or {}).get("status") or ind_d.get("ind_status") or "—").title(),
            "biz_score": biz_score,
            "biz_verdict": biz_verdict,
            "biz_direction": tr.get("direction") or "—",
            "investing_phase": investing_phase,
            "cashflow_verdict": cf_verdict,
            "cashflow_rows": cash_hist,
            "quarterly_rows": q_hist,
            "smart_money": {
                "shp_period": shp.get("period"),
                "promoters_pct": prom_pct,
                "d_prom_q": d_prom_q,
                "d_fii_q": d_fii_q,
                "d_dii_q": d_dii_q,
                "d_inst_q": d_inst_q,
                "d_inst_y": _num(shp.get("d_inst_y")),
                "shp_label": shp.get("label"),
                "deliv_pct": deliv_pct,
                "deliv_ratio": deliv_ratio,
                "deals_90d": deals_tally,
                "post_shp_bear_bars": bear_bars,
                "post_shp_bear_turn_cr": bear_turn_cr,
                "post_shp_bear_turn_mult": bear_turn_mult,
                "nse_flags": v3_surv,
            },
            "multi_engine_table": multi_engine_table,
            "council": {
                "chair_verdict": chair_verdict,
                "vote_trajectory": vote_traj,
                "vote_flipped": vote_flipped,
                "chair_headline": chair_headline,
                "bull_pros": bull_pros[:6],
                "bear_cons": bear_cons[:6],
                "bear_contra": bear_contra,
                "bull_contra": bull_contra,
                "playbooks": (council or {}).get("playbooks") or [],
            },
        },
        "sec2_play": {
            "play_label": play_label,
            "strategy_fit": strategy_fit,
            "sizing": sizing_txt,
            "entry_ref": round(entry_ref, 1),
            "entry_trigger": entry_trigger,
            "gap_guard_pct": gap_guard_pct,
            "macro_scaling": macro_scaling,
        },
        "sec3_risk_targets": {
            "entry_ref": round(entry_ref, 1),
            "hard_stop": tech_stop,
            "risk_pct": risk_pct_eff,
            "atr": atr,
            "atr_pct": atr_pct,
            "stop_basis": stop_basis,
            "stop_collision_note": stop_collision_note,
            "v3_exit_rule": v3_exit_rule,
            "fundamental_invalidation": fund_invalidation,
            "targets": targets,
        },
        "sec4_scenarios": {
            "paths": [path_a, path_b, path_c],
            "scorecard": scorecard,
            "diligence_questions": diligence_qs,
        },
        "v3_lean": v3,
        "agreement": agr,
        "dna3": dna3,
        "dossier": dossier,
        "council_raw": council,
    }
    try:
        from utils import business_levers as _bl
        out_brief["business_levers"] = _bl.build_quantitative_levers(ticker, R, out_brief, df=df)
    except Exception:
        out_brief["business_levers"] = None
    try:
        from utils import winner_radar as _wr, pattern_engine as _pe
        _wfp = _wr.lookup_symbol(ticker)
        _eg = _pe.exit_archetype_for_industry(s1.get("industry") or "")
        out_brief["winner_fingerprint"] = {
            **(_wfp if isinstance(_wfp, dict) else {}),
            "exit_watch": _eg,
        }
    except Exception:
        out_brief["winner_fingerprint"] = None
    return out_brief


# ---------------------------------------------------------------------------
# Markdown Exporter (Executive 4-Pillar Institutional Memo)
# ---------------------------------------------------------------------------
def brief_to_markdown(brief: Dict[str, Any], R: Optional[Dict[str, Any]] = None) -> str:
    """Render the 4-pillar institutional brief into clean, zero-fluff GitHub Markdown."""
    s1 = brief["sec1_business"]
    s2 = brief["sec2_play"]
    s3 = brief["sec3_risk_targets"]
    s4 = brief["sec4_scenarios"]
    cs = brief["cheat_sheet"]

    L: List[str] = [
        f"# Institutional Investment & Business Report: {brief['name']} (`{brief['symbol']}`)",
        f"**CMP:** ₹{brief['price']:,.2f} · **As of:** `{brief['as_of']}` · **Industry:** {s1['industry']} ({s1['ind_group']}"
        + (f", Rank #{s1['ind_rank']}" if s1.get("ind_rank") else "")
        + ")"
        + (f" · **MCap:** ₹{brief['mcap_cr']:,.0f} Cr" if brief.get("mcap_cr") else ""),
        "",
        "## Executive Cheat Sheet",
    ]
    if brief.get("cheat_sheet_tldr"):
        L += [f"> **In One Line:** {brief['cheat_sheet_tldr']}", ""]
    wfp = brief.get("winner_fingerprint") or {}
    if wfp.get("found"):
        L += [
            f"- **🎯 Winner Pattern Fingerprint:** **{int(wfp.get('winner_score', 0))}/5** "
            f"(`{str(wfp.get('predicted_archetype', '—')).replace('_', ' ')}`) · {wfp.get('badges') or 'No active ignition badge'}",
        ]
        if wfp.get("climax_warn"):
            L += ["- **🚨 Climax / Squat Warning:** Stretched ≥50% over 200-DMA (43% suffer ≥15% pullback in 3m) — do NOT chase fresh buys."]
    if (wfp.get("exit_watch") or {}).get("rule"):
        ew = wfp["exit_watch"]
        L += [f"- **🛡️ Discretionary Exit Watch ({ew['archetype']}):** {ew['rule']}"]
    L += [
        f"- **Verdict:** {cs['Verdict']}",
        f"- **Best Play:** {cs['Best Play']}",
        f"- **Entry:** {cs['Entry']}",
        f"- **Hard Stop:** {cs['Hard Stop']}",
        f"- **Base / CF Target:** {cs['Base / CF Target']}",
    ]
    cs_rows = brief.get("cheat_sheet_rows") or []
    if cs_rows:
        cols = list(cs_rows[0].keys())
        L += [
            "",
            "| " + " | ".join(cols) + " |",
            "|" + "|".join("---" for _ in cols) + "|",
        ]
        for cr in cs_rows:
            L.append("| " + " | ".join(str(cr.get(k, "—")) for k in cols) + " |")

    if brief["caveats"]:
        L += ["", "### Data Gaps, Caveats & Surveillance Flags"]
        for c in brief["caveats"]:
            L.append(f"- **{c['title']}:** {c['detail']}")

    if brief["disagreements"]:
        L += ["", "### Engine Disagreements & Tensions"]
        for d_txt in brief["disagreements"]:
            L.append(f"- {d_txt}")

    # Section 1
    L += [
        "",
        "## 1. Comprehensive Business Understanding & Core Levers",
        f"- **Business & Industry Cycle:** {s1['industry']} is **{s1['ind_group']}** ({s1['ind_status']}"
        + (f", Rank #{s1['ind_rank']}" if s1.get("ind_rank") else "")
        + f"). Business Score: **{_fmt(s1['biz_score'], '.0f')}/100 ({s1['biz_verdict']}, {s1['biz_direction']})**."
        + (f" **Investing Phase Active:** {s1['investing_phase'].get('text', 'elevated capex')}." if s1.get("investing_phase") else " Operating phase (no abnormal capex distortion flagged)."),
        f"- **Cash-Flow Reality Check:** {s1['cashflow_verdict']}",
    ]

    bl_data = brief.get("business_levers") or {}
    if bl_data.get("mismatch_tag"):
        L += [
            "",
            f"### Fundamental-vs-Chart Read: `{bl_data['mismatch_tag']}`",
            f"> {bl_data.get('mismatch_summary', '')}",
        ]
    if bl_data.get("levers"):
        L += [
            "",
            f"### Business Levers ({bl_data.get('archetype_label', '')})",
            "| Business Lever | Current Telemetry | Status | Business Read |",
            "|---|---|---|---|",
        ]
        for lv in bl_data["levers"]:
            L.append(
                f"| **{lv.get('Business Lever', '')}** | {lv.get('Current Telemetry', '')} | "
                f"{lv.get('Status', '')} | {lv.get('Business Read', '')} |"
            )
    peer_rows = (bl_data.get("peers") or {}).get("rows") or []
    if peer_rows:
        pcols = list(peer_rows[0].keys())
        L += [
            "",
            f"### Peer Comparison ({(bl_data.get('peers') or {}).get('industry', '')})",
            "| " + " | ".join(pcols) + " |",
            "|" + "|".join("---" for _ in pcols) + "|",
        ]
        for pr in peer_rows:
            L.append("| " + " | ".join("—" if pr.get(k) is None else str(pr.get(k)) for k in pcols) + " |")

    if s1["cashflow_rows"]:
        L += [
            "",
            "| FY | Sales (₹Cr) | OPM % | PAT (₹Cr) | CFO (₹Cr) | Capex (₹Cr) | CFO/PAT | FCF/PAT | ROCE % | D/E |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in s1["cashflow_rows"]:
            L.append(
                f"| {row.get('fy', '—')} | {_fmt(row.get('sales_cr'), ',.0f')} | {_fmt(row.get('opm_pct'))} | "
                f"{_fmt(row.get('np_cr'), ',.0f')} | {_fmt(row.get('cfo_cr'), ',.0f')} | {_fmt(row.get('capex_cr'), ',.0f')} | "
                f"**{_fmt(row.get('cfo_pat'), '.2f')}×** | {_fmt(row.get('fcf_pat'), '.2f')}× | "
                f"{_fmt(row.get('roce_pct'), '.0f')}% | {_fmt(row.get('de_ratio'), '.2f')} |"
            )

    if s1["quarterly_rows"]:
        L += [
            "",
            "| Quarter | Sales (₹Cr) | Sales YoY | OPM % | PAT (₹Cr) | PAT YoY |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for qr in s1["quarterly_rows"]:
            L.append(
                f"| {qr.get('qtr', '—')} | {_fmt(qr.get('sales_cr'), ',.0f')} | {_pct(qr.get('sales_yoy'))} | "
                f"{_fmt(qr.get('opm_pct'))}% | {_fmt(qr.get('np_cr'), ',.0f')} | {_pct(qr.get('np_yoy'))} |"
            )

    sm = s1["smart_money"]
    L += [
        "",
        f"- **Smart Money & Governance ({sm.get('shp_period') or 'SHP'}):** "
        f"Promoters **{_fmt(sm.get('promoters_pct'), '.1f')}%** (`dProm` {_fmt(sm.get('d_prom_q'), '+.2f')}pp) · "
        f"FII {_fmt(sm.get('d_fii_q'), '+.2f')}pp · DII {_fmt(sm.get('d_dii_q'), '+.2f')}pp · "
        f"Inst Net {_fmt(sm.get('d_inst_q'), '+.2f')}pp QoQ ({sm.get('shp_label') or '—'}) · "
        f"Delivery **{_fmt(sm.get('deliv_pct'), '.1f')}%** ({_fmt(sm.get('deliv_ratio'), '.2f')}× 20d avg)"
        + (f" · **NSE Surveillance:** `{sm['nse_flags']}`" if sm.get("nse_flags") else " · NSE Surveillance: Clean"),
    ]
    if sm.get("post_shp_bear_bars"):
        L.append(
            f"- **Post-SHP Bear Bar Alert:** {len(sm['post_shp_bear_bars'])} heavy BEAR bar(s) totaling "
            f"**₹{sm['post_shp_bear_turn_cr']:,.1f} Cr ({sm['post_shp_bear_turn_mult']:.1f}× daily turnover)** occurred AFTER the quarterly SHP filing."
        )

    L += [
        "",
        "### Multi-Engine Alignment Table",
        "| Engine | Signal | Telemetry & Caveats |",
        "|---|---|---|",
    ]
    for row in s1["multi_engine_table"]:
        L.append(f"| **{row['Engine']}** | `{row['Signal']}` | {row['Reading']} |")

    cn = s1["council"]
    L += [
        "",
        f"### 3-Expert Council Synthesis — `{cn['chair_verdict']}` ({cn['vote_trajectory']})",
        f"_{cn['chair_headline']}_",
        "",
        "**Bull Case (Pros):**",
    ] + [f"- {x}" for x in cn["bull_pros"]] + [
        "",
        "**Bear Case (Cons):**",
    ] + [f"- {x}" for x in cn["bear_cons"]] + [
        "",
        f"- **🔴 Bear Thesis-Killer Contra:** {cn['bear_contra']}",
        f"- **🟢 Bull Opportunity-Cost Contra:** {cn['bull_contra']}",
    ]

    # Section 2
    L += [
        "",
        f"## 2. Best Potential Play — {s2['play_label']}",
        f"- **Strategy Fit:** {s2['strategy_fit']}",
        f"- **Position Sizing:** {s2['sizing']}",
        f"- **Exact Entry Trigger:** {s2['entry_trigger']}",
        f"- **Macro Scaling Condition:** {s2['macro_scaling']}",
    ]

    # Section 3
    L += [
        "",
        "## 3. Exact Stoploss, Invalidation & Tiered Targets",
        f"- **Hard Technical Stoploss:** **{_inr(s3['hard_stop'], 1)}** (**-{s3['risk_pct']:.1f}%** from {_inr(s3['entry_ref'], 1)} ref · ATR ₹{s3['atr']:,.1f} / {s3['atr_pct']:.1f}% · {s3['stop_basis']})",
    ]
    if s3.get("stop_collision_note"):
        L.append(f"- **Zero-Collision Guard:** {s3['stop_collision_note']}")
    L += [
        f"- {s3['v3_exit_rule']}",
        f"- {s3['fundamental_invalidation']}",
        "",
        "| Target Tier | Price (₹) | Upside vs Entry | R:R Ratio | Anchor / Caveat |",
        "|---|---:|---:|---:|---|",
    ]
    for tgt in s3["targets"]:
        L.append(f"| **{tgt['tier']}** | **{_inr(tgt['price'], 1)}** | **{tgt['upside']}** | **{tgt['rr']}** | {tgt['basis']} |")

    # Section 4
    L += ["", "## 4. Future Business Directions (12–24M Scenario Tree & Leading Metrics)"]
    for p_obj in s4["paths"]:
        L += [
            f"### {p_obj['name']} (`{p_obj['target_zone']}`)",
            f"{p_obj['catalyst']}",
        ] + [f"- {k}" for k in p_obj["early_kpis"]] + [""]

    L += [
        "### Quarterly Monitoring Scorecard (Next 2 Quarters)",
        "| Dimension | Current Telemetry | Green Threshold | Red Threshold (Exit/Downgrade) |",
        "|---|---|---|---|",
    ]
    for sc in s4["scorecard"]:
        L.append(f"| **{sc['Dimension']}** | {sc['Current Telemetry']} | {sc['Green Threshold (Next 2Q)']} | {sc['Red Threshold (Exit / Downgrade)']} |")

    L += [
        "",
        "---",
        "### 5-Line Executive Cheat Sheet",
        f"1. **Verdict:** {cs['Verdict']}",
        f"2. **Best Play:** {cs['Best Play']}",
        f"3. **Entry:** {cs['Entry']}",
        f"4. **Hard Stop:** {cs['Hard Stop']}",
        f"5. **Base / CF Target:** {cs['Base / CF Target']}",
        "",
        "_Strictly grounded in stored Nifty Dashboard telemetry (NSE OHLCV, Screener weekly fundamentals, Valuation v4.1, Forensics v6, V3-Lean, and 3-Expert Council). Not investment advice._",
    ]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------
# Pure-Python Executive PDF Export (fpdf2 — Streamlit Cloud safe)
# ---------------------------------------------------------------------------
def render_brief_pdf(brief: Dict[str, Any], R: Optional[Dict[str, Any]] = None) -> bytes:
    """Render a clean, multi-page institutional PDF dossier using fpdf2 (zero browser dependency)."""
    from fpdf import FPDF
    from fpdf.enums import XPos, YPos

    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=14)
    pdf.add_page()
    W = pdf.epw

    s1 = brief["sec1_business"]
    s2 = brief["sec2_play"]
    s3 = brief["sec3_risk_targets"]
    s4 = brief["sec4_scenarios"]
    cs = brief["cheat_sheet"]

    def _hdr(title: str):
        pdf.ln(3)
        pdf.set_x(pdf.l_margin)
        pdf.set_fill_color(20, 42, 74)
        pdf.set_text_color(255, 255, 255)
        pdf.set_font("Helvetica", "B", 10.0)
        pdf.cell(W, 6.8, _pdf_safe(f"  {title}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT, fill=True)
        pdf.set_text_color(20, 24, 31)
        pdf.ln(1.5)

    def _kv(label: str, val: str):
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "", 8.6)
        clean_val = re.sub(r"\*\*", "", str(val or ""))
        pdf.multi_cell(
            W,
            4.5,
            _pdf_safe(f"**{label}:** {clean_val}"),
            markdown=True,
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )

    # Banner
    pdf.set_fill_color(13, 27, 48)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 12.5)
    pdf.cell(W, 8.5, _pdf_safe(f"  {brief['name']} ({brief['symbol']})  |  CMP Rs {brief['price']:,.2f}"),
             new_x=XPos.LMARGIN, new_y=YPos.NEXT, fill=True)
    pdf.set_font("Helvetica", "", 8.4)
    sub = f"  As of {brief['as_of']} | {s1['industry']} ({s1['ind_group']}) | Institutional 4-Pillar Stock Report"
    pdf.cell(W, 5.8, _pdf_safe(sub), new_x=XPos.LMARGIN, new_y=YPos.NEXT, fill=True)
    pdf.set_text_color(20, 24, 31)
    pdf.ln(2)

    # 5-Line Executive Cheat Sheet Box
    pdf.set_fill_color(240, 246, 252)
    pdf.set_draw_color(180, 200, 224)
    pdf.set_font("Helvetica", "B", 9.2)
    pdf.cell(W, 6.0, _pdf_safe("  5-LINE EXECUTIVE CHEAT SHEET (PLAIN-ENGLISH PLAN)"),
             new_x=XPos.LMARGIN, new_y=YPos.NEXT, fill=True, border="LTR")
    if brief.get("cheat_sheet_tldr"):
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "B", 8.4)
        pdf.multi_cell(W, 4.5, _pdf_safe(f"  TL;DR: {brief['cheat_sheet_tldr']}"),
                       fill=True, border="LR", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 8.3)
    for k in ("Verdict", "Best Play", "Entry", "Hard Stop", "Base / CF Target"):
        pdf.set_x(pdf.l_margin)
        clean_cs = re.sub(r"\*\*", "", str(cs[k]))
        pdf.multi_cell(W, 4.4, _pdf_safe(f"  {k}: {clean_cs}"),
                       fill=True, border="LR", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.cell(W, 1, "", new_x=XPos.LMARGIN, new_y=YPos.NEXT, border="T")

    cs_rows = brief.get("cheat_sheet_rows") or []
    if cs_rows:
        pdf.ln(1.5)
        pdf.set_font("Helvetica", "", 7.5)
        cols = list(cs_rows[0].keys())
        with pdf.table(
            col_widths=(30, 28, 28, 22, 26, 56),
            borders_layout="ALL",
            cell_fill_color=245,
            cell_fill_mode="ROWS",
            line_height=4.0,
        ) as tbl_cs:
            hr_cs = tbl_cs.row()
            for hc in cols:
                hr_cs.cell(_pdf_safe(hc))
            for cr in cs_rows:
                rr_cs = tbl_cs.row()
                for hc in cols:
                    rr_cs.cell(_pdf_safe(cr.get(hc, "-")))

    if brief["caveats"] or brief["disagreements"]:
        _hdr("DATA GAPS, CAVEATS & ENGINE DISAGREEMENTS")
        for c in brief["caveats"]:
            _kv(f"[{c['severity'].upper()}] {c['title']}", c["detail"])
        for d_txt in brief["disagreements"]:
            _kv("TENSION", d_txt)

    _hdr("1. BUSINESS UNDERSTANDING, MULTI-ENGINE ALIGNMENT & COUNCIL")
    _kv("Cycle & Score", f"{s1['industry']} ({s1['ind_group']}, {s1['ind_status']}) | Biz Score {_fmt(s1['biz_score'], '.0f')}/100 ({s1['biz_verdict']}, {s1['biz_direction']})")
    _kv("Cash-Flow Reality", s1["cashflow_verdict"])
    pdf.ln(1)
    pdf.set_font("Helvetica", "", 7.6)
    with pdf.table(
        col_widths=(36, 28, 126),
        borders_layout="ALL",
        cell_fill_color=245,
        cell_fill_mode="ROWS",
        line_height=4.2,
    ) as tbl:
        hdr_row = tbl.row()
        for h_txt in ("Engine", "Signal", "Telemetry & Caveats"):
            hdr_row.cell(_pdf_safe(h_txt))
        for row in s1["multi_engine_table"]:
            r_obj = tbl.row()
            r_obj.cell(_pdf_safe(row["Engine"]))
            r_obj.cell(_pdf_safe(row["Signal"]))
            r_obj.cell(_pdf_safe(row["Reading"]))

    cn = s1["council"]
    pdf.ln(1.5)
    _kv("3-Expert Council", f"{cn['chair_verdict']} ({cn['vote_trajectory']}) - {cn['chair_headline']}")
    _kv("Bear Thesis-Killer Contra", cn["bear_contra"])
    _kv("Bull Opportunity-Cost Contra", cn["bull_contra"])

    _hdr(f"2. BEST POTENTIAL PLAY: {s2['play_label']}")
    _kv("Strategy Fit", s2["strategy_fit"])
    _kv("Position Sizing", s2["sizing"])
    _kv("Entry Trigger", s2["entry_trigger"])
    _kv("Macro Scaling", s2["macro_scaling"])

    _hdr("3. EXACT STOPLOSS, INVALIDATION & TIERED TARGETS")
    _kv("Hard Technical Stop", f"{_inr(s3['hard_stop'], 1)} (-{s3['risk_pct']:.1f}% vs {_inr(s3['entry_ref'], 1)}; ATR {s3['atr_pct']:.1f}%; {s3['stop_basis']})")
    if s3.get("stop_collision_note"):
        _kv("Zero-Collision Guard", s3["stop_collision_note"])
    _kv("Systematic Exit", s3["v3_exit_rule"])
    _kv("Fundamental Invalidation", s3["fundamental_invalidation"])
    pdf.ln(1)
    pdf.set_font("Helvetica", "", 7.6)
    with pdf.table(
        col_widths=(36, 22, 20, 18, 94),
        borders_layout="ALL",
        cell_fill_color=245,
        cell_fill_mode="ROWS",
        line_height=4.2,
    ) as tbl2:
        hdr2 = tbl2.row()
        for h_txt in ("Target Tier", "Price", "Upside", "R:R", "Anchor / Caveat"):
            hdr2.cell(_pdf_safe(h_txt))
        for tgt in s3["targets"]:
            r2 = tbl2.row()
            r2.cell(_pdf_safe(tgt["tier"]))
            r2.cell(_pdf_safe(_inr(tgt["price"], 1)))
            r2.cell(_pdf_safe(tgt["upside"]))
            r2.cell(_pdf_safe(tgt["rr"]))
            r2.cell(_pdf_safe(tgt["basis"]))

    _hdr("4. FUTURE BUSINESS DIRECTIONS (12-24M) & MONITORING SCORECARD")
    for p_obj in s4["paths"]:
        _kv(p_obj["name"], f"[{p_obj['target_zone']}] {p_obj['catalyst']}")
        for kpi in p_obj["early_kpis"]:
            pdf.set_x(pdf.l_margin)
            pdf.set_font("Helvetica", "", 8.1)
            pdf.multi_cell(W, 4.2, _pdf_safe(f"  - {re.sub(r'[*]{2}', '', kpi)}"),
                           new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(1.5)
    for sc in s4["scorecard"]:
        _kv(sc["Dimension"], f"Now: {sc['Current Telemetry']} | GREEN: {sc['Green Threshold (Next 2Q)']} | RED: {sc['Red Threshold (Exit / Downgrade)']}")

    raw_out = pdf.output()
    return bytes(raw_out) if isinstance(raw_out, (bytes, bytearray)) else str(raw_out).encode("latin-1")


# ---------------------------------------------------------------------------
# Optional LLM Executive Polish (Reusing expert_council.resolve_llm_config)
# ---------------------------------------------------------------------------
LLM_MASTER_SYSTEM_PROMPT = (
    "You are an institutional Indian equity portfolio manager and business forensics analyst writing a sharp, "
    "zero-fluff 4-pillar Stock Report strictly grounded in Nifty Dashboard telemetry. "
    "NEVER invent external financial numbers, dates, or events not present in the provided JSON. "
    "EMPIRICAL RULES FROM OUR 10Y NSE WINNER-CAPTURE & BLINDED STUDIES: "
    "(1) Do NOT reject a Stage-2 Earnings Inflection or Winner Pattern Score >=3/5 stock solely because P/E is >p90 — "
    "high multiples are normal for early multi-baggers; manage risk via the sector-adaptive exit watch (Cyclicals: 5d < 100-DMA; Compounders: 3d < 200-DMA). "
    "(2) Explicitly surface any active `winner_fingerprint` signals (Tight Spring Coil / Sleeping-Sector #1 / Big Delivery Jump / Qtr EI / OPM-CWIP / Climax Warning). "
    "(3) Your core value-add as AI is risk forensics and writing 2-3 crisp, falsifiable 'I am wrong if...' (X-THESIS) break conditions — never override Tier-1 hard risk stops. "
    "Explicitly call out data gaps, Valuation Quality Grade / Failed Gates caveats (multiple-recovery vs zero-rerating Counterfactual), "
    "lagging quarterly SHP vs post-SHP heavy BEAR liquidation bars, NSE ASM/GSM surveillance status, and engine disagreements. "
    "Structure output cleanly with: "
    "1. Comprehensive Business Understanding (Cycle, Cash-Flow CFO/PAT & FCF/PAT, Smart Money, Multi-Engine Table, 3-Expert Bull/Bear/Contra), "
    "2. Best Potential Play (Strategy Fit, Sizing, Exact Entry Trigger, Macro Scaling), "
    "3. Exact Stoploss (Zero-Collision >=1.5-2x ATR), Sector-Adaptive Exit Watch (5d<100D or 3d<200D), Fundamental Invalidation (2-3 falsifiable X-THESIS rules) & Tiered Targets, "
    "4. Future Business Directions (Path A Bull, Path B Base, Path C Bear + 5-Row Quarterly Monitoring Scorecard), "
    "and conclude with a 5-Line Executive Cheat Sheet (Verdict | Best Play | Entry | Hard Stop | Base/CF Target)."
)


def build_llm_master_prompt(brief: Dict[str, Any]) -> Tuple[str, str]:
    """Build strictly grounded (system_prompt, user_prompt) payload for optional LLM polish."""
    payload = {
        "ticker": brief["ticker"],
        "name": brief["name"],
        "as_of": brief["as_of"],
        "price": brief["price"],
        "mcap_cr": brief["mcap_cr"],
        "caveats": brief["caveats"],
        "disagreements": brief["disagreements"],
        "winner_fingerprint": brief.get("winner_fingerprint"),
        "sec1_business": {
            k: v for k, v in brief["sec1_business"].items() if k != "council"
        },
        "council_summary": brief["sec1_business"]["council"],
        "sec2_play": brief["sec2_play"],
        "sec3_risk_targets": brief["sec3_risk_targets"],
        "v3_lean": brief["v3_lean"],
        "agreement": brief["agreement"],
        "dna3": brief["dna3"],
        "business_levers": brief.get("business_levers"),
    }
    user_prompt = (
        f"Generate the executive 4-pillar Institutional Investment & Business Report for {brief['name']} ({brief['symbol']}) "
        f"as of {brief['as_of']} strictly from this grounded dashboard telemetry JSON:\n\n"
        f"{json.dumps(payload, separators=(',', ':'), default=str)}"
    )
    return LLM_MASTER_SYSTEM_PROMPT, user_prompt


def run_llm_stock_brief(
    brief: Dict[str, Any],
    *,
    provider: Optional[str] = None,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
) -> Dict[str, Any]:
    """Run optional live LLM polish via existing `expert_council` provider/header routing."""
    import time as _time
    import uuid as _uuid
    from utils import expert_council as ec

    t0 = _time.perf_counter()
    backend, desc = ec.llm_backend_status(
        provider=provider, api_key=api_key, model=model, base_url=base_url
    )
    if backend == "none":
        raise RuntimeError(desc)
    cfg = ec.resolve_llm_config(
        provider=backend, api_key=api_key, model=model, base_url=base_url
    )
    sys_p, usr_p = build_llm_master_prompt(brief)

    if cfg["provider"] == "gemini":
        import google.generativeai as genai
        genai.configure(api_key=cfg["api_key"])
        mdl = genai.GenerativeModel(
            model_name=cfg["model"],
            system_instruction=sys_p,
            generation_config={"temperature": 0.2, "max_output_tokens": 3200},
        )
        resp = mdl.generate_content(usr_p)
        raw_text = (getattr(resp, "text", None) or "").strip()
    else:
        from openai import OpenAI
        sym_slug = re.sub(r"[^a-z0-9]+", "-", str(brief.get("symbol", "stock")).lower()).strip("-")
        sid = f"stock-report-{sym_slug}-{_uuid.uuid4().hex[:10]}"
        headers = ec._opencode_headers(cfg, session_id=sid)
        client = OpenAI(
            base_url=cfg["base_url"],
            api_key=(cfg["api_key"] or "not-needed"),
            timeout=120,
            max_retries=1,
            default_headers=headers or None,
        )
        mdl_lo = cfg["model"].lower()
        kw: Dict[str, Any] = {
            "model": cfg["model"],
            "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
            "max_tokens": 3200,
        }
        if "reasoner" not in mdl_lo and not mdl_lo.startswith(("o1", "o3")):
            kw["temperature"] = 0.2
        resp = client.chat.completions.create(**kw)
        msg = resp.choices[0].message if getattr(resp, "choices", None) else None
        raw_text = (getattr(msg, "content", None) or "").strip()
        if not raw_text and msg is not None:
            raw_text = (getattr(msg, "reasoning_content", None) or "").strip()

    text = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL | re.IGNORECASE).strip()
    if not text:
        raise RuntimeError(f"Empty response from {cfg['label']} ({cfg['model']})")
    return {
        "markdown": text,
        "provider": cfg["label"],
        "model": cfg["model"],
        "elapsed_sec": round(_time.perf_counter() - t0, 1),
    }
