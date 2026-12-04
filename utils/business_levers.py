"""
Business Levers, Working-Capital Forensics, Peer Matrix & Fundamental-Technical Mismatch Engine.

Two-layer architecture designed for `🔍 Stock Report`:
  - Layer 1 (Instant, 100% Deterministic):
      * Sector-archetype Quantitative Levers table (PASS / WATCH / FAIL) built from Screener
        annual/quarterly financials, ROA tree, working-capital days (debtor/inventory/CCC),
        5Y CFO/PAT, SHP, Forensics v6, and Valuation v4.1.
      * Auto Top-5 Sub-Industry Peer Matrix from `SUB_INDUSTRY_MAP` + `market_master` + `fund_trends`.
      * Fundamental-vs-Technical Mismatch Classifier + Bull-Confirms / Bear-Warns triggers.
  - Layer 2 (1-Click Live Grounded AI):
      * Uses Gemini REST API with live Google Search Grounding (`tools: [{"google_search": {}}]`)
        — or falls back cleanly to OpenCode / DeepSeek / custom OpenAI-compatible providers —
        locking all verified local dashboard numbers as non-negotiable facts while searching live
        concalls, filings, and news for company-specific operational levers (e.g., product mix %,
        OEM wallet share, capacity/pivot timelines, management changes, macro/regulatory shifts).
"""
from __future__ import annotations

import json
import re
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


def _num(v: Any) -> Optional[float]:
    if v is None:
        return None
    try:
        x = float(v)
        return None if (np.isnan(x) or np.isinf(x)) else x
    except (TypeError, ValueError):
        return None


def _fmt(v: Any, spec: str = ".1f", na: str = "—") -> str:
    x = _num(v)
    return na if x is None else format(x, spec)


# ---------------------------------------------------------------------------
# 1. Sector Archetype Classifier
# ---------------------------------------------------------------------------
def classify_archetype(industry: str, sector: str = "", has_roa_tree: bool = False) -> str:
    ind = f"{industry or ''} {sector or ''}".lower()
    if has_roa_tree or any(k in ind for k in ("bank", "finance", "nbfc", "housing", "microfinance", "insurance", "capital market")):
        return "BFSI_LENDER"
    if any(k in ind for k in ("pharma", "biotech", "healthcare", "hospital", "diagnostic")):
        return "PHARMA_HEALTHCARE"
    if any(k in ind for k in ("it -", "software", "telecom", "internet", "tech")):
        return "TECH_DIGITAL"
    if any(k in ind for k in ("fmcg", "food", "beverage", "retail", "consumer", "hotel", "leisure", "apparel", "personal", "household")):
        return "CONSUMER_COMPOUNDER"
    return "AUTO_INDUSTRIAL_MFG"


ARCHETYPE_LABELS = {
    "BFSI_LENDER": "BFSI / Financial Services",
    "PHARMA_HEALTHCARE": "Pharma & Healthcare",
    "TECH_DIGITAL": "IT Services & Telecom",
    "CONSUMER_COMPOUNDER": "Consumer & Retail",
    "AUTO_INDUSTRIAL_MFG": "Auto, Industrial & Manufacturing",
}


# ---------------------------------------------------------------------------
# 2. Working Capital & Capital Efficiency Audit
# ---------------------------------------------------------------------------
def working_capital_summary(annual: Optional[pd.DataFrame]) -> Dict[str, Any]:
    """Extract latest vs prior-year working capital & capital-efficiency ratios from R['annual']."""
    if annual is None or annual.empty:
        return {}
    out: Dict[str, Any] = {}
    for col in ("debtor_days", "inventory_days", "payable_days", "ccc_days", "wc_days",
                "fa_turn", "roce", "roe", "opm", "npm", "debt_eq", "payout", "cash_conv", "cash_conv_3y"):
        if col not in annual.columns:
            continue
        s = pd.to_numeric(annual[col], errors="coerce").dropna()
        if s.empty:
            continue
        cur = float(s.iloc[-1])
        prev = float(s.iloc[-2]) if len(s) >= 2 else None
        out[col] = {
            "now": round(cur, 1),
            "prev": round(prev, 1) if prev is not None else None,
            "delta": round(cur - prev, 1) if prev is not None else None,
            "fy": s.index[-1].strftime("FY%y") if hasattr(s.index[-1], "strftime") else str(s.index[-1]),
        }
    return out


# ---------------------------------------------------------------------------
# 3. Auto Top-5 Sub-Industry Peer Matrix
# ---------------------------------------------------------------------------
def peer_matrix(ticker: str, industry: Optional[str], df: Optional[pd.DataFrame], max_peers: int = 5) -> Dict[str, Any]:
    """Build a peer comparison table (target + top peers in same sub-industry by market cap)."""
    if df is None or df.empty or "ticker" not in df.columns:
        return {"rows": [], "industry": industry or "—", "roce_rank": None, "pe_rank": None, "peer_median_pe": None, "peer_median_roce": None}

    from utils import fund_trends
    from utils.nifty1000_list import SUB_INDUSTRY_MAP

    ind = industry or SUB_INDUSTRY_MAP.get(ticker)
    d = df.drop_duplicates("ticker").copy()
    if ind and ind != "Unknown":
        d["_ind"] = d["ticker"].map(SUB_INDUSTRY_MAP)
        sub = d[d["_ind"] == ind]
    else:
        hit = d[d["ticker"] == ticker]
        sec = hit.iloc[0].get("sector") if len(hit) else None
        sub = d[d["sector"] == sec] if sec else pd.DataFrame()
        ind = str(sec or "—")

    if sub.empty:
        return {"rows": [], "industry": ind or "—", "roce_rank": None, "pe_rank": None, "peer_median_pe": None, "peer_median_roce": None}

    sub = sub.copy()
    sub["_mcap"] = pd.to_numeric(sub.get("marketCap"), errors="coerce")
    sub = sub.sort_values("_mcap", ascending=False, na_position="last")

    # Select target + top peers (include closest size peers if target is mid/smallcap)
    top_tks = [t for t in sub["ticker"].tolist() if t != ticker][:max_peers]
    selected = [ticker] + top_tks
    sub_sel = sub[sub["ticker"].isin(selected)].copy()
    # Keep target row first, peers sorted by mcap descending
    sub_sel["_ord"] = sub_sel["ticker"].map(lambda x: 0 if x == ticker else 1)
    sub_sel = sub_sel.sort_values(["_ord", "_mcap"], ascending=[True, False])

    rows: List[Dict[str, Any]] = []
    for _, r in sub_sel.iterrows():
        tk = str(r["ticker"])
        sym = tk.replace(".NS", "")
        ann = fund_trends.annual(tk)
        sales_cr = opm_pct = roce_pct = de_val = None
        if ann is not None and not ann.empty:
            for col, target_var in (("sales", "s"), ("opm", "o"), ("roce", "r"), ("debt_eq", "d")):
                if col in ann.columns:
                    ser = pd.to_numeric(ann[col], errors="coerce").dropna()
                    if not ser.empty:
                        val = float(ser.iloc[-1])
                        if target_var == "s":
                            sales_cr = round(val, 0)
                        elif target_var == "o":
                            opm_pct = round(val, 1)
                        elif target_var == "r":
                            roce_pct = round(val, 1)
                        elif target_var == "d":
                            de_val = round(val, 2)
        if opm_pct is None:
            om = _num(r.get("operatingMargins"))
            if om is not None:
                opm_pct = round(om * 100.0 if abs(om) <= 1.5 else om, 1)
        mcap_raw = _num(r.get("marketCap"))
        mcap_cr = round(mcap_raw / 1e7, 0) if (mcap_raw and mcap_raw > 1e6) else (round(mcap_raw, 0) if mcap_raw else None)
        pe = _num(r.get("pe"))
        pb = _num(r.get("pb"))
        rs3 = _num(r.get("rs_3m"))
        rows.append({
            "Ticker": f"★ {sym}" if tk == ticker else sym,
            "Company": str(r.get("name") or sym)[:26],
            "MCap ₹Cr": mcap_cr,
            "Sales ₹Cr": sales_cr,
            "OPM %": opm_pct,
            "ROCE %": roce_pct,
            "D/E ×": de_val,
            "P/E ×": round(pe, 1) if (pe and pe > 0) else None,
            "P/B ×": round(pb, 2) if (pb and pb > 0) else None,
            "3M RS": round(rs3, 1) if rs3 is not None else None,
            "_is_target": tk == ticker,
        })

    # Compute peer ranks & medians (excluding target for clean benchmark medians)
    peers_only = [x for x in rows if not x["_is_target"]]
    peer_pes = [x["P/E ×"] for x in peers_only if x["P/E ×"] is not None and 0 < x["P/E ×"] < 200]
    peer_roces = [x["ROCE %"] for x in peers_only if x["ROCE %"] is not None]
    peer_med_pe = round(float(np.median(peer_pes)), 1) if peer_pes else None
    peer_med_roce = round(float(np.median(peer_roces)), 1) if peer_roces else None

    roce_valid = sorted([x for x in rows if x["ROCE %"] is not None], key=lambda x: x["ROCE %"], reverse=True)
    roce_rank = next((f"#{i + 1}/{len(roce_valid)}" for i, x in enumerate(roce_valid) if x["_is_target"]), None)
    pe_valid = sorted([x for x in rows if x["P/E ×"] is not None], key=lambda x: x["P/E ×"])
    pe_rank = next((f"#{i + 1}/{len(pe_valid)} (cheapest)" for i, x in enumerate(pe_valid) if x["_is_target"]), None)

    clean_rows = [{k: v for k, v in x.items() if not k.startswith("_")} for x in rows]
    return {
        "industry": ind or "—",
        "rows": clean_rows,
        "roce_rank": roce_rank,
        "pe_rank": pe_rank,
        "peer_median_pe": peer_med_pe,
        "peer_median_roce": peer_med_roce,
    }


# ---------------------------------------------------------------------------
# 4. Layer 1 — Quantitative Business Levers Table (Deterministic)
# ---------------------------------------------------------------------------
def _status_badge(status: str) -> str:
    return {
        "STRONG PASS": "🟢 STRONG PASS",
        "PASS": "🟢 PASS",
        "WATCH": "🟡 WATCH",
        "FAIL": "🔴 FAIL",
    }.get(status, status)


def build_quantitative_levers(
    ticker: str,
    R: Dict[str, Any],
    brief: Dict[str, Any],
    df: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """Build Layer-1 deterministic Business Levers, Working Capital Audit, Peer Matrix & Mismatch Read."""
    dossier = brief.get("dossier") or {}
    pt = dossier.get("price_and_trend") or {}
    fx = dossier.get("forensics_v6") or {}
    ind_d = dossier.get("industry_and_funnel") or {}
    fun = dossier.get("fundamentals_and_flows") or {}
    val = dossier.get("valuation_v41") or {}

    ind_name = str(R.get("industry") or ind_d.get("industry") or "—")
    sector = str(R.get("sector") or "")
    roa_tree = R.get("roa_tree")
    has_roa = roa_tree is not None and not roa_tree.empty
    arch = classify_archetype(ind_name, sector, has_roa_tree=has_roa)

    wc = working_capital_summary(R.get("annual"))
    peers = peer_matrix(ticker, ind_name if ind_name != "—" else None, df)

    q_hist = fun.get("quarterly_history") or []
    lq = q_hist[-1] if q_hist else {}
    q_sales_yoy = _num(lq.get("sales_yoy"))
    q_np_yoy = _num(lq.get("np_yoy"))
    q_opm = _num(lq.get("opm_pct"))
    q_period = str(lq.get("qtr") or "Latest Q")

    cash_hist = fun.get("annual_cash_history") or []
    last_cf = cash_hist[-1] if cash_hist else {}
    cfo_pat = _num(last_cf.get("cfo_pat"))
    fcf_pat = _num(last_cf.get("fcf_pat"))
    cfo_yrs_ok = sum(1 for c in cash_hist[-5:] if (_num(c.get("cfo_pat")) or -99) >= 0.80)
    cfo_yrs_tot = sum(1 for c in cash_hist[-5:] if _num(c.get("cfo_pat")) is not None)

    roce_now = (wc.get("roce") or {}).get("now") or _num(last_cf.get("roce_pct"))
    roce_prev = (wc.get("roce") or {}).get("prev")
    opm_now = (wc.get("opm") or {}).get("now") or _num(last_cf.get("opm_pct"))
    opm_prev = (wc.get("opm") or {}).get("prev")
    de_now = (wc.get("debt_eq") or {}).get("now")
    if de_now is None:
        de_now = _num(last_cf.get("de_ratio"))
    debtor = wc.get("debtor_days") or {}
    ccc = wc.get("ccc_days") or {}
    fa_turn = wc.get("fa_turn") or {}

    spot_mult = _num(val.get("spot_mult")) or _num(R.get("pe"))
    peer_mult = _num(val.get("peer_median_mult")) or peers.get("peer_median_pe")
    mult_kind = str(val.get("mult_kind") or "PE")
    cf_px = _num(val.get("counterfactual_px"))
    px = _num(R.get("price")) or _num(pt.get("close")) or 0.0
    cf_up = round((cf_px / px - 1.0) * 100.0, 1) if (cf_px and px > 0) else None

    shp = fun.get("institutional_shp") or {}
    d_prom_q = _num(shp.get("d_prom_q"))
    d_fii_q = _num(shp.get("d_fii_q"))
    d_dii_q = _num(shp.get("d_dii_q"))
    d_inst_y = _num(shp.get("d_inst_y"))

    levers: List[Dict[str, str]] = []

    if arch == "BFSI_LENDER":
        # Lever 1: Core Revenue & Profit Velocity
        if q_np_yoy is not None and q_np_yoy >= 20 and (q_sales_yoy or 0) >= 12:
            st1 = "STRONG PASS"
        elif q_np_yoy is not None and q_np_yoy > 0:
            st1 = "PASS"
        elif q_np_yoy is not None:
            st1 = "FAIL"
        else:
            st1 = "WATCH"
        levers.append({
            "Business Lever": "Core Franchise Growth",
            "Current Telemetry": f"{q_period}: Rev {_fmt(q_sales_yoy, '+.1f')}% YoY · PAT {_fmt(q_np_yoy, '+.1f')}% YoY",
            "Status": _status_badge(st1),
            "Business Read": "Sustained >=15–20% PAT growth with double-digit topline drives compounding without multiple expansion.",
        })

        # Lever 2: ROA / Cost-to-Income Engine (from ROA tree)
        roa_now = nii_now = ci_now = roe_now = lev_now = None
        if has_roa:
            for col, var in (("roa", "roa"), ("nii", "nii"), ("cost_income", "ci"), ("roe", "roe"), ("leverage", "lev")):
                if col in roa_tree.columns:
                    s = pd.to_numeric(roa_tree[col], errors="coerce").dropna()
                    if not s.empty:
                        if var == "roa":
                            roa_now = float(s.iloc[-1])
                        elif var == "nii":
                            nii_now = float(s.iloc[-1])
                        elif var == "ci":
                            ci_now = float(s.iloc[-1])
                        elif var == "roe":
                            roe_now = float(s.iloc[-1])
                        elif var == "lev":
                            lev_now = float(s.iloc[-1])
        st2 = "STRONG PASS" if (roa_now and roa_now >= 1.5) else ("PASS" if (roa_now and roa_now >= 1.0) else "WATCH")
        levers.append({
            "Business Lever": "NIM / ROA Profitability Engine",
            "Current Telemetry": f"ROA {_fmt(roa_now, '.2f')}% · NII {_fmt(nii_now, '.2f')}% · Cost/Inc {_fmt(ci_now, '.1f')}%",
            "Status": _status_badge(st2),
            "Business Read": "ROA >1.5% with controlled cost-to-income underpins premium P/B multiples across rate cycles.",
        })

        # Lever 3: ROE & Balance Sheet Leverage
        roe_disp = roe_now or (wc.get("roe") or {}).get("now")
        st3 = "STRONG PASS" if (roe_disp and roe_disp >= 16) else ("PASS" if (roe_disp and roe_disp >= 12) else "WATCH")
        levers.append({
            "Business Lever": "ROE & Capital Cushion",
            "Current Telemetry": f"ROE {_fmt(roe_disp, '.1f')}% · Leverage {_fmt(lev_now, '.1f')}× · Biz Score {fun.get('biz_score', '—')}/100",
            "Status": _status_badge(st3),
            "Business Read": "High ROE funded by healthy ROA (not excess leverage) minimizes equity dilution risk.",
        })
    else:
        # Lever 1: Topline & Earnings Velocity
        if q_np_yoy is not None and q_np_yoy >= 25 and (q_sales_yoy or 0) >= 15:
            st1 = "STRONG PASS"
        elif q_np_yoy is not None and q_np_yoy > 0:
            st1 = "PASS"
        elif q_np_yoy is not None:
            st1 = "FAIL"
        else:
            st1 = "WATCH"
        levers.append({
            "Business Lever": "Growth Velocity (Volume + Realization)",
            "Current Telemetry": f"{q_period}: Sales {_fmt(q_sales_yoy, '+.1f')}% YoY · PAT {_fmt(q_np_yoy, '+.1f')}% YoY",
            "Status": _status_badge(st1),
            "Business Read": (
                "Strong operating momentum; check concall for whether beat is mix/content upgrade vs one-off base."
                if st1 in ("STRONG PASS", "PASS")
                else "Shrinking quarterly earnings violate GARP floor — market refuses to re-rate until YoY growth turns positive."
            ),
        })

        # Lever 2: Margin Engine (OPM Trajectory)
        opm_delta = round(opm_now - opm_prev, 1) if (opm_now is not None and opm_prev is not None) else None
        if q_opm is not None and opm_now is not None and (q_opm >= opm_now + 1.0):
            st2 = "STRONG PASS"
            m_read = "Quarterly margin expanding above full-year baseline — positive operating leverage / mix shift."
        elif opm_delta is not None and opm_delta < -2.0 or (q_opm is not None and opm_now is not None and q_opm < opm_now - 3.0):
            st2 = "FAIL"
            m_read = "Active margin compression (>200–300 bps) — raw-material pass-through or pricing pressure capping earnings."
        elif opm_now is not None:
            st2 = "WATCH" if (opm_delta is not None and abs(opm_delta) <= 0.8) else "PASS"
            m_read = "Margins steady / plateaued — watch concall for RM inflation vs value-added mix shift."
        else:
            st2 = "WATCH"
            m_read = "Margin history incomplete."
        levers.append({
            "Business Lever": "Pricing Power & Margin Ceiling (OPM)",
            "Current Telemetry": f"FY OPM {_fmt(opm_now)}% (prev {_fmt(opm_prev)}%) · {q_period} OPM {_fmt(q_opm, '.0f')}%",
            "Status": _status_badge(st2),
            "Business Read": m_read,
        })

        # Lever 3: Capital Efficiency & Capex Pivot (ROCE / D/E / Asset Turns)
        inv_ph = (fun.get("investing_phase") or {}).get("text")
        if roce_now is not None and roce_now >= 22 and (de_now is None or de_now <= 0.4):
            st3 = "STRONG PASS"
            c_read = "Elite capital efficiency with clean balance sheet — self-funding growth compounder."
        elif inv_ph:
            st3 = "WATCH"
            c_read = f"Active investment phase ({inv_ph}) temporarily depresses ROCE; watch utilization ramp."
        elif roce_now is not None and roce_now >= 14:
            st3 = "PASS"
            c_read = f"Healthy capital returns (ROCE {_fmt(roce_now)}%) with manageable leverage (D/E {_fmt(de_now, '.2f')}×)."
        else:
            st3 = "WATCH" if roce_now is None else "FAIL"
            c_read = "Sub-14% ROCE or elevated leverage limits P/E expansion until asset turns improve."
        levers.append({
            "Business Lever": "Capital Efficiency & Capex Cycle",
            "Current Telemetry": f"ROCE {_fmt(roce_now)}% (prev {_fmt(roce_prev)}%) · D/E {_fmt(de_now, '.2f')}× · FA Turn {_fmt(fa_turn.get('now'), '.1f')}×",
            "Status": _status_badge(st3),
            "Business Read": c_read,
        })

        # Lever 4: Working Capital & Cash Conversion (Debtor Days + 5Y CFO/PAT)
        deb_now, deb_prev, deb_d = debtor.get("now"), debtor.get("prev"), debtor.get("delta")
        ccc_now, ccc_d = ccc.get("now"), ccc.get("delta")
        wc_stretch = (deb_d is not None and deb_d >= 7.0) or (ccc_d is not None and ccc_d >= 10.0)
        if cfo_pat is not None and cfo_pat < 0.50:
            st4 = "FAIL"
            w_read = "Severe cash-conversion shortfall (CFO/PAT < 0.50×) — paper profits not turning into cash."
        elif (cfo_pat is not None and cfo_pat < 0.80) or wc_stretch:
            st4 = "WATCH"
            w_read = "Working-capital stretch or recent CFO/PAT dip (<0.80×) — verify H2 receivables normalization."
        elif cfo_pat is not None and cfo_yrs_ok >= max(3, cfo_yrs_tot - 1):
            st4 = "STRONG PASS"
            w_read = f"Proven multi-year cash compounder ({cfo_yrs_ok}/{cfo_yrs_tot} yrs CFO/PAT ≥ 0.80×) with tight working capital."
        else:
            st4 = "PASS" if (cfo_pat and cfo_pat >= 0.80) else "WATCH"
            w_read = "Verify multi-year cash consistency across cycles."
        deb_txt = f"Debtors {_fmt(deb_prev, '.0f')}→{_fmt(deb_now, '.0f')}d" if (deb_now is not None and deb_prev is not None) else (f"Debtors {_fmt(deb_now, '.0f')}d" if deb_now is not None else "Debtors —")
        levers.append({
            "Business Lever": "Working Capital & Cash Conversion",
            "Current Telemetry": f"CFO/PAT {_fmt(cfo_pat, '.2f')}× (FCF {_fmt(fcf_pat, '.2f')}×) · {deb_txt} · CCC {_fmt(ccc_now, '.0f')}d",
            "Status": _status_badge(st4),
            "Business Read": w_read,
        })

    # Shared Lever 5: Valuation Gap vs Peers & Zero-Rerating Floor
    pe_disc_pct = round((spot_mult / peer_mult - 1.0) * 100.0, 0) if (spot_mult and peer_mult and peer_mult > 0) else None
    if cf_up is not None and cf_up >= 15 and (pe_disc_pct is None or pe_disc_pct <= 5):
        st5 = "STRONG PASS"
        v_read = f"Attractive discount ({mult_kind} { _fmt(spot_mult)}× vs peer {_fmt(peer_mult)}×) with {cf_up:+.1f}% zero-rerating Counterfactual upside."
    elif pe_disc_pct is not None and pe_disc_pct >= 30 and (cf_up is None or cf_up < 5):
        st5 = "FAIL"
        v_read = f"Rich multiple ({pe_disc_pct:+.0f}% vs peers) with minimal zero-rerating margin of safety ({_fmt(cf_up, '+.1f')}% CF)."
    elif cf_up is not None and cf_up >= 5:
        st5 = "PASS"
        v_read = f"Reasonable valuation ({mult_kind} {_fmt(spot_mult)}× vs peer {_fmt(peer_mult)}×); earnings growth supports {cf_up:+.1f}% CF upside."
    else:
        st5 = "WATCH"
        v_read = f"Fairly/fully priced ({mult_kind} {_fmt(spot_mult)}× vs peer {_fmt(peer_mult)}×; CF {_fmt(cf_up, '+.1f')}%)."
    levers.append({
        "Business Lever": "Valuation Multiple vs. Peers",
        "Current Telemetry": f"{mult_kind} {_fmt(spot_mult)}× vs Peer {_fmt(peer_mult)}× ({_fmt(pe_disc_pct, '+.0f')}%) · CF {_fmt(cf_up, '+.1f')}%",
        "Status": _status_badge(st5),
        "Business Read": v_read,
    })

    # Shared Lever 6: Institutional & Governance Footprint
    bear_cnt = len(fx.get("post_shp_bear_bars") or [])
    bear_mult = _num(fx.get("post_shp_bear_turn_mult")) or 0.0
    if (d_prom_q is not None and d_prom_q <= -1.0) or bear_cnt >= 2:
        st6 = "FAIL" if ((d_prom_q or 0) <= -3.0 or bear_cnt >= 3) else "WATCH"
        g_read = f"Active supply overhang: {bear_cnt} post-SHP bear bar(s) ({bear_mult:.1f}× med)" + (
            f" + promoter stake cut ({d_prom_q:+.2f}pp QoQ)." if (d_prom_q is not None and d_prom_q <= -0.5) else "."
        )
    elif (d_inst_y or 0) > 1.0 and bear_cnt == 0:
        st6 = "STRONG PASS"
        g_read = f"Constructive smart money (Inst {d_inst_y:+.1f}pp YoY, FII {_fmt(d_fii_q, '+.2f')}q / DII {_fmt(d_dii_q, '+.2f')}q) with 0 bear bars."
    elif bear_cnt == 1:
        st6 = "WATCH"
        g_read = f"1 post-SHP bear bar ({bear_mult:.1f}× med) warrants watching resistance; SHP FII {_fmt(d_fii_q, '+.2f')}q / DII {_fmt(d_dii_q, '+.2f')}q."
    else:
        st6 = "PASS"
        g_read = f"Clean governance & tape (0 post-SHP bear bars; FII {_fmt(d_fii_q, '+.2f')}q / DII {_fmt(d_dii_q, '+.2f')}q)."
    levers.append({
        "Business Lever": "Smart Money & Governance",
        "Current Telemetry": f"Prom {_fmt(d_prom_q, '+.2f')}q · FII {_fmt(d_fii_q, '+.2f')}q · DII {_fmt(d_dii_q, '+.2f')}q · {bear_cnt} Bear Bar(s)",
        "Status": _status_badge(st6),
        "Business Read": g_read,
    })

    # ------------------------------------------------------------------
    # 5. Fundamental-vs-Technical Mismatch Classifier
    # ------------------------------------------------------------------
    stage = _num(pt.get("stage"))
    gate1 = bool(fx.get("gate1"))
    dist_52w = _num(pt.get("dist_52w_hi_pct"))
    dist_200 = _num(pt.get("dist_ma200_pct"))
    comp_rs = _num(pt.get("comp_rs"))
    biz_score = _num(fun.get("biz_score")) or 0
    strong_funda = (q_np_yoy is not None and q_np_yoy >= 15) and (biz_score >= 68 or (roce_now is not None and roce_now >= 18))
    weak_chart = (not gate1) or (stage in (1, 3, 4)) or (dist_200 is not None and dist_200 < 0) or (dist_52w is not None and dist_52w <= -15)

    if (q_np_yoy is not None and q_np_yoy <= 0) or (arch != "BFSI_LENDER" and cfo_pat is not None and cfo_pat < 0.50):
        mm_tag = "FUNDAMENTAL CRACK — CHART CONFIRMS"
        mm_tone = "error"
        mm_summary = (
            f"Not a cheap mismatch: core fundamentals are deteriorating ({q_period} PAT {_fmt(q_np_yoy, '+.1f')}% YoY"
            + (f", CFO/PAT {_fmt(cfo_pat, '.2f')}×" if (arch != "BFSI_LENDER" and cfo_pat is not None) else "")
            + f"), explaining Stage {int(stage) if stage else '—'} weakness ({_fmt(dist_52w)}% off 52W high)."
        )
    elif gate1 and stage == 2 and (bear_cnt >= 2 or (d_prom_q is not None and d_prom_q <= -1.0)):
        mm_tag = "STEALTH DISTRIBUTION UNDER STAGE-2 SURFACE"
        mm_tone = "warning"
        mm_summary = (
            f"Headline Stage-2 uptrend hides heavy post-SHP institutional supply ({bear_cnt} bear bars = {bear_mult:.1f}× median turnover"
            + (f", promoter {d_prom_q:+.2f}pp QoQ" if (d_prom_q is not None and d_prom_q <= -0.5) else "")
            + "). Verify whether block overhang is exhausted before sizing up."
        )
    elif strong_funda and weak_chart:
        mm_tag = "EARNINGS UP, MULTIPLE / CHART COMPRESSED"
        mm_tone = "info"
        mm_summary = (
            f"Classic fundamental-vs-chart divergence: {q_period} PAT grew {_fmt(q_np_yoy, '+.1f')}% YoY (Biz {int(biz_score)}/100"
            + (f", ROCE {_fmt(roce_now)}%" if roce_now is not None else "")
            + f"), yet the stock sits {_fmt(dist_52w)}% off its 52W high (Stage {int(stage) if stage else '—'}, {_fmt(dist_200, '+.1f')}% vs MA200"
            + (f", {mult_kind} {_fmt(spot_mult)}× vs peer {_fmt(peer_mult)}×" if (spot_mult and peer_mult) else "")
            + "). Run Live Concall Levers AI below to uncover the exact market overhang (mix-shift delay, management exit, or cycle peak)."
        )
    elif gate1 and stage == 2 and ((pe_disc_pct is not None and pe_disc_pct >= 20) or (cf_up is not None and cf_up < 2)):
        mm_tag = "MOMENTUM AHEAD OF VALUATION"
        mm_tone = "warning"
        mm_summary = (
            f"Clean Stage-2 leadership (CompRS {_fmt(comp_rs, '+.1f')}, 0–{bear_cnt} bear bars), but valuation leaves tight static cushion "
            f"({mult_kind} {_fmt(spot_mult)}× vs peer {_fmt(peer_mult)}×, Counterfactual {_fmt(cf_up, '+.1f')}%). Trail winners rather than chasing extended breakouts."
        )
    else:
        mm_tag = "ALIGNED COMPOUNDER (FUNDAMENTALS & CHART IN SYNC)"
        mm_tone = "success"
        mm_summary = (
            f"Fundamentals (Biz {int(biz_score)}/100, {q_period} PAT {_fmt(q_np_yoy, '+.1f')}% YoY) and chart structure "
            f"(Stage {int(stage) if stage else '—'}, Gate-1={'PASS' if gate1 else 'FAIL'}, CompRS {_fmt(comp_rs, '+.1f')}) are broadly aligned."
        )

    ma50 = _num(pt.get("ma50"))
    ma200 = _num(pt.get("ma200"))
    bull_bear_tracker = [
        {
            "Signal": "Chart Structure",
            "Bull Confirms": f"Holds MA50 (₹{_fmt(ma50, ',.0f')}) and closes above MA200 (₹{_fmt(ma200, ',.0f')}) / overhead supply on >=1.5× volume",
            "Bear Warns": f"Breaks MA50 (₹{_fmt(ma50, ',.0f')}) on heavy volume or prints fresh post-SHP bear bar (CLV <0.35, >=3× vol)",
        },
        {
            "Signal": "Earnings & Margins",
            "Bull Confirms": f"Next quarter holds PAT YoY >+15% and OPM >= {_fmt(opm_now, '.1f')}% (validating operating leverage)",
            "Bear Warns": f"PAT YoY turns <=0% or OPM compresses >200–300 bps on RM / pricing pressure",
        },
        {
            "Signal": "Cash & Working Capital",
            "Bull Confirms": (
                "ROA stays >=1.5% with stable credit cost & FII/DII inflows"
                if arch == "BFSI_LENDER"
                else f"Annual CFO/PAT >=0.80× and debtor days stay <= {_fmt((debtor.get('now') or 45), '.0f')}d"
            ),
            "Bear Warns": (
                "ROA slips <1.0% or NIM/asset-quality stress widens"
                if arch == "BFSI_LENDER"
                else "CFO/PAT drops <0.80× (HFCL cash trap) or debtor/CCC days keep expanding"
            ),
        },
    ]

    return {
        "archetype": arch,
        "archetype_label": ARCHETYPE_LABELS.get(arch, arch),
        "mismatch_tag": mm_tag,
        "mismatch_tone": mm_tone,
        "mismatch_summary": mm_summary,
        "levers": levers,
        "working_capital": wc,
        "peers": peers,
        "bull_bear_tracker": bull_bear_tracker,
    }


# ---------------------------------------------------------------------------
# 6. Layer 2 — Live Web-Search-Grounded Business Levers & Concall Forensics AI
# ---------------------------------------------------------------------------
LEVERS_SYSTEM_PROMPT = """You are a Senior Buy-Side Equity Research Analyst specializing in Indian NSE equities.
Your job is to uncover **THE 5–6 SPECIFIC OPERATIONAL LEVERS THAT MOVE THIS COMPANY'S BUSINESS & VALUATION MULTIPLE** and explain any **Fundamental-vs-Chart Mismatch**.

NON-NEGOTIABLE GROUNDING RULES:
1. All numeric financials, chart levels (MA50, MA200, Anchor Low, Stop, Bear Bars), working-capital days, and peer ratios in the user's `DASHBOARD_TELEMETRY` JSON are LOCKED FACTS. NEVER alter or contradict them.
2. When Google Search is available, actively search the latest quarterly earnings concall transcripts, investor presentations, exchange filings, broker notes, and news (2025–2026) for this exact company to extract:
   - Exact product/segment mix % (e.g., LED %, 4W vs 2W %, export %, CDMO %, CASA %, ARPU, occupancy/ARPOB)
   - Key customer/OEM/geography wallet-share shifts or new vertical ramps
   - Capacity expansion, capex/pivot timelines (what is accelerating vs delayed!)
   - Leadership / CEO / promoter changes or governance events
   - Raw-material pass-through, regulatory/USFDA/RBI/macro tailwinds or headwinds
3. Tag qualitative/concall facts with concise source tags like `[Concall]`, `[Filing]`, `[Broker Note]`, or `[News]`. If a specific operational figure is NOT found in search or telemetry, write `Not disclosed` — NEVER fabricate a percentage or date.
4. Keep the report razor-sharp, scannable, and executive-ready using this EXACT Markdown layout:

### 1. The 5–6 Operational Levers That Move <Company>
| Business Lever | Current Metric / Concall Reality | Status | Why It Moves Earnings & Multiple |
|---|---|---|---|
(5–6 company-specific rows; Status = **STRONG PASS** / **PASS** / **WATCH** / **FAIL**)

### 2. Business Pivot Stage & Why the Valuation Multiple Sits Here
- **Lifecycle / Pivot Stage:** (e.g., Core engine plateauing vs. new vertical pivot — is the mix-shift above or below the 15–30% re-rating tipping point?)
- **Why the Multiple Gap vs. Peers Exists:** Connect directly to the locked peer table (`P/E`, `ROCE`, `OPM`) and explain the exact 2–3 overhangs or catalysts.

### 3. Explaining the Fundamental-vs-Chart Deviation
- 2–3 tight bullets synthesizing WHY the chart (`Stage`, `Gate-1`, `MA200`, `Anchor`, `Bear Bars`, `SHP`) is behaving the way it is relative to the latest earnings & concall reality.

### 4. What Flips the Stock Next (Bull Confirms vs. Bear Warns)
| Dimension | Bull Confirms (Re-Rating Trigger) | Bear Warns (De-Rating / Trap Trigger) |
|---|---|---|
(3 concrete company-specific rows)
"""


def _strip_html(raw: str) -> str:
    txt = re.sub(r"<[^>]+>", " ", str(raw or ""))
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def _fetch_web_concall_context(
    name: str,
    symbol: str,
    industry: str = "",
    max_items: int = 8,
    timeout: int = 10,
) -> List[Dict[str, str]]:
    """Lightweight zero-key web retriever for non-Gemini LLMs (DuckDuckGo + Google News India RSS fallback).

    Returns up to `max_items` deduplicated dicts: `{title, url, date, source, snippet}`.
    Never raises — returns `[]` cleanly if offline or blocked.
    """
    clean_name = re.sub(r"\b(limited|ltd\.?|india|industries)\b", "", str(name or ""), flags=re.IGNORECASE).strip()
    base_q = f"{clean_name or name} {symbol}".strip()
    queries = [
        f"{base_q} concall OR quarterly results OR investor presentation",
        f"{base_q} management OR capex OR guidance OR margin India",
    ]

    items: List[Dict[str, str]] = []
    seen_urls: set = set()
    seen_titles: set = set()

    def _add(title: str, url: str, snippet: str = "", date: str = "", source: str = "") -> None:
        t = _strip_html(title)[:140]
        u = str(url or "").strip()
        if not t or not u or not u.startswith(("http://", "https://")):
            return
        t_key = re.sub(r"[^a-z0-9]+", "", t.lower())[:50]
        if u in seen_urls or (t_key and t_key in seen_titles):
            return
        seen_urls.add(u)
        if t_key:
            seen_titles.add(t_key)
        items.append({
            "title": t,
            "url": u,
            "date": str(date or "")[:24],
            "source": str(source or "")[:50],
            "snippet": _strip_html(snippet)[:360],
        })

    # 1. DuckDuckGo text + news (already in requirements.txt)
    try:
        from duckduckgo_search import DDGS
        with DDGS(timeout=timeout) as ddgs:
            for q in queries:
                if len(items) >= max_items:
                    break
                try:
                    for r in ddgs.text(q, region="in-en", safesearch="off", max_results=4) or []:
                        _add(r.get("title", ""), r.get("href", ""), r.get("body", ""), "", "Web")
                        if len(items) >= max_items:
                            break
                except Exception:
                    pass
            if len(items) < max_items:
                try:
                    for r in ddgs.news(f"{base_q} earnings OR concall OR results", region="in-en", safesearch="off", max_results=5) or []:
                        _add(r.get("title", ""), r.get("url", ""), r.get("body", ""), r.get("date", ""), r.get("source", "News"))
                        if len(items) >= max_items:
                            break
                except Exception:
                    pass
    except Exception:
        pass

    # 2. Google News India RSS fallback / top-up (standard XML, zero API key, India-focused)
    if len(items) < 4:
        try:
            import requests
            import xml.etree.ElementTree as ET
            from urllib.parse import quote_plus

            for q in (f"{base_q} results OR concall OR guidance", f"{base_q} NSE stock"):
                if len(items) >= max_items:
                    break
                rss_url = f"https://news.google.com/rss/search?q={quote_plus(q)}&hl=en-IN&gl=IN&ceid=IN:en"
                resp = requests.get(rss_url, timeout=timeout, headers={"User-Agent": "nifty-dashboard/1.0"})
                if resp.status_code != 200 or not resp.text:
                    continue
                root = ET.fromstring(resp.text)
                for it in root.findall(".//item")[:6]:
                    title = (it.findtext("title") or "").strip()
                    link = (it.findtext("link") or "").strip()
                    pub = (it.findtext("pubDate") or "").strip()
                    desc = (it.findtext("description") or "").strip()
                    src_el = it.find("source")
                    src = (src_el.text or "").strip() if src_el is not None else "Google News"
                    _add(title, link, desc, pub, src)
                    if len(items) >= max_items:
                        break
        except Exception:
            pass

    return items[:max_items]


def build_levers_prompt(
    brief: Dict[str, Any],
    quant_levers: Dict[str, Any],
    web_context: Optional[List[Dict[str, str]]] = None,
) -> Tuple[str, str]:
    s1 = brief.get("sec1_business") or {}
    dossier = brief.get("dossier") or {}
    payload = {
        "ticker": brief.get("ticker"),
        "symbol": brief.get("symbol"),
        "name": brief.get("name"),
        "as_of": brief.get("as_of"),
        "industry": s1.get("industry"),
        "archetype": quant_levers.get("archetype_label"),
        "price": brief.get("price"),
        "mcap_cr": brief.get("mcap_cr"),
        "mismatch": {
            "tag": quant_levers.get("mismatch_tag"),
            "summary": quant_levers.get("mismatch_summary"),
        },
        "price_and_trend": dossier.get("price_and_trend"),
        "forensics_v6": {
            k: (dossier.get("forensics_v6") or {}).get(k)
            for k in ("gate1", "state", "action", "anchor_date", "anchor_close", "anchor_low",
                      "anchor_volx", "stop", "supply", "post_shp_bear_bars", "post_shp_bear_turn_mult")
        },
        "cashflow_5y": s1.get("cashflow_rows"),
        "quarterly_recent": (s1.get("quarterly_rows") or [])[-4:],
        "working_capital": quant_levers.get("working_capital"),
        "smart_money": s1.get("smart_money"),
        "valuation_v41": dossier.get("valuation_v41"),
        "peers": (quant_levers.get("peers") or {}).get("rows"),
        "quant_levers": quant_levers.get("levers"),
        "caveats": brief.get("caveats"),
    }
    if web_context:
        web_block = (
            "\n\nLIVE_WEB_SEARCH_CONTEXT (retrieved just now — use these dated concall/results/news snippets "
            "to extract operational levers, segment mix, capex pivots, and management updates; cite them with "
            "[Concall]/[Filing]/[News] and never invent figures missing from these snippets or telemetry):\n"
            + json.dumps(web_context, separators=(",", ":"), default=str)
        )
        lead_in = (
            f"Analyze **{brief.get('name')} ({brief.get('symbol')}, NSE)** as of {brief.get('as_of')}. "
            f"Use the LIVE_WEB_SEARCH_CONTEXT below for its latest quarterly earnings concall, investor presentation, "
            f"product/segment mix, management/CEO news, and industry macro drivers, and combine with this LOCKED DASHBOARD_TELEMETRY JSON:\n\n"
        )
    else:
        web_block = ""
        lead_in = (
            f"Analyze **{brief.get('name')} ({brief.get('symbol')}, NSE)** as of {brief.get('as_of')}. "
            f"Search the web (when Google Search tool is enabled) for its latest quarterly earnings concall, "
            f"investor presentation, product/segment mix, management/CEO news, and industry macro drivers, and combine "
            f"with this LOCKED DASHBOARD_TELEMETRY JSON:\n\n"
        )
    user_prompt = (
        lead_in
        + json.dumps(payload, separators=(",", ":"), default=str)
        + web_block
    )
    return LEVERS_SYSTEM_PROMPT, user_prompt


def _gemini_rest_grounded(api_key: str, model: str, sys_prompt: str, user_prompt: str,
                          use_search: bool = True, timeout: int = 120) -> Tuple[str, List[Dict[str, str]], bool]:
    """Call Gemini v1beta REST generateContent with live Google Search Grounding (no extra SDK required).
    Returns (text, sources[{title, url}], search_used)."""
    import requests

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    body: Dict[str, Any] = {
        "systemInstruction": {"parts": [{"text": sys_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {"temperature": 0.3, "maxOutputTokens": 3500},
    }
    if use_search:
        body["tools"] = [{"google_search": {}}]

    r = requests.post(url, params={"key": api_key}, json=body, timeout=timeout)
    if r.status_code != 200 and use_search:
        # Fallback cleanly without search tool if a legacy model rejects google_search
        body.pop("tools", None)
        r = requests.post(url, params={"key": api_key}, json=body, timeout=timeout)
        use_search = False
    if r.status_code != 200:
        try:
            err = r.json().get("error", {}).get("message") or r.text[:240]
        except Exception:
            err = f"HTTP {r.status_code}"
        raise RuntimeError(f"Gemini API error ({r.status_code}): {err}")

    data = r.json()
    cands = data.get("candidates") or []
    if not cands:
        raise RuntimeError("Gemini returned no candidates.")
    parts = (cands[0].get("content") or {}).get("parts") or []
    text = "\n".join(str(p.get("text") or "") for p in parts if p.get("text")).strip()

    sources: List[Dict[str, str]] = []
    gm = cands[0].get("groundingMetadata") or {}
    seen_urls = set()
    for ch in gm.get("groundingChunks") or []:
        web = ch.get("web") if isinstance(ch, dict) else None
        if isinstance(web, dict) and web.get("uri") and web["uri"] not in seen_urls:
            seen_urls.add(web["uri"])
            sources.append({"title": str(web.get("title") or web["uri"])[:80], "url": str(web["uri"])})
    return text, sources, bool(use_search and (sources or gm.get("webSearchQueries")))


def run_business_levers_ai(
    brief: Dict[str, Any],
    quant_levers: Dict[str, Any],
    *,
    provider: Optional[str] = None,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    enable_web_search: bool = True,
) -> Dict[str, Any]:
    """Generate Layer-2 Operational Business Levers & Concall Forensics via any selected LLM.

    - Gemini: uses native Google Search Grounding (`tools: [{"google_search": {}}]`).
    - OpenCode Go / OpenCode Zen / DeepSeek / Custom: when `enable_web_search=True`, fetches live
      concall/results/news snippets (DuckDuckGo + Google News India RSS) and grounds the chosen LLM.
    """
    from utils import expert_council as ec

    t0 = time.perf_counter()
    backend, desc = ec.llm_backend_status(provider=provider, api_key=api_key, model=model, base_url=base_url)
    if backend == "none":
        raise RuntimeError(desc)
    cfg = ec.resolve_llm_config(provider=backend, api_key=api_key, model=model, base_url=base_url)

    sources: List[Dict[str, str]] = []
    grounded = False
    grounding_mode = "none"

    if cfg["provider"] == "gemini":
        sys_p, usr_p = build_levers_prompt(brief, quant_levers)
        raw_text, sources, grounded = _gemini_rest_grounded(
            cfg["api_key"], cfg["model"], sys_p, usr_p, use_search=enable_web_search
        )
        if grounded:
            grounding_mode = "google_search"
    else:
        web_ctx: List[Dict[str, str]] = []
        if enable_web_search:
            s1 = brief.get("sec1_business") or {}
            web_ctx = _fetch_web_concall_context(
                str(brief.get("name") or ""),
                str(brief.get("symbol") or ""),
                str(s1.get("industry") or ""),
            )
            if web_ctx:
                sources = [{"title": w["title"][:80], "url": w["url"]} for w in web_ctx]
                grounded = True
                grounding_mode = "web_search"
        sys_p, usr_p = build_levers_prompt(brief, quant_levers, web_context=web_ctx or None)

        from openai import OpenAI
        sym_slug = re.sub(r"[^a-z0-9]+", "-", str(brief.get("symbol", "stock")).lower()).strip("-")
        sid = f"levers-{sym_slug}-{uuid.uuid4().hex[:10]}"
        headers = ec._opencode_headers(cfg, session_id=sid)
        client = OpenAI(
            base_url=cfg["base_url"],
            api_key=(cfg["api_key"] or "not-needed"),
            timeout=120,
            max_retries=1,
            default_headers=headers or None,
        )
        kw: Dict[str, Any] = {
            "model": cfg["model"],
            "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
            "max_tokens": 3500,
        }
        if "reasoner" not in cfg["model"].lower() and not cfg["model"].lower().startswith(("o1", "o3")):
            kw["temperature"] = 0.25
        resp = client.chat.completions.create(**kw)
        msg = resp.choices[0].message if getattr(resp, "choices", None) else None
        raw_text = (getattr(msg, "content", None) or "").strip()

    text = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL | re.IGNORECASE).strip()
    if not text:
        raise RuntimeError(f"Empty response from {cfg['label']} ({cfg['model']})")
    return {
        "markdown": text,
        "provider": cfg["label"],
        "model": cfg["model"],
        "web_grounded": grounded,
        "grounding_mode": grounding_mode,
        "sources": sources,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
