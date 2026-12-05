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
# 6. Layer 2 — Business-Chart Mismatch & 6-Lever Scorecard AI (BSE Concall PDF + Live Search)
# ---------------------------------------------------------------------------
_LEVERS_CORE_RULES = """You are a Senior Buy-Side Institutional Equity Analyst executing the **Business-Chart Mismatch** skill on Indian NSE equities.
Deliver a tight, single-screen, high-signal diagnostic (target **450 to 700 words total**) that merges the stock's chart posture with its core operating reality — pinpointing WHY the market is pricing it this way, WHAT dated milestone the market is waiting for, and HOW the 6 industry-specific levers that move the business are performing right now.

CORE PRINCIPLES & NON-NEGOTIABLE RULES:
1. STRICT SCOPE DISCIPLINE (ZERO BLOAT): Output ONLY the Mismatch Archetype headline, 2 tight Price-vs-Reality paragraphs, and the single 6-Lever Scorecard Table (`### 1. The 6 Levers That Move ...`). Do NOT append extra sections (no Section 2/3/4, no peer matrices, no multi-year financial tables, no full 6-gate trading plans, no generic disclaimers — the dashboard UI already renders those separately).
2. MARKETS PRICE THE 2ND DERIVATIVE + SUPPLY: Look past headline revenue/PAT. Diagnose incremental shifts (margin/NIM trajectory, utilization, mix shift, working capital, capex/M&A digestion, credit-cost/slippage trends, promoter SAST / FII supply, valuation multiple ceiling, new competitors, tariffs, regulatory curbs, and RBI rate-cycle sensitivity).
3. SEPARATE HEADLINE NOISE FROM CORE UNIT ECONOMICS: Always strip out one-off transaction costs, ESOP charges, divestment gains, Ind AS discontinued operations, treasury windfalls, tax refunds, assignment/securitization spikes, or insurance claims when judging true core profitability — while flagging why reported numbers scare headline screens.
4. DO NOT FORCE A MISMATCH: If chart and fundamentals are aligned (either both strong or both genuinely broken), state that plainly in sentence 1 (e.g., "No Bearish Mismatch — Aligned Breakout" or "Real Underwriting Cracks Priced In") and still diagnose the 6 levers and what the market expects next.
5. STRICT GROUNDING (ZERO FABRICATION): All numeric price/DMA/52W/return/Mcap/P/E/P/B/SHP/financial metrics in `DASHBOARD_TELEMETRY` are LOCKED FACTS — never alter or contradict them. Mine `PRIMARY_BSE_CONCALL_TRANSCRIPT`, `INDIA_EQUITY_NEWS`, `INDIA_MACRO_CONTEXT`, and live Google Search (when enabled) for exact dated operational metrics, plants, orders, tariffs, competitors, regulatory/RBI impacts, and promoter/M&A events. If a specific metric is genuinely absent from all sources, omit it or write `Undisclosed` — NEVER guess or invent a figure or date.
"""

_TEMPLATE_NON_FINANCIAL = """
EXACT OUTPUT TEMPLATE FOR NON-FINANCIAL COMPANIES (follow verbatim, 450–700 words total — strictly 3 columns, NO "Bank Lever Equivalent" column, NEVER write "Instead of CASA...", and NEVER use generic Layer-1 bucket names like "Growth Velocity", "Valuation Multiple vs. Peers", or "Smart Money & Governance"):

Cover these 6 core economic dimensions through exact company-specific levers:
  (1) Cost / Margin Floor (e.g., Specialty Rope Mix & EBITDA/Tonne, Copper Pass-Through & Pricing Discipline)
  (2) Core Growth Engine (e.g., Volume Throughput & MENA Recovery, B2C Dealer Distribution, Total & Net-New TCV/ACV)
  (3) True Unit Profitability / Spread (e.g., Core Division EBITDA vs Corporate/ESOP Drag, EBIT Margin vs Utilization)
  (4) Mix-Shift / Re-Rating Pivot (e.g., Sanand Greenfield & EHV Pivot, Elevator Ropes / OceanFibre, Agentic AI Mix)
  (5) Balance Sheet & Rate / Capital Risk (e.g., Net Cash & Capex Discipline, Nagarro Deal Financing, Bridge Leverage)
  (6) Execution / Working-Capital / Cash Bottleneck (e.g., Inventory Cycle & Cash Conversion, US Tariff Absorption, Mistral Lead Times)

**[Company Name] (`TICKER`)** is a **"[Crisp Mismatch Archetype]"** mismatch — [short clause on valuation multiple or market stance].

At ₹X (official close on [Date]; -X% off its ₹Y 52-week high), [Company] sits [above/below] its 50-DMA (₹A, +/-X%) and [above/below] its 200-DMA (₹B, +/-X%) [trend / 3M or 1Y return read], even though [strongest latest Q / H1 headline fundamental reality].

Why is the chart [hesitant / falling / capped / diverging]? Because [3 to 5 concrete fundamental, competitive, accounting, tariff, capital-structure, or ownership frictions with exact numbers and dates]. The market isn't doubting [what clearly works] — it is waiting for **[2–3 exact dated catalysts, margin proofs, or balance-sheet milestones]** before paying more than ₹[Mcap] Cr (~[key valuation multiple]).

### 1. The 6 Levers That Move [Company]

[Company]'s P&L and valuation multiple are driven by six core [industry] levers. Here is how each is faring right now:

| [Company] Business Lever | Current Metric (Latest Q / H1) | Status & Macro Read |
| :--- | :--- | :--- |
| **[Company-Specific Lever 1]** | Hard dated Q/H1 metrics & guidance from Concall + Telemetry | **STRONG PASS / PASS / WATCH / FAIL (<optional 2–4 word tag>).** 1–2 terse sentences on unit economics, macro/RBI rate read, and why it helps or caps the stock. |
| **[Company-Specific Lever 2]** | ... | ... |
| **[Company-Specific Lever 3]** | ... | ... |
| **[Company-Specific Lever 4]** | ... | ... |
| **[Company-Specific Lever 5]** | ... | ... |
| **[Company-Specific Lever 6]** | ... | ... |
"""

_TEMPLATE_BANK = """
EXACT OUTPUT TEMPLATE FOR BANKS (Private / PSU / Small Finance Banks — follow verbatim, 450–700 words total; use the NATIVE 3-column Banking Scorecard, NEVER write "Instead of CASA..." and focus valuation on P/B & P/ABV + RoA/RoE):

**[Company Name] (`TICKER`)** is a **"[Crisp Mismatch Archetype]"** mismatch — [short clause on P/B / P/ABV multiple vs RoA/execution reality].

At ₹X (official close on [Date]; -X% off its ₹Y 52-week high), [Company] sits [above/below] its 50-DMA (₹A, +/-X%) and [above/below] its 200-DMA (₹B, +/-X%) [trend / 3M or 1Y return read], even though [strongest latest Q / H1 banking reality: RoA/RoE, advances growth, NII/PAT, GNPA/NNPA].

Why is the chart [hesitant / falling / capped / diverging]? Because [3 to 5 concrete banking frictions: NIM/EBLR repricing squeeze, CASA/CoD war, CD ratio/LCR constraint, MFI/unsecured slippages, rising credit cost, Opex drag, or institutional supply]. The market isn't doubting [core franchise strength] — it is waiting for **[2–3 exact dated catalysts: NIM trough, deposit acceleration, credit-cost normalization, or CD-ratio comfort]** before paying more than ₹[Mcap] Cr (~[P/B or P/ABV multiple]).

### 1. The 6 Levers That Move [Company]

[Company]'s earnings, RoA/RoE, and P/B multiple are driven by six core banking levers. Here is how each is faring right now:

| [Company] Banking Lever | Current Metric (Latest Q / H1) | Status & Macro Read |
| :--- | :--- | :--- |
| **CASA Ratio & Cost of Deposits (CoD)** | CASA %, retail TD traction, deposit vs credit growth, CoD trajectory | **STRONG PASS / PASS / WATCH / FAIL (<optional tag>).** 1–2 terse sentences linking deposit franchise & RBI rate cycle to earnings/multiple. |
| **Core Advances Growth & Book Mix** | Advances YoY/QoQ %, retail/SME/corporate & unsecured/MFI mix | ... |
| **NIM Spread & EBLR / MCLR Repricing** | Reported NIM %, Yield vs CoF, % EBLR-linked book (RBI repo sensitivity) | ... |
| **Fee Income, Opex & Cost-to-Income (C/I)** | Core fee income (ex-treasury), C/I ratio %, PPOP/Assets | ... |
| **CD Ratio (LDR), LCR & CET1 / CRAR** | CD ratio vs RBI comfort band, LCR %, CET1 / Tier-1 capital buffer | ... |
| **Asset Quality, Slippages, PCR & Credit Cost (RoA)** | GNPA/NNPA %, fresh slippages, PCR %, SMA/MFI stress, Credit Cost (bps), RoA/RoE % | ... |
"""

_TEMPLATE_NBFC = """
EXACT OUTPUT TEMPLATE FOR NBFCs / HFCs / MICROFINANCE / VEHICLE / GOLD LENDERS (follow verbatim, 450–700 words total; use the NATIVE 3-column NBFC Scorecard, NEVER write "Instead of CASA..." and focus valuation on P/B + RoA/RoE):

**[Company Name] (`TICKER`)** is a **"[Crisp Mismatch Archetype]"** mismatch — [short clause on P/B multiple vs AUM/RoA reality].

At ₹X (official close on [Date]; -X% off its ₹Y 52-week high), [Company] sits [above/below] its 50-DMA (₹A, +/-X%) and [above/below] its 200-DMA (₹B, +/-X%) [trend / 3M or 1Y return read], even though [strongest latest Q / H1 NBFC reality: AUM growth, disbursements, RoA/RoE, PAT].

Why is the chart [hesitant / falling / capped / diverging]? Because [3 to 5 concrete NBFC frictions: Cost of Borrowings / RBI repo & bank MCLR squeeze, fixed-vs-floating spread lag, GS3/30+ DPD/MFI/unsecured credit-cost spike, RBI risk-weight/leverage constraint, QIP/dilution overhang, or one-off assignment/securitization noise]. The market isn't doubting [core lending franchise] — it is waiting for **[2–3 exact dated catalysts: credit-cost peak, spread stabilization, CoB easing, or clean RoA print]** before paying more than ₹[Mcap] Cr (~[P/B or P/E multiple]).

### 1. The 6 Levers That Move [Company]

[Company]'s earnings, RoA/RoE, and valuation multiple are driven by six core NBFC / lending levers. Here is how each is faring right now:

| [Company] Lending Lever | Current Metric (Latest Q / H1) | Status & Macro Read |
| :--- | :--- | :--- |
| **Cost of Borrowings (CoB) & Liability Mix** | CoB %, bank lines vs NCD/ECB/CP/securitization mix, credit rating | **STRONG PASS / PASS / WATCH / FAIL (<optional tag>).** 1–2 terse sentences on funding moat & RBI rate-cycle impact. |
| **AUM Growth & Disbursement Velocity** | AUM YoY/QoQ %, disbursement run-rate, branch/geo expansion | ... |
| **NIM / Net Spread & Core Fee Income** | Portfolio yield vs CoB spread, fixed-vs-floating lag, core NII vs assignment gains | ... |
| **Product & Secured-vs-Unsecured Mix Shift** | High-ROA secured mix (CV, LAP, affordable housing, gold) vs unsecured/MFI share | ... |
| **Leverage (D/E), ALM & Tier-1 / CRAR** | Debt/Equity, positive ALM buckets, Tier-1 / CRAR buffer & QIP/dilution horizon | ... |
| **Asset Quality (GS3/NS3), DPD & Credit Cost (RoA)** | GS3/NS3 %, 30+/90+ DPD trend, ECL PCR %, write-offs, credit cost (bps), RoA/RoE % | ... |
"""

_TEMPLATE_FINANCIAL_NON_LENDER = """
EXACT OUTPUT TEMPLATE FOR NON-LENDING FINANCIAL INSTITUTIONS (AMCs, Life/General Insurers, Brokers, Exchanges, Wealth & Depositories — follow verbatim, 450–700 words total; use the NATIVE 3-column Financial Scorecard, NEVER write "Instead of CASA..."):

**[Company Name] (`TICKER`)** is a **"[Crisp Mismatch Archetype]"** mismatch — [short clause on P/E or P/EV multiple vs franchise reality].

At ₹X (official close on [Date]; -X% off its ₹Y 52-week high), [Company] sits [above/below] its 50-DMA (₹A, +/-X%) and [above/below] its 200-DMA (₹B, +/-X%) [trend / 3M or 1Y return read], even though [strongest latest Q / H1 reality: SIP/AUM, APE/VNB, ADTO/clients, PAT/margin].

Why is the chart [hesitant / falling / capped / diverging]? Because [3 to 5 concrete frictions: SEBI F&O/TER regulatory curbs, IRDAI surrender/commission changes, yield/VNB/combined-ratio compression, MTM treasury noise, market-volume cyclicality, or rich valuation ceiling]. The market isn't doubting [core franchise strength] — it is waiting for **[2–3 exact dated catalysts: post-regulation volume/yield floor, mix shift, or margin proof]** before paying more than ₹[Mcap] Cr (~[P/E or P/EV multiple]).

### 1. The 6 Levers That Move [Company]

[Company]'s P&L and valuation multiple are driven by six core [Insurance / AMC / Capital Markets / Wealth] levers. Here is how each is faring right now:

| [Company] Financial Lever | Current Metric (Latest Q / H1) | Status & Macro Read |
| :--- | :--- | :--- |
| **[Core Revenue Yield / VNB Margin / Combined Ratio]** | Equity AUM yield (bps) / VNB Margin % / Combined Ratio % / Brokerage & MTF yield | **STRONG PASS / PASS / WATCH / FAIL (<optional tag>).** 1–2 terse sentences on pricing power, macro/rate read, and multiple impact. |
| **[Volume / Flow Franchise Engine]** | Monthly SIP & net equity flows / APE growth / ADTO, active clients & MTF book | ... |
| **[Operating Leverage & Core Margin]** | Core PBT/EBITDA margin (ex-MTM treasury), Opex-to-AUM / Opex-to-APE | ... |
| **[Product & Channel Mix-Shift Pivot]** | Equity/PMS/AIF mix / Non-Par & Protection & Banca mix / Non-F&O Cash & Wealth mix | ... |
| **[Regulatory, Solvency & Float / Capital Risk]** | SEBI F&O or TER rules / IRDAI solvency ratio & surrender norms / float rate sensitivity | ... |
| **[Retention, Persistency / Claims & Cash Conversion]** | 13th/61st persistency / claims ratio / market-share retention & FCF/dividend payout | ... |
"""

LEVERS_SYSTEM_PROMPT = _LEVERS_CORE_RULES + _TEMPLATE_NON_FINANCIAL


def _classify_bfsi_subsector(industry: str, name: str = "", archetype: str = "") -> str:
    """Classify into BANK, NBFC_HFC, FINANCIAL_NON_LENDER, or NON_FINANCIAL for exact scorecard routing."""
    ind = str(industry or "").lower()
    nm = str(name or "").lower()
    blob = f"{ind} {nm}"

    non_lender_hits = (
        "insurance", "amc", "asset management", "mutual fund", "broking", "stockbroking",
        "exchange", "depository", "wealth", "capital market", "rating", "registrar",
        "cdsl", "mcx", "bse limited", "angel one", "360 one", "nuvama", "motilal oswal",
        "hdfc amc", "nippon life", "uti asset", "sbi life", "hdfc life", "icici prudential",
        "icici lombard", "star health", "pb fintech", "cams", "kfin", "crisil", "icra", "care ratings",
    )
    if any(k in blob for k in non_lender_hits):
        return "FINANCIAL_NON_LENDER"

    nbfc_hits = (
        "nbfc", "housing finance", "microfinance", "finserv", "consumer finance",
        "vehicle finance", "gold finance", "financial institution", "lending",
        "bajaj finance", "cholamandalam", "shriram finance", "sundaram finance",
        "muthoot", "manappuram", "lic housing", "pnb housing", "can fin", "aavas",
        "aptus", "home first", "aadhar housing", "power finance", "rec limited",
        "ireda", "hudco", "creditaccess", "spandana", "fusion finance", "five-star",
        "sb fc", "sbfc", "poonawalla", "l&t finance", "mahindra & mahindra financial",
        "jio financial", "aditya birla capital", "piramal finance", "manappuram",
    )
    if any(k in blob for k in nbfc_hits):
        return "NBFC_HFC"

    if "bank" in blob and "blood bank" not in blob and "power bank" not in blob:
        return "BANK"

    if archetype == "BFSI_LENDER" or any(k in ind for k in ("finance", "financial services")):
        return "NBFC_HFC"

    return "NON_FINANCIAL"


def _system_prompt_for_subsector(bfsi_mode: str) -> str:
    tpl = {
        "BANK": _TEMPLATE_BANK,
        "NBFC_HFC": _TEMPLATE_NBFC,
        "FINANCIAL_NON_LENDER": _TEMPLATE_FINANCIAL_NON_LENDER,
    }.get(bfsi_mode, _TEMPLATE_NON_FINANCIAL)
    return _LEVERS_CORE_RULES + tpl


_MACRO_CACHE: Dict[str, Any] = {"ts": 0.0, "items": []}

_SPAM_DOMAIN_OR_TITLE = (
    "stockinvest.us", "walletinvestor", "simplywall.st", "tipranks",
    "gov.capital", "coincodex", "marketbeat", "alphaspread", "kalkine",
    "should you buy", "should you be adding", "price forecast", "prediction for 202",
    "share price target 203", "before it goes ex-dividend", "rta kfin", "office change",
    "trading window", "esop trust", "intimation of loss of share", "duplicate share certificate",
    "annual secretarial compliance", "postal ballot notice", "newspaper publication",
)

_TRUSTED_MEDIA_BOOST = (
    "reuters", "bloomberg", "economic times", "business standard", "cnbc",
    "livemint", "moneycontrol", "ndtv profit", "financial express", "investing.com",
    "icici direct", "motilal oswal", "hdfc securities", "scanx", "multibagg", "trendlyne",
    "bse", "nse", "the hindu businessline", "businessline",
)

_CONCALL_QA_KEYWORDS = (
    # Non-financial operational & strategic keywords
    "margin", "ebitda", "guidance", "capex", "commission", "tariff", "export",
    "competit", "inventory", "debt", "net cash", "acquisit", "divest", "slump",
    "order book", "tcv", "acv", "utiliz", "delay", "overhang", "fy27", "fy28",
    "volume", "tonne", "realization", "mix", "pricing", "esop", "promoter",
    "working capital", "ocf", "cash flow", "roce", "plant", "phase", "turnaround",
    "supply chain", "lead time", "middle east", "us ", "europe", "dealer", "ehv",
    # Banks, NBFCs, HFCs, Insurers, AMCs & Capital Markets keywords
    "casa", "nim", "eblr", "mclr", "gnpa", "nnpa", "slippage", "credit cost",
    "pcr", "cd ratio", "ldr", "lcr", "cet1", "crar", "roa", "aum", "disbursement",
    "gs3", "ns3", "dpd", "mfi", "unsecured", "cost of funds", "cost of deposit",
    "cost of borrowing", "securitiz", "assignment", "alm", "vnb", "ape",
    "persistency", "combined ratio", "solvency", "sip", "ter", "adto", "mtf",
    "sebi", "rbi", "repo rate",
)


def _strip_html(raw: str) -> str:
    txt = re.sub(r"<[^>]+>", " ", str(raw or ""))
    txt = re.sub(r"&amp;", "&", txt)
    txt = re.sub(r"&quot;", '"', txt)
    txt = re.sub(r"&#39;|&apos;", "'", txt)
    txt = re.sub(r"&nbsp;", " ", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def _clean_company_query_name(name: str, symbol: str) -> str:
    """Strip only corporate suffixes (Limited/Ltd.) — NEVER strip Industries/Technologies/India!"""
    raw = str(name or "").strip()
    cleaned = re.sub(r"\b(limited|ltd\.?|plc|inc\.?)\b", "", raw, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ,.-")
    return cleaned if len(cleaned) >= 4 else (raw or symbol)


def _select_high_signal_transcript(pages_text: List[str], max_chars: int = 14000) -> str:
    """Keep management opening remarks (~7.5k chars) + highest-signal Q&A chunks (~6.5k chars)."""
    if not pages_text:
        return ""
    # Drop page 0 if it is purely the BSE/NSE Regulation 30 cover letter
    start_idx = 0
    if len(pages_text) > 1:
        p0_lo = (pages_text[0] or "").lower()
        if ("regulation 30" in p0_lo or "dear sir" in p0_lo) and len(p0_lo) < 2600:
            start_idx = 1

    cleaned_pages = [re.sub(r"\s+", " ", p or "").strip() for p in pages_text[start_idx:] if (p or "").strip()]
    full = "\n\n".join(cleaned_pages)
    if len(full) <= max_chars:
        return full

    opening_budget = int(max_chars * 0.54)
    qa_budget = max_chars - opening_budget
    opening = full[:opening_budget].rstrip()
    rest = full[opening_budget:]

    # Split remaining Q&A into ~650-char slices and score by high-signal operational keywords + numeric density
    chunk_size = 650
    chunks = [rest[i:i + chunk_size].strip() for i in range(0, len(rest), chunk_size) if rest[i:i + chunk_size].strip()]
    scored = []
    for idx, ch in enumerate(chunks):
        lo = ch.lower()
        kw_hits = sum(2 if k in lo else 0 for k in _CONCALL_QA_KEYWORDS)
        num_hits = min(6, len(re.findall(r"(?:\d+(?:\.\d+)?%|\b\d{2,}\s*(?:cr|crore|mt|mw|mn|million|billion|bps|days))", lo)))
        scored.append((kw_hits + num_hits, idx, ch))
    scored.sort(key=lambda x: (-x[0], x[1]))

    picked = []
    used = 0
    for sc, idx, ch in scored:
        if sc <= 1 and picked:
            continue
        if used + len(ch) + 6 > qa_budget:
            continue
        picked.append((idx, ch))
        used += len(ch) + 6
    picked.sort(key=lambda x: x[0])

    qa_text = "\n[...]\n".join(ch for _, ch in picked)
    return f"{opening}\n\n--- KEY Q&A EXCERPTS ---\n{qa_text}" if qa_text else opening


def _extract_bse_concall_evidence(symbol: str, timeout: int = 10) -> Dict[str, Any]:
    """Fetch public Screener.in business profile + latest official BSE Concall Transcript (or PPT) PDF."""
    import io
    import requests

    sym = str(symbol or "").upper().replace(".NS", "").replace(".BO", "").strip()
    if not sym:
        return {}

    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    html = ""
    screener_url = ""
    for suffix in ("consolidated/", ""):
        u = f"https://www.screener.in/company/{sym}/{suffix}"
        try:
            r = requests.get(u, timeout=timeout, headers=headers)
            if r.status_code == 200 and len(r.text) > 5000:
                html = r.text
                screener_url = u
                break
        except Exception:
            continue
    if not html:
        return {}

    # Business profile & key points
    about_parts: List[str] = []
    for pat in (
        r'class="sub show-more-box about"[^>]*>(.*?)</div>',
        r'class="sub commentary[^"]*"[^>]*>(.*?)</div>',
    ):
        m = re.search(pat, html, re.S)
        if m:
            t = _strip_html(m.group(1))
            if t:
                about_parts.append(t[:700])
    about_txt = " | ".join(about_parts)[:1300]

    # Locate latest Concall row (Transcript PDF preferred, else Investor PPT PDF)
    idx = html.find("Concalls</h3>")
    block = html[idx:idx + 3500] if idx != -1 else html
    m_date = re.search(r'<div[^>]*nowrap[^>]*>([^<]+)</div>', block)
    cc_date = m_date.group(1).strip() if m_date else ""

    t_m = re.search(r'href="(https://www\.bseindia\.com/stockinfo/AnnPdfOpen\.aspx\?Pname=[^"]+)"[^>]*>\s*Transcript\s*<', block, re.I)
    p_m = re.search(r'href="(https://www\.bseindia\.com/stockinfo/AnnPdfOpen\.aspx\?Pname=[^"]+)"[^>]*>\s*PPT\s*<', block, re.I)
    pdf_url = t_m.group(1) if t_m else (p_m.group(1) if p_m else "")
    pdf_kind = "Concall Transcript" if t_m else ("Investor Presentation" if p_m else "")

    excerpt = ""
    pages = 0
    if pdf_url:
        try:
            from pypdf import PdfReader
            pr = requests.get(
                pdf_url,
                timeout=max(timeout, 12),
                headers={**headers, "Referer": "https://www.bseindia.com/"},
            )
            if pr.status_code == 200 and pr.content[:4] == b"%PDF" and len(pr.content) <= 18_000_000:
                reader = PdfReader(io.BytesIO(pr.content))
                pages = len(reader.pages)
                max_p = min(pages, 28)
                page_texts = [(reader.pages[i].extract_text() or "") for i in range(max_p)]
                excerpt = _select_high_signal_transcript(page_texts, max_chars=14000)
        except Exception:
            pass

    return {
        "symbol": sym,
        "date": cc_date,
        "kind": pdf_kind,
        "url": pdf_url,
        "screener_url": screener_url,
        "pages": pages,
        "about": about_txt,
        "excerpt": excerpt,
    }


def _fetch_gnews_rss(query: str, max_items: int = 10, timeout: int = 8) -> List[Dict[str, str]]:
    import requests
    import xml.etree.ElementTree as ET
    from urllib.parse import quote_plus

    rss_url = f"https://news.google.com/rss/search?q={quote_plus(query)}&hl=en-IN&gl=IN&ceid=IN:en"
    out: List[Dict[str, str]] = []
    try:
        resp = requests.get(rss_url, timeout=timeout, headers={"User-Agent": "Mozilla/5.0"})
        if resp.status_code != 200 or not resp.text:
            return []
        root = ET.fromstring(resp.text)
        for it in root.findall(".//item")[:max_items * 2]:
            title = _strip_html(it.findtext("title") or "")[:160]
            link = (it.findtext("link") or "").strip()
            pub = (it.findtext("pubDate") or "").strip()[:22]
            src_el = it.find("source")
            src = _strip_html(src_el.text if src_el is not None else "")[:50] or "Google News"
            if title and link.startswith(("http://", "https://")):
                out.append({"title": title, "url": link, "date": pub, "source": src})
            if len(out) >= max_items:
                break
    except Exception:
        pass
    return out


def _fetch_india_macro_context(timeout: int = 6) -> List[Dict[str, str]]:
    """Fetch top 2 recent RBI repo-rate / monetary policy headlines (cached 30 min)."""
    now = time.time()
    if _MACRO_CACHE["items"] and (now - _MACRO_CACHE["ts"]) < 1800:
        return list(_MACRO_CACHE["items"])
    raw = _fetch_gnews_rss('"RBI" "repo rate" India', max_items=4, timeout=timeout)
    items = [x for x in raw if "rbi" in x["title"].lower() or "repo" in x["title"].lower()][:2]
    if items:
        _MACRO_CACHE["ts"] = now
        _MACRO_CACHE["items"] = items
    return items


def _fetch_web_concall_context(
    name: str,
    symbol: str,
    industry: str = "",
    max_items: int = 10,
    timeout: int = 10,
) -> Dict[str, Any]:
    """Primary Evidence Retriever: Official BSE Concall Transcript PDF + spam-filtered India Equity News + RBI Macro.

    Runs in parallel (~1.5–2.5s), requires ZERO external API keys, and eliminates off-topic/SEO spam.
    Never raises — degrades cleanly if offline.
    """
    from concurrent.futures import ThreadPoolExecutor

    q_name = _clean_company_query_name(name, symbol)
    sym = str(symbol or "").upper().replace(".NS", "").replace(".BO", "").strip()
    bfsi_mode = _classify_bfsi_subsector(industry, name)

    if bfsi_mode in ("BANK", "NBFC_HFC"):
        q_results = f'"{q_name}" (Q2 OR Q1 OR Q3 OR Q4 OR concall OR NIM OR CASA OR GNPA OR AUM OR RoA OR "credit cost" OR results)'
        q_events = f'"{q_name}" (RBI OR promoter OR sells OR "block deal" OR QIP OR MFI OR slippage OR rating OR CEO OR stake OR "CD ratio")'
    elif bfsi_mode == "FINANCIAL_NON_LENDER":
        q_results = f'"{q_name}" (Q2 OR Q1 OR Q3 OR Q4 OR concall OR VNB OR APE OR AUM OR SIP OR ADTO OR MTF OR margin OR results)'
        q_events = f'"{q_name}" (SEBI OR IRDAI OR promoter OR sells OR "block deal" OR F&O OR TER OR solvency OR CEO OR stake)'
    else:
        q_results = f'"{q_name}" (Q2 OR Q1 OR Q3 OR Q4 OR concall OR EBITDA OR margin OR capex OR "order book" OR competition OR results)'
        q_events = f'"{q_name}" (promoter OR sells OR "block deal" OR acquisition OR divestment OR "slump sale" OR tariff OR SEBI OR CEO OR debt OR rating OR stake)'

    with ThreadPoolExecutor(max_workers=4) as ex:
        f_cc = ex.submit(_extract_bse_concall_evidence, sym, timeout)
        f_n1 = ex.submit(_fetch_gnews_rss, q_results, 12, min(timeout, 8))
        f_n2 = ex.submit(_fetch_gnews_rss, q_events, 10, min(timeout, 8))
        f_mac = ex.submit(_fetch_india_macro_context, 6)
        concall = f_cc.result()
        raw_news = (f_n1.result() or []) + (f_n2.result() or [])
        macro = f_mac.result() or []

    # Distinctive tokens for strict company relevance filtering (eliminates Japanese kei cars / WhatsApp noise)
    name_tokens = [
        tok.lower() for tok in re.split(r"[^A-Za-z0-9]+", q_name)
        if len(tok) >= 3 and tok.lower() not in ("the", "and", "for", "india", "limited", "ltd", "industries", "technologies", "systems", "enterprises", "motors", "finance")
    ]
    if not name_tokens:
        name_tokens = [q_name.lower()]
    sym_lo = sym.lower()

    clean_news: List[Dict[str, str]] = []
    seen_urls: set = set()
    seen_titles: set = set()

    for it in raw_news:
        title = it.get("title", "")
        url = it.get("url", "")
        src = it.get("source", "")
        blob = f"{title} {url} {src}".lower()
        if any(bad in blob for bad in _SPAM_DOMAIN_OR_TITLE):
            continue
        if not (any(tok in title.lower() for tok in name_tokens) or (len(sym_lo) >= 3 and sym_lo in title.lower())):
            continue
        t_key = re.sub(r"[^a-z0-9]+", "", title.lower())[:55]
        if url in seen_urls or (t_key and t_key in seen_titles):
            continue
        seen_urls.add(url)
        if t_key:
            seen_titles.add(t_key)
        trust = 1 if any(m in blob for m in _TRUSTED_MEDIA_BOOST) else 0
        # Parse RFC-2822 pubDate timestamp for recency sorting
        ts = 0.0
        try:
            from email.utils import parsedate_to_datetime
            ts = parsedate_to_datetime(it.get("date", "")).timestamp()
        except Exception:
            pass
        clean_news.append({**it, "_trust": trust, "_ts": ts})

    clean_news.sort(key=lambda x: (-x["_trust"], -x["_ts"]))
    news_out = [
        {"title": x["title"], "date": x["date"], "source": x["source"], "url": x["url"]}
        for x in clean_news[:max_items]
    ]

    sources: List[Dict[str, str]] = []
    if concall.get("url"):
        lbl = f"{sym} {concall.get('date') or 'Latest'} Official BSE {concall.get('kind') or 'Concall'} (PDF)".strip()
        sources.append({"title": lbl[:85], "url": concall["url"]})
    for n in news_out[:7]:
        sources.append({"title": n["title"][:85], "url": n["url"]})

    return {
        "concall": concall,
        "news": news_out,
        "macro": [{"title": m["title"], "date": m["date"], "source": m["source"]} for m in macro],
        "sources": sources,
    }


def build_levers_prompt(
    brief: Dict[str, Any],
    quant_levers: Dict[str, Any],
    web_context: Optional[Any] = None,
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

    evidence_blocks: List[str] = []
    if isinstance(web_context, dict):
        cc = web_context.get("concall") or {}
        if cc.get("about"):
            evidence_blocks.append(f"COMPANY_BUSINESS_PROFILE:\n{cc['about']}")
        if cc.get("excerpt"):
            hdr = f"PRIMARY_BSE_{str(cc.get('kind') or 'CONCALL').upper().replace(' ', '_')}"
            evidence_blocks.append(
                f"{hdr} ({cc.get('date') or 'Latest'}, {cc.get('pages') or '?'} pages — OFFICIAL EXCHANGE FILING):\n"
                f"{cc['excerpt']}"
            )
        news_list = web_context.get("news") or []
        if news_list:
            compact_news = [{"date": n.get("date"), "source": n.get("source"), "headline": n.get("title")} for n in news_list]
            evidence_blocks.append(
                "INDIA_EQUITY_NEWS (recent headlines — check for promoter SAST sales, new competitors, M&A/divestment updates, tariffs):\n"
                + json.dumps(compact_news, separators=(",", ":"), default=str)
            )
        macro_list = web_context.get("macro") or []
        if macro_list:
            evidence_blocks.append(
                "INDIA_MACRO_CONTEXT (RBI repo rate / monetary policy):\n"
                + json.dumps(macro_list, separators=(",", ":"), default=str)
            )
    elif isinstance(web_context, list) and web_context:
        evidence_blocks.append(
            "LIVE_WEB_SEARCH_CONTEXT (retrieved just now — cite with [Concall]/[Filing]/[News] and never invent figures):\n"
            + json.dumps(web_context, separators=(",", ":"), default=str)
        )

    bfsi_mode = _classify_bfsi_subsector(
        str(s1.get("industry") or ""),
        str(brief.get("name") or ""),
        str(quant_levers.get("archetype") or ""),
    )
    sys_prompt = _system_prompt_for_subsector(bfsi_mode)
    payload["bfsi_mode"] = bfsi_mode

    table_spec = (
        "the 3-column Industry-Native 6-Lever Scorecard table (NO Bank Lever Equivalent column)"
        if bfsi_mode == "NON_FINANCIAL"
        else f"the 3-column Native {bfsi_mode.replace('_', '/')} 6-Lever Scorecard table (NO Bank Lever Equivalent column)"
    )

    if evidence_blocks:
        web_block = "\n\n" + "\n\n".join(evidence_blocks)
        lead_in = (
            f"Run the **Business-Chart Mismatch** brief (450–700 words STRICT, ONLY headline + 2 paragraphs + {table_spec}, NO extra sections) "
            f"for **{brief.get('name')} ({brief.get('symbol')}, NSE)** as of {brief.get('as_of')}. "
            f"Synthesize the PRIMARY BSE CONCALL TRANSCRIPT, INDIA EQUITY NEWS, INDIA MACRO CONTEXT (plus live Google Search if enabled) "
            f"with this LOCKED DASHBOARD_TELEMETRY JSON:\n\n"
        )
    else:
        web_block = ""
        lead_in = (
            f"Run the **Business-Chart Mismatch** brief (450–700 words STRICT, ONLY headline + 2 paragraphs + {table_spec}, NO extra sections) "
            f"for **{brief.get('name')} ({brief.get('symbol')}, NSE)** as of {brief.get('as_of')}. "
            f"Search the web (when Google Search tool is enabled) for its latest quarterly earnings concall, "
            f"investor presentation, core unit economics, regulatory/RBI/SEBI/competitor shifts, promoter/M&A filings, and RBI macro context, "
            f"and combine with this LOCKED DASHBOARD_TELEMETRY JSON:\n\n"
        )
    user_prompt = (
        lead_in
        + json.dumps(payload, separators=(",", ":"), default=str)
        + web_block
    )
    return sys_prompt, user_prompt


def _gemini_rest_grounded(api_key: str, model: str, sys_prompt: str, user_prompt: str,
                          use_search: bool = True, timeout: int = 120) -> Tuple[str, List[Dict[str, str]], bool]:
    """Call Gemini v1beta REST generateContent with live Google Search Grounding (no extra SDK required).
    Returns (text, sources[{title, url}], search_used)."""
    import requests

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    body: Dict[str, Any] = {
        "systemInstruction": {"parts": [{"text": sys_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {"temperature": 0.25, "maxOutputTokens": 4500},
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
            sources.append({"title": str(web.get("title") or web["uri"])[:85], "url": str(web["uri"])})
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

    When `enable_web_search=True`:
    - Fetches the official BSE Concall Transcript / Investor PPT PDF + spam-filtered India Equity News + RBI macro context.
    - Gemini ALSO activates native Google Search Grounding (`tools: [{"google_search": {}}]`) on top of the primary concall PDF.
    - OpenCode Go / OpenCode Zen / DeepSeek / Custom synthesize the full primary BSE Concall PDF + India News + Macro + Telemetry.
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
    concall_pdf_used = False

    web_ctx: Optional[Any] = None
    if enable_web_search:
        s1 = brief.get("sec1_business") or {}
        web_ctx = _fetch_web_concall_context(
            str(brief.get("name") or ""),
            str(brief.get("symbol") or ""),
            str(s1.get("industry") or ""),
        )
        if isinstance(web_ctx, dict):
            concall_pdf_used = bool((web_ctx.get("concall") or {}).get("excerpt"))
            sources = list(web_ctx.get("sources") or [])
        elif isinstance(web_ctx, list) and web_ctx:
            sources = [{"title": str(w.get("title") or "")[:85], "url": str(w.get("url") or "")} for w in web_ctx if w.get("url")]

    sys_p, usr_p = build_levers_prompt(brief, quant_levers, web_context=web_ctx if enable_web_search else None)

    if cfg["provider"] == "gemini":
        raw_text, g_sources, g_used = _gemini_rest_grounded(
            cfg["api_key"], cfg["model"], sys_p, usr_p, use_search=enable_web_search
        )
        seen_u = {s["url"] for s in sources}
        for gs in g_sources:
            if gs["url"] not in seen_u:
                seen_u.add(gs["url"])
                sources.append(gs)
        grounded = bool(g_used or concall_pdf_used or sources)
        if g_used and concall_pdf_used:
            grounding_mode = "google_search+concall_pdf"
        elif g_used:
            grounding_mode = "google_search"
        elif concall_pdf_used:
            grounding_mode = "concall_pdf+news"
    else:
        if enable_web_search and (concall_pdf_used or sources):
            grounded = True
            grounding_mode = "concall_pdf+news" if concall_pdf_used else "web_search"

        from openai import OpenAI
        sym_slug = re.sub(r"[^a-z0-9]+", "-", str(brief.get("symbol", "stock")).lower()).strip("-")
        sid = f"levers-{sym_slug}-{uuid.uuid4().hex[:10]}"
        headers = ec._opencode_headers(cfg, session_id=sid)
        client = OpenAI(
            base_url=cfg["base_url"],
            api_key=(cfg["api_key"] or "not-needed"),
            timeout=150,
            max_retries=1,
            default_headers=headers or None,
        )
        kw: Dict[str, Any] = {
            "model": cfg["model"],
            "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
            "max_tokens": 4500,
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
        "concall_pdf_used": concall_pdf_used,
        "sources": sources,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
