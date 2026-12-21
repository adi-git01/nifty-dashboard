"""
Stock Report Scanner X-Ray, Valuation v5 Card & Empirical Study Caveats (`utils/stock_report_xray.py`).
========================================================================================================
Pure-Python engine (zero Streamlit) powering the 5-Tab Hedge-Fund Workflow inside `📋 Stock Report`:
  1. `load_valuation_v5_card(sym, price, df)` — exact Valuation v5.0 scorecard (parity with Cockpit & Valuation Lab)
  2. `build_scanner_xray(sym, df, R, brief, ck)` — complete Hit / Red-Flag audit across ALL 6 Model Books,
     Setup Radar, Winner Radar, Pattern Lab, Valuation Radar, Techno-Funda Sweet Spot, Forensics v6 & Surveillance.
  3. `build_study_caveats(sym, R, brief, ck, val_card)` — plain-English caveats tailored to THIS stock
     grounded in our Workflow v3, 9Y PIT Valuation v5, and 40-Chart Blind Validation empirical studies.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


def _sym_clean(ticker: str) -> str:
    return str(ticker or "").replace(".NS", "").replace(".BO", "").upper().strip()


def _safe_json(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f) or {}
    except Exception:
        return {}


def _safe_float(v: Any) -> Optional[float]:
    try:
        x = float(v)
        return x if np.isfinite(x) else None
    except Exception:
        return None


def _safe_bool(v: Any) -> bool:
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    return str(v or "").strip().lower() in ("true", "1", "yes")


# ------------------------------------------------------------------ 1. Valuation v5.0 Card
TRACK_LABELS = {
    "BFSI_EXCESS_RETURN": "🏦 BFSI Excess-Return P/B",
    "CAPEX_EV_EBITDA": "🏭 EV/EBITDA + CWIP",
    "COMPOUNDER_2STAGE": "💎 2-Stage Compounder",
    "CYCLICAL_MIDCYCLE": "⚙️ Mid-Cycle Normalized",
}


def load_valuation_v5_card(
    symbol: str,
    price: Optional[float] = None,
    *,
    root: str = ".",
) -> Dict[str, Any]:
    """Load exact Valuation v5.0 telemetry for `symbol` (100% parity with Cockpit & Valuation Lab)."""
    sym = _sym_clean(symbol)
    snap_path = os.path.join(root, "data", "valuation_snapshot.csv")
    if not os.path.exists(snap_path):
        return {"ok": False, "reason": "valuation_snapshot.csv not built yet"}
    try:
        dfv = pd.read_csv(snap_path)
    except Exception as e:
        return {"ok": False, "reason": f"snapshot unreadable ({type(e).__name__})"}
    if dfv.empty or "ticker" not in dfv.columns:
        return {"ok": False, "reason": "empty valuation snapshot"}

    t_ns = f"{sym}.NS"
    m = dfv[dfv["ticker"].astype(str).str.upper().isin([t_ns, sym])]
    if m.empty:
        return {"ok": False, "reason": "not in Valuation v5 universe"}
    r = m.iloc[-1]
    if str(r.get("status", "")) != "OK":
        return {"ok": False, "reason": str(r.get("reason") or r.get("status") or "not valued")}

    cmp_px = _safe_float(price) or _safe_float(r.get("price"))
    p10 = _safe_float(r.get("p10"))
    p50 = _safe_float(r.get("p50"))
    p90 = _safe_float(r.get("p90"))
    gates_ok = _safe_bool(r.get("gates_ok", True))
    traps = str(r.get("trap_flags") or "").strip()
    if traps.lower() == "nan":
        traps = ""
    rerate = str(r.get("rerate_flags") or "").strip()
    if rerate.lower() == "nan":
        rerate = ""
    early_turn = _safe_bool(r.get("early_turnaround", False))
    track_raw = str(r.get("track") or "").strip()
    track_lbl = TRACK_LABELS.get(track_raw, track_raw or str(r.get("identity") or "—"))

    # Exact verdict parity with Valuation Lab & table_columns
    cmp_pct = _safe_float(r.get("cmp_pct"))
    rating_raw = str(r.get("rating") or "—").strip()
    if not gates_ok:
        verdict = "⚪ UNRATED"
        bucket = "NOT VALUED"
    elif traps and (cmp_pct is not None and cmp_pct < 40) and not early_turn:
        verdict = "⚠️ HOLD (Trap)"
        bucket = "HOLD"
    elif early_turn and (cmp_pct is not None and cmp_pct < 40):
        verdict = "🌅 EARLY TURNAROUND"
        bucket = "HOLD"
    else:
        verdict = rating_raw
        if cmp_pct is None:
            bucket = "NOT VALUED"
        elif cmp_pct < 20:
            bucket = "BUY"
        elif cmp_pct < 40:
            bucket = "ACCUMULATE"
        elif cmp_pct <= 70:
            bucket = "HOLD"
        elif cmp_pct <= 88:
            bucket = "REDUCE"
        else:
            bucket = "SELL"

    upside_p50 = ((p50 / cmp_px - 1.0) * 100.0) if (cmp_px and cmp_px > 0 and p50 and p50 > 0) else None
    implied = _safe_float(r.get("implied_metric"))
    delivered = _safe_float(r.get("delivered_metric"))
    exp_gap = _safe_float(r.get("expectations_gap_pp"))
    roic_op = _safe_float(r.get("roic_op"))
    wacc = _safe_float(r.get("wacc"))
    cf_up = _safe_float(r.get("cf_upside_pct"))
    cagr_base = _safe_float(r.get("cagr_base"))
    cagr_base_pct = cagr_base * 100.0 if cagr_base is not None else None

    return {
        "ok": True,
        "symbol": sym,
        "as_of": str(r.get("as_of") or "")[:10],
        "price": cmp_px,
        "p10": p10,
        "p50": p50,
        "p90": p90,
        "upside_p50": upside_p50,
        "cmp_pct": cmp_pct,
        "verdict": verdict,
        "rating_raw": rating_raw,
        "bucket": bucket,
        "gates_ok": gates_ok,
        "confidence": str(r.get("confidence") or "—"),
        "q_grade": str(r.get("q_grade") or "—"),
        "q_note": str(r.get("q_note") or "") if pd.notna(r.get("q_note")) else "",
        "track": track_raw,
        "track_label": track_lbl,
        "implied_metric": implied,
        "delivered_metric": delivered,
        "expectations_gap_pp": exp_gap,
        "roic_op": roic_op,
        "wacc": wacc,
        "cf_upside_pct": cf_up,
        "cagr_base_pct": cagr_base_pct,
        "v3_state": str(r.get("v3_state") or "—"),
        "cap_cycle_state": str(r.get("cap_cycle_state") or "NEUTRAL"),
        "trap_flags": traps,
        "rerate_flags": rerate,
        "early_turnaround": early_turn,
    }


# ------------------------------------------------------------------ 2. Complete Scanner & Model Book X-Ray
def _find_in_holdings(items: list, sym: str) -> Optional[dict]:
    for x in items or []:
        if not isinstance(x, dict):
            continue
        s = _sym_clean(x.get("symbol") or x.get("ticker") or x.get("Ticker") or "")
        if s == sym:
            return x
    return None


def build_scanner_xray(
    symbol: str,
    df: Optional[pd.DataFrame],
    R: Dict[str, Any],
    brief: Dict[str, Any],
    ck: Optional[Dict[str, Any]] = None,
    val_card: Optional[Dict[str, Any]] = None,
    *,
    root: str = ".",
) -> Dict[str, Any]:
    """Audit EVERY model book, scanner, radar, and red-flag engine in the dashboard for `symbol`."""
    sym = _sym_clean(symbol)
    t_ns = f"{sym}.NS"
    bullish: List[Dict[str, str]] = []
    warnings: List[Dict[str, str]] = []
    neutral: List[Dict[str, str]] = []

    def add_hit(cat: str, engine: str, status: str, detail: str):
        bullish.append({"Category": cat, "Engine / Scanner": engine, "Signal": status, "Detail": detail})

    def add_warn(cat: str, engine: str, status: str, detail: str):
        warnings.append({"Category": cat, "Engine / Scanner": engine, "Signal": status, "Detail": detail})

    def add_neu(cat: str, engine: str, status: str, detail: str):
        neutral.append({"Category": cat, "Engine / Scanner": engine, "Signal": status, "Detail": detail})

    # --- A. Model Books (all 6 live books) ---
    tf_snap = _safe_json(os.path.join(root, "data", "tf_max_alpha_snapshot.json"))
    g4c_h = _find_in_holdings(tf_snap.get("g4c_holdings"), sym)
    tf_h = _find_in_holdings(tf_snap.get("holdings"), sym)
    if g4c_h:
        _wt = _safe_float(g4c_h.get("weight_pct"))
        _pnl = _safe_float(g4c_h.get("pnl_pct"))
        add_hit("Model Book", "🛡️ G4c (V3-Cycle Shielded)", "🟢 HELD",
                f"Weight {_wt:.1f}% · P&L {_pnl:+.1f}%" if (_wt is not None and _pnl is not None) else "Active G4c holding")
    else:
        g4c_top = _find_in_holdings(tf_snap.get("g4c_top_ranked"), sym)
        if g4c_top:
            add_hit("Model Book", "🛡️ G4c Top Ranked", "🟢 CANDIDATE",
                    f"In G4c top-ranked eligible pool (score/rank eligible)")
        else:
            add_neu("Model Book", "🛡️ G4c (V3-Cycle Shielded)", "⚪ Not Held", "Not in current G4c 15-stock model book")

    if tf_h:
        _wt = _safe_float(tf_h.get("weight_pct"))
        _pnl = _safe_float(tf_h.get("pnl_pct"))
        add_hit("Model Book", "🚀 TF-MaxAlpha", "🟢 HELD",
                f"Weight {_wt:.1f}% · P&L {_pnl:+.1f}%" if (_wt is not None and _pnl is not None) else "Active TF-MaxAlpha holding")
    else:
        add_neu("Model Book", "🚀 TF-MaxAlpha", "⚪ Not Held", "Not in current TF-MaxAlpha model book")

    v3_snap = _safe_json(os.path.join(root, "data", "v3_lean_snapshot.json"))
    v3_h = _find_in_holdings(v3_snap.get("holdings"), sym)
    v3_b = brief.get("v3_lean") or {}
    v3_rk = v3_b.get("v3b_rank")
    if v3_h:
        _pnl = _safe_float(v3_h.get("unrealized_pct"))
        add_hit("Model Book", "⚡ V3-Lean", "🟢 HELD",
                f"Rank #{v3_h.get('v3b_rank', '—')} · Tranches {v3_h.get('tranches', '—')} · P&L {f'{_pnl:+.1f}%' if _pnl is not None else '—'}")
    elif v3_rk is not None and int(v3_rk) <= 54:
        add_hit("Model Book", "⚡ V3-Lean Rank", "🟢 TOP-54", f"Ranked #{int(v3_rk)} (inside Top-54 hold zone)")
    elif v3_rk is not None:
        add_neu("Model Book", "⚡ V3-Lean Rank", "⚪ Outside #54", f"Ranked #{int(v3_rk)} (needs Top-15 entry / Top-54 hold)")

    cyc_snap = _safe_json(os.path.join(root, "data", "v3_cycle_snapshot.json"))
    cyc_h = _find_in_holdings(cyc_snap.get("holdings"), sym)
    if cyc_h:
        _pnl = _safe_float(cyc_h.get("unrealized_pct"))
        add_hit("Model Book", "🔄 V3-Cycle Book", "🟢 HELD",
                f"Sector {cyc_h.get('sector', '—')} · P&L {f'{_pnl:+.1f}%' if _pnl is not None else '—'}")

    dna_snap = _safe_json(os.path.join(root, "data", "dna3_portfolio_snapshot.json"))
    dna_h = _find_in_holdings(dna_snap.get("portfolio"), sym)
    if dna_h:
        _rs = _safe_float(dna_h.get("RS_Score"))
        _pnl = _safe_float(dna_h.get("PnL%"))
        add_hit("Model Book", "🧬 OptComp-V22 (DNA3)", "🟢 HELD",
                f"RS {f'{_rs:+.1f}' if _rs is not None else '—'} · P&L {f'{_pnl:+.1f}%' if _pnl is not None else '—'}")

    wf_snap = _safe_json(os.path.join(root, "data", "wfv3_nextgen_snapshot.json"))
    wf_h = _find_in_holdings(wf_snap.get("holdings"), sym)
    if wf_h:
        _pnl = _safe_float(wf_h.get("pnl_pct"))
        add_hit("Model Book", "🧪 WFv3 NextGen", "🟢 HELD",
                f"P&L {f'{_pnl:+.1f}%' if _pnl is not None else '—'} · {wf_h.get('upgrade_tags', '')}")

    # SIMBA 15-Stock Shadow Model Books (v2 Backtested vs v1 Classic)
    sb_snap = _safe_json(os.path.join(root, "data", "simba_books_snapshot.json"))
    sb_v2_h = _find_in_holdings((sb_snap.get("v2_backtested") or {}).get("holdings"), sym)
    sb_v1_h = _find_in_holdings((sb_snap.get("v1_classic") or {}).get("holdings"), sym)
    if sb_v2_h:
        _pnl = _safe_float(sb_v2_h.get("pnl_pct"))
        add_hit("Model Book", "🚀 SIMBA v2 (15-Stock Book)", "🟢 HELD",
                f"Rank #{sb_v2_h.get('rank', '—')} · {sb_v2_h.get('reason_tag', '')} · P&L {f'{_pnl:+.1f}%' if _pnl is not None else '—'}")
    if sb_v1_h:
        _pnl = _safe_float(sb_v1_h.get("pnl_pct"))
        add_hit("Model Book", "📦 SIMBA v1 (Classic Book)", "🟢 HELD",
                f"Rank #{sb_v1_h.get('rank', '—')} · {sb_v1_h.get('reason_tag', '')} · P&L {f'{_pnl:+.1f}%' if _pnl is not None else '—'}")

    # --- B. SIMBA v1 & v2 Flags + Trend Scanner / Agreement ---
    srow = R.get("simba") or {}
    if srow and srow.get("grade"):
        grd = str(srow.get("grade"))
        sc = _safe_float(srow.get("score"))
        if grd in ("A+", "A", "A-", "B+"):
            add_hit("Trend & Quality", "🦁 SIMBA v1 Grade", f"🟢 {grd}", f"Score {sc:.0f}/100" if sc is not None else f"Grade {grd}")
        elif grd in ("D", "F"):
            add_warn("Trend & Quality", "🦁 SIMBA v1 Grade", f"🔴 {grd}", f"Weak SIMBA score ({sc:.0f}/100)" if sc is not None else f"Grade {grd}")
        else:
            add_neu("Trend & Quality", "🦁 SIMBA v1 Grade", f"⚪ {grd}", f"Score {sc:.0f}/100" if sc is not None else f"Grade {grd}")

    # Live SIMBA v2 flags straight from master dataframe row (zero extra compute)
    if df is not None and not df.empty and "ticker" in df.columns:
        _srm = df[df["ticker"].astype(str).str.upper().isin([t_ns, sym])]
        if not _srm.empty and "simba_stage" in _srm.columns:
            try:
                from utils import simba as _SB
                _r0 = _srm.iloc[-1]
                if pd.notna(_r0.get("simba_stage")):
                    sf = _SB.simba_flags_row(_r0)
                    _gcb = sf.get("simba_g_core_bits") or "—"
                    if sf["simba_g_core"]:
                        add_hit("SIMBA v2 Flags", "🚀 G-Core (G2–G6)", "🟢 PASS",
                                f"Bits {_gcb} (G2–G6 all true; +3.10 pp 6M, 8/8 yrs positive) · MRS {sf['simba_mrs'] if sf['simba_mrs'] is not None else '—'}")
                    elif _gcb != "—":
                        add_neu("SIMBA v2 Flags", "🚀 G-Core (G2–G6)", "⚪ PARTIAL", f"Bits {_gcb} (ignores G1 dormancy & G7 ext cap)")

                    if sf["simba_vcp_s2_mtf3"]:
                        add_hit("SIMBA v2 Flags", "💎 VCP + Stage-2 + MTF 3/3", "🟢 #1 COMBO",
                                "Highest-edge SIMBA cell (hist. +4.38 pp 4M / +5.09 pp 6M, −8.3% MAE)")
                    elif sf["simba_vcp_s4_trap"]:
                        add_warn("SIMBA v2 Flags", "🚨 VCP + Stage-4 Trap", "🔴 AVOID",
                                 "Deadly coil in Stage-4 downtrend (hist. −2.42 pp 4M / −3.65 pp 6M, 11.2% crash rate)")

                    if sf["simba_mtf"] == 3:
                        add_hit("SIMBA v2 Flags", "📈 MTF RSI Aligned (D/W/M)", "🟢 3 / 3",
                                f"RSI {sf['simba_rsi_d']:.0f} / {sf['simba_rsi_w']:.0f} / {sf['simba_rsi_m']:.0f} (8/8 yrs positive)")
                    elif sf["simba_mtf"] == 0:
                        add_warn("SIMBA v2 Flags", "📉 MTF RSI Aligned (D/W/M)", "🔴 0 / 3",
                                 "Daily/Weekly/Monthly RSI all below threshold (hist. −1.57 pp 4M)")

                    if sf["simba_si_10d"]:
                        add_hit("SIMBA v2 Flags", "🎯 SI Opportunity (≤10d)", "🟢 ACTIVE",
                                f"Fired {sf['simba_si_since']}d ago · hist. +2.04 pp 4M / +3.54 pp 6M")
                    elif sf["simba_mach_10d"]:
                        add_hit("SIMBA v2 Flags", "🔥 Machayega Breakout (≤10d)", "🟢 ACTIVE",
                                f"Fired {sf['simba_m_since']}d ago · Pivot ₹{sf['simba_m_pivot'] if sf['simba_m_pivot'] is not None else '—'}")

                    if sf["simba_caution_v2"] == 3:
                        add_warn("SIMBA v2 Flags", "🛡️ Bachayega Caution v2", "🔴 L3 EXIT",
                                 "Close below flat/falling 150-DMA (hist. −2.08 pp 6M, 7/8 yrs negative)")
                    elif sf["simba_caution_v2"] == 2:
                        add_warn("SIMBA v2 Flags", "🛡️ Bachayega Caution v2", "🟠 L2 WARN",
                                 f"Weekly RSI <50 ({sf['simba_rsi_w']}) or MRS <0 ({sf['simba_mrs']})")
                    elif sf["simba_caution_v1"] == 1 and sf["simba_caution_v2"] == 0:
                        add_neu("SIMBA v2 Flags", "🛡️ Bachayega Caution v2", "⚪ CLEAN",
                                f"Distribution days ({sf['simba_dist_days']}) ignored in v2 (tested +0.49 pp / 59.1% win)")
            except Exception:
                pass

    tech = R.get("tech") or {}
    scanner_sig = str(tech.get("scanner") or "").upper()
    _rs3m = _safe_float(tech.get("rs_3m"))
    _rs3m_s = f"{_rs3m:+.1f} pp" if _rs3m is not None else "—"
    if scanner_sig in ("STRONG UPTREND", "UPTREND"):
        add_hit("Trend & Quality", "🌊 Trend Scanner", f"🟢 {scanner_sig}", f"3M RS {_rs3m_s}")
    elif scanner_sig in ("DOWNTREND", "STRONG DOWNTREND"):
        add_warn("Trend & Quality", "🌊 Trend Scanner", f"🔴 {scanner_sig}", f"Price below trend averages · 3M RS {_rs3m_s}")

    # --- C. Technical Setup Radar (5 Mutually-Exclusive Buckets) ---
    try:
        from utils import setup_scanners as SS
        buckets = SS.build_setup_buckets(df, my_tickers=[sym], warnings_only_mine=False, root=root)
        b_meta = {k: title for k, title, _ in SS.BUCKET_META}
        hit_bucket = False
        for k in ("fresh_breakouts", "tight_coils", "stage2_pullbacks", "sleeping_leaders"):
            dfb = buckets.get(k)
            if dfb is not None and not dfb.empty and sym in set(dfb["_sym"]):
                row_b = dfb[dfb["_sym"] == sym].iloc[0]
                add_hit("Technical Setup Radar", b_meta[k], "🟢 MATCH",
                        f"{row_b.get('Setup Signal', '')} · {row_b.get('Vol & Deliv %', '')} · RSI {row_b.get('RSI Zone', '')}")
                hit_bucket = True
        dfw = buckets.get("warnings_exits")
        if dfw is not None and not dfw.empty and sym in set(dfw["_sym"]):
            row_w = dfw[dfw["_sym"] == sym].iloc[0]
            add_warn("Technical Setup Radar", b_meta["warnings_exits"], "🔴 WARNING",
                     f"{row_w.get('Setup Signal', '')} · Sector {row_w.get('Sector Weather', '')}")
        elif not hit_bucket:
            add_neu("Technical Setup Radar", "🎯 5 Setup Buckets", "⚪ None Active",
                    "Not in a fresh breakout, tight coil, 50D pullback, or sleeping-leader trigger today")
    except Exception:
        pass

    # --- D. Winner Radar (Coil / Ignition / Dormant Leader / PIT EI / Climax / Retail Crowding) ---
    wr_path = os.path.join(root, "data", "winner_radar_latest.csv")
    if os.path.exists(wr_path):
        try:
            wr = pd.read_csv(wr_path)
            wr["_s"] = wr["symbol"].astype(str).str.upper().str.strip() if "symbol" in wr.columns else wr["ticker"].astype(str).str.replace(".NS", "", regex=False).str.upper().str.strip()
            wm = wr[wr["_s"] == sym]
            if not wm.empty:
                w = wm.iloc[-1]
                if _safe_bool(w.get("vol_comp")) or _safe_bool(w.get("coil_flag")) or _safe_bool(w.get("volcomp_coil")):
                    add_hit("Winner Radar", "🌀 Tight Spring Coil", "🟢 ACTIVE",
                            f"VolComp {w.get('vol_comp_ratio', w.get('volcomp_vel', w.get('volcomp', '—')))} — quiet volatility squeeze near highs")
                if _safe_bool(w.get("ignition_thrust")) or _safe_bool(w.get("ignition_flag")):
                    add_hit("Winner Radar", "🔥 Big Delivery Jump (Ignition)", "🟢 ACTIVE",
                            "High-conviction delivery & volume breakout bar")
                if _safe_bool(w.get("dormant_leader")):
                    add_hit("Winner Radar", "🌅 Sleeping-Sector #1 Leader", "🟢 ACTIVE",
                            "Strongest leader waking up inside an out-of-favour sector")
                if _safe_bool(w.get("qtr_ei_48d")) or _safe_bool(w.get("qtr_ei")) or _safe_bool(w.get("pit_ei")):
                    add_hit("Winner Radar", "⚡ PIT Earnings Inflection", "🟢 ACTIVE",
                            "Quarterly sales/PAT acceleration confirmed on zero-lookahead PIT filings")
                if _safe_bool(w.get("opm_trough")) or _safe_bool(w.get("opm_jump")):
                    add_hit("Winner Radar", "🧱 OPM Margin Jump", "🟢 ACTIVE", "Operating margin expanding vs prior year")
                if _safe_bool(w.get("fii_dii_accum")) or _safe_bool(w.get("fii_dii_buying")) or _safe_bool(w.get("inst_accum")):
                    add_hit("Winner Radar", "💼 FII+DII Accumulating", "🟢 ACTIVE", "Institutions steadily adding stake")
                if _safe_bool(w.get("climax_warn")):
                    add_warn("Winner Radar", "🚨 Parabolic Climax Warning", "🔴 STRETCHED",
                             "≥50% above 200-DMA — do NOT chase fresh entries; tighten trail")
                if _safe_bool(w.get("retail_crowd_warn")) or _safe_bool(w.get("retail_crowd")) or _safe_bool(w.get("crowd_warn")):
                    add_warn("Winner Radar", "⚠️ Retail Crowding Warning", "🟠 CROWDED",
                             "Shareholder count jumped sharply (>+15% QoQ) — halve starter size")
        except Exception:
            pass

    # --- E. Pattern Lab Statistical Situations & Exit Watch ---
    pf_path = os.path.join(root, "data", "pattern_flags_latest.csv")
    if os.path.exists(pf_path):
        try:
            pf = pd.read_csv(pf_path)
            scol = "symbol" if "symbol" in pf.columns else "ticker"
            pf["_s"] = pf[scol].astype(str).str.replace(".NS", "", regex=False).str.upper().str.strip()
            pm = pf[pf["_s"] == sym]
            for _, pr in pm.iterrows():
                sit = str(pr.get("situation_label") or pr.get("situation") or pr.get("flag") or "")
                med3 = _safe_float(pr.get("med_3m") or pr.get("univ_med_3m"))
                s_low = sit.lower()
                if any(w in s_low for w in ("exit", "below 200", "climax", "breakdown", "failed")):
                    add_warn("Pattern Lab", f"🧬 {sit}", "🔴 WATCH",
                             f"Active statistical warning" + (f" · universe 3M median {med3:+.1f}%" if med3 is not None else ""))
                elif sit:
                    add_hit("Pattern Lab", f"🧬 {sit}", "🟢 ACTIVE",
                            f"Statistical chart situation" + (f" · universe 3M median {med3:+.1f}%" if med3 is not None else ""))
        except Exception:
            pass

    # --- F. Forensics v6 & Technical Cockpit ---
    plan = R.get("plan") or {}
    fx_act = str(plan.get("action") or "").upper()
    fx_state = str(plan.get("state") or "").upper()
    fx_sup = str(plan.get("supply") or "").upper()
    if fx_act in ("BUY NOW", "BUY ON TRIGGER"):
        add_hit("Chart Forensics", "🔬 Forensics v6", f"🟢 {fx_act}",
                f"Event state: {fx_state} · Overhead supply: {fx_sup}")
    elif fx_state == "VETO" or "AVOID" in fx_act:
        lbl_fx = "VETO" if fx_state == "VETO" else (fx_act or fx_state)
        add_warn("Chart Forensics", "🔬 Forensics v6", f"🔴 {lbl_fx}",
                 f"Still below broken breakout anchor low (action: {fx_act or '—'}, state: {fx_state})")
    elif fx_state == "RECLAIMED":
        add_hit("Chart Forensics", "🔬 Forensics v6", "🔄 RECLAIMED",
                "Previously broke anchor low, now trading back at/above it (stale VETO cleared)")
    # Targeted empirical VETO lethal-combo warnings (Dec-2026 148k-checkpoint study)
    if fx_state == "VETO":
        _tech_x = R.get("tech") or {}
        _stg_x = _safe_float(_tech_x.get("stage"))
        _d200_x = _safe_float((ck or {}).get("d200_pct"))
        _ma50_x, _ma200_x = _safe_float(_tech_x.get("ma50")), _safe_float(_tech_x.get("ma200"))
        _is_s4_x = bool(_stg_x == 4 or (_d200_x is not None and _d200_x < 0 and _ma50_x and _ma200_x and _ma50_x < _ma200_x))
        _vc_x = _safe_float(((ck or {}).get("coil") or {}).get("volcomp"))
        _rs3_x = _safe_float(_tech_x.get("rs_3m"))
        if _is_s4_x and _vc_x is not None and _vc_x <= 0.75:
            add_warn("Chart Forensics", "🚨 Lethal Breakdown Combo", "🔴 S4 + COIL + VETO",
                     f"Stage-4 + Tight Coil ({_vc_x:.2f} ≤ 0.75) + active VETO — hist. −2.84 pp 4M, 11.3% crash rate")
        if _rs3_x is not None and _rs3_x > 25.0:
            add_warn("Chart Forensics", "⚠️ Exhaustion Crack Combo", "🔴 SUPER RS + VETO",
                     f"Super RS (+{_rs3_x:.1f} pp 3M > +25) + active VETO — hist. −3.19 pp 3M, 13.2% crash rate")
    if "NEAR OVERHANG" in fx_sup or "INSIDE" in fx_sup:
        add_warn("Chart Forensics", "🧱 Overhead Trapped Supply", f"🟠 {fx_sup}",
                 "Heavy volume shelf just overhead — wait for a clean close above trigger")

    vc = val_card if val_card is not None else load_valuation_v5_card(sym, R.get("price"), root=root)
    if ck and isinstance(ck, dict):
        ew = ck.get("exit_watch") or {}
        if ew.get("triggered"):
            add_warn("Exit Watch", f"🛡️ {ew.get('archetype', '')} Exit Rule", "🔴 TRIGGERED",
                     str(ew.get("status_line") or ew.get("rule") or "Exit rule triggered"))
        story_reg = ((ck.get("story") or {}).get("latest_regime") or {})
        v3_s = str(
            ck.get("sec_state")
            or story_reg.get("sec_state")
            or vc.get("v3_state")
            or ""
        ).upper()
        sec_nm = ck.get("sector") or R.get("industry") or ""
        _raw_b50 = ck.get("sec_b50")
        b50_v = _safe_float(_raw_b50 if _raw_b50 is not None else story_reg.get("sec_b50_pct"))
        b50_txt = f" ({b50_v:.0f}% > 50D)" if b50_v is not None else ""
        if v3_s == "CLEAN_STAGE2":
            add_hit("Sector Weather", "🌦️ V3-Cycle Sub-Industry", "🟢 CLEAN STAGE-2",
                    f"{sec_nm} in healthy uptrend{b50_txt}")
        elif v3_s == "SOFT_TRIM_50%":
            add_warn("Sector Weather", "🌦️ V3-Cycle Sub-Industry", "🟡 SOFT TRIM 50%",
                     f"{sec_nm} cooling{b50_txt} — trim size / avoid aggressive new entries")
        elif v3_s == "HARD_EXIT":
            add_warn("Sector Weather", "🌦️ V3-Cycle Sub-Industry", "🔴 HARD EXIT",
                     f"{sec_nm} broken{b50_txt} — Tier-1 sector headwind")

    # --- G. Valuation v5 Radar & Techno-Funda Sweet Spot ---
    if vc.get("ok"):
        if vc.get("gates_ok") and not vc.get("trap_flags") and not vc.get("early_turnaround") and vc.get("bucket") in ("BUY", "ACCUMULATE"):
            _p50_t = f"₹{vc['p50']:,.0f}" if vc.get("p50") is not None else "—"
            _up_t = f" ({vc['upside_p50']:+.0f}%)" if vc.get("upside_p50") is not None else ""
            add_hit("Valuation Radar", "💎 Clean BUY / Accumulate", f"🟢 {vc['verdict']}",
                    f"Fair P50 {_p50_t}{_up_t} · Zero Traps · {vc.get('track_label', '—')}")
        elif vc.get("early_turnaround"):
            add_hit("Valuation Radar", "🌅 Early Turnaround", "🟢 WATCH STAGE-2",
                    "Cheap on fundamentals + PIT acceleration + institutional buying (wait for chart turn)")
        if vc.get("expectations_gap_pp") is not None and vc["expectations_gap_pp"] >= 8.0 and not vc.get("trap_flags"):
            _del_t = f"{vc['delivered_metric']:.1f}%" if vc.get("delivered_metric") is not None else "—"
            _imp_t = f"{vc['implied_metric']:.1f}%" if vc.get("implied_metric") is not None else "—"
            add_hit("Valuation Radar", "🎯 Expectations Gap", f"🟢 +{vc['expectations_gap_pp']:.1f} pp",
                    f"Delivered ({_del_t}) beats Market Priced-In ({_imp_t})")
        if vc.get("trap_flags"):
            if vc.get("bucket") in ("REDUCE", "SELL"):
                add_warn("Valuation Radar", "⚠️ Valuation Risk Flag", "🟠 RISK FLAG",
                         f"Rich ({vc['verdict']}) + active risk flag: {vc['trap_flags']} — trail strictly")
            else:
                add_warn("Valuation Radar", "🚨 Value-Trap Guardrail", "🔴 BLOCKED",
                         f"Tripped: {vc['trap_flags']} (BUY capped at HOLD until resolved)")
        elif not vc.get("gates_ok"):
            add_warn("Valuation Radar", "⚪ Valuation Sanity Gate", "🟠 UNRATED",
                     f"Model sanity gate failed ({vc.get('q_note') or 'distorted base/ROIC'}) — do not rely on Fair Value")
        elif vc.get("bucket") in ("REDUCE", "SELL"):
            _cp_t = f"P{vc['cmp_pct']:.0f}" if vc.get("cmp_pct") is not None else "Rich"
            _p50_t2 = f"₹{vc['p50']:,.0f}" if vc.get("p50") is not None else "—"
            add_warn("Valuation Radar", "💰 Rich Valuation Stretch", f"🟠 {vc['verdict']}",
                     f"CMP at {_cp_t} (above Fair {_p50_t2}) — momentum trail only, honor stops")

        # Double-Green Techno-Funda Sweet Spot check
        d200 = _safe_float((R.get("tech") or {}).get("dist_200dma"))
        chart_green = fx_act in ("BUY NOW", "BUY ON TRIGGER")
        val_green = (vc.get("bucket") in ("BUY", "ACCUMULATE") or (vc.get("expectations_gap_pp") or -99) >= 5.0) and not vc.get("trap_flags")
        if chart_green and val_green and (d200 is None or d200 > 0):
            add_hit("Techno-Funda Sweet Spot", "💎 Double-Green Compounder", "🟢 SWEET SPOT",
                    "Chart Trigger + Reasonable Valuation v5 + Zero Traps aligned!")

    # --- H. Post-SHP Bear Bars & Surveillance (ASM / BE) ---
    sm = (brief.get("sec1_business") or {}).get("smart_money") or {}
    if sm.get("post_shp_bear_bars"):
        add_warn("Governance & Flows", "🩸 Post-SHP Bear Liquidation", "🔴 ALERT",
                 f"{len(sm['post_shp_bear_bars'])} heavy liquidation bar(s) totaling ₹{sm.get('post_shp_bear_turn_cr', 0):,.1f} Cr since last SHP")
    if df is not None and not df.empty and "ticker" in df.columns:
        rm = df[df["ticker"].astype(str).str.upper().isin([t_ns, sym])]
        if not rm.empty:
            row_df = rm.iloc[-1]
            for scol in ("surveillance", "nse_surv", "asm_stage"):
                sv = str(row_df.get(scol) or "").strip()
                if sv and sv.lower() not in ("nan", "none", "-", "ok", "normal"):
                    add_warn("Exchange Hygiene", "⚠️ NSE Surveillance", f"🟠 {sv}",
                             "Stock carries exchange surveillance tag (ASM/ESM/BE) — check margin & circuit rules")
                    break

    n_hit, n_warn = len(bullish), len(warnings)
    if n_hit >= 4 and n_warn == 0:
        badge = f"🟢 Strong Multi-Engine Alignment ({n_hit} Hits · 0 Warnings)"
    elif n_hit >= 2 and n_warn <= 1:
        badge = f"🟢 Constructive Setup ({n_hit} Hits · {n_warn} Warning)"
    elif n_warn >= 3 and n_hit <= 1:
        badge = f"🔴 Heavy Headwinds ({n_hit} Hits · {n_warn} Warnings)"
    else:
        badge = f"🟡 Mixed Signals ({n_hit} Hits · {n_warn} Warnings)"

    return {
        "symbol": sym,
        "bullish": bullish,
        "warnings": warnings,
        "neutral": neutral,
        "summary_badge": badge,
        "n_hits": n_hit,
        "n_warnings": n_warn,
    }


# ------------------------------------------------------------------ 3. Tailored Empirical Study Caveats
def build_study_caveats(
    symbol: str,
    R: Dict[str, Any],
    brief: Dict[str, Any],
    ck: Optional[Dict[str, Any]] = None,
    val_card: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, str]]:
    """Generate stock-specific plain-English caveats backed by our empirical studies."""
    caveats: List[Dict[str, str]] = []
    tech = R.get("tech") or {}
    px = _safe_float(R.get("price"))
    ma50 = _safe_float(tech.get("ma50"))
    ma200 = _safe_float(tech.get("ma200"))
    d50 = ((px / ma50 - 1.0) * 100.0) if (px and ma50 and ma50 > 0) else None
    d200 = ((px / ma200 - 1.0) * 100.0) if (px and ma200 and ma200 > 0) else None

    # 1. Mid-cap 3-6% below 50-DMA dip study
    if d50 is not None and -6.5 <= d50 <= -1.0 and (d200 is None or d200 > 0):
        caveats.append({
            "severity": "info",
            "title": "📉 Normal 50-DMA Dip vs. Deeper Shakeout (2019–2026 Mid-Cap Study)",
            "detail": (
                f"Stock is **{d50:+.1f}%** below its 50-DMA while still above the 200-DMA. Historically, 60% of 3–6% "
                f"dips reclaim the 50-DMA within 20 sessions, but ~44% test the 200-DMA first. **Rule:** Never place tight "
                f"intraday stops here — use a **🛡️ Disaster-Only GTT (-12% / 200-DMA)** and wait for a high-volume reclaim "
                f"above 50-DMA before adding."
            ),
        })

    # 2. Cyclical vs Compounder Exit Study (Workflow v3 + Winner Capture)
    wfp = brief.get("winner_fingerprint") or {}
    ew = (ck or {}).get("exit_watch") or wfp.get("exit_watch") or {}
    arch = str(ew.get("archetype") or "").strip()
    if arch:
        is_cyc = "cycl" in arch.lower()
        caveats.append({
            "severity": "warning" if ew.get("triggered") else "info",
            "title": f"🛡️ Holding Rule ({arch} Archetype — Winner Capture Study)",
            "detail": (
                f"Selling on the first 1-day break under the 100-DMA kicked us out of 4 out of 5 multi-baggers early. "
                + (
                    "**Cyclical Rule:** Exit only after **5 consecutive closes below the 100-DMA** (or sector HARD_EXIT)."
                    if is_cyc else
                    "**Compounder Rule:** Exit core holdings only after **3 consecutive closes below the 200-DMA** (protects multi-year compounding)."
                )
            ),
        })

    # 3. Own-Stock Re-Rating Hindsight Caveat (Pattern Lab / 40-Chart Study)
    story = (ck or {}).get("story") or {}
    own_sum = story.get("latest_own") or {}
    if own_sum.get("hindsight_caveat"):
        caveats.append({
            "severity": "warning",
            "title": "🧬 Own-Stock Past Matches Flattered by Re-Rating",
            "detail": (
                "This stock's own historical dip-buy odds are inflated by a prior multi-year re-rating wave. "
                "Weight the **9-Year Peer Stocks in the Same Setup** much more heavily than its own past average."
            ),
        })

    # 4. Parabolic Climax / Over-Extension
    if (d200 is not None and d200 >= 45.0) or wfp.get("climax_warn"):
        _d200_msg = f"**{d200:+.1f}%** above its 200-DMA" if d200 is not None else "in a parabolic climax stretch"
        caveats.append({
            "severity": "warning",
            "title": "🚨 Parabolic Extension Warning (≥45–50% above 200-DMA)",
            "detail": (
                f"Stock is {_d200_msg}. Backtests show fresh buys this extended suffer sharp "
                f"mean-reversion drawdowns. **Rule:** Do NOT chase fresh entries; existing holders trail cleanly."
            ),
        })

    # 5. Valuation v5 Value-Trap or Rich Multiple Caveat (9Y PIT Backtest: 17,483 stock-quarters)
    vc = val_card or {}
    if vc.get("ok") and vc.get("trap_flags") and vc.get("bucket") not in ("REDUCE", "SELL"):
        caveats.append({
            "severity": "error",
            "title": f"🚨 Valuation v5 Value-Trap Guardrail Active ({vc['trap_flags']})",
            "detail": (
                "In our 9-year PIT backtest (17,483 stock-quarters), optically cheap stocks that tripped Trap Guardrails "
                "averaged **−3.3% over the next year** (vs +17.6% for clean v5 BUYs). Do not catch the falling knife until "
                "sector weather & quarterly earnings confirm a real turn."
            ),
        })
    elif vc.get("ok") and vc.get("bucket") in ("REDUCE", "SELL"):
        _rf = f" · Active risk flag: `{vc['trap_flags']}`" if vc.get("trap_flags") else ""
        caveats.append({
            "severity": "warning" if vc.get("trap_flags") else "info",
            "title": f"💰 Rich Valuation ({vc['verdict']} · P{vc['cmp_pct']:.0f}) — Momentum Rules Apply",
            "detail": (
                f"Price already bakes in optimistic future growth{_rf}. High-growth leaders can keep trending while rich, "
                "but valuation offers zero cushion if earnings disappoint — treat strictly as a **trend trade** and honor your stop."
            ),
        })

    # 6. Retail Crowding Warning
    if "crowd" in str(vc.get("trap_flags") or "").lower() or "crowd" in str(wfp.get("badges") or "").lower():
        caveats.append({
            "severity": "warning",
            "title": "👥 Retail Crowding Alert (>+15% QoQ Shareholders)",
            "detail": (
                "Rapid retail inflow often precedes multi-month sideways digestion or sharp shakeouts. "
                "Start at **half size** and add ONLY if price proves itself in profit."
            ),
        })

    # 7. Universal Workflow v3 + Blind LLM Guardrail (always 1 crisp reminder)
    caveats.append({
        "severity": "info",
        "title": "🧭 Empirical Guardrail (Workflow v3 & 40-Case Blind AI Test)",
        "detail": (
            "1) **Never average down** — add only in profit after the breakout holds 10–15 sessions. "
            "2) **AI/Concall memos frame risks & 'I'm wrong if…' conditions** — they never override hard chart stops or sector HARD_EXIT vetoes."
        ),
    })
    return caveats
