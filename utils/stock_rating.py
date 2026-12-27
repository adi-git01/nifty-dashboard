"""
Empirically Backtested `/100` Stock Report Composite Rating (`utils/stock_rating.py`).
======================================================================================
Single source of truth shared by `📋 Stock Report` and `⚖️ Compare Stocks` (100% parity).

Calibrated via a survivorship-safe Strict Point-in-Time backtest (2019-2025, 20,673 stock-quarters incl. dead
stocks; `research/backtest_stock_rating.py`, `research/stock_rating_backtest_summary.json`,
`analysis/STOCK_RATING_BACKTEST_V2.md`). Max points come from `PILLAR_WEIGHTS` (12M rank IC all / OOS 2023-25):
      P1 · Industry & Capital-Cycle   (15 pts)  [12M IC +0.04 / +0.07]
      P2 · Primary Trend & Momentum   (35 pts)  [12M IC +0.08 / +0.12; best 1M-3M pillar in momentum years]
      P3 · Business Quality & Flows   (20 pts)  [12M IC +0.16 / +0.30]
      P4 · Tactical Setup & Supply    ( 5 pts)  [~0 IC at every horizon 1M-12M]
      P5 · Valuation v5 & Expectations(25 pts)  [12M IC +0.21 / +0.28]
  - Hard-Veto Ceilings (with Systemic Washout Exemption when market b200 < 20%):
      * Cap 49: Exit Watch Triggered (5d<100D Cyclical / 3d<200D Compounder),
                Stage 4 downtrend, or severe solvency/loss failure.
                (Dec-2026 audit: Forensics `VETO` was removed as a blind Cap-49 override
                because Gate-1 / Stage-2 `VETO` beat `GO` at 3M/4M/6M; active `VETO` now
                only affects P4 setup pts + emits explicit risk warnings when paired with
                Stage-4 + Tight Coil <=0.75 or Super RS > +25.)
      * Cap 64: Non-washout Sector HARD_EXIT, Valuation v5 Value-Trap Guardrail on cheap stock,
                Price below 200-DMA (Stage-1 turnaround waiting for confirmation), or
                Parabolic Blowoff (d200 >= 55% & RSI >= 80).
      OOS (2023-2025) with caps: 12M IC +0.227 (t=6.2); 30%-crash rate 34.6% (<50) -> 6.7% (80+), monotonic
      across all 4 tiers (+39.7% -> +15.9% -> -1.4% -> -2.9% median excess 12M).
"""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


PILLAR_WEIGHTS = {
    "cycle": 15,      # P1: Industry & Capital-Cycle
    "trend": 35,      # P2: Primary Trend & Momentum
    "business": 20,   # P3: Business Quality, PIT Earnings & Smart Money
    "setup": 5,       # P4: Tactical Setup & Supply-Demand Microstructure (~0 IC at 1M-12M)
    "valuation": 25,  # P5: Pure Valuation v5.0 & Expectations Gap
}
# Dec-2026 re-weight from 20/35/15/15/15: survivorship-safe backtest, 12M rank IC 0.175 -> 0.210
# (2019-22: 0.115 -> 0.147). Evidence: analysis/STOCK_RATING_BACKTEST_V2.md.


def pillar_pts(key: str, frac: float) -> int:
    """Points floor equal to `frac` of a pillar's max (keeps presets valid if weights change)."""
    return int(round(PILLAR_WEIGHTS[key] * frac))


def weights_label(sep: str = "/") -> str:
    """e.g. '15/35/20/5/25' in cycle/trend/business/setup/valuation order."""
    return sep.join(str(PILLAR_WEIGHTS[k]) for k in ("cycle", "trend", "business", "setup", "valuation"))

_LOG = logging.getLogger(__name__)

# Which pillar each batch-loaded feed drives, for the missing-feed warning.
FEED_PILLARS = {
    "industry_board": "Sector & Cycle",
    "v3_cycle": "Sector & Cycle",
    "institutional_flows": "Quality & PIT",
    "business_brief": "Quality & PIT",
    "valuation_v5": "Valuation",
}


def _sf(v: Any) -> Optional[float]:
    try:
        x = float(v)
        return x if np.isfinite(x) else None
    except Exception:
        return None


def _lin(val: Optional[float], pts: list[tuple[float, float]]) -> Optional[float]:
    if val is None or not np.isfinite(val):
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return float(np.clip(np.interp(float(val), xs, ys), 0.0, 100.0))


def _wavg(pairs: list[tuple[Optional[float], float]], default: float = 50.0) -> float:
    num = den = 0.0
    tot = sum(w for _, w in pairs)
    for v, w in pairs:
        if v is not None and np.isfinite(v):
            num += v * w
            den += w
    if den <= 0 or den < 0.35 * tot:
        return default
    return float(np.clip(num / den, 0.0, 100.0))


def _grade_and_tier(final_score: int, veto_cap: Optional[dict], sleeve: str) -> tuple[str, str, str]:
    """Return (grade, tier_label, tone)."""
    if final_score >= 82:
        return "A+", f"🟢 Actionable Leader · {sleeve}", "positive"
    if final_score >= 75:
        return "A", f"🟢 Actionable Leader · {sleeve}", "positive"
    if final_score >= 68:
        return "B+", f"🔵 Constructive / Conditional · {sleeve}", "info"
    if final_score >= 60:
        return "B", f"🟡 Watchlist / Selective · {sleeve}", "warning"
    if final_score >= 50:
        return "C", f"🟠 Mixed / Wait Confirmation · {sleeve}", "warning"
    if final_score >= 40:
        return "D", "🔴 Weak / Vetoed · Avoid Fresh Buy", "negative"
    return "F", "🔴 Broken / Trap · Stay Away / Exit", "negative"


def compute_stock_rating(
    symbol: str,
    *,
    # P1: Industry & Cycle
    v3_state: str = "Unknown",
    sec_b50: Optional[float] = None,
    sec_b200: Optional[float] = None,
    ind_score: Optional[float] = None,
    ind_rank: Optional[int] = None,
    ind_of: Optional[int] = None,
    cap_cycle_state: str = "NEUTRAL",
    univ_b200: Optional[float] = None,
    # P2: Primary Trend & Momentum
    price: Optional[float] = None,
    ma50: Optional[float] = None,
    ma200: Optional[float] = None,
    d50_pct: Optional[float] = None,
    d200_pct: Optional[float] = None,
    dist_52w: Optional[float] = None,
    comp_rs: Optional[float] = None,
    rs_3m: Optional[float] = None,
    stage: Optional[int] = None,
    # P3: Business Quality, PIT Earnings & Smart Money
    biz_score: Optional[float] = None,
    sales_yoy: Optional[float] = None,
    pat_yoy: Optional[float] = None,
    roce: Optional[float] = None,
    cfo_pat: Optional[float] = None,
    de_ratio: Optional[float] = None,
    inst_label: str = "",
    inst_y_chg: Optional[float] = None,
    post_shp_bear: bool = False,
    retail_crowded: bool = False,
    loss_making: bool = False,
    # P4: Tactical Setup & Supply-Demand Microstructure
    fx_action: str = "",
    fx_state: str = "",
    fx_supply: str = "",
    fx_signature: str = "",
    fx_shakeout: bool = False,
    volcomp: Optional[float] = None,
    rsi14: Optional[float] = None,
    adx_state: str = "",
    stop_risk_pct: Optional[float] = None,
    # P5: Pure Valuation v5.0 & Expectations
    val_ok: bool = False,
    val_gates_ok: bool = True,
    val_bucket: str = "",
    val_verdict: str = "",
    val_upside_p50: Optional[float] = None,
    val_exp_gap: Optional[float] = None,
    val_cf_up: Optional[float] = None,
    val_cmp_pct: Optional[float] = None,
    val_roic: Optional[float] = None,
    val_wacc: Optional[float] = None,
    val_trap_flags: str = "",
    val_early_turn: bool = False,
    val_is_bfsi: bool = False,
    # Hard-Veto & Confirmation Context
    exit_watch_triggered: bool = False,
    exit_watch_label: str = "",
    n_xray_hits: int = 0,
    n_xray_warnings: int = 0,
) -> Dict[str, Any]:
    """Compute the empirically backtested 0..100 composite rating + 5 orthogonal pillar scores + Hard-Veto caps."""
    sym = str(symbol or "").replace(".NS", "").replace(".BO", "").upper().strip()

    # Derive d50/d200 if price & MAs supplied
    px = _sf(price)
    m50 = _sf(ma50)
    m200 = _sf(ma200)
    if d50_pct is None and px and m50 and m50 > 0:
        d50_pct = (px / m50 - 1.0) * 100.0
    if d200_pct is None and px and m200 and m200 > 0:
        d200_pct = (px / m200 - 1.0) * 100.0
    d50 = _sf(d50_pct)
    d200 = _sf(d200_pct)
    d52 = _sf(dist_52w)
    crs = _sf(comp_rs)
    r3 = _sf(rs_3m)

    # ================================================================= P1: Industry & Capital-Cycle (0..100 -> 20 pts)
    v3_u = str(v3_state or "").upper()
    v3_adj = 6.0 if v3_u == "CLEAN_STAGE2" else (-6.0 if v3_u == "SOFT_TRIM_50%" else (-16.0 if v3_u == "HARD_EXIT" else 0.0))
    cap_u = str(cap_cycle_state or "NEUTRAL").upper()
    s_cap = 85.0 if "SCARCITY" in cap_u else (20.0 if "GLUT" in cap_u else 55.0)
    s_b50 = float(np.clip(sec_b50, 0, 100)) if _sf(sec_b50) is not None else None
    s_b200 = float(np.clip(sec_b200, 0, 100)) if _sf(sec_b200) is not None else None
    s_isc = float(np.clip(ind_score, 0, 100)) if _sf(ind_score) is not None else None
    if s_b50 is None and v3_u in ("CLEAN_STAGE2", "SOFT_TRIM_50%", "HARD_EXIT"):
        s_b50 = 70.0 if v3_u == "CLEAN_STAGE2" else (44.0 if v3_u == "SOFT_TRIM_50%" else 25.0)
    p1_raw = _wavg([(s_b50, 0.35), (s_b200, 0.25), (s_isc, 0.25), (s_cap, 0.15)], default=50.0)
    p1_100 = float(np.clip(p1_raw + v3_adj, 0.0, 100.0))
    p1_note = (
        f"{'Clean Stage-2' if v3_u == 'CLEAN_STAGE2' else 'Soft Trim' if v3_u == 'SOFT_TRIM_50%' else 'Hard Exit' if v3_u == 'HARD_EXIT' else 'Neutral'}"
        + (f" · #{ind_rank}/{ind_of}" if (ind_rank and ind_of) else (f" · {s_b50:.0f}% >50D" if s_b50 is not None else ""))
    )

    # ================================================================= P2: Primary Trend & Momentum (0..100 -> 35 pts)
    above200 = bool(d200 is not None and d200 > 0)
    above50 = bool(d50 is not None and d50 > 0)
    ma50_gt_200 = bool(m50 and m200 and m50 > m200) if (m50 and m200) else bool(d200 is not None and d50 is not None and d200 > d50)
    s_ma = (40.0 if above200 else 0.0) + (30.0 if ma50_gt_200 else 0.0) + (30.0 if above50 else (12.0 if (d50 is not None and d50 >= -5.0 and above200) else 0.0))
    s_rs = _wavg([
        (_lin(crs, [(-25, 0), (-8, 25), (0, 50), (8, 75), (20, 95), (35, 100)]), 0.60),
        (_lin(r3, [(-25, 0), (-8, 25), (0, 50), (10, 78), (25, 100)]), 0.40),
    ], default=50.0)
    s_52 = _lin(d52, [(-45, 0), (-25, 25), (-15, 60), (-5, 92), (0, 100)]) if d52 is not None else None
    p2_100 = _wavg([(s_rs, 0.50), (s_ma, 0.30), (s_52, 0.20)], default=50.0)
    # Single anti-parabolic extension damper (matches backtest)
    if d200 is not None and d200 > 45.0:
        p2_100 = max(0.0, p2_100 - float(np.clip(0.8 * (d200 - 45.0), 0.0, 28.0)))
    p2_note = (
        f"{'Stage-2' if (above200 and ma50_gt_200) else ('Stage-4' if stage == 4 else 'Base/Weak')}"
        + (f" · RS {crs:+.1f}" if crs is not None else (f" · 3M {r3:+.1f}" if r3 is not None else ""))
        + (f" · {d200:+.0f}%/200D" if d200 is not None else "")
    )

    # ================================================================= P3: Business Quality, PIT & Flows (0..100 -> 15 pts)
    s_biz = float(np.clip(biz_score, 0, 100)) if _sf(biz_score) is not None else None
    s_roce = _lin(_sf(roce), [(5, 0), (10, 30), (15, 55), (22, 82), (32, 100)])
    s_pit_gr = _wavg([
        (_lin(_sf(sales_yoy), [(-10, 0), (0, 25), (10, 55), (20, 82), (35, 100)]), 0.45),
        (_lin(_sf(pat_yoy), [(-25, 0), (0, 25), (15, 60), (30, 85), (50, 100)]), 0.55),
    ], default=np.nan)
    if not np.isfinite(s_pit_gr):
        s_pit_gr = None
    inst_u = str(inst_label or "").upper()
    s_inst = 85.0 if inst_u == "ACCUMULATING" else (25.0 if inst_u == "DISTRIBUTING" else (55.0 if inst_u == "NEUTRAL" else None))
    if s_inst is None and _sf(inst_y_chg) is not None:
        s_inst = _lin(_sf(inst_y_chg), [(-3, 15), (-0.5, 40), (0, 55), (1.5, 80), (4, 100)])
    p3_100 = _wavg([(s_biz, 0.45), (s_roce, 0.15), (s_pit_gr, 0.25), (s_inst, 0.15)], default=50.0)
    if post_shp_bear:
        p3_100 = max(0.0, p3_100 - 15.0)
    if retail_crowded:
        p3_100 = max(0.0, p3_100 - 8.0)
    if loss_making:
        p3_100 = min(p3_100, 30.0)
    p3_bits = []
    if _sf(pat_yoy) is not None:
        p3_bits.append(f"PAT {_sf(pat_yoy):+.0f}%")
    elif s_biz is not None:
        p3_bits.append(f"Health {s_biz:.0f}")
    if inst_u in ("ACCUMULATING", "DISTRIBUTING"):
        p3_bits.append("Inst +" if inst_u == "ACCUMULATING" else "Inst −")
    p3_note = " · ".join(p3_bits) or "Steady fundamentals"

    # ================================================================= P4: Tactical Setup & Microstructure (0..100 -> 15 pts)
    fx_a = str(fx_action or "").upper()
    fx_s = str(fx_state or "").upper()
    fx_sup = str(fx_supply or "").upper()
    # Uncoupled from Gate-1: focus on Anchor quality, Supply air, Coil & RSI timing
    if fx_s == "VETO":
        s_anc = 12.0
    elif fx_s == "RECLAIMED":
        s_anc = 52.0
    elif fx_a == "BUY NOW":
        s_anc = 92.0
    elif fx_a == "BUY ON TRIGGER":
        s_anc = 76.0
    elif fx_s in ("GO", "WAIT (RUNNING)", "WAIT (40-80%)"):
        # Dec-2026 audit: full GO credit requires true Gate-1 (above 50D & 200D, within 15% of 52WH, non-Stage-4).
        # Stage-2 Dip / >15% off 52WH is neutral (52); below 200-DMA / Stage-4 is penalized (38, -1.38 to -1.97 pp 4M).
        _g1_ok = bool(above200 and above50 and (d52 is None or d52 >= -15.0) and stage != 4)
        s_anc = 70.0 if _g1_ok else (52.0 if (above200 and stage != 4) else 38.0)
    elif fx_s == "FADE":
        s_anc = 30.0
    elif "BEAR" in fx_s:
        s_anc = 15.0
    else:
        s_anc = 50.0
    if str(fx_signature or "").upper() == "ABSORPTION":
        s_anc = min(100.0, s_anc + 8.0)
    if fx_shakeout:
        s_anc = min(100.0, s_anc + 6.0)

    s_sup = 90.0 if "CLEAN AIR" in fx_sup else (74.0 if "INSIDE" in fx_sup else (62.0 if "FAR" in fx_sup else (22.0 if "NEAR" in fx_sup else 52.0)))
    s_coil = _lin(_sf(volcomp), [(0.55, 100), (0.75, 85), (0.85, 72), (1.00, 48), (1.25, 18), (1.50, 5)])
    r_v = _sf(rsi14)
    if r_v is not None:
        if 42 <= r_v <= 56 and above200:
            s_tim = 86.0
        elif 56 < r_v <= 72:
            s_tim = 74.0
        elif r_v > 78:
            s_tim = 25.0
        elif 35 <= r_v < 42:
            s_tim = 52.0
        else:
            s_tim = 32.0
    else:
        s_tim = None
    p4_100 = _wavg([(s_anc, 0.40), (s_sup, 0.25), (s_coil, 0.15), (s_tim, 0.20)], default=50.0)
    p4_note = " · ".join(x for x in (
        fx_a.title() if fx_a else ("VETO" if fx_s == "VETO" else ""),
        fx_sup.title() if fx_sup and fx_sup != "NOT COMPUTED" else "",
        f"RSI {r_v:.0f}" if r_v is not None else "",
    ) if x)[:34] or "Neutral tape"

    # ================================================================= P5: Pure Valuation v5 & Expectations (0..100 -> 15 pts)
    traps = str(val_trap_flags or "").strip()
    if traps.lower() == "nan":
        traps = ""
    if not val_ok or not val_gates_ok:
        p5_100 = 35.0 if loss_making else 50.0
        p5_note = "Unrated / neutral" if not loss_making else "Loss-making"
    else:
        s_fv = _lin(_sf(val_upside_p50), [(-40, 0), (-15, 22), (0, 45), (15, 68), (30, 88), (50, 100)])
        if val_is_bfsi:
            s_eg = _lin(_sf(val_exp_gap), [(-6, 5), (-2, 30), (0, 50), (2.5, 75), (5, 95), (8, 100)])
        else:
            s_eg = _lin(_sf(val_exp_gap), [(-15, 5), (-5, 30), (0, 50), (5, 72), (12, 92), (20, 100)])
        s_cf = _lin(_sf(val_cf_up), [(-25, 10), (-5, 35), (5, 55), (15, 78), (30, 100)])
        # v6.0: under spot_mult, P50 sits closer to CMP, so emphasize Expectations Gap + zero-rerate compounding
        p5_100 = _wavg([(s_fv, 0.25), (s_eg, 0.45), (s_cf, 0.30)], default=50.0)
        # ROIC > WACC economic bonus/malus (bounded +-8 pts)
        if _sf(val_roic) is not None and _sf(val_wacc) is not None:
            spread = float(val_roic) - float(val_wacc)
            p5_100 = float(np.clip(p5_100 + np.clip(spread * 0.5, -8.0, 8.0), 0.0, 100.0))
        if traps and val_bucket in ("BUY", "ACCUMULATE", "HOLD") and not val_early_turn:
            p5_100 = min(p5_100, 28.0)
        up_s = f"{_sf(val_upside_p50):+.0f}% vs P50" if _sf(val_upside_p50) is not None else ""
        gap_s = f"Gap {_sf(val_exp_gap):+.0f}pp" if _sf(val_exp_gap) is not None else ""
        p5_note = " · ".join(x for x in (str(val_verdict or val_bucket).split(" (")[0], up_s or gap_s) if x)[:34] or "Valued"

    # ================================================================= Weighted Sum + Hard-Veto Ceilings
    pts_p1 = round(p1_100 * PILLAR_WEIGHTS["cycle"] / 100.0, 1)
    pts_p2 = round(p2_100 * PILLAR_WEIGHTS["trend"] / 100.0, 1)
    pts_p3 = round(p3_100 * PILLAR_WEIGHTS["business"] / 100.0, 1)
    pts_p4 = round(p4_100 * PILLAR_WEIGHTS["setup"] / 100.0, 1)
    pts_p5 = round(p5_100 * PILLAR_WEIGHTS["valuation"] / 100.0, 1)
    raw_total = int(round(pts_p1 + pts_p2 + pts_p3 + pts_p4 + pts_p5))

    # Systemic Washout Exemption (matches valuation.py L1701 & backtest)
    is_washout = bool(_sf(univ_b200) is not None and float(univ_b200) < 20.0)
    veto_caps: List[Dict[str, Any]] = []

    # Tier-1 Hard Structural Breaks -> Cap 49
    # Note: Forensics `VETO` is intentionally NOT a blind Cap-49 override (Dec-2026 148k-checkpoint audit:
    # `VETO` inside Gate-1 averaged +2.21 pp 4M vs +1.96 pp for `GO`; Stage-4/EW/Below-200D carry the real risk).
    if exit_watch_triggered:
        veto_caps.append({"cap": 49, "reason": f"Exit Watch Fired ({exit_watch_label or 'Broken Trend'})"})
    if stage == 4:
        veto_caps.append({"cap": 49, "reason": "Stage-4 Downtrend"})
    solv_fail = bool(loss_making or (_sf(cfo_pat) is not None and float(cfo_pat) < 0.35 and not val_is_bfsi) or (_sf(de_ratio) is not None and float(de_ratio) > 2.2 and not val_is_bfsi))
    if solv_fail:
        veto_caps.append({"cap": 49, "reason": "Loss-Making / Weak Cash or High Debt"})

    # Tier-2 Headwinds / Premature Entries / Traps -> Cap 64
    if v3_u == "HARD_EXIT" and not is_washout:
        veto_caps.append({"cap": 64, "reason": "Sector in V3-Cycle HARD_EXIT"})
    if traps and val_bucket in ("BUY", "ACCUMULATE", "HOLD") and not val_early_turn:
        veto_caps.append({"cap": 64, "reason": f"Valuation v5 Trap ({traps.split(';')[0]})"})
    if d200 is not None and d200 < 0:
        veto_caps.append({"cap": 62 if val_early_turn else 58, "reason": "Below 200-DMA (Wait Stage-2 Reclaim)"})
    if d200 is not None and d200 >= 55.0 and (r_v is None or r_v >= 78.0):
        veto_caps.append({"cap": 64, "reason": f"Parabolic Extension (+{d200:.0f}% > 200D)"})

    active_veto = min(veto_caps, key=lambda x: x["cap"]) if veto_caps else None
    final_total = min(raw_total, active_veto["cap"]) if active_veto else raw_total
    final_total = int(np.clip(final_total, 0, 100))

    # Archetype Sleeve Tag (resolves Momentum vs Double-Green vs Early Turnaround)
    val_rich = val_ok and val_gates_ok and val_bucket in ("REDUCE", "SELL")
    val_good = val_ok and val_gates_ok and (val_bucket in ("BUY", "ACCUMULATE") or (_sf(val_exp_gap) or -99) >= 5.0) and not traps
    if active_veto and active_veto["cap"] <= 49:
        sleeve = "Broken / Avoid"
    elif val_early_turn and (d200 is not None and d200 < 0):
        sleeve = "Early Turnaround (Wait Stage-2)"
    elif above200 and val_good:
        sleeve = "💎 Double-Green Core"
    elif above200 and val_rich:
        sleeve = "🚀 Momentum Leader (Honor Stop)"
    elif above200:
        sleeve = "Stage-2 Compounder"
    else:
        sleeve = "Watchlist / Base"

    grade, tier_label, tone = _grade_and_tier(final_total, active_veto, sleeve)

    # Dedicated sub-scores for Compare Stocks Swing vs Core/GARP tie-breaks
    swing_sub = round(0.25 * p1_100 + 0.45 * p2_100 + 0.30 * p4_100, 1)
    garp_sub = round(0.20 * p1_100 + 0.20 * p2_100 + 0.30 * p3_100 + 0.30 * p5_100, 1)

    pillars = [
        {"key": "cycle",     "icon": "🏭", "label": "Sector & Cycle",  "pts": pts_p1, "max": PILLAR_WEIGHTS["cycle"],     "pct": round(p1_100, 1), "note": p1_note},
        {"key": "trend",     "icon": "🌊", "label": "Trend & RS",      "pts": pts_p2, "max": PILLAR_WEIGHTS["trend"],     "pct": round(p2_100, 1), "note": p2_note},
        {"key": "business",  "icon": "📊", "label": "Quality & PIT",   "pts": pts_p3, "max": PILLAR_WEIGHTS["business"],  "pct": round(p3_100, 1), "note": p3_note},
        {"key": "setup",     "icon": "🎯", "label": "Tactical Setup",  "pts": pts_p4, "max": PILLAR_WEIGHTS["setup"],     "pct": round(p4_100, 1), "note": p4_note},
        {"key": "valuation", "icon": "💰", "label": "Valuation v5",    "pts": pts_p5, "max": PILLAR_WEIGHTS["valuation"], "pct": round(p5_100, 1), "note": p5_note},
    ]

    # Targeted empirical VETO warnings (non-capping): only the two combinations proven lethal in 2019-2026 audit
    risk_warnings: List[str] = []
    vc_v = _sf(volcomp)
    is_stage4_eff = bool(stage == 4 or (d200 is not None and d200 < 0 and not ma50_gt_200))
    if fx_s == "VETO" and is_stage4_eff and vc_v is not None and vc_v <= 0.75:
        risk_warnings.append(
            f"Lethal Breakdown: Stage-4 + Tight Coil ({vc_v:.2f} ≤ 0.75) + active VETO (hist. −2.84 pp 4M, 11.3% crash rate)"
        )
    if fx_s == "VETO" and r3 is not None and r3 > 25.0:
        risk_warnings.append(
            f"Exhaustion Crack: Super RS (+{r3:.1f} pp 3M > +25) + active VETO (hist. −3.19 pp 3M, 13.2% crash rate)"
        )

    return {
        "symbol": sym,
        "total": final_total,
        "raw_total": raw_total,
        "grade": grade,
        "tier": tier_label,
        "sleeve": sleeve,
        "tone": tone,
        "veto_cap": active_veto,
        "all_vetoes": veto_caps,
        "risk_warnings": risk_warnings,
        "pillars": pillars,
        "pillar_map": {p["key"]: p for p in pillars},
        "swing_sub": swing_sub,
        "garp_sub": garp_sub,
        "n_xray_hits": int(n_xray_hits),
        "n_xray_warnings": int(n_xray_warnings),
    }


def score_from_stock_report(
    sym: str,
    df: Optional[pd.DataFrame],
    R: Dict[str, Any],
    brief: Dict[str, Any],
    ck: Optional[Dict[str, Any]],
    vc: Dict[str, Any],
    xr: Dict[str, Any],
) -> Dict[str, Any]:
    """Build exact `/100` score card directly from Stock Report's already-loaded objects (zero extra I/O)."""
    tech = R.get("tech") or {}
    plan = R.get("plan") or {}
    ind = R.get("ind") or {}
    tr = R.get("trends") or {}
    lq = tr.get("latest") or {}
    s1 = (brief or {}).get("sec1_business") or {}
    sm = s1.get("smart_money") or {}
    cf_rows = s1.get("cashflow_rows") or []
    last_cf = cf_rows[-1] if cf_rows else {}

    # Market breadth for Systemic Washout exemption
    univ_b200 = None
    if df is not None and not df.empty and "dist_200dma" in df.columns:
        d2 = pd.to_numeric(df["dist_200dma"], errors="coerce").dropna()
        if len(d2) >= 50:
            univ_b200 = float((d2 > 0).mean() * 100.0)

    inst_label, inst_y = "", None
    try:
        from utils import fund_trends as _ft
        im = _ft.inst_map().get(f"{sym}.NS") or _ft.inst_map().get(sym) or {}
        inst_label = str(im.get("label") or "")
        inst_y = _sf(im.get("d_inst_y"))
    except Exception as e:
        _LOG.warning("score_from_stock_report(%s): institutional_flows unavailable (%s)", sym, type(e).__name__)

    ew = (ck or {}).get("exit_watch") or {}
    coil = (ck or {}).get("coil") or {}
    rsi_i = (ck or {}).get("rsi") or {}
    lad = (ck or {}).get("ladder") or {}
    fx = (ck or {}).get("forensics") or {}

    traps_s = str(vc.get("trap_flags") or "")
    v3_s = str((ck or {}).get("sec_state") or vc.get("v3_state") or "Unknown")
    sec_b50 = _sf((ck or {}).get("sec_b50")) if ck else _sf(ind.get("above_50"))
    sec_b200 = _sf(ind.get("above_200"))

    return compute_stock_rating(
        sym,
        v3_state=v3_s,
        sec_b50=sec_b50,
        sec_b200=sec_b200,
        ind_score=_sf(ind.get("score")),
        ind_rank=int(ind["rank"]) if ind.get("rank") else None,
        ind_of=int(ind["of"]) if ind.get("of") else None,
        cap_cycle_state=str(vc.get("cap_cycle_state") or "NEUTRAL"),
        univ_b200=univ_b200,
        price=_sf(R.get("price")),
        ma50=_sf(tech.get("ma50")),
        ma200=_sf(tech.get("ma200")),
        d50_pct=_sf((ck or {}).get("d50_pct")),
        d200_pct=_sf((ck or {}).get("d200_pct")),
        dist_52w=_sf(tech.get("dist_52w")),
        comp_rs=_sf(tech.get("comp_rs")),
        rs_3m=_sf(tech.get("rs_3m")),
        stage=int(tech["stage"]) if _sf(tech.get("stage")) is not None else None,
        biz_score=_sf(tr.get("score")),
        sales_yoy=_sf(lq.get("sales_yoy")),
        pat_yoy=_sf(lq.get("np_yoy")),
        roce=_sf(last_cf.get("roce_pct")),
        cfo_pat=_sf(last_cf.get("cfo_pat")),
        de_ratio=_sf(last_cf.get("de_ratio")),
        inst_label=inst_label,
        inst_y_chg=inst_y,
        post_shp_bear=bool(sm.get("post_shp_bear_bars")),
        retail_crowded=("CROWD" in traps_s.upper()),
        loss_making=bool(_sf(lq.get("np")) is not None and float(lq["np"]) <= 0 and _sf(last_cf.get("np_cr")) is not None and float(last_cf["np_cr"]) <= 0),
        fx_action=str(fx.get("action") or plan.get("action") or ""),
        fx_state=str(fx.get("state") or plan.get("state") or ""),
        fx_supply=str(fx.get("supply") or plan.get("supply") or ""),
        fx_signature=str(fx.get("signature") or ""),
        fx_shakeout=bool(fx.get("shakeout", False)),
        volcomp=_sf(coil.get("volcomp_20_63")) if _sf(coil.get("volcomp_20_63")) is not None else _sf(coil.get("volcomp")),
        rsi14=_sf(rsi_i.get("rsi")) or _sf(tech.get("rsi")),
        stop_risk_pct=_sf(lad.get("stop_risk_pct")),
        val_ok=bool(vc.get("ok")),
        val_gates_ok=bool(vc.get("gates_ok", True)),
        val_bucket=str(vc.get("bucket") or ""),
        val_verdict=str(vc.get("verdict") or ""),
        val_upside_p50=_sf(vc.get("upside_p50")),
        val_exp_gap=_sf(vc.get("expectations_gap_pp")),
        val_cf_up=_sf(vc.get("cf_upside_pct")),
        val_cmp_pct=_sf(vc.get("cmp_pct")),
        val_roic=_sf(vc.get("roic_op")),
        val_wacc=_sf(vc.get("wacc")),
        val_trap_flags=traps_s,
        val_early_turn=bool(vc.get("early_turnaround", False)),
        val_is_bfsi=(str(vc.get("track") or "") == "BFSI_EXCESS_RETURN"),
        exit_watch_triggered=bool(ew.get("triggered", False)),
        exit_watch_label=str(ew.get("label") or ""),
        n_xray_hits=int((xr or {}).get("n_hits", 0)),
        n_xray_warnings=int((xr or {}).get("n_warnings", 0)),
    )


def score_from_snapshot_row(
    sym: str,
    row: pd.Series,
    vc: Dict[str, Any],
    *,
    ind_info: Optional[Dict[str, Any]] = None,
    v3_info: Optional[Dict[str, Any]] = None,
    biz_info: Optional[Dict[str, Any]] = None,
    inst_info: Optional[Dict[str, Any]] = None,
    xr: Optional[Dict[str, Any]] = None,
    univ_b200: Optional[float] = None,
) -> Dict[str, Any]:
    """Fast `<5ms` `/100` score from daily snapshot row + Valuation v5 card (for Compare Stocks & batch ranking)."""
    ind = ind_info or {}
    v3 = v3_info or {}
    biz = biz_info or {}
    inst = inst_info or {}
    px = _sf(row.get("price")) or _sf(row.get("currentPrice"))
    ma50 = _sf(row.get("fiftyDayAverage"))
    ma200 = _sf(row.get("twoHundredDayAverage"))
    d50 = _sf(row.get("dist_50dma"))
    if d50 is None:
        d50 = _sf(row.get("dist_ma50"))
    d200 = _sf(row.get("dist_200dma"))
    if d50 is None and px and ma50 and ma50 > 0:
        d50 = (px / ma50 - 1.0) * 100.0
    if d200 is None and px and ma200 and ma200 > 0:
        d200 = (px / ma200 - 1.0) * 100.0

    traps_s = str(vc.get("trap_flags") or "")
    v3_s = str(v3.get("v3_state") or vc.get("v3_state") or "Unknown")
    return compute_stock_rating(
        sym,
        v3_state=v3_s,
        sec_b50=_sf(v3.get("b50")) if _sf(v3.get("b50")) is not None else _sf(ind.get("above_50")),
        sec_b200=_sf(v3.get("b200")) if _sf(v3.get("b200")) is not None else _sf(ind.get("above_200")),
        ind_score=_sf(ind.get("score")),
        ind_rank=int(ind["rank"]) if ind.get("rank") else None,
        ind_of=int(ind["of"]) if ind.get("of") else None,
        cap_cycle_state=str(vc.get("cap_cycle_state") or "NEUTRAL"),
        univ_b200=univ_b200,
        price=px,
        ma50=ma50,
        ma200=ma200,
        d50_pct=d50,
        d200_pct=d200,
        dist_52w=_sf(row.get("dist_52w")) if _sf(row.get("dist_52w")) is not None else _sf(row.get("fx_dist_hi")),
        comp_rs=_sf(row.get("comp_rs")),
        rs_3m=_sf(row.get("rs_3m")),
        stage=int(row["simba_stage"]) if _sf(row.get("simba_stage")) is not None else None,
        biz_score=_sf(biz.get("score")),
        sales_yoy=_sf(biz.get("sales_yoy")),
        pat_yoy=_sf(biz.get("np_yoy")),
        roce=_sf(row.get("roce")) if _sf(row.get("roce")) is not None else _sf(vc.get("roic_op")),
        inst_label=str(inst.get("label") or ""),
        inst_y_chg=_sf(inst.get("d_inst_y")),
        retail_crowded=("CROWD" in traps_s.upper()),
        fx_action=str(row.get("fx_action") or ""),
        fx_state=str(row.get("fx_state") or ""),
        fx_supply=str(row.get("fx_supply") or ""),
        fx_signature=str(row.get("fx_signature") or ""),
        fx_shakeout=bool(row.get("fx_shakeout")) if pd.notna(row.get("fx_shakeout")) else False,
        volcomp=_sf(row.get("volcomp_20_63")) if _sf(row.get("volcomp_20_63")) is not None else _sf(row.get("volcomp")),
        rsi14=_sf(row.get("fx_rsi")) if _sf(row.get("fx_rsi")) is not None else _sf(row.get("rsi")),
        val_ok=bool(vc.get("ok")),
        val_gates_ok=bool(vc.get("gates_ok", True)),
        val_bucket=str(vc.get("bucket") or ""),
        val_verdict=str(vc.get("verdict") or ""),
        val_upside_p50=_sf(vc.get("upside_p50")),
        val_exp_gap=_sf(vc.get("expectations_gap_pp")),
        val_cf_up=_sf(vc.get("cf_upside_pct")),
        val_cmp_pct=_sf(vc.get("cmp_pct")),
        val_roic=_sf(vc.get("roic_op")),
        val_wacc=_sf(vc.get("wacc")),
        val_trap_flags=traps_s,
        val_early_turn=bool(vc.get("early_turnaround", False)),
        val_is_bfsi=(str(vc.get("track") or "") == "BFSI_EXCESS_RETURN"),
        exit_watch_triggered=bool(d200 is not None and d200 < -5.0 and d50 is not None and d50 < -5.0),
        n_xray_hits=int((xr or {}).get("n_hits", 0)),
        n_xray_warnings=int((xr or {}).get("n_warnings", 0)),
    )


# ---------------------------------------------------------------------------
# Universe-Wide Batch Scorer & 1-Click Quick-Filter Presets (Stock Score Screener)
# ---------------------------------------------------------------------------
SCORE_PRESETS: List[Dict[str, Any]] = [
    {
        "id": "leaders",
        "label": "🏆 All-Round Leaders",
        "desc": "Score ≥ 75/100 with zero Hard-Veto caps — highest-conviction clean leaders across all 5 pillars.",
        "min_score": 75, "min_cycle": 0, "min_trend": 0, "min_business": 0, "min_setup": 0, "min_valuation": 0,
        "hide_veto": True, "only_mine": False,
    },
    {
        "id": "value_trend",
        "label": "💎 Value + Trend Sweet Spot",
        "desc": (f"Strong Stage-2 Trend (≥ {pillar_pts('trend', 0.63)}/{PILLAR_WEIGHTS['trend']}) married with attractive "
                 f"Valuation v5 (≥ {pillar_pts('valuation', 0.67)}/{PILLAR_WEIGHTS['valuation']}) & zero Veto caps."),
        "min_score": 65, "min_cycle": 0, "min_trend": pillar_pts("trend", 0.63), "min_business": 0, "min_setup": 0,
        "min_valuation": pillar_pts("valuation", 0.67),
        "hide_veto": True, "only_mine": False,
    },
    {
        "id": "cycle_earnings",
        "label": "🚀 Sector & Earnings Wave",
        "desc": (f"Leading V3-Cycle sector (≥ {pillar_pts('cycle', 0.70)}/{PILLAR_WEIGHTS['cycle']}) + strong PIT Earnings/Flows "
                 f"(≥ {pillar_pts('business', 0.73)}/{PILLAR_WEIGHTS['business']}) + clean Setup "
                 f"(≥ {pillar_pts('setup', 0.67)}/{PILLAR_WEIGHTS['setup']})."),
        "min_score": 65, "min_cycle": pillar_pts("cycle", 0.70), "min_trend": 0, "min_business": pillar_pts("business", 0.73),
        "min_setup": pillar_pts("setup", 0.67), "min_valuation": 0,
        "hide_veto": True, "only_mine": False,
    },
    {
        "id": "coiled_setups",
        "label": "⚡ Coiled Clean Setups",
        "desc": (f"High overall rank (≥ 70/100) + ready-to-trigger Setup & Microstructure "
                 f"(≥ {pillar_pts('setup', 0.73)}/{PILLAR_WEIGHTS['setup']}) & zero Veto caps."),
        "min_score": 70, "min_cycle": 0, "min_trend": 0, "min_business": 0, "min_setup": pillar_pts("setup", 0.73), "min_valuation": 0,
        "hide_veto": True, "only_mine": False,
    },
    {
        "id": "my_book",
        "label": "📒 My Book & Watchlist",
        "desc": "Ranks every stock in your active portfolio & watchlist from strongest to weakest so you spot laggards fast.",
        "min_score": 0, "min_cycle": 0, "min_trend": 0, "min_business": 0, "min_setup": 0, "min_valuation": 0,
        "hide_veto": False, "only_mine": True,
    },
    {
        "id": "full",
        "label": "🌐 Full Universe (Custom)",
        "desc": "All liquid NSE stocks ranked 1..N by /100 Stock Score — dial any pillar slider freely below.",
        "min_score": 0, "min_cycle": 0, "min_trend": 0, "min_business": 0, "min_setup": 0, "min_valuation": 0,
        "hide_veto": False, "only_mine": False,
    },
]


def _size_tier_from_mcap(mcap_cr: Optional[float]) -> str:
    if mcap_cr is None or not np.isfinite(mcap_cr) or mcap_cr <= 0:
        return "Small"
    if mcap_cr >= 50_000:
        return "Large"
    if mcap_cr >= 15_000:
        return "Mid"
    if mcap_cr >= 2_500:
        return "Small"
    return "Micro"


def _val_card_from_v5_row(vr: Dict[str, Any], price: Optional[float]) -> Dict[str, Any]:
    """Build an exact Valuation v5 card dict from an in-memory `valuation_snapshot.csv` row (zero disk I/O)."""
    if not vr or str(vr.get("status", "")) != "OK":
        return {"ok": False}
    p50 = _sf(vr.get("p50"))
    px = _sf(price) or _sf(vr.get("price"))
    up50 = ((p50 / px - 1.0) * 100.0) if (p50 and px and px > 0) else _sf(vr.get("upside_p50"))
    cf_up = _sf(vr.get("cf_upside_pct"))
    if cf_up is None:
        cf_px = _sf(vr.get("counterfactual_px")) or _sf(vr.get("cf_price"))
        if cf_px and px and px > 0:
            cf_up = (cf_px / px - 1.0) * 100.0
    g_raw = vr.get("gates_ok", True)
    gates_ok = (str(g_raw).strip().lower() not in ("false", "0", "no")) if pd.notna(g_raw) else True
    et_raw = vr.get("early_turnaround", False)
    early_turn = (str(et_raw).strip().lower() in ("true", "1", "yes")) if pd.notna(et_raw) else False
    traps = "" if pd.isna(vr.get("trap_flags")) else str(vr.get("trap_flags") or "").strip()
    if traps.lower() == "nan":
        traps = ""
    cmp_pct = _sf(vr.get("cmp_pct"))
    rating_raw = str(vr.get("rating") or "—").strip()
    if not gates_ok:
        verdict, bucket = "⚪ UNRATED", "NOT VALUED"
    elif traps and (cmp_pct is not None and cmp_pct < 40) and not early_turn:
        verdict, bucket = "⚠️ HOLD (Trap)", "HOLD"
    elif early_turn and (cmp_pct is not None and cmp_pct < 40):
        verdict, bucket = "🌅 EARLY TURNAROUND", "HOLD"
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
    return {
        "ok": bool(p50 is not None and p50 > 0),
        "gates_ok": gates_ok,
        "bucket": bucket,
        "verdict": verdict,
        "p50": p50,
        "upside_p50": round(up50, 1) if up50 is not None else None,
        "expectations_gap_pp": _sf(vr.get("expectations_gap_pp")),
        "cf_upside_pct": round(cf_up, 1) if cf_up is not None else None,
        "cmp_pct": cmp_pct,
        "roic_op": _sf(vr.get("roic_op")),
        "wacc": _sf(vr.get("wacc")),
        "trap_flags": traps,
        "early_turnaround": early_turn,
        "track": str(vr.get("track") or ""),
        "v3_state": "" if pd.isna(vr.get("v3_state")) else str(vr.get("v3_state") or ""),
        "cap_cycle_state": "NEUTRAL" if pd.isna(vr.get("cap_cycle_state")) else str(vr.get("cap_cycle_state") or "NEUTRAL"),
    }


def score_universe(
    df: pd.DataFrame,
    *,
    root: str = ".",
    my_tickers: Optional[set] = None,
) -> pd.DataFrame:
    """
    Score & rank the entire snapshot universe by our 9Y PIT-backtested `/100` Stock Score
    and all 5 orthogonal pillar sub-scores in a single fast pass (<0.6s for ~1,500 stocks).
    """
    if df is None or df.empty or "ticker" not in df.columns:
        return pd.DataFrame()

    from utils import fund_trends as FT
    from utils.nifty1000_list import SUB_INDUSTRY_MAP

    d = df.drop_duplicates("ticker").copy()

    # 1. Market-wide b200 for Systemic Washout Exemption
    univ_b200 = None
    if "dist_200dma" in d.columns:
        s200 = pd.to_numeric(d["dist_200dma"], errors="coerce").dropna()
        if len(s200) >= 50:
            univ_b200 = float((s200 > 0).mean() * 100.0)

    # 2. Batch-load Industry Board, V3-Cycle states, Institutional map, Business brief cache, Valuation v5.
    # Every failed or empty feed is recorded (out.attrs["feed_warnings"]) instead of silently scoring neutral.
    feed_issues: List[str] = []
    board_map: Dict[str, Dict[str, Any]] = {}
    try:
        from utils.industry_board_view import get_board
        B = get_board(d)
        if B is not None and not B.empty and "industry" in B.columns:
            of_n = len(B)
            for _, br in B.iterrows():
                board_map[str(br["industry"])] = {
                    "score": _sf(br.get("score")),
                    "rank": int(br["rank"]) if pd.notna(br.get("rank")) else None,
                    "of": of_n,
                    "group": str(br.get("group") or ""),
                    "above_50": _sf(br.get("above_50")),
                    "above_200": _sf(br.get("above_200")),
                }
    except Exception as e:
        feed_issues.append(f"industry_board: {type(e).__name__}")

    v3_map: Dict[str, Dict[str, Any]] = {}
    try:
        from utils.stock_compare_v2 import _load_v3_pulse_map
        v3_map = _load_v3_pulse_map(root) or {}
    except Exception as e:
        feed_issues.append(f"v3_cycle: {type(e).__name__}")

    try:
        inst_all = FT.inst_map(root=root) or {}
    except Exception as e:
        inst_all = {}
        feed_issues.append(f"institutional_flows: {type(e).__name__}")

    # Pre-load nightly business_scores.csv ONCE (zero per-stock recomputation)
    brief_all: Dict[str, Dict[str, Any]] = {}
    try:
        bp = os.path.join(root, FT.BRIEF_CACHE)
        if os.path.exists(bp):
            bdf = pd.read_csv(bp)
            for rec in bdf.to_dict("records"):
                tk_b = str(rec.get("ticker") or "")
                if tk_b:
                    brief_all[tk_b] = rec
    except Exception as e:
        feed_issues.append(f"business_brief: {type(e).__name__}")

    # Pre-load Valuation v5 snapshot (`data/valuation_snapshot.csv`) ONCE
    v5_map: Dict[str, Dict[str, Any]] = {}
    try:
        vp = os.path.join(root, "data", "valuation_snapshot.csv")
        if os.path.exists(vp):
            v5_df = pd.read_csv(vp)
            if isinstance(v5_df, pd.DataFrame) and not v5_df.empty and "ticker" in v5_df.columns:
                for rec in v5_df.to_dict("records"):
                    s_v = str(rec.get("ticker") or "").replace(".NS", "").replace(".BO", "").upper().strip()
                    if s_v:
                        v5_map[s_v] = rec
    except Exception as e:
        feed_issues.append(f"valuation_v5: {type(e).__name__}")

    # A feed that loaded but came back empty silently scores its pillar neutral for every stock.
    failed = {x.split(":")[0] for x in feed_issues}
    for name, m in (("industry_board", board_map), ("v3_cycle", v3_map), ("institutional_flows", inst_all),
                    ("business_brief", brief_all), ("valuation_v5", v5_map)):
        if name not in failed and not m:
            feed_issues.append(f"{name}: empty")
    if feed_issues:
        _LOG.warning("score_universe: scoring without %s", "; ".join(feed_issues))

    mine_norm = {str(x).replace(".NS", "").replace(".BO", "").upper().strip() for x in (my_tickers or set())}

    rows_out: List[Dict[str, Any]] = []
    for _, row in d.iterrows():
        t_raw = str(row.get("ticker") or "").strip()
        if not t_raw:
            continue
        sym = t_raw.replace(".NS", "").replace(".BO", "").upper()
        t_ns = f"{sym}.NS"
        px = _sf(row.get("price")) or _sf(row.get("currentPrice"))
        if px is None or px <= 0:
            continue

        mc = _sf(row.get("marketCap"))
        mcap_cr = round(mc / 1e7, 0) if (mc and mc > 1e6) else (round(mc, 0) if mc else None)
        sub_ind = str(SUB_INDUSTRY_MAP.get(t_ns) or row.get("sector_granular") or row.get("sector") or "Unclassified")
        sec = str(row.get("sector") or "Unknown")

        vc = _val_card_from_v5_row(v5_map.get(sym) or {}, px)
        ind_i = board_map.get(sub_ind) or {}
        v3_i = v3_map.get(sub_ind) or {}
        inst_i = inst_all.get(t_ns) or inst_all.get(sym) or {}
        biz_i = brief_all.get(t_ns) or brief_all.get(sym) or {}

        sc = score_from_snapshot_row(
            sym, row, vc,
            ind_info=ind_i, v3_info=v3_i, biz_info=biz_i, inst_info=inst_i, univ_b200=univ_b200,
        )
        p_by_k = {p["key"]: p for p in sc["pillars"]}
        veto = sc.get("veto_cap")

        v3_lbl = str(v3_i.get("v3_state") or vc.get("v3_state") or "—")
        v3_short = {"CLEAN_STAGE2": "🟢 Clean", "SOFT_TRIM_50%": "🟡 Soft Trim", "HARD_EXIT": "🔴 Hard Exit"}.get(v3_lbl.upper(), v3_lbl)

        comp_rs = _sf(row.get("comp_rs"))
        if comp_rs is not None and abs(comp_rs) > 200:
            comp_rs = None

        _d50_raw = _sf(row.get("dist_50dma"))
        _ma50_v = _sf(row.get("fiftyDayAverage"))
        if _d50_raw is None and px and _ma50_v and _ma50_v > 0:
            _d50_raw = (px / _ma50_v - 1.0) * 100.0
        _roce_raw = _sf(biz_i.get("roce"))
        if _roce_raw is None:
            _roce_raw = _sf(vc.get("roic_op"))
        rows_out.append({
            "ticker": t_ns,
            "sym": sym,
            "name": str(row.get("name") or sym),
            "sector": sec,
            "sub_industry": sub_ind,
            "size_tier": str(row.get("size_tier") or _size_tier_from_mcap(mcap_cr)),
            "price": round(px, 2),
            "mcap_cr": mcap_cr,
            "stock_score": int(sc["total"]),
            "raw_score": int(sc["raw_total"]),
            "grade": str(sc["grade"]),
            "tier_badge": f"{sc['grade']} · {sc['tier']}",
            "pts_cycle": float(p_by_k["cycle"]["pts"]),
            "pts_trend": float(p_by_k["trend"]["pts"]),
            "pts_business": float(p_by_k["business"]["pts"]),
            "pts_setup": float(p_by_k["setup"]["pts"]),
            "pts_valuation": float(p_by_k["valuation"]["pts"]),
            "note_cycle": p_by_k["cycle"]["note"],
            "note_trend": p_by_k["trend"]["note"],
            "note_business": p_by_k["business"]["note"],
            "note_setup": p_by_k["setup"]["note"],
            "note_valuation": p_by_k["valuation"]["note"],
            "veto_capped": bool(veto is not None),
            "veto_cap": int(veto["cap"]) if veto else None,
            "veto_reason": str(veto["reason"]) if veto else "",
            "veto_badge": (f"🛑 ≤{veto['cap']} {veto['reason']}" if (veto and veto["cap"] <= 49) else (f"⚠️ ≤{veto['cap']} {veto['reason']}" if veto else "✅ Clean")),
            "v3_state": v3_short,
            "ind_group": str(ind_i.get("group") or "Unranked").upper(),
            "comp_rs": round(comp_rs, 1) if comp_rs is not None else np.nan,
            "rs_3m": round(_sf(row.get("rs_3m")), 1) if _sf(row.get("rs_3m")) is not None else np.nan,
            "d50_pct": round(_d50_raw, 1) if _d50_raw is not None else np.nan,
            "d200_pct": round(_sf(row.get("dist_200dma")), 1) if _sf(row.get("dist_200dma")) is not None else np.nan,
            "dist_52w": round(_sf(row.get("dist_52w")), 1) if _sf(row.get("dist_52w")) is not None else np.nan,
            "sales_yoy": round(_sf(biz_i.get("sales_yoy")), 1) if _sf(biz_i.get("sales_yoy")) is not None else np.nan,
            "pat_yoy": round(_sf(biz_i.get("np_yoy")), 1) if _sf(biz_i.get("np_yoy")) is not None else np.nan,
            "roce": round(_roce_raw, 1) if _roce_raw is not None else np.nan,
            "inst_label": str(inst_i.get("label") or "—"),
            "fx_action": str(row.get("fx_action") or "—"),
            "val_verdict": str(vc.get("verdict") or "—").split(" (")[0] if vc.get("ok") else "Unrated",
            "val_upside_p50": vc.get("upside_p50") if vc.get("ok") else np.nan,
            "val_exp_gap": vc.get("expectations_gap_pp") if vc.get("ok") else np.nan,
            "is_mine": sym in mine_norm,
        })

    if not rows_out:
        empty = pd.DataFrame()
        empty.attrs["feed_warnings"] = list(feed_issues)
        return empty

    out = pd.DataFrame(rows_out)
    out = out.sort_values(
        by=["stock_score", "raw_score", "pts_trend", "comp_rs"],
        ascending=[False, False, False, False],
        na_position="last",
    ).reset_index(drop=True)
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    out.attrs["feed_warnings"] = list(feed_issues)
    return out


def feed_warning_text(feed_warnings: List[str]) -> str:
    """One-line, user-facing description of which feeds are missing and which pillars they hit."""
    if not feed_warnings:
        return ""
    names = [w.split(":")[0].strip() for w in feed_warnings]
    pillars = sorted({FEED_PILLARS.get(n, n) for n in names})
    return (f"Scored without {', '.join(names)} — the {', '.join(pillars)} pillar(s) default to neutral "
            "for every stock, so ranks may be off until the feed is back.")


def filter_score_universe(
    scored_df: pd.DataFrame,
    *,
    min_score: int = 0,
    min_cycle: float = 0.0,
    min_trend: float = 0.0,
    min_business: float = 0.0,
    min_setup: float = 0.0,
    min_valuation: float = 0.0,
    hide_veto: bool = False,
    only_mine: bool = False,
    sectors: Optional[List[str]] = None,
    sub_industries: Optional[List[str]] = None,
    v3_states: Optional[List[str]] = None,
    ind_groups: Optional[List[str]] = None,
    size_tiers: Optional[List[str]] = None,
    search: str = "",
    sort_by: str = "stock_score",
) -> pd.DataFrame:
    """Filter and sort the universe leaderboard by overall `/100` score and individual pillar floors."""
    if scored_df is None or scored_df.empty:
        return pd.DataFrame()
    f = scored_df.copy()
    if min_score > 0:
        f = f[f["stock_score"] >= min_score]
    if min_cycle > 0:
        f = f[f["pts_cycle"] >= min_cycle]
    if min_trend > 0:
        f = f[f["pts_trend"] >= min_trend]
    if min_business > 0:
        f = f[f["pts_business"] >= min_business]
    if min_setup > 0:
        f = f[f["pts_setup"] >= min_setup]
    if min_valuation > 0:
        f = f[f["pts_valuation"] >= min_valuation]
    if hide_veto:
        f = f[~f["veto_capped"]]
    if only_mine:
        f = f[f["is_mine"]]
    if sectors:
        f = f[f["sector"].isin(sectors)]
    if sub_industries:
        f = f[f["sub_industry"].isin(sub_industries)]
    if v3_states and "v3_state" in f.columns:
        f = f[f["v3_state"].isin(v3_states)]
    if ind_groups and "ind_group" in f.columns:
        f = f[f["ind_group"].isin([g.upper() for g in ind_groups])]
    if size_tiers:
        f = f[f["size_tier"].isin(size_tiers)]
    if search and search.strip():
        q = search.strip().lower()
        f = f[
            f["sym"].astype(str).str.lower().str.contains(q, regex=False)
            | f["name"].astype(str).str.lower().str.contains(q, regex=False)
            | f["sub_industry"].astype(str).str.lower().str.contains(q, regex=False)
        ]

    sort_col = sort_by if sort_by in f.columns else "stock_score"
    tie_cols = [c for c in ("stock_score", "raw_score", "pts_trend", "comp_rs") if c != sort_col and c in f.columns]
    f = f.sort_values(by=[sort_col] + tie_cols, ascending=False, na_position="last").reset_index(drop=True)
    f["rank"] = np.arange(1, len(f) + 1)
    return f
