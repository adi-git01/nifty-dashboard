"""
Damodaran First-Principles + Edward Chancellor Capital-Cycle Engine.
====================================================================
Pure-Python, zero-Streamlit module shared by utils/valuation.py (v5.0),
utils/valuation_view.py, and research/backtest_valuation_v5.py.

Strictly causal whenever `as_of` is passed (zero look-ahead leakage).
"""
from __future__ import annotations

import os
from typing import Dict, Optional

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# 1. V3-Cycle Sub-Industry Pulse Loader
# ---------------------------------------------------------------------------
def load_v3_cycle_map(root: str = ".") -> Dict[str, dict]:
    """Load data/sub_industry_cycle_pulse.csv keyed by sub-industry name."""
    path = os.path.join(root, "data", "sub_industry_cycle_pulse.csv")
    if not os.path.exists(path):
        return {}
    try:
        df = pd.read_csv(path)
    except Exception:
        return {}
    if df.empty or "industry" not in df.columns:
        return {}
    out: Dict[str, dict] = {}
    for r in df.to_dict("records"):
        ind = str(r.get("industry", "")).strip()
        if not ind:
            continue
        state = str(r.get("v3_state", r.get("state", "")) or "").strip().upper()
        tier_raw = r.get("v3_tier", r.get("tier", 3))
        try:
            tier = int(float(tier_raw)) if pd.notna(tier_raw) else 3
        except Exception:
            tier = 3
        shield_col = r.get("v3_crash_shield")
        if pd.notna(shield_col):
            crash_shield = bool(shield_col) if isinstance(shield_col, (bool, np.bool_)) else str(shield_col).strip().lower() in ("true", "1", "yes")
        else:
            crash_shield = bool(state == "HARD_EXIT" and tier in (1, 2))
        out[ind] = {
            "v3_state": state or "UNKNOWN",
            "v3_tier": tier,
            "v3_crash_shield": crash_shield,
            "b50": float(r["b50"]) if pd.notna(r.get("b50")) else np.nan,
            "b200": float(r["b200"]) if pd.notna(r.get("b200")) else np.nan,
            "rs_63": float(r["rs_63"]) if pd.notna(r.get("rs_63")) else np.nan,
            "rot_6m": float(r["rot_6m"]) if pd.notna(r.get("rot_6m")) else np.nan,
            "mkt_regime": str(r.get("mkt_regime", "") or "").strip().upper(),
            "throttle_pct": float(r["throttle_pct"]) if pd.notna(r.get("throttle_pct")) else np.nan,
        }
    return out


# ---------------------------------------------------------------------------
# 2. Sector Capital-Cycle & Stock Capex Profile (Strictly Causal)
# ---------------------------------------------------------------------------
def _annual_fy_only(df: pd.DataFrame, pit_cutoff: Optional[pd.Timestamp] = None) -> pd.DataFrame:
    """Filter annual long-table to true FY rows (drop headline mcap_cr/price_scr and Sep-30 semi-annual rows)."""
    if df is None or df.empty:
        return pd.DataFrame()
    sub = df[~df["field"].isin(("mcap_cr", "price_scr"))].copy()
    sub["period"] = pd.to_datetime(sub["period"], errors="coerce")
    sub = sub.dropna(subset=["period"])
    if pit_cutoff is not None:
        sub = sub[sub["period"] + pd.Timedelta(days=92) <= pit_cutoff]
    return sub


def compute_sector_capital_cycle(
    annual_df: pd.DataFrame,
    funda_df: pd.DataFrame,
    as_of: Optional[pd.Timestamp | str] = None,
) -> Dict[str, dict]:
    """
    Edward Chancellor Capital-Cycle detector by sub-industry (`sector_granular`).
    Uses YoY growth in Gross Block (`fixed_assets + cwip`) paired with YoY `roce` change.
    """
    if annual_df is None or annual_df.empty or funda_df is None or funda_df.empty:
        return {}
    pit = pd.Timestamp(as_of).tz_localize(None).normalize() if as_of is not None else None
    sub = _annual_fy_only(annual_df, pit)
    if sub.empty:
        return {}
    need = sub[sub["field"].isin(("fixed_assets", "cwip", "roce", "sales", "np"))]
    if need.empty:
        return {}
    # Map ticker -> sub-industry
    if "sector_granular" not in funda_df.columns:
        return {}
    gran_map = funda_df["sector_granular"].dropna().astype(str).to_dict()

    per_sec: Dict[str, list] = {}
    for t, g in need.groupby("ticker", sort=False):
        gran = gran_map.get(t, "")
        if not gran:
            continue
        piv = g.pivot_table(index="period", columns="field", values="value", aggfunc="last").sort_index()
        # Drop Sep-30 balance-sheet-only rows where sales/np are NaN
        if "sales" in piv.columns and "np" in piv.columns:
            piv = piv[piv["sales"].notna() | piv["np"].notna()]
        elif "fixed_assets" in piv.columns:
            piv = piv[piv["fixed_assets"].notna()]
        if len(piv) < 2 or "fixed_assets" not in piv.columns:
            continue
        fa = pd.to_numeric(piv["fixed_assets"], errors="coerce")
        cwip = pd.to_numeric(piv["cwip"], errors="coerce").fillna(0.0) if "cwip" in piv.columns else pd.Series(0.0, index=piv.index)
        gb = (fa + cwip).dropna()
        if len(gb) < 2 or gb.iloc[-2] <= 0 or gb.iloc[-1] <= 0:
            continue
        cap_g = float(gb.iloc[-1] / gb.iloc[-2] - 1.0)
        if not np.isfinite(cap_g) or cap_g < -0.8 or cap_g > 5.0:
            continue
        cwip_fa = float(cwip.iloc[-1] / fa.iloc[-1]) if pd.notna(fa.iloc[-1]) and fa.iloc[-1] > 0 else 0.0
        roce_s = pd.to_numeric(piv["roce"], errors="coerce").dropna() if "roce" in piv.columns else pd.Series(dtype=float)
        d_roce = float(roce_s.iloc[-1] - roce_s.iloc[-2]) if len(roce_s) >= 2 else np.nan
        roce_last = float(roce_s.iloc[-1]) if len(roce_s) >= 1 else np.nan
        per_sec.setdefault(gran, []).append((cap_g, cwip_fa, d_roce, roce_last))

    out: Dict[str, dict] = {}
    for gran, rows in per_sec.items():
        n = len(rows)
        cap_gs = [r[0] for r in rows]
        cwips = [r[1] for r in rows]
        d_roces = [r[2] for r in rows if np.isfinite(r[2])]
        roces = [r[3] for r in rows if np.isfinite(r[3])]
        med_cap_g = float(np.median(cap_gs))
        pct_surge = float(np.mean([x >= 0.25 for x in cap_gs]))
        med_cwip_fa = float(np.median(cwips))
        med_d_roce = float(np.median(d_roces)) if d_roces else np.nan
        med_roce = float(np.median(roces)) if roces else np.nan
        if n >= 3 and (med_cap_g >= 0.20 or pct_surge >= 0.50) and (not np.isfinite(med_d_roce) or med_d_roce <= 0.0):
            state = "CAPITAL_GLUT"
        elif n >= 3 and med_cap_g <= 0.10 and ((np.isfinite(med_d_roce) and med_d_roce > 0.0) or (np.isfinite(med_roce) and med_roce >= 15.0)):
            state = "CAPITAL_SCARCITY"
        else:
            state = "NEUTRAL"
        out[gran] = {
            "cap_cycle_state": state,
            "n_stocks": n,
            "med_cap_g": round(med_cap_g, 4),
            "pct_cap_surge": round(pct_surge, 4),
            "med_cwip_fa": round(med_cwip_fa, 4),
            "med_d_roce": round(med_d_roce, 2) if np.isfinite(med_d_roce) else np.nan,
            "med_roce": round(med_roce, 2) if np.isfinite(med_roce) else np.nan,
        }
    return out


def compute_stock_capex_profile(
    a_fa: pd.Series,
    a_cwip: pd.Series,
    a_roce: pd.Series,
    roce_op: float,
    cfo_pat_3y: float,
) -> dict:
    """Stock-level CWIP inflection vs. investment-trap profile."""
    fa = a_fa.dropna() if a_fa is not None else pd.Series(dtype=float)
    cwip = a_cwip.dropna() if a_cwip is not None else pd.Series(dtype=float)
    roce = a_roce.dropna() if a_roce is not None else pd.Series(dtype=float)

    fa_now = float(fa.iloc[-1]) if len(fa) else np.nan
    cwip_now = float(cwip.iloc[-1]) if len(cwip) else 0.0
    cwip_fa = (cwip_now / fa_now) if np.isfinite(fa_now) and fa_now > 0 else 0.0

    # Align FA + CWIP for 1Y and 2Y growth
    cap_g_1y = np.nan
    fa_2y_g = np.nan
    if len(fa) >= 2 and fa.iloc[-2] > 0:
        gb_now = fa_now + cwip_now
        c_prev = float(cwip.loc[fa.index[-2]]) if fa.index[-2] in cwip.index else 0.0
        gb_prev = float(fa.iloc[-2]) + c_prev
        if gb_prev > 0:
            cap_g_1y = float(gb_now / gb_prev - 1.0)
    if len(fa) >= 3 and fa.iloc[-3] > 0:
        fa_2y_g = float(fa_now / float(fa.iloc[-3]) - 1.0)

    d_roce_1y = float(roce.iloc[-1] - roce.iloc[-2]) if len(roce) >= 2 else np.nan
    roce_ref = roce_op if np.isfinite(roce_op) else (float(roce.iloc[-1]) / 100.0 if len(roce) else np.nan)
    cwip_inflect = bool(
        cwip_fa >= 0.18
        and np.isfinite(roce_ref) and roce_ref >= 0.14
        and (not np.isfinite(cfo_pat_3y) or cfo_pat_3y >= 0.70)
    )
    inv_trap = bool(
        np.isfinite(cap_g_1y) and cap_g_1y >= 0.25
        and np.isfinite(d_roce_1y) and d_roce_1y <= -2.0
    )
    return {
        "fa_now": fa_now,
        "cwip_now": cwip_now,
        "cwip_fa": float(cwip_fa),
        "cap_g_1y": cap_g_1y,
        "fa_2y_g": fa_2y_g,
        "d_roce_1y": d_roce_1y,
        "cwip_inflect": cwip_inflect,
        "inv_trap": inv_trap,
    }


# ---------------------------------------------------------------------------
# 3. Damodaran CAPM Cost of Capital, Operating ROIC & Clean Operating Earnings
# ---------------------------------------------------------------------------
def compute_roic_wacc(
    *,
    mcap_cr: float,
    book_cr: float,
    borr_cr: float,
    inv_cr: float,
    cwip_cr: float,
    ebitda_ttm: float,
    dep_last: float,
    int_ttm: float,
    tax_eff: float,
    beta_raw: float = np.nan,
    us: bool = False,
) -> dict:
    """
    Compute Damodaran CAPM Ke, WACC, Operating Invested Capital (ex-excess investments & CWIP),
    NOPAT, Operating ROIC, and Clean Normalized Net Profit (stripping non-operating other_income
    and one-offs, using current run-rate interest).
    """
    rf = 0.042 if us else 0.068
    erp = 0.045 if us else 0.045
    b_raw = float(beta_raw) if np.isfinite(beta_raw) and beta_raw > 0 else 1.0
    beta = 0.67 * float(np.clip(b_raw, 0.65, 1.55)) + 0.33 * 1.0

    # Size premium (India Cr vs US $10M units)
    if us:
        sp = 0.0 if mcap_cr >= 5000 else (0.006 if mcap_cr >= 1000 else 0.012)
    else:
        sp = 0.0 if mcap_cr >= 50_000 else (0.006 if mcap_cr >= 10_000 else 0.012)

    ke = float(np.clip(rf + beta * erp + sp, 0.085 if us else 0.108, 0.130 if us else 0.142))

    borr = max(float(borr_cr), 0.0) if np.isfinite(borr_cr) else 0.0
    inv = max(float(inv_cr), 0.0) if np.isfinite(inv_cr) else 0.0
    cwip = max(float(cwip_cr), 0.0) if np.isfinite(cwip_cr) else 0.0
    book = float(book_cr) if np.isfinite(book_cr) else np.nan
    dep = max(float(dep_last), 0.0) if np.isfinite(dep_last) else 0.0
    intr = max(float(int_ttm), 0.0) if np.isfinite(int_ttm) else 0.0
    tax = float(np.clip(tax_eff, 0.15, 0.32)) if np.isfinite(tax_eff) else (0.21 if us else 0.25)

    kd_pre = float(np.clip(intr / borr, 0.055 if us else 0.075, 0.10 if us else 0.13)) if borr > 1.0 else (0.065 if us else 0.09)
    kd_after = kd_pre * (1.0 - tax)

    ev_tot = max(mcap_cr, 0.0) + borr
    w_e = (mcap_cr / ev_tot) if ev_tot > 0 else 1.0
    w_d = 1.0 - w_e
    wacc = float(np.clip(w_e * ke + w_d * kd_after, 0.075 if us else 0.095, ke))

    ebit_ttm = (ebitda_ttm - dep) if np.isfinite(ebitda_ttm) else np.nan
    nopat_ttm = ebit_ttm * (1.0 - tax) if np.isfinite(ebit_ttm) else np.nan
    clean_np_ttm = (ebit_ttm - intr) * (1.0 - tax) if np.isfinite(ebit_ttm) else np.nan

    # Operating Invested Capital excludes excess investments and unproductive CWIP
    if np.isfinite(book) and book > 0:
        ic_total = max(book + borr - 0.85 * inv, 0.45 * book)
        ic_op = max(ic_total - cwip, 0.45 * ic_total)
        roic_op = float(nopat_ttm / ic_op) if (np.isfinite(nopat_ttm) and ic_op > 0) else np.nan
        if np.isfinite(roic_op):
            roic_op = float(np.clip(roic_op, -0.50, 1.20))
    else:
        ic_total, ic_op, roic_op = np.nan, np.nan, np.nan

    ev_cr = max(mcap_cr + borr - 0.85 * inv, 0.25 * mcap_cr) if np.isfinite(mcap_cr) else np.nan
    ev_ebitda = float(ev_cr / ebitda_ttm) if (np.isfinite(ev_cr) and np.isfinite(ebitda_ttm) and ebitda_ttm > 0) else np.nan

    return {
        "ke": ke,
        "wacc": wacc,
        "beta_shrunk": beta,
        "tax_eff": tax,
        "ebitda_ttm": ebitda_ttm,
        "ebit_ttm": ebit_ttm,
        "nopat_ttm": nopat_ttm,
        "clean_np_ttm": clean_np_ttm,
        "ic_total": ic_total,
        "ic_op": ic_op,
        "roic_op": roic_op,
        "ev_cr": ev_cr,
        "ev_ebitda": ev_ebitda,
        "net_debt_cr": borr - 0.85 * inv,
    }


# ---------------------------------------------------------------------------
# 4. Damodaran 2-Stage + Fade Reverse-Implied Expectations & BFSI Excess Return
# ---------------------------------------------------------------------------
def _pv_pe_for_growth(g5: float, ke: float, roic_op: float, us: bool = False) -> float:
    """
    Theoretical P/E for a 2-stage + 5Y linear fade equity cash-flow model:
      Years 1..5:  earnings grow at g5, FCFE = E_t * (1 - clip(g5 / ROIC_5, 0, 0.92))
      Years 6..10: g fades linearly g5 -> g_inf, ROIC fades ROIC_5 -> ROIC_inf
      Terminal Y10: E_11 * (1 - g_inf / ROIC_inf) / (Ke - g_inf)
    """
    g_inf = 0.040 if us else 0.080
    ke_eff = max(ke, g_inf + 0.025)
    r5 = float(np.clip(roic_op if np.isfinite(roic_op) and roic_op > 0.05 else ke_eff + 0.05, 0.09, 0.48))
    r_inf = float(np.clip(0.60 * r5 + 0.40 * ke_eff, ke_eff + 0.01, 0.28))
    e = 1.0
    pv = 0.0
    for t in range(1, 6):
        e *= (1.0 + g5)
        rr = float(np.clip(max(g5, 0.0) / r5, 0.0, 0.92))
        pv += e * (1.0 - rr) / ((1.0 + ke_eff) ** t)
    for t in range(6, 11):
        frac = (t - 5) / 5.0
        gt = g5 + (g_inf - g5) * frac
        rt = r5 + (r_inf - r5) * frac
        e *= (1.0 + gt)
        rr = float(np.clip(max(gt, 0.0) / max(rt, 0.08), 0.0, 0.92))
        pv += e * (1.0 - rr) / ((1.0 + ke_eff) ** t)
    e11 = e * (1.0 + g_inf)
    rr_inf = float(np.clip(g_inf / r_inf, 0.0, 0.85))
    tv = e11 * (1.0 - rr_inf) / (ke_eff - g_inf)
    pv += tv / ((1.0 + ke_eff) ** 10)
    return float(pv)


def solve_implied_growth_5y(spot_pe: float, ke: float, roic_op: float, us: bool = False) -> float:
    """Bisection solver: 5Y annual EPS CAGR implied by `spot_pe` at cost of equity `ke`."""
    if not np.isfinite(spot_pe) or spot_pe <= 0 or not np.isfinite(ke):
        return np.nan
    lo, hi = -0.15, 0.75
    if _pv_pe_for_growth(lo, ke, roic_op, us) >= spot_pe:
        return lo
    if _pv_pe_for_growth(hi, ke, roic_op, us) <= spot_pe:
        return hi
    for _ in range(42):
        mid = 0.5 * (lo + hi)
        if _pv_pe_for_growth(mid, ke, roic_op, us) < spot_pe:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


def bfsi_justified_pb(
    roe_sust: float,
    ke: float,
    payout: float = 0.15,
    alpha: float = 0.55,
    us: bool = False,
) -> float:
    """
    Damodaran Ch. 21 2-Stage Excess-Return Justified P/B for Banks/NBFCs/HFCs:
      Years 1..5: Book compounds at ROE_sust * (1 - payout), dividends discounted at Ke.
      Terminal Y5: PB_term = max(0.45, (ROE_term - g_inf) / (Ke - g_inf)),
                   where ROE_term = alpha * ROE_sust + (1 - alpha) * Ke.
    """
    if not np.isfinite(roe_sust) or not np.isfinite(ke):
        return np.nan
    g_inf = 0.040 if us else 0.080
    ke_eff = max(ke, g_inf + 0.025)
    p = float(np.clip(payout if np.isfinite(payout) else 0.15, 0.0, 0.70))
    r_s = float(np.clip(roe_sust, -0.05, 0.30))
    bv = 1.0
    pv_div = 0.0
    for t in range(1, 6):
        eps_t = bv * r_s
        div_t = max(eps_t * p, 0.0)
        pv_div += div_t / ((1.0 + ke_eff) ** t)
        bv = max(bv + eps_t - div_t, 0.1)
    roe_term = alpha * r_s + (1.0 - alpha) * ke_eff
    pb_term = max(0.55, (roe_term - g_inf) / (ke_eff - g_inf))
    pv_term = (bv * pb_term) / ((1.0 + ke_eff) ** 5)
    return float(np.clip(pv_div + pv_term, 0.50, 6.50))


def bfsi_terminal_pb(roe_sust: float, ke: float, alpha: float = 0.55, us: bool = False) -> float:
    """Exit P/B at Year-3 terminal horizon (prevents double-discounting when applied to BVPS_h)."""
    if not np.isfinite(roe_sust) or not np.isfinite(ke):
        return np.nan
    g_inf = 0.040 if us else 0.080
    ke_eff = max(ke, g_inf + 0.025)
    r_s = float(np.clip(roe_sust, -0.05, 0.30))
    roe_term = alpha * r_s + (1.0 - alpha) * ke_eff
    pb_cap = 7.50 if r_s >= 0.18 else 5.50
    return float(np.clip((roe_term - g_inf) / (ke_eff - g_inf), 0.55, pb_cap))


def solve_implied_roe_bfsi(
    spot_pb: float,
    ke: float,
    payout: float = 0.15,
    alpha: float = 0.55,
    us: bool = False,
) -> float:
    """Bisection solver: sustainable 5Y ROE implied by `spot_pb` at cost of equity `ke`."""
    if not np.isfinite(spot_pb) or spot_pb <= 0 or not np.isfinite(ke):
        return np.nan
    lo, hi = 0.02, 0.35
    if bfsi_justified_pb(lo, ke, payout, alpha, us) >= spot_pb:
        return lo
    if bfsi_justified_pb(hi, ke, payout, alpha, us) <= spot_pb:
        return hi
    for _ in range(42):
        mid = 0.5 * (lo + hi)
        if bfsi_justified_pb(mid, ke, payout, alpha, us) < spot_pb:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


def justified_ev_ebitda(
    *,
    wacc: float,
    g_base: float,
    roic_op: float,
    tax_eff: float,
    dep_ebitda_ratio: float,
    us: bool = False,
) -> float:
    """
    Damodaran Ch. 18 2-stage FCFF-implied EV/EBITDA (steady-state + 5Y high-growth bridge).
    Converts clean operating growth & ROIC directly into a justified EV/EBITDA multiple.
    """
    if not np.isfinite(wacc) or not np.isfinite(g_base):
        return np.nan
    g_inf = 0.040 if us else 0.080
    r = max(wacc, g_inf + 0.022)
    tax = float(np.clip(tax_eff if np.isfinite(tax_eff) else 0.25, 0.15, 0.32))
    d_rat = float(np.clip(dep_ebitda_ratio if np.isfinite(dep_ebitda_ratio) else 0.22, 0.02, 0.65))
    roic5 = float(np.clip(roic_op if np.isfinite(roic_op) and roic_op > 0.05 else r + 0.04, 0.08, 0.48))
    roic_inf = float(np.clip(0.60 * roic5 + 0.40 * r, r + 0.01, 0.26))
    g5 = float(np.clip(g_base, -0.05, 0.30))

    # Start with EBITDA_0 = 1.0 -> EBIT_0 = (1 - d_rat), NOPAT_0 = (1 - d_rat)*(1 - tax)
    ebitda = 1.0
    pv = 0.0
    for t in range(1, 6):
        ebitda *= (1.0 + g5)
        nopat = ebitda * (1.0 - d_rat) * (1.0 - tax)
        rr = float(np.clip(max(g5, 0.0) / roic5, 0.0, 0.90))
        fcff = nopat * (1.0 - rr)
        pv += fcff / ((1.0 + r) ** t)
    for t in range(6, 11):
        frac = (t - 5) / 5.0
        gt = g5 + (g_inf - g5) * frac
        rt = roic5 + (roic_inf - roic5) * frac
        ebitda *= (1.0 + gt)
        nopat = ebitda * (1.0 - d_rat) * (1.0 - tax)
        rr = float(np.clip(max(gt, 0.0) / max(rt, 0.07), 0.0, 0.90))
        pv += nopat * (1.0 - rr) / ((1.0 + r) ** t)
    nopat11 = ebitda * (1.0 + g_inf) * (1.0 - d_rat) * (1.0 - tax)
    rr_inf = float(np.clip(g_inf / roic_inf, 0.0, 0.85))
    tv = nopat11 * (1.0 - rr_inf) / (r - g_inf)
    pv += tv / ((1.0 + r) ** 10)
    return float(np.clip(pv, 3.0, 45.0))


def _pv_pe_for_cap(cap_years: float, g5: float, ke: float, roic_op: float, us: bool = False) -> float:
    """
    Theoretical P/E when excess-return growth `g5` persists for `T = cap_years` (0..20y,
    fractional interpolation allowed) followed by a 5Y linear fade to `g_inf` and `r_inf`.
    """
    g_inf = 0.040 if us else 0.080
    ke_eff = max(ke, g_inf + 0.025)
    r5 = float(np.clip(roic_op if np.isfinite(roic_op) and roic_op > 0.05 else ke_eff + 0.05, 0.09, 0.48))
    r_inf = float(np.clip(0.60 * r5 + 0.40 * ke_eff, ke_eff + 0.01, 0.28))

    def _pe_int(t_full: int) -> float:
        e = 1.0
        pv = 0.0
        for t in range(1, t_full + 1):
            e *= (1.0 + g5)
            rr = float(np.clip(max(g5, 0.0) / r5, 0.0, 0.92))
            pv += e * (1.0 - rr) / ((1.0 + ke_eff) ** t)
        for k in range(1, 6):
            t = t_full + k
            frac = k / 5.0
            gt = g5 + (g_inf - g5) * frac
            rt = r5 + (r_inf - r5) * frac
            e *= (1.0 + gt)
            rr = float(np.clip(max(gt, 0.0) / max(rt, 0.08), 0.0, 0.92))
            pv += e * (1.0 - rr) / ((1.0 + ke_eff) ** t)
        e_term = e * (1.0 + g_inf)
        rr_inf = float(np.clip(g_inf / r_inf, 0.0, 0.85))
        tv = e_term * (1.0 - rr_inf) / (ke_eff - g_inf)
        pv += tv / ((1.0 + ke_eff) ** (t_full + 5))
        return float(pv)

    t_c = float(np.clip(cap_years, 0.0, 20.0))
    t0 = int(np.floor(t_c))
    if t0 >= 20 or abs(t_c - t0) < 1e-9:
        return _pe_int(t0)
    frac = t_c - t0
    return (1.0 - frac) * _pe_int(t0) + frac * _pe_int(t0 + 1)


def solve_implied_cap_years(
    spot_pe: float,
    ke: float,
    g_base: float,
    roic_op: float,
    us: bool = False,
) -> float:
    """
    Bisection solver: how many years of Competitive Advantage Period (CAP, 0..20y)
    at `g_base` and `roic_op` today's `spot_pe` prices in before a 5Y fade to `g_inf`.
    Returns NaN when `spot_pe <= 0` or `g_base <= g_inf`.
    """
    g_inf = 0.040 if us else 0.080
    if not (np.isfinite(spot_pe) and spot_pe > 0 and np.isfinite(ke) and np.isfinite(g_base)):
        return np.nan
    if g_base <= g_inf:
        return np.nan
    g_eff = float(np.clip(g_base, g_inf + 0.005, 0.45))
    lo, hi = 0.0, 20.0
    if _pv_pe_for_cap(lo, g_eff, ke, roic_op, us) >= spot_pe:
        return lo
    if _pv_pe_for_cap(hi, g_eff, ke, roic_op, us) <= spot_pe:
        return hi
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        if _pv_pe_for_cap(mid, g_eff, ke, roic_op, us) < spot_pe:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


def compute_incremental_roic(
    a_op,
    a_dep,
    a_fa,
    a_cwip,
    a_book,
    a_borr,
    a_inv,
    tax_eff: float = 0.25,
) -> float:
    """
    3-year Incremental ROIC: (NOPAT_t - NOPAT_{t-3}) / (IC_op_t - IC_op_{t-3}).
    All inputs are PIT-sliced annual Series indexed by period. Returns NaN if <4
    aligned years or ΔIC_op <= 5% of IC_op_{t-3}. Clips result to [-0.50, 1.00].
    """
    import pandas as pd

    if a_op is None or a_book is None:
        return np.nan
    op_s = pd.to_numeric(a_op, errors="coerce").dropna()
    bk_s = pd.to_numeric(a_book, errors="coerce").dropna()
    idx = op_s.index.intersection(bk_s.index).sort_values()
    if len(idx) < 4:
        return np.nan
    dep_s = pd.to_numeric(a_dep, errors="coerce").reindex(idx).fillna(0.0) if a_dep is not None else pd.Series(0.0, index=idx)
    borr_s = pd.to_numeric(a_borr, errors="coerce").reindex(idx).fillna(0.0).clip(lower=0.0) if a_borr is not None else pd.Series(0.0, index=idx)
    inv_s = pd.to_numeric(a_inv, errors="coerce").reindex(idx).fillna(0.0).clip(lower=0.0) if a_inv is not None else pd.Series(0.0, index=idx)
    cwip_s = pd.to_numeric(a_cwip, errors="coerce").reindex(idx).fillna(0.0).clip(lower=0.0) if a_cwip is not None else pd.Series(0.0, index=idx)
    tax = float(np.clip(tax_eff if np.isfinite(tax_eff) else 0.25, 0.15, 0.35))

    i0, i1 = idx[-4], idx[-1]
    nopat0 = (float(op_s.loc[i0]) - float(dep_s.loc[i0])) * (1.0 - tax)
    nopat1 = (float(op_s.loc[i1]) - float(dep_s.loc[i1])) * (1.0 - tax)

    def _ic_op(dt):
        bk = float(bk_s.loc[dt])
        br = float(borr_s.loc[dt])
        iv = float(inv_s.loc[dt])
        cw = float(cwip_s.loc[dt])
        ic_tot = max(bk + br - 0.85 * iv, 0.45 * bk) if bk > 0 else max(bk + br - 0.85 * iv, 0.1)
        return max(ic_tot - cw, 0.45 * ic_tot, 0.1)

    ic0 = _ic_op(i0)
    ic1 = _ic_op(i1)
    d_ic = ic1 - ic0
    if not (np.isfinite(d_ic) and d_ic > 0.05 * ic0):
        return np.nan
    return float(np.clip((nopat1 - nopat0) / d_ic, -0.50, 1.00))
