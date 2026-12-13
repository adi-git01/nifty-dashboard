"""63-Bucket Institutional 5-Pillar Sub-Industry Cycle Pulse Engine (as of 2026-12-02).

Integrates exact parameter specifications from the 5-Member Sector Expert Council:
  - Pillar 1: Forensic Accounting & Capital-Cycle Engine (Non-BFSI 1N + BFSI 1F + Realty/Telecom routing)
  - Pillar 2: Valuation Cycle & Mean-Reversion Engine (VAL_OK + OOS Fallback + Bubble Cap + Cyclical Paradox)
  - Pillar 3: Multi-Timeframe Chart Structure & Technical Breadth Engine (6-State Stage Machine + EB Clusters)
  - Pillar 4: Microstructure & Institutional Flow Engine (Masked Delivery + Calendar-Qtr SHP + Handover_Idx + Sym PEAD + IAS)
  - Pillar 5: Family-Weighted Composite + Live Macro Supply-Demand Modifiers (PIT Macro + Yahoo Finance Enrichment)

Outputs under scratch/sub_industry_pit_store/:
  - sub_industry_5pillar_pulse_2026_12_02.csv
  - sub_industry_5pillar_pulse_2026_12_02.json
"""
from __future__ import annotations

import json
import math
import os
import warnings
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parent) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parent))
from _paths import STORE  # noqa: E402
from _paths import REPO  # noqa: E402
SUB_ALIAS = {
    "Telecom -  Equipment & Accessories": "Telecom - Equipment & Accessories",
    "Auto Components & Equipments": "Auto Components",
}
MFI_SYMBOLS = {
    "CREDITACC", "SPANDANA", "FUSION", "ARMANFIN", "SATIN", "MUTHOOTMF",
    "UJJIVANSFB", "UJJIVAN", "BANDHANBNK", "EQUITASBNK", "SURYODAY", "BHARATFIN",
}
DAIRY_SYMBOLS = {
    "HATSUN", "DODLA", "HERITGFOOD", "PARAGMILK", "VADILALIND", "UMANGDAIRY",
    "PRABHAT", "KWALITY",
}
NON_FERROUS_EXTRA = {"VEDL", "HINDZINC", "GRAVITA"}
DEFENSE_EXTRA = {"MAZDOCK", "SOLARINDS"}
SFB_EXCLUDE_FROM_BANKS = {"BANDHANBNK", "EQUITASBNK", "SURYODAY"}

TARGET_8 = {
    "Banks_Core",
    "MFI_Microfinance",
    "Dairy_Products",
    "Ferrous Metals",
    "Non_Ferrous_Expanded",
    "Chemicals & Petrochemicals",
    "Pharmaceuticals & Biotechnology",
    "Defense_Expanded",
}

BFSI_BUCKETS = {"Banks_Core", "MFI_Microfinance", "Finance", "Insurance"}
REALTY_BUCKETS = {"Realty"}
TELECOM_BUCKETS = {"Telecom - Services"}

# Expert 5 Family Pillar Weights: (F, V, T, Fl)
FAMILY_WEIGHTS = {
    "Credit & Financial Cycles": (0.35, 0.25, 0.20, 0.20),
    "Commodity & Raw-Material Cyclicals": (0.20, 0.25, 0.35, 0.20),
    "Chemicals, Agri & Materials Processing": (0.25, 0.25, 0.30, 0.20),
    "Capex, Infrastructure, Defense & Industrials": (0.35, 0.15, 0.35, 0.15),
    "Autos, Mobility & Transport": (0.30, 0.20, 0.30, 0.20),
    "Pharma, Healthcare & Tech Exports": (0.35, 0.25, 0.20, 0.20),
    "Real Estate & Consumer Discretionary": (0.20, 0.20, 0.35, 0.25),
    "Dairy, Staples, Telecom & Diversified": (0.35, 0.25, 0.25, 0.15),
}


def norm_t(s: Any) -> str:
    return str(s).replace(".NS", "").replace(".BO", "").strip().upper()


def s_med(vals: List[float] | np.ndarray | pd.Series) -> float:
    a = np.asarray(vals, dtype=float)
    a = a[np.isfinite(a)]
    return float(np.median(a)) if len(a) > 0 else np.nan


def s_mean(vals: List[float] | np.ndarray | pd.Series) -> float:
    a = np.asarray(vals, dtype=float)
    a = a[np.isfinite(a)]
    return float(np.mean(a)) if len(a) > 0 else np.nan


def clip(v: float, lo: float, hi: float) -> float:
    if not np.isfinite(v):
        return np.nan
    return float(max(lo, min(hi, v)))


def pct_rank_series(s: pd.Series, higher_is_better: bool = True, neutral: float = 50.0) -> pd.Series:
    valid = s.replace([np.inf, -np.inf], np.nan)
    if valid.notna().sum() < 3:
        return pd.Series(neutral, index=s.index)
    r = valid.rank(pct=True, method="average") * 100.0
    if not higher_is_better:
        r = 100.0 - r
    return r.fillna(neutral)


def load_fundamentals_merged() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load and merge annual/ext_annual (preferring consolidated) and quarterly/ext_quarterly."""
    fa1 = pd.read_csv(os.path.join(REPO, "fundamentals_annual.csv"))
    fa2 = pd.read_csv(os.path.join(REPO, "fundamentals_ext_annual.csv"))
    fa = pd.concat([fa1, fa2], ignore_index=True)
    fa["sym"] = fa["ticker"].map(norm_t)
    fa["basis_prio"] = np.where(fa["basis"].fillna("").str.lower() == "consolidated", 0, 1)
    fa = fa.sort_values(["sym", "field", "period", "basis_prio"]).drop_duplicates(
        subset=["sym", "field", "period"], keep="first"
    )
    fa["value"] = pd.to_numeric(fa["value"], errors="coerce")

    fq1 = pd.read_csv(os.path.join(REPO, "fundamentals_quarterly.csv"))
    fq2 = pd.read_csv(os.path.join(REPO, "fundamentals_ext_quarterly.csv"))
    fq = pd.concat([fq1, fq2], ignore_index=True)
    fq["sym"] = fq["ticker"].map(norm_t)
    fq = fq.drop_duplicates(subset=["sym", "field", "period"], keep="first")
    fq["value"] = pd.to_numeric(fq["value"], errors="coerce")
    return fa, fq


def build_stock_fundamental_table(fa: pd.DataFrame, fq: pd.DataFrame) -> pd.DataFrame:
    """Compute stock-level forensic Pillar 1 + Pillar 2 + Pillar 4 SHP features."""
    # Split annual into semi-annual BS, FY annual, and PIT mcap
    fa_bs_fields = {"cwip", "fixed_assets", "borrowings", "deposits", "eq_cap", "reserves", "investments", "total_liab"}
    fa_fy_fields = {"cfo", "cfi", "cff", "ccc_days", "inventory_days", "debtor_days", "payable_days", "wc_days", "roce", "roe", "dep", "sales", "op", "np", "pbt"}
    fa_pit_fields = {"mcap_cr", "price_scr"}

    # Pivot helper per ticker
    fa_bs = fa[fa["field"].isin(fa_bs_fields) & fa["period"].str.endswith(("-03-31", "-09-30"))]
    fa_fy = fa[fa["field"].isin(fa_fy_fields) & fa["period"].str.endswith("-03-31")]
    fa_pit = fa[fa["field"].isin(fa_pit_fields)]

    # Calendar quarter-ends ONLY for FQ (eliminates SEBI Reg 31 mid-quarter rows 2026-10-31, 2026-11-30)
    fq_cal = fq[fq["period"].str.endswith(("-03-31", "-06-30", "-09-30", "-12-31"))].copy()

    # Fast nested dict builder: d[sym][field] -> sorted list of (period, val)
    def to_nested(df: pd.DataFrame) -> Dict[str, Dict[str, List[Tuple[str, float]]]]:
        out: Dict[str, Dict[str, List[Tuple[str, float]]]] = {}
        df_s = df.dropna(subset=["value"]).sort_values(["sym", "field", "period"])
        for (sym, fld), grp in df_s.groupby(["sym", "field"], sort=False):
            out.setdefault(sym, {})[fld] = list(zip(grp["period"].values, grp["value"].values.astype(float)))
        return out

    d_bs = to_nested(fa_bs)
    d_fy = to_nested(fa_fy)
    d_pit = to_nested(fa_pit)
    d_q = to_nested(fq_cal)

    all_syms = sorted(set(d_bs) | set(d_fy) | set(d_q) | set(d_pit))
    rows = []

    def get_val(series: List[Tuple[str, float]] | None, idx: int = -1) -> float:
        if not series or abs(idx) > len(series):
            return np.nan
        return float(series[idx][1])

    def get_by_period(series: List[Tuple[str, float]] | None, period: str) -> float:
        if not series:
            return np.nan
        for p, v in series:
            if p == period:
                return float(v)
        return np.nan

    def prev_year_period(p: str) -> str:
        return f"{int(p[:4]) - 1}{p[4:]}"

    for sym in all_syms:
        bs = d_bs.get(sym, {})
        fy = d_fy.get(sym, {})
        pit = d_pit.get(sym, {})
        q = d_q.get(sym, {})

        mcap_cr = get_val(pit.get("mcap_cr"), -1)
        price_scr = get_val(pit.get("price_scr"), -1)

        # Quarterly P&L series
        q_sales = q.get("sales", [])
        q_op = q.get("op", [])
        q_opm = q.get("opm", [])
        q_np = q.get("np", [])
        q_int = q.get("interest", [])
        q_oi = q.get("other_income", [])
        q_gnpa = q.get("gnpa", [])
        q_nnpa = q.get("nnpa", [])
        q_cet1 = q.get("cet1", [])

        # Latest OPM & 12Q rank
        opm_now = get_val(q_opm, -1)
        opm_q1 = get_val(q_opm, -2)
        opm_yoy = np.nan
        opm_qoq = opm_now - opm_q1 if np.isfinite(opm_now) and np.isfinite(opm_q1) else np.nan
        opm_rank_12q = np.nan
        if len(q_opm) >= 5:
            p_now = q_opm[-1][0]
            v_y1 = get_by_period(q_opm, prev_year_period(p_now))
            if np.isfinite(v_y1):
                opm_yoy = opm_now - v_y1
            last12 = [v for _, v in q_opm[-12:]]
            if len(last12) >= 6:
                opm_rank_12q = float(np.mean(np.array(last12) <= opm_now) * 100.0)

        # Sales YoY, Sales Accel, Operating Leverage Spread, TTM sums
        sales_yoy = np.nan
        sales_accel = np.nan
        op_yoy = np.nan
        oplev_spread = np.nan
        ttm_sales = sum(v for _, v in q_sales[-4:]) if len(q_sales) >= 4 else get_val(fy.get("sales"), -1)
        ttm_op = sum(v for _, v in q_op[-4:]) if len(q_op) >= 4 else get_val(fy.get("op"), -1)
        ttm_np = sum(v for _, v in q_np[-4:]) if len(q_np) >= 4 else get_val(fy.get("np"), -1)
        ttm_int = sum(v for _, v in q_int[-4:]) if len(q_int) >= 4 else np.nan
        ttm_oi = sum(v for _, v in q_oi[-4:]) if len(q_oi) >= 4 else np.nan
        ttm_sales_prev = sum(v for _, v in q_sales[-8:-4]) if len(q_sales) >= 8 else np.nan
        ttm_op_prev = sum(v for _, v in q_op[-8:-4]) if len(q_op) >= 8 else np.nan

        if len(q_sales) >= 5:
            p_now = q_sales[-1][0]
            s_now = q_sales[-1][1]
            s_y1 = get_by_period(q_sales, prev_year_period(p_now))
            if np.isfinite(s_y1) and abs(s_y1) > 1.0:
                sales_yoy = (s_now / s_y1 - 1.0) * 100.0
            if len(q_sales) >= 7:
                p_prev2 = q_sales[-3][0]
                s_p2 = q_sales[-3][1]
                s_p2_y1 = get_by_period(q_sales, prev_year_period(p_prev2))
                if np.isfinite(s_p2_y1) and abs(s_p2_y1) > 1.0 and np.isfinite(sales_yoy):
                    sales_yoy_p2 = (s_p2 / s_p2_y1 - 1.0) * 100.0
                    sales_accel = sales_yoy - sales_yoy_p2
        if np.isfinite(ttm_op) and np.isfinite(ttm_op_prev) and ttm_op_prev > 1.0:
            op_yoy = (ttm_op / ttm_op_prev - 1.0) * 100.0
            if np.isfinite(sales_yoy):
                oplev_spread = clip(op_yoy - sales_yoy, -150.0, 150.0)

        # Other Income / PBT Forensic Ratio
        oi_to_pbt = np.nan
        pbt_fy = get_val(fy.get("pbt"), -1)
        if np.isfinite(ttm_oi) and np.isfinite(pbt_fy) and pbt_fy > 1.0:
            oi_to_pbt = clip((ttm_oi / pbt_fy) * 100.0, -50.0, 200.0)

        # Semi-Annual BS Capital Cycle
        cwip_s = bs.get("cwip", [])
        fa_s = bs.get("fixed_assets", [])
        bor_s = bs.get("borrowings", [])
        dep_s = bs.get("deposits", [])
        eq_s = bs.get("eq_cap", [])
        res_s = bs.get("reserves", [])
        tl_s = bs.get("total_liab", [])

        cwip_now = get_val(cwip_s, -1)
        fa_now = get_val(fa_s, -1)
        bor_now = get_val(bor_s, -1)
        dep_now = get_val(dep_s, -1)
        eq_now = get_val(eq_s, -1)
        res_now = get_val(res_s, -1)
        tl_now = get_val(tl_s, -1)
        nw_now = (eq_now + res_now) if (np.isfinite(eq_now) and np.isfinite(res_now)) else np.nan
        gb_now = (fa_now + (cwip_now if np.isfinite(cwip_now) else 0.0)) if np.isfinite(fa_now) else np.nan

        cwip_ratio = np.nan
        dcwip_yoy_pp = np.nan
        comm_pulse = 0.0
        org_capex_dep = np.nan
        dfat_yoy = np.nan
        bor_yoy_pct = np.nan
        asset_dep_gap = np.nan

        if np.isfinite(gb_now) and gb_now > 1.0 and np.isfinite(cwip_now):
            cwip_ratio = (cwip_now / gb_now) * 100.0

        if len(fa_s) >= 2:
            # Prefer YoY Mar-to-Mar for annual capex/FAT, AND latest Sep-to-Mar (or Mar-to-Mar) for live CWIP commissioning pulse!
            fa_mar = [(p, v) for p, v in fa_s if p.endswith("-03-31")]
            cwip_mar = [(p, v) for p, v in cwip_s if p.endswith("-03-31")]
            # Live CWIP commissioning check: compare latest BS (e.g. 2026-09-30) against prior BS (2026-03-31) OR Mar-to-Mar
            p_prev_bs = fa_s[-2][0]
            fa_prev = fa_s[-2][1]
            cwip_prev = get_by_period(cwip_s, p_prev_bs)
            if np.isfinite(fa_prev) and fa_prev > 1.0:
                fa_chg_live = (fa_now / fa_prev - 1.0) * 100.0
                cwip_chg_live = ((cwip_now / cwip_prev - 1.0) * 100.0) if (np.isfinite(cwip_now) and np.isfinite(cwip_prev) and cwip_prev > 1.0) else np.nan
                if np.isfinite(cwip_prev):
                    gb_prev = fa_prev + cwip_prev
                    if gb_prev > 1.0 and np.isfinite(cwip_ratio):
                        dcwip_yoy_pp = cwip_ratio - (cwip_prev / gb_prev) * 100.0
                if fa_chg_live >= 8.0 and (np.isfinite(cwip_chg_live) and cwip_chg_live <= -12.0):
                    comm_pulse = 1.0
            # Full-year FY Mar-to-Mar for OrgCapex/Dep and ΔFAT_YoY (matches annual dep!)
            if len(fa_mar) >= 2:
                fa_m0, fa_m1 = fa_mar[-1][1], fa_mar[-2][1]
                cw_m0 = get_by_period(cwip_mar, fa_mar[-1][0])
                cw_m1 = get_by_period(cwip_mar, fa_mar[-2][0])
                if np.isfinite(fa_m1) and fa_m1 > 1.0:
                    fa_yoy_m = (fa_m0 / fa_m1 - 1.0) * 100.0
                    cw_yoy_m = ((cw_m0 / cw_m1 - 1.0) * 100.0) if (np.isfinite(cw_m0) and np.isfinite(cw_m1) and cw_m1 > 1.0) else np.nan
                    if fa_yoy_m >= 15.0 and (np.isfinite(cw_yoy_m) and cw_yoy_m <= -10.0):
                        comm_pulse = 1.0
                    dep_fy = get_val(fy.get("dep"), -1)
                    if np.isfinite(dep_fy) and dep_fy > 0.5:
                        dcw = (cw_m0 - cw_m1) if (np.isfinite(cw_m0) and np.isfinite(cw_m1)) else 0.0
                        org_capex = (fa_m0 - fa_m1) + dcw + dep_fy
                        org_capex_dep = clip(org_capex / dep_fy, -5.0, 15.0)
                    gb_m0 = fa_m0 + (cw_m0 if np.isfinite(cw_m0) else 0.0)
                    gb_m1 = fa_m1 + (cw_m1 if np.isfinite(cw_m1) else 0.0)
                    if np.isfinite(ttm_sales) and np.isfinite(ttm_sales_prev) and gb_m0 > 1.0 and gb_m1 > 1.0:
                        dfat_yoy = (ttm_sales / gb_m0) - (ttm_sales_prev / gb_m1)

        if len(bor_s) >= 2:
            bor_mar = [(p, v) for p, v in bor_s if p.endswith("-03-31")]
            if len(bor_mar) >= 2 and bor_mar[-2][1] > 1.0:
                bor_yoy_pct = clip((bor_now / bor_mar[-2][1] - 1.0) * 100.0, -90.0, 300.0)
            elif bor_s[-2][1] > 1.0 and np.isfinite(bor_now):
                bor_yoy_pct = clip((bor_now / bor_s[-2][1] - 1.0) * 100.0, -90.0, 300.0)

        if len(tl_s) >= 2 and len(dep_s) >= 2:
            tl_mar = [(p, v) for p, v in tl_s if p.endswith("-03-31")]
            dep_mar = [(p, v) for p, v in dep_s if p.endswith("-03-31")]
            if len(tl_mar) >= 2 and len(dep_mar) >= 2 and tl_mar[-2][1] > 1.0 and dep_mar[-2][1] > 1.0:
                asset_dep_gap = ((tl_mar[-1][1] / tl_mar[-2][1] - 1.0) - (dep_mar[-1][1] / dep_mar[-2][1] - 1.0)) * 100.0

        # Working Capital, Cash Forensics, Dickinson, ROCE_TTM
        cfo_s = fy.get("cfo", [])
        cfi_s = fy.get("cfi", [])
        op_fy_s = fy.get("op", [])
        np_fy_s = fy.get("np", [])
        dep_fy_s = fy.get("dep", [])
        inv_s = fy.get("inventory_days", [])
        ccc_s = fy.get("ccc_days", [])
        deb_s = fy.get("debtor_days", [])

        cfo_1y = get_val(cfo_s, -1)
        cfo_y1 = get_val(cfo_s, -2)
        cfi_1y = get_val(cfi_s, -1)
        op_1y = get_val(op_fy_s, -1)
        np_1y = get_val(np_fy_s, -1)
        dep_1y = get_val(dep_fy_s, -1)

        ccr_1y = clip(cfo_1y / op_1y, -2.0, 3.0) if (np.isfinite(cfo_1y) and np.isfinite(op_1y) and op_1y > 1.0) else np.nan
        ccr_3y = np.nan
        if len(cfo_s) >= 3 and len(op_fy_s) >= 3:
            s_cfo3 = sum(v for _, v in cfo_s[-3:])
            s_op3 = sum(v for _, v in op_fy_s[-3:])
            if s_op3 > 3.0:
                ccr_3y = clip(s_cfo3 / s_op3, -2.0, 3.0)

        sloan_accrual = np.nan
        if np.isfinite(np_1y) and np.isfinite(cfo_1y) and np.isfinite(tl_now) and tl_now > 1.0:
            sloan_accrual = clip(((np_1y - cfo_1y) / tl_now) * 100.0, -50.0, 50.0)

        dickinson_gm = 1.0 if (np.isfinite(cfo_1y) and np.isfinite(cfi_1y) and cfo_1y > 0 and cfi_1y < 0) else (
            0.0 if (np.isfinite(cfo_1y) and np.isfinite(cfi_1y)) else np.nan
        )

        dinv_yoy = (inv_s[-1][1] - inv_s[-2][1]) if len(inv_s) >= 2 else np.nan
        dccc_yoy = (ccc_s[-1][1] - ccc_s[-2][1]) if len(ccc_s) >= 2 else np.nan
        ddeb_yoy = (deb_s[-1][1] - deb_s[-2][1]) if len(deb_s) >= 2 else np.nan

        cfo_mcap_pct = clip((cfo_1y / mcap_cr) * 100.0, -50.0, 50.0) if (np.isfinite(cfo_1y) and np.isfinite(mcap_cr) and mcap_cr > 10.0) else np.nan
        cfo_yoy_pos = 1.0 if (np.isfinite(cfo_1y) and np.isfinite(cfo_y1) and cfo_1y > cfo_y1 and cfo_1y > 0) else (
            0.0 if (np.isfinite(cfo_1y) and np.isfinite(cfo_y1)) else np.nan
        )

        debt_to_op = clip(bor_now / ttm_op, -5.0, 20.0) if (np.isfinite(bor_now) and np.isfinite(ttm_op) and ttm_op > 1.0) else np.nan
        d_debt_to_op = np.nan
        if np.isfinite(debt_to_op) and len(bor_s) >= 2 and np.isfinite(ttm_op_prev) and ttm_op_prev > 1.0:
            bor_mar = [(p, v) for p, v in bor_s if p.endswith("-03-31")]
            bor_y1 = bor_mar[-2][1] if len(bor_mar) >= 2 else bor_s[-2][1]
            if np.isfinite(bor_y1):
                d_debt_to_op = clip(debt_to_op - (bor_y1 / ttm_op_prev), -10.0, 10.0)

        # Live ROCE_TTM & delta
        roce_ttm = np.nan
        droce_ttm = np.nan
        if np.isfinite(ttm_op) and np.isfinite(dep_1y) and np.isfinite(nw_now) and np.isfinite(bor_now):
            ce_now = nw_now + bor_now
            if ce_now > 5.0:
                roce_ttm = clip(((ttm_op - dep_1y) / ce_now) * 100.0, -50.0, 100.0)
                roce_fy_prev = get_val(fy.get("roce"), -2)
                if np.isfinite(roce_fy_prev):
                    droce_ttm = clip(roce_ttm - roce_fy_prev, -40.0, 40.0)
        if not np.isfinite(roce_ttm):
            roce_ttm = get_val(fy.get("roce"), -1)
            r_prev = get_val(fy.get("roce"), -2)
            if np.isfinite(roce_ttm) and np.isfinite(r_prev):
                droce_ttm = clip(roce_ttm - r_prev, -40.0, 40.0)

        # BFSI Engine 1F metrics
        nii_yoy = np.nan
        nim_proxy = np.nan
        dnim_yoy_bps = np.nan
        roa_ttm = np.nan
        roe_ttm = np.nan
        gnpa_now = get_val(q_gnpa, -1)
        dgnpa_yoy = np.nan
        dnnpa_qoq = np.nan
        pcr_now = np.nan
        cet1_now = get_val(q_cet1, -1)

        if len(q_sales) >= 5 and len(q_int) >= 5:
            q_int_map = dict(q_int)
            p_now = q_sales[-1][0]
            p_y1 = prev_year_period(p_now)
            if p_now in q_int_map and p_y1 in q_int_map:
                nii_now = q_sales[-1][1] - q_int_map[p_now]
                s_y1 = get_by_period(q_sales, p_y1)
                if np.isfinite(s_y1):
                    nii_y1 = s_y1 - q_int_map[p_y1]
                    if nii_y1 > 1.0:
                        nii_yoy = clip((nii_now / nii_y1 - 1.0) * 100.0, -60.0, 150.0)
                    if np.isfinite(tl_now) and tl_now > 10.0:
                        nim_proxy = clip((4.0 * nii_now / tl_now) * 100.0, 0.0, 25.0)
                        tl_mar = [(p, v) for p, v in tl_s if p.endswith("-03-31")]
                        tl_y1 = tl_mar[-2][1] if len(tl_mar) >= 2 else (tl_s[-2][1] if len(tl_s) >= 2 else np.nan)
                        if np.isfinite(tl_y1) and tl_y1 > 10.0:
                            dnim_yoy_bps = clip((nim_proxy - (4.0 * nii_y1 / tl_y1) * 100.0) * 100.0, -500.0, 500.0)

        if np.isfinite(ttm_np) and np.isfinite(tl_now) and tl_now > 10.0:
            roa_ttm = clip((ttm_np / tl_now) * 100.0, -10.0, 20.0)
        if np.isfinite(ttm_np) and np.isfinite(nw_now) and nw_now > 5.0:
            roe_ttm = clip((ttm_np / nw_now) * 100.0, -60.0, 80.0)

        if len(q_gnpa) >= 5:
            g_y1 = get_by_period(q_gnpa, prev_year_period(q_gnpa[-1][0]))
            if np.isfinite(g_y1):
                dgnpa_yoy = gnpa_now - g_y1
        if len(q_nnpa) >= 2:
            dnnpa_qoq = q_nnpa[-1][1] - q_nnpa[-2][1]
        nnpa_now = get_val(q_nnpa, -1)
        if np.isfinite(gnpa_now) and gnpa_now > 0.05 and np.isfinite(nnpa_now):
            pcr_now = clip((1.0 - nnpa_now / gnpa_now) * 100.0, 0.0, 100.0)

        # Pillar 2 Valuation Fundamental Ratios
        ev_cr = (mcap_cr + (bor_now if np.isfinite(bor_now) else 0.0)) if np.isfinite(mcap_cr) else np.nan
        pe_ttm = clip(mcap_cr / ttm_np, 0.0, 300.0) if (np.isfinite(mcap_cr) and np.isfinite(ttm_np) and ttm_np > 0.5) else np.nan
        loss_maker = 1.0 if (np.isfinite(ttm_np) and ttm_np <= 0.0) else 0.0
        pb_now = clip(mcap_cr / nw_now, 0.05, 60.0) if (np.isfinite(mcap_cr) and np.isfinite(nw_now) and nw_now > 1.0) else np.nan
        pb_roe_gap = np.nan
        if np.isfinite(pb_now) and np.isfinite(roe_ttm):
            implied_roe = (0.06 + 0.065 * pb_now) * 100.0
            pb_roe_gap = clip(implied_roe - roe_ttm, -60.0, 150.0)

        ev_op5y = np.nan
        if np.isfinite(ev_cr) and len(op_fy_s) >= 3:
            mean_op5 = float(np.mean([v for _, v in op_fy_s[-5:]]))
            if mean_op5 > 1.0:
                ev_op5y = clip(ev_cr / mean_op5, 0.5, 150.0)
        ev_gb = clip(ev_cr / gb_now, 0.1, 40.0) if (np.isfinite(ev_cr) and np.isfinite(gb_now) and gb_now > 1.0) else np.nan

        # Pillar 4 Calendar-Quarter SHP & Handover_Idx
        fii_s = q.get("fii", [])
        dii_s = q.get("dii", [])
        prom_s = q.get("promoters", [])
        hold_s = q.get("holders", [])

        dinst_2q = np.nan
        prom_sig = np.nan
        handover_idx = np.nan
        dhold_2q_pct = np.nan

        # Align institutional sum = fii + dii on common calendar quarters
        fii_m = dict(fii_s)
        dii_m = dict(dii_s)
        inst_periods = sorted(set(fii_m) | set(dii_m))
        if len(inst_periods) >= 3:
            p0, p2 = inst_periods[-1], inst_periods[-3]
            i0 = fii_m.get(p0, 0.0) + dii_m.get(p0, 0.0)
            i2 = fii_m.get(p2, 0.0) + dii_m.get(p2, 0.0)
            dinst_2q = clip(i0 - i2, -30.0, 30.0)

        if len(prom_s) >= 3:
            pr0, pr2 = prom_s[-1][1], prom_s[-3][1]
            # MPS-exempt: ignore forced sell-down from >75% toward 75%
            if pr2 > 74.9 and pr0 >= 73.5 and pr0 < pr2:
                prom_sig = 0.0
            else:
                prom_sig = clip(pr0 - pr2, -30.0, 30.0)

        if len(hold_s) >= 3 and hold_s[-1][1] > 10 and hold_s[-3][1] > 10:
            ln_h = math.log(hold_s[-1][1] / hold_s[-3][1])
            dhold_2q_pct = (hold_s[-1][1] / hold_s[-3][1] - 1.0) * 100.0
            inst_prom_chg = (dinst_2q if np.isfinite(dinst_2q) else 0.0) + (prom_sig if np.isfinite(prom_sig) else 0.0)
            handover_idx = clip(ln_h * max(0.0, -inst_prom_chg), 0.0, 20.0)

        rows.append({
            "sym": sym, "mcap_cr": mcap_cr, "price_scr": price_scr, "nw_now": nw_now,
            "opm_now": opm_now, "opm_yoy": opm_yoy, "opm_qoq": opm_qoq, "opm_rank_12q": opm_rank_12q,
            "sales_yoy": sales_yoy, "sales_accel": sales_accel, "op_yoy": op_yoy, "oplev_spread": oplev_spread,
            "oi_to_pbt": oi_to_pbt, "cwip_ratio": cwip_ratio, "dcwip_yoy_pp": dcwip_yoy_pp,
            "comm_pulse": comm_pulse, "org_capex_dep": org_capex_dep, "dfat_yoy": dfat_yoy,
            "bor_yoy_pct": bor_yoy_pct, "asset_dep_gap": asset_dep_gap,
            "ccr_1y": ccr_1y, "ccr_3y": ccr_3y, "sloan_accrual": sloan_accrual, "dickinson_gm": dickinson_gm,
            "dinv_yoy": dinv_yoy, "dccc_yoy": dccc_yoy, "ddeb_yoy": ddeb_yoy,
            "cfo_mcap_pct": cfo_mcap_pct, "cfo_yoy_pos": cfo_yoy_pos,
            "debt_to_op": debt_to_op, "d_debt_to_op": d_debt_to_op,
            "roce_ttm": roce_ttm, "droce_ttm": droce_ttm,
            "nii_yoy": nii_yoy, "nim_proxy": nim_proxy, "dnim_yoy_bps": dnim_yoy_bps,
            "roa_ttm": roa_ttm, "roe_ttm": roe_ttm,
            "gnpa_now": gnpa_now, "dgnpa_yoy": dgnpa_yoy, "dnnpa_qoq": dnnpa_qoq, "pcr_now": pcr_now, "cet1_now": cet1_now,
            "pe_ttm": pe_ttm, "loss_maker": loss_maker, "pb_now": pb_now, "pb_roe_gap": pb_roe_gap,
            "ev_op5y": ev_op5y, "ev_gb": ev_gb,
            "dinst_2q": dinst_2q, "prom_sig": prom_sig, "handover_idx": handover_idx, "dhold_2q_pct": dhold_2q_pct,
        })
    return pd.DataFrame(rows).set_index("sym")


def compute_pb_z6y(fa: pd.DataFrame) -> Dict[str, float]:
    """Compute stock-level 6-year P/B Z-score using monthly_prices.csv + historical equity+reserves."""
    mp_path = os.path.join(REPO, "monthly_prices.csv")
    if not os.path.exists(mp_path):
        return {}
    mp = pd.read_csv(mp_path)
    mp["sym"] = mp["ticker"].map(norm_t)
    mp["date"] = pd.to_datetime(mp["date"])
    mp["close"] = pd.to_numeric(mp["close"], errors="coerce")
    mp = mp.dropna(subset=["close"]).sort_values(["sym", "date"])

    # Historical Net Worth (eq_cap + reserves) per sym & period
    nw_df = fa[fa["field"].isin(["eq_cap", "reserves"]) & fa["period"].str.endswith(("-03-31", "-09-30"))].pivot_table(
        index=["sym", "period"], columns="field", values="value", aggfunc="first"
    ).reset_index()
    if "eq_cap" not in nw_df.columns or "reserves" not in nw_df.columns:
        return {}
    nw_df["nw"] = nw_df["eq_cap"].fillna(0.0) + nw_df["reserves"].fillna(0.0)
    nw_df["date"] = pd.to_datetime(nw_df["period"])
    nw_df = nw_df[nw_df["nw"] > 1.0].sort_values(["sym", "date"])

    # Latest mcap_cr & price_scr to infer current shares scaling (constant-share approx over 6Y; exact on latest)
    pit_mcap = fa[fa["field"] == "mcap_cr"].sort_values("period").drop_duplicates("sym", keep="last").set_index("sym")["value"].to_dict()

    out = {}
    nw_groups = {k: g[["date", "nw"]].values for k, g in nw_df.groupby("sym", sort=False)}
    for sym, grp in mp.groupby("sym", sort=False):
        if sym not in nw_groups or sym not in pit_mcap or len(grp) < 24:
            continue
        mcap_now = float(pit_mcap[sym])
        p_now = float(grp["close"].iloc[-1])
        if not np.isfinite(mcap_now) or mcap_now <= 1.0 or p_now <= 0:
            continue
        nwg = nw_groups[sym]
        nw_dates = nwg[:, 0]
        nw_vals = nwg[:, 1].astype(float)
        # Match each monthly price to latest prior net worth
        m_dates = grp["date"].values
        m_px = grp["close"].values.astype(float)
        idx = np.searchsorted(nw_dates, m_dates, side="right") - 1
        valid = idx >= 0
        if valid.sum() < 24:
            continue
        est_mcap = mcap_now * (m_px[valid] / p_now)
        pb_hist = est_mcap / nw_vals[idx[valid]]
        pb_hist = pb_hist[np.isfinite(pb_hist) & (pb_hist > 0.05) & (pb_hist < 80.0)]
        if len(pb_hist) < 24:
            continue
        # Log P/B Z-score (much cleaner for right-skewed Indian multiples)
        lpb = np.log(pb_hist)
        sd = float(np.std(lpb, ddof=1))
        if sd > 1e-4:
            out[sym] = clip((lpb[-1] - float(np.mean(lpb))) / sd, -3.5, 3.5)
    return out


def compute_macro_modifiers() -> Tuple[Dict[str, Any], Dict[str, Tuple[float, str]]]:
    """Compute live macro dashboard snapshot and per-bucket P5 Macro Supply-Demand Modifiers (-10 to +10)."""
    macro = pd.read_parquet(os.path.join(STORE, "pit_macro_daily_2016_2026.parquet")).sort_values("date")
    yf_m = pd.read_parquet(os.path.join(STORE, "yf_macro_enrichment.parquet")).sort_index()
    with open(os.path.join(STORE, "yf_macro_enrichment_summary.json")) as f:
        yf_sum = json.load(f)

    last = macro.iloc[-1]
    prev63 = macro.iloc[-64] if len(macro) > 64 else macro.iloc[0]

    def chg63(col: str) -> float:
        v1 = float(last[col]) if pd.notna(last[col]) else np.nan
        v0 = float(prev63[col]) if pd.notna(prev63[col]) else np.nan
        return (v1 / v0 - 1.0) * 100.0 if (np.isfinite(v1) and np.isfinite(v0) and abs(v0) > 1e-6) else np.nan

    snap = {
        "as_of": str(last["date"])[:10],
        "fx_inr_usd": round(float(last["fx_inr_usd"]), 2),
        "fx_63d_pct": round(chg63("fx_inr_usd"), 2),
        "brent_usd": round(float(last["cmd_brent_usd"]), 2),
        "brent_63d_pct": round(chg63("cmd_brent_usd"), 2),
        "copper_fut": round(float(last["cmd_copper_fut"]), 3),
        "copper_63d_pct": round(chg63("cmd_copper_fut"), 2),
        "natgas_usd": round(float(last["cmd_natgas_usd"]), 2),
        "us_10y_pct": round(float(last["us_10y_yield"]), 2),
        "india_10y_pct": round(float(last["india_10y_gsec"]), 2),
        "india_short_pct": round(float(last["india_short_rate"]), 2),
        "india_term_spread_pp": round(float(last["india_term_spread"]), 2),
        "fred_iron_ore_usd": round(float(last["fred_iron_ore_usd"]), 2),
        "fred_alum_usd": round(float(last["fred_alum_usd"]), 1),
        "nifty_pe": round(float(last["nifty_pe"]), 2),
        "smallcap_pe": round(float(last["smallcap_pe"]), 2),
        "fii_idx_long_pct": round(float(last["fii_idx_long_pct"]), 1),
        "yf_hrc_63d": yf_sum.get("yf_hrc_steel", {}).get("ret_63d_pct", 0.0),
        "yf_slx_63d": yf_sum.get("yf_steel_etf", {}).get("ret_63d_pct", 0.0),
        "yf_silver_63d": yf_sum.get("yf_silver_fut", {}).get("ret_63d_pct", 0.0),
        "yf_alum_63d": yf_sum.get("yf_alum_fut", {}).get("ret_63d_pct", 0.0),
        "yf_corn_63d": yf_sum.get("yf_corn_fut", {}).get("ret_63d_pct", 0.0),
        "yf_milk_63d": yf_sum.get("yf_milk_fut", {}).get("ret_63d_pct", 0.0),
        "yf_xbi_252d": yf_sum.get("yf_us_biotech", {}).get("ret_252d_pct", 0.0),
        "yf_xbi_p5y": yf_sum.get("yf_us_biotech", {}).get("pct_rank_5y", 50.0),
        "yf_igv_63d": yf_sum.get("yf_us_software", {}).get("ret_63d_pct", 0.0),
        "yf_fxi_63d": yf_sum.get("yf_china_fxi", {}).get("ret_63d_pct", 0.0),
        "yf_bdry_63d": yf_sum.get("yf_shipping", {}).get("ret_63d_pct", 0.0),
        "yf_soxx_63d": yf_sum.get("yf_semis_sox", {}).get("ret_63d_pct", 0.0),
        "yf_ita_252d": yf_sum.get("yf_global_def", {}).get("ret_252d_pct", 0.0),
        "yf_india_vix": yf_sum.get("yf_india_vix", {}).get("last_val", 15.0),
        "yf_us_vix": yf_sum.get("yf_us_vix", {}).get("last_val", 20.0),
    }

    # Explicit causal macro modifier (-10 to +10) per sub-industry based on live commodity/rate/FX transmission
    mods: Dict[str, Tuple[float, str]] = {}
    brent = snap["brent_usd"]
    brent63 = snap["brent_63d_pct"]
    inr63 = snap["fx_63d_pct"]
    spread = snap["india_term_spread_pp"]
    us10y = snap["us_10y_pct"]

    # Steep yield curve (+1.69%) supports Banks NIM/carry; high 10Y (7.38%) squeezes rate-sensitive Realty/NBFC
    mods["Banks_Core"] = (4.5 if spread >= 1.2 else 0.0, f"Steep India curve (+{spread:.2f}pp) aids bank carry/NIM")
    mods["MFI_Microfinance"] = (-2.0 if snap["india_10y_pct"] >= 7.2 else 1.5, f"Elevated India 10Y ({snap['india_10y_pct']:.2f}%) keeps MFI CoF sticky")
    mods["Finance"] = (-1.5 if snap["india_10y_pct"] >= 7.2 else 1.5, f"India 10Y {snap['india_10y_pct']:.2f}% caps NBFC CoF relief")
    mods["Insurance"] = (2.5, f"Higher yields ({snap['india_10y_pct']:.2f}%) aid investment float")

    # Commodity & Metals
    mods["Non_Ferrous_Expanded"] = (-7.5, f"Silver {snap['yf_silver_63d']:+.1f}% & Alum {snap['yf_alum_63d']:+.1f}% 63d crash; China FXI {snap['yf_fxi_63d']:+.1f}%")
    mods["Non - Ferrous Metals"] = (-7.0, f"Alum {snap['yf_alum_63d']:+.1f}% 63d crash; China FXI {snap['yf_fxi_63d']:+.1f}%")
    mods["Ferrous Metals"] = (-4.0, f"Global Steel SLX {snap['yf_slx_63d']:+.1f}% & China FXI {snap['yf_fxi_63d']:+.1f}% dumping risk (US HRC tariff outlier)")
    mods["Oil"] = (5.0 if brent >= 85 else 0.0, f"Brent ${brent:.1f} ({brent63:+.1f}% 63d) boosts upstream realizations")
    mods["Petroleum Products"] = (-3.5 if brent >= 90 else 1.0, f"Brent ${brent:.1f} squeezes OMC marketing margins")
    mods["Gas"] = (-2.0, f"High Brent ${brent:.1f} lifts LNG/APM feedstock pressure")
    mods["Consumable Fuels"] = (2.5, f"Energy spike (Brent ${brent:.1f}) supports thermal/coal parity")

    # Chemicals / Agri / Construction Materials
    mods["Chemicals & Petrochemicals"] = (-5.5, f"Brent ${brent:.1f} input shock + China FXI {snap['yf_fxi_63d']:+.1f}% dumping")
    mods["Fertilizers & Agrochemicals"] = (-3.5, f"Brent ${brent:.1f} & INR {snap['fx_inr_usd']} lift feedstock/subsidy lag")
    mods["Cement & Cement Products"] = (-3.0, f"Brent ${brent:.1f} raises petcoke/freight; India 10Y {snap['india_10y_pct']:.2f}%")
    mods["Other Construction Materials"] = (-3.0, f"Crude-linked polymers/energy headwind (Brent ${brent:.1f})")
    mods["Textiles & Apparels"] = (2.5, f"Weak INR ₹{snap['fx_inr_usd']} ({inr63:+.1f}% 63d) aids export competitiveness")

    # Pharma & IT
    mods["Pharmaceuticals & Biotechnology"] = (7.0, f"US Biotech XBI +{snap['yf_xbi_252d']:.1f}% (99th pctl) CDMO tailwind + weak INR ₹{snap['fx_inr_usd']}")
    mods["Healthcare Services"] = (2.5, "Defensive domestic secular; insulated from crude/FX")
    mods["IT - Software"] = (1.5 if inr63 > 0 else -2.0, f"INR ₹{snap['fx_inr_usd']} tailwind offset by US 10Y {us10y:.2f}% & IGV {snap['yf_igv_63d']:+.1f}%")
    mods["IT - Services"] = (1.0, f"INR tailwind vs sluggish US software spend (IGV {snap['yf_igv_63d']:+.1f}%)")
    mods["IT - Hardware"] = (-3.5, f"SOXX {snap['yf_soxx_63d']:+.1f}% 63d & weak INR raise import BOM")

    # Defense & Capex
    mods["Defense_Expanded"] = (3.5, f"Global Defense ITA +{snap['yf_ita_252d']:.1f}% 252d & domestic indigenization floor")
    mods["Aerospace & Defense"] = (3.5, f"Global Defense ITA +{snap['yf_ita_252d']:.1f}% 252d structural tailwind")
    mods["Electrical Equipment"] = (1.5, f"Copper ${snap['copper_fut']:.2f} cost pressure vs T&D grid capex demand")

    # Dairy / Staples / Telecom / Autos / Realty
    mods["Dairy_Products"] = (4.5, f"Feed Corn {snap['yf_corn_63d']:+.1f}% deflation vs Milk {snap['yf_milk_63d']:+.1f}% stabilizes dairy spread")
    mods["Automobiles"] = (-2.0, f"Brent ${brent:.1f} & India 10Y {snap['india_10y_pct']:.2f}% dampen financing/fuel sentiment")
    mods["Auto Components"] = (-1.5, f"Export INR help offset by crude/auto financing rates")
    mods["Transport Services"] = (-5.5, f"Brent ${brent:.1f} fuel squeeze + Dry Bulk BDRY {snap['yf_bdry_63d']:+.1f}% 63d")
    mods["Realty"] = (-3.5, f"India 10Y {snap['india_10y_pct']:.2f}% & US 10Y {us10y:.2f}% keep mortgage rates elevated")
    mods["Consumer Durables"] = (-2.5, f"Copper ${snap['copper_fut']:.2f} & INR ₹{snap['fx_inr_usd']} squeeze BOM margins")
    mods["Telecom - Services"] = (3.0, "Domestic ARPU pricing power; immune to global tariff/crude shocks")
    mods["Telecom - Equipment & Accessories"] = (-2.5, f"SOXX {snap['yf_soxx_63d']:+.1f}% & INR import cost headwind")
    return snap, mods


def main() -> None:
    print("=== 63-Bucket 5-Pillar Sub-Industry Cycle Pulse Engine ===")

    # 1. Load Schema (63 buckets -> 8 families)
    with open(os.path.join(STORE, "sub_industry_playbook_schema.json")) as f:
        schema = json.load(f)
    sub_to_family: Dict[str, str] = {}
    for fam, info in schema["family_templates"].items():
        for s in info["sub_industries"]:
            sub_to_family[s] = fam

    clock = pd.read_csv(os.path.join(STORE, "all_sub_industries_cycle_clock_2026_12_02.csv"))
    all_buckets = list(clock["sub_industry"].values)
    print(f"Loaded {len(all_buckets)} buckets from cycle clock.")

    # 2. Load Prices, Indices, Taxonomy
    print("Loading PIT price & taxonomy store...")
    px = pd.read_parquet(
        os.path.join(STORE, "pit_prices_2016_2026.parquet"),
        columns=[
            "date", "raw_symbol", "entity_id", "open", "high", "low", "close",
            "adj_tr_close", "ret_tr", "turn_cr", "med_turn_20d_cr",
            "deliv_pct", "is_t2t", "is_operating_equity", "inferred_uc", "inferred_lc",
        ],
    )
    px = px[px["date"] >= pd.Timestamp("2022-06-01")].copy()  # 4.5Y window covers 3Y DD, 200DMA+63d slope, 180d washout, 126d deliv
    px["sym"] = px["raw_symbol"].map(norm_t)
    max_dt = px["date"].max()
    print(f"Price slice: {px['date'].min().date()} .. {max_dt.date()} | rows={len(px):,}")

    idx_df = pd.read_parquet(os.path.join(STORE, "pit_indices_2016_2026.parquet"))
    n500_names = [x for x in idx_df["index"].dropna().unique() if "500" in str(x)]
    n500_pick = next((x for x in n500_names if str(x).strip().lower() in ("nifty 500", "nifty500")), n500_names[0])
    n500_df = idx_df[idx_df["index"] == n500_pick].sort_values("date").drop_duplicates("date")
    n500 = (1.0 + n500_df.set_index("date")["est_tri_ret"].fillna(0.0)).cumprod() * 100.0

    tax = pd.read_parquet(os.path.join(STORE, "pit_taxonomy.parquet"))[["entity_id", "sub_industry"]].copy()
    tax["sub_industry"] = tax["sub_industry"].replace(SUB_ALIAS)
    ent_to_sub = tax.set_index("entity_id")["sub_industry"].to_dict()

    # Build exact 63-bucket constituent maps on latest date
    last_px = px[(px["date"] == max_dt) & (px["is_operating_equity"] == True)].copy()
    last_px["sub_base"] = last_px["entity_id"].map(ent_to_sub)

    bucket_eids_liq2: Dict[str, List[str]] = {}
    bucket_syms_liq2: Dict[str, List[str]] = {}
    bucket_eids_all: Dict[str, List[str]] = {}

    for b in all_buckets:
        if b == "Banks_Core":
            sub_df = last_px[(last_px["sub_base"] == "Banks") & (~last_px["sym"].isin(SFB_EXCLUDE_FROM_BANKS))]
        elif b == "MFI_Microfinance":
            sub_df = last_px[last_px["sym"].isin(MFI_SYMBOLS)]
        elif b == "Dairy_Products":
            sub_df = last_px[last_px["sym"].isin(DAIRY_SYMBOLS)]
        elif b == "Non_Ferrous_Expanded":
            sub_df = last_px[(last_px["sub_base"] == "Non - Ferrous Metals") | (last_px["sym"].isin(NON_FERROUS_EXTRA))]
        elif b == "Defense_Expanded":
            sub_df = last_px[(last_px["sub_base"] == "Aerospace & Defense") | (last_px["sym"].isin(DEFENSE_EXTRA))]
        else:
            sub_df = last_px[last_px["sub_base"] == b]

        liq2_df = sub_df[sub_df["med_turn_20d_cr"] >= 2.0]
        all_op = sub_df[sub_df["med_turn_20d_cr"] >= 0.25]
        # If bucket has < 2 names >= 2 Cr, gracefully use >= 0.25 Cr for fundamental/technical evaluation
        use_df = liq2_df if len(liq2_df) >= 2 else (all_op if len(all_op) >= 1 else sub_df)
        bucket_eids_liq2[b] = use_df["entity_id"].unique().tolist()
        bucket_syms_liq2[b] = use_df["sym"].unique().tolist()
        bucket_eids_all[b] = all_op["entity_id"].unique().tolist() if len(all_op) >= 1 else use_df["entity_id"].unique().tolist()

    # 3. Load Fundamentals, Valuation, Business Scores, Event Logs
    print("Building stock-level Pillar 1, 2, 4 tables...")
    fa, fq = load_fundamentals_merged()
    stock_fund = build_stock_fundamental_table(fa, fq)
    pb_z6y_map = compute_pb_z6y(fa)
    stock_fund["pb_z6y"] = stock_fund.index.map(pb_z6y_map)
    print(f"Stock fundamentals computed: {len(stock_fund)} tickers | PB_Z6Y computed: {len(pb_z6y_map)} tickers")

    val = pd.read_csv(os.path.join(REPO, "valuation_snapshot.csv"))
    val["sym"] = val["ticker"].map(norm_t)
    val = val.drop_duplicates("sym", keep="last").set_index("sym")

    bs = pd.read_csv(os.path.join(REPO, "business_scores.csv"))
    bs["sym"] = bs["ticker"].map(norm_t)
    bs = bs.drop_duplicates("sym", keep="last").set_index("sym")

    brk = pd.read_csv(os.path.join(REPO, "breakout_log.csv"))
    brk["sym"] = brk["ticker"].map(norm_t)
    brk["dt"] = pd.to_datetime(brk["breakout_date"])

    rsd = pd.read_csv(os.path.join(REPO, "rs_divergence_log.csv"))
    rsd["sym"] = rsd["ticker"].map(norm_t)
    rsd_dt_col = [c for c in rsd.columns if "date" in c.lower()][0]
    rsd["dt"] = pd.to_datetime(rsd[rsd_dt_col])

    ias = pd.read_csv(os.path.join(REPO, "ias_signal_log.csv"))
    ias["sym"] = ias["ticker"].map(norm_t)
    ias["dt"] = pd.to_datetime(ias["signal_date"])

    es = pd.read_csv(os.path.join(REPO, "earnings_shock_log.csv"))
    es["sym"] = es["ticker"].map(norm_t)
    es["dt"] = pd.to_datetime(es["signal_date"])

    # Pivot daily matrices for Pillar 3 & Pillar 4 microstructure (fast vectorized NumPy)
    print("Pivoting daily price & microstructure matrices...")
    dates = np.sort(px["date"].unique())
    dt_idx = pd.DatetimeIndex(dates)
    T = len(dates)
    dt60_cut = dt_idx[-60] if T >= 60 else dt_idx[0]
    dt63_cut = dt_idx[-63] if T >= 63 else dt_idx[0]
    dt90_cut = dt_idx[-90] if T >= 90 else dt_idx[0]

    # Filter logs to trailing windows
    brk_60 = brk[brk["dt"] >= dt60_cut].copy()
    rsd_60 = rsd[rsd["dt"] >= dt60_cut].copy()
    ias_63 = ias[ias["dt"] >= dt63_cut].copy()
    es_90 = es[es["dt"] >= dt90_cut].copy()

    # Keep only active operating equities in our buckets
    needed_eids = sorted({e for lst in bucket_eids_all.values() for e in lst} | {e for lst in bucket_eids_liq2.values() for e in lst})
    px_sub = px[px["entity_id"].isin(needed_eids)].copy()

    # Mask deliv_pct on T2T, UC, LC (Expert 4 hard rule!)
    bad_deliv = (px_sub["is_t2t"] == True) | (px_sub["inferred_uc"] == 1) | (px_sub["inferred_lc"] == 1)
    px_sub["deliv_clean"] = np.where(bad_deliv, np.nan, px_sub["deliv_pct"])
    px_sub["dturn_cr"] = px_sub["turn_cr"] * (px_sub["deliv_clean"] / 100.0)
    rng = (px_sub["high"] - px_sub["low"]).replace(0, np.nan)
    px_sub["clv"] = np.clip((2.0 * px_sub["close"] - px_sub["high"] - px_sub["low"]) / rng, -1.0, 1.0)
    px_sub["tr_pct"] = (px_sub["high"] - px_sub["low"]) / px_sub["close"].replace(0, np.nan)

    def piv(col: str) -> pd.DataFrame:
        return px_sub.pivot_table(index="date", columns="entity_id", values=col, aggfunc="last").reindex(dt_idx)

    m_tr = piv("adj_tr_close")
    m_ret = piv("ret_tr")
    m_turn = piv("turn_cr")
    m_medturn = piv("med_turn_20d_cr")
    m_deliv = piv("deliv_clean")
    m_dturn = piv("dturn_cr")
    m_clv = piv("clv")
    m_trpct = piv("tr_pct")
    m_t2t = piv("is_t2t").fillna(False).astype(float)

    # Stock rolling technicals
    s_dma200 = m_tr.rolling(200, min_periods=120).mean()
    s_dma50 = m_tr.rolling(50, min_periods=35).mean()
    s_hi252 = m_tr.rolling(252, min_periods=120).max()
    s_lo252 = m_tr.rolling(252, min_periods=120).min()
    s_above200 = (m_tr > s_dma200).astype(float).where(m_tr.notna() & s_dma200.notna())
    s_above50 = (m_tr > s_dma50).astype(float).where(m_tr.notna() & s_dma50.notna())
    s_near15 = ((m_tr / s_hi252 - 1.0) >= -0.15).astype(float).where(m_tr.notna() & s_hi252.notna())
    s_at_hi = ((m_tr / s_hi252 - 1.0) >= -0.02).astype(float).where(m_tr.notna() & s_hi252.notna())
    s_at_lo = ((m_tr / s_lo252 - 1.0) <= 0.05).astype(float).where(m_tr.notna() & s_lo252.notna())
    s_atr14 = m_trpct.rolling(14, min_periods=10).mean()
    s_atr63 = m_trpct.rolling(63, min_periods=40).mean()

    # Symmetric PIT PEAD shocks over trailing 90 sessions (Expert 4!)
    m_turn_ratio = m_turn / m_medturn.replace(0, np.nan)
    pos_shock = ((m_ret >= 0.04) & (m_turn_ratio >= 2.5) & (m_clv >= 0.50)).iloc[-90:].sum(axis=0)
    neg_shock = ((m_ret <= -0.04) & (m_turn_ratio >= 2.5) & (m_clv <= -0.50)).iloc[-90:].sum(axis=0)

    n500_al = n500.reindex(dt_idx).ffill()

    # Macro Modifiers
    macro_snap, macro_mods = compute_macro_modifiers()

    # 4. Evaluate All 63 Buckets
    print("Evaluating Pillars 1-5 across all 63 sub-industries...")
    records: List[Dict[str, Any]] = []
    clock_map = clock.set_index("sub_industry").to_dict("index")

    for b in all_buckets:
        fam = sub_to_family.get(b, "Dairy, Staples, Telecom & Diversified")
        eids = [e for e in bucket_eids_liq2[b] if e in m_tr.columns]
        eids_b = [e for e in bucket_eids_all[b] if e in m_tr.columns]
        syms = bucket_syms_liq2[b]
        n_liq = len(syms)
        clk = clock_map.get(b, {})

        # ================= PILLAR 1: FUNDAMENTALS =================
        is_bfsi = b in BFSI_BUCKETS
        is_realty = b in REALTY_BUCKETS
        is_telecom = b in TELECOM_BUCKETS
        sf_sub = stock_fund.reindex([s for s in syms if s in stock_fund.index])
        bs_sub = bs.reindex([s for s in syms if s in bs.index])
        fq_cov_pct = (len(sf_sub) / max(n_liq, 1)) * 100.0

        bs_score_med = s_med(bs_sub["score"]) if len(bs_sub) else np.nan
        if len(bs_sub) and "direction" in bs_sub.columns:
            d_s = bs_sub["direction"].fillna("").str.lower()
            bs_net_dir = float(((d_s == "improving").mean() - (d_s == "deteriorating").mean()) * 100.0)
        else:
            bs_net_dir = np.nan

        opm_med = s_med(sf_sub["opm_now"]) if not is_bfsi else np.nan
        dopm_yoy = s_med(sf_sub["opm_yoy"]) if not is_bfsi else np.nan
        dopm_qoq = s_med(sf_sub["opm_qoq"]) if not is_bfsi else np.nan
        opm_rank12 = s_med(sf_sub["opm_rank_12q"]) if not is_bfsi else np.nan
        sales_yoy = s_med(sf_sub["sales_yoy"])
        sales_accel = s_med(sf_sub["sales_accel"])
        oplev_spread = s_med(sf_sub["oplev_spread"]) if not is_bfsi else np.nan
        oi_to_pbt = s_med(sf_sub["oi_to_pbt"]) if not is_bfsi else np.nan

        cwip_ratio = s_med(sf_sub["cwip_ratio"]) if not is_bfsi else np.nan
        dcwip_yoy = s_med(sf_sub["dcwip_yoy_pp"]) if not is_bfsi else np.nan
        comm_pulse_pct = float(sf_sub["comm_pulse"].mean() * 100.0) if (len(sf_sub) and not is_bfsi) else np.nan
        org_capex_dep = s_med(sf_sub["org_capex_dep"]) if not is_bfsi else np.nan
        dfat_yoy = s_med(sf_sub["dfat_yoy"]) if not is_bfsi else np.nan
        bor_yoy_pct = s_med(sf_sub["bor_yoy_pct"])
        ccr_1y = s_med(sf_sub["ccr_1y"]) if not is_bfsi else np.nan
        ccr_3y = s_med(sf_sub["ccr_3y"]) if not is_bfsi else np.nan
        sloan_acc = s_med(sf_sub["sloan_accrual"]) if not is_bfsi else np.nan
        dickinson_gm = float(sf_sub["dickinson_gm"].mean() * 100.0) if (len(sf_sub) and not is_bfsi and sf_sub["dickinson_gm"].notna().any()) else np.nan
        dinv_yoy = s_med(sf_sub["dinv_yoy"]) if (not is_bfsi and not is_realty) else np.nan
        dccc_yoy = s_med(sf_sub["dccc_yoy"]) if (not is_bfsi and not is_realty) else np.nan
        ddeb_yoy = s_med(sf_sub["ddeb_yoy"]) if not is_bfsi else np.nan
        cfo_mcap_pct = s_med(sf_sub["cfo_mcap_pct"])
        cfo_yoy_pos_pct = float(sf_sub["cfo_yoy_pos"].mean() * 100.0) if (len(sf_sub) and sf_sub["cfo_yoy_pos"].notna().any()) else np.nan
        debt_to_op = s_med(sf_sub["debt_to_op"]) if not is_bfsi else np.nan
        d_debt_to_op = s_med(sf_sub["d_debt_to_op"]) if not is_bfsi else np.nan
        roce_ttm = s_med(sf_sub["roce_ttm"]) if (not is_bfsi and not is_telecom) else np.nan
        droce_ttm = s_med(sf_sub["droce_ttm"]) if (not is_bfsi and not is_telecom) else np.nan

        # BFSI Engine 1F aggregates (exclude Insurance from NII/NIM since insurers have no interest expense)
        is_ins = b == "Insurance"
        nii_yoy = s_med(sf_sub["nii_yoy"]) if (is_bfsi and not is_ins) else np.nan
        nim_proxy = s_med(sf_sub["nim_proxy"]) if (is_bfsi and not is_ins) else np.nan
        dnim_bps = s_med(sf_sub["dnim_yoy_bps"]) if (is_bfsi and not is_ins) else np.nan
        roa_ttm = s_med(sf_sub["roa_ttm"]) if is_bfsi else np.nan
        roe_ttm = s_med(sf_sub["roe_ttm"])
        gnpa_med = s_med(sf_sub["gnpa_now"]) if is_bfsi else np.nan
        dgnpa_yoy = s_med(sf_sub["dgnpa_yoy"]) if is_bfsi else np.nan
        dnnpa_qoq = s_med(sf_sub["dnnpa_qoq"]) if is_bfsi else np.nan
        pcr_med = s_med(sf_sub["pcr_now"]) if is_bfsi else np.nan
        asset_dep_gap = s_med(sf_sub["asset_dep_gap"]) if is_bfsi else np.nan
        cet1_med = s_med(sf_sub["cet1_now"]) if is_bfsi else np.nan

        # False-Start Veto (Expert 1)
        p1_veto_reasons = []
        if not is_bfsi and not is_realty:
            if np.isfinite(oi_to_pbt) and oi_to_pbt > 30.0:
                p1_veto_reasons.append(f"OI/PBT={oi_to_pbt:.0f}%>30%")
            if np.isfinite(ccr_1y) and ccr_1y < 0.60 and np.isfinite(ddeb_yoy) and ddeb_yoy > 10.0:
                p1_veto_reasons.append(f"CCR={ccr_1y:.2f}<0.6&Deb+{ddeb_yoy:.0f}d")
            if np.isfinite(sales_yoy) and sales_yoy < -5.0:
                p1_veto_reasons.append(f"SalesYoY={sales_yoy:.1f}%<-5%")
        elif is_bfsi:
            if np.isfinite(dgnpa_yoy) and dgnpa_yoy > 0.50:
                p1_veto_reasons.append(f"GNPA+{dgnpa_yoy:.2f}pp")
            if np.isfinite(dnnpa_qoq) and dnnpa_qoq > 0.20:
                p1_veto_reasons.append(f"NNPA_QoQ+{dnnpa_qoq:.2f}pp")
        p1_false_veto = len(p1_veto_reasons) > 0

        # ================= PILLAR 2: VALUATION =================
        val_sub = val.reindex([s for s in syms if s in val.index])
        val_ok = val_sub[val_sub["status"] == "OK"] if len(val_sub) else pd.DataFrame()
        val_ok_pct = (len(val_ok) / max(n_liq, 1)) * 100.0
        oos_fallback = val_ok_pct < 35.0

        cmp_capw = np.nan
        stretch_med = np.nan
        ex_cagr_med = np.nan
        derate_pct = np.nan
        cc_pct = np.nan
        if len(val_ok) >= 1:
            w = sf_sub.reindex(val_ok.index)["mcap_cr"].fillna(1000.0).clip(lower=100.0)
            c_s = pd.to_numeric(val_ok["cmp_pct"], errors="coerce")
            valid_c = c_s.notna()
            if valid_c.any():
                cmp_capw = float(np.average(c_s[valid_c], weights=w[valid_c]))
            sm = pd.to_numeric(val_ok["spot_mult"], errors="coerce")
            bm = pd.to_numeric(val_ok["base_mult"], errors="coerce").replace(0, np.nan)
            stretch_med = s_med((sm / bm).clip(0.2, 5.0))
            cb = pd.to_numeric(val_ok["cagr_base"], errors="coerce")
            hu = pd.to_numeric(val_ok["hurdle"], errors="coerce")
            ex_cagr_med = s_med((cb - hu) * 100.0 if (cb.abs().median() < 2.0) else (cb - hu))
            if "derating" in val_ok.columns:
                derate_pct = float((val_ok["derating"].astype(str).str.lower() == "true").mean() * 100.0)
            if "q_sev" in val_ok.columns:
                cc_pct = float((pd.to_numeric(val_ok["q_sev"], errors="coerce") <= 1).mean() * 100.0)

        med_pe = s_med(sf_sub["pe_ttm"])
        loss_pct = float(sf_sub["loss_maker"].mean() * 100.0) if len(sf_sub) else np.nan
        med_pb = s_med(sf_sub["pb_now"])
        pb_roe_gap = s_med(sf_sub["pb_roe_gap"])
        pb_z6y = s_med(sf_sub["pb_z6y"])
        ev_op5y = s_med(sf_sub["ev_op5y"]) if not is_bfsi else np.nan
        ev_gb = s_med(sf_sub["ev_gb"]) if not is_bfsi else np.nan

        # Expert 2 Valuation Regimes
        val_bubble_cap = bool(np.isfinite(med_pe) and med_pe >= 55.0 and np.isfinite(pb_roe_gap) and pb_roe_gap >= 25.0)
        cyc_trough_paradox = bool(
            (not is_bfsi)
            and ((np.isfinite(med_pe) and med_pe > 35.0) or (np.isfinite(loss_pct) and loss_pct >= 25.0))
            and (np.isfinite(opm_rank12) and opm_rank12 <= 30.0)
            and ((np.isfinite(med_pb) and med_pb <= 2.2) or (np.isfinite(ev_gb) and ev_gb <= 1.6))
        )
        cyc_peak_trap = bool(
            (not is_bfsi)
            and (np.isfinite(med_pe) and med_pe <= 15.0)
            and (np.isfinite(opm_rank12) and opm_rank12 >= 75.0)
            and ((np.isfinite(pb_z6y) and pb_z6y >= 0.8) or (np.isfinite(med_pb) and med_pb >= 2.5))
        )

        # ================= PILLAR 3: TECHNICALS & CHART STRUCTURE (EXPERT 3) =================
        if len(eids) >= 1:
            r_ew = m_ret[eids].mean(axis=1).fillna(0.0)
            idx_ew = (1.0 + r_ew).cumprod() * 100.0
            # Turnover-weighted index for EW vs TW spread
            w_tw = m_medturn[eids].shift(1).fillna(0.0)
            w_sum = w_tw.sum(axis=1).replace(0, np.nan)
            r_tw = (m_ret[eids].fillna(0.0) * w_tw).sum(axis=1) / w_sum
            r_tw = r_tw.fillna(r_ew)
            idx_tw = (1.0 + r_tw).cumprod() * 100.0

            dma200 = idx_ew.rolling(200, min_periods=120).mean()
            dma50 = idx_ew.rolling(50, min_periods=35).mean()
            dist_dma200 = float((idx_ew.iloc[-1] / dma200.iloc[-1] - 1.0) * 100.0) if np.isfinite(dma200.iloc[-1]) else np.nan
            slope200_21d = float((dma200.iloc[-1] / dma200.iloc[-22] - 1.0) * 100.0) if (T > 22 and np.isfinite(dma200.iloc[-22])) else np.nan
            slope200_63d = float((dma200.iloc[-1] / dma200.iloc[-64] - 1.0) * 100.0) if (T > 64 and np.isfinite(dma200.iloc[-64])) else np.nan
            gc_spread = float((dma50.iloc[-1] / dma200.iloc[-1] - 1.0) * 100.0) if (np.isfinite(dma50.iloc[-1]) and np.isfinite(dma200.iloc[-1])) else np.nan

            # Anti-chase bell curve E_ext
            if np.isfinite(dist_dma200):
                if dist_dma200 < 5.0:
                    e_ext = clip((dist_dma200 + 5.0) / 10.0, 0.0, 1.0) * 100.0
                elif dist_dma200 <= 15.0:
                    e_ext = 100.0
                else:
                    e_ext = max(0.0, 1.0 - (dist_dma200 - 15.0) / 20.0) * 100.0
            else:
                e_ext = 50.0

            # Multi-TF Breadth on eids_b
            b200_ts = s_above200[eids_b].mean(axis=1) * 100.0
            b50_ts = s_above50[eids_b].mean(axis=1) * 100.0
            b200_now = float(b200_ts.iloc[-1]) if np.isfinite(b200_ts.iloc[-1]) else np.nan
            b50_now = float(b50_ts.iloc[-1]) if np.isfinite(b50_ts.iloc[-1]) else np.nan
            b200_win = b200_ts.iloc[-180:].dropna()
            if len(b200_win):
                min_b200_180 = float(b200_win.min())
                washout_age = int(len(b200_win) - 1 - int(np.argmin(b200_win.values)))
            else:
                min_b200_180, washout_age = np.nan, 180
            b200_thrust = (b200_now - min_b200_180) if (np.isfinite(b200_now) and np.isfinite(min_b200_180)) else np.nan
            b_spread = (b50_now - b200_now) if (np.isfinite(b50_now) and np.isfinite(b200_now)) else np.nan
            d21_b50 = float(b50_ts.iloc[-1] - b50_ts.iloc[-22]) if (T > 22 and np.isfinite(b50_ts.iloc[-22])) else np.nan
            d21_b200 = float(b200_ts.iloc[-1] - b200_ts.iloc[-22]) if (T > 22 and np.isfinite(b200_ts.iloc[-22])) else np.nan
            near15_now = float(s_near15[eids_b].iloc[-1].mean() * 100.0)

            # Volatility & Base Structure
            sd20 = float(r_ew.iloc[-20:].std(ddof=1))
            sd63 = float(r_ew.iloc[-63:].std(ddof=1))
            vol_ratio = (sd20 / sd63) if sd63 > 1e-6 else np.nan
            atr_comp = s_med((s_atr14[eids].iloc[-1] / s_atr63[eids].iloc[-1]).values)
            dd_52w = float((idx_ew.iloc[-1] / idx_ew.iloc[-252:].max() - 1.0) * 100.0)
            dd_3y = float((idx_ew.iloc[-1] / idx_ew.iloc[-756:].max() - 1.0) * 100.0) if T >= 252 else dd_52w
            base_rec_gap = dd_52w - dd_3y

            # Multi-TF RS & Mansfield RS
            rs_line = idx_ew / n500_al
            rs_sma200 = rs_line.rolling(200, min_periods=120).mean()
            rs_sma50 = rs_line.rolling(50, min_periods=35).mean()
            mrs_ts = (rs_line / rs_sma200 - 1.0) * 100.0
            mrs_now = float(mrs_ts.iloc[-1]) if np.isfinite(mrs_ts.iloc[-1]) else np.nan
            d21_mrs = float(mrs_ts.iloc[-1] - mrs_ts.iloc[-22]) if (T > 22 and np.isfinite(mrs_ts.iloc[-22])) else np.nan
            rs_above50 = 1 if (np.isfinite(rs_sma50.iloc[-1]) and rs_line.iloc[-1] > rs_sma50.iloc[-1]) else 0
            rs_63 = float((rs_line.iloc[-1] / rs_line.iloc[-64] - 1.0) * 100.0) if T > 64 else np.nan
            rs_126 = float((rs_line.iloc[-1] / rs_line.iloc[-127] - 1.0) * 100.0) if T > 127 else np.nan
            rs_252 = float((rs_line.iloc[-1] / rs_line.iloc[-253] - 1.0) * 100.0) if T > 253 else np.nan
            rs_struct = (
                0.25 * clip(rs_63, -30, 30)
                + 0.45 * clip(rs_126, -40, 40)
                + 0.30 * clip(mrs_now, -25, 25)
            ) if (np.isfinite(rs_63) and np.isfinite(rs_126) and np.isfinite(mrs_now)) else np.nan

            # Cumulative A/D Line Divergence, EW-TW Spread, NH-NL, CLV_20d
            adv = (m_ret[eids_b] > 0).sum(axis=1)
            dec = (m_ret[eids_b] < 0).sum(axis=1)
            act = m_ret[eids_b].notna().sum(axis=1).replace(0, np.nan)
            ad_line = ((adv - dec) / act).fillna(0.0).cumsum()
            ad_slope21 = float(ad_line.iloc[-1] - ad_line.iloc[-22]) if T > 22 else 0.0
            ad_bear_div = int((dd_52w >= -8.0) and (ad_line.iloc[-1] < ad_line.iloc[-63:].max() - 0.15) and (ad_slope21 < 0))
            ew_ret63 = float((idx_ew.iloc[-1] / idx_ew.iloc[-64] - 1.0) * 100.0) if T > 64 else 0.0
            tw_ret63 = float((idx_tw.iloc[-1] / idx_tw.iloc[-64] - 1.0) * 100.0) if T > 64 else 0.0
            ew_minus_tw_63 = ew_ret63 - tw_ret63
            nh_nl_20 = float(((s_at_hi[eids_b].mean(axis=1) - s_at_lo[eids_b].mean(axis=1)).iloc[-20:].mean()) * 100.0)
        else:
            dist_dma200 = slope200_21d = slope200_63d = gc_spread = e_ext = np.nan
            b200_now = b50_now = min_b200_180 = b200_thrust = b_spread = d21_b50 = d21_b200 = near15_now = np.nan
            washout_age = 180
            vol_ratio = atr_comp = dd_52w = dd_3y = base_rec_gap = np.nan
            mrs_now = d21_mrs = rs_63 = rs_126 = rs_252 = rs_struct = np.nan
            rs_above50 = ad_bear_div = 0
            ew_minus_tw_63 = nh_nl_20 = np.nan

        # Trailing 60-Session EB-Shrunk Breakout & RS-Divergence Clusters (Expert 3)
        sym_set = set(syms)
        b_brk = brk_60[brk_60["sym"].isin(sym_set)]
        k_bl = 0.0
        if len(b_brk):
            g1 = b_brk[b_brk["gate1"].astype(str).str.lower() == "true"] if "gate1" in b_brk.columns else b_brk
            if "kind" in g1.columns:
                k_ok = g1["kind"].isin(["52W breakout", "ATH breakout"]) | (
                    (g1["kind"] == "squeeze release") & (g1["momentum"].astype(str).str.lower() == "true")
                )
                g1 = g1[k_ok]
            for _, grp_s in g1.groupby("sym"):
                ab_flag = (grp_s["absorption"].astype(str).str.lower() == "true").all() if "absorption" in grp_s.columns else False
                vx_max = pd.to_numeric(grp_s["vol_x"], errors="coerce").max() if "vol_x" in grp_s.columns else 1.0
                w_u = 0.5 if ab_flag else (1.25 if (np.isfinite(vx_max) and vx_max >= 2.0) else 1.0)
                k_bl += w_u
        bl_dens_eb = (k_bl + 6.0 * 0.16) / (n_liq + 6.0)

        b_rsd = rsd_60[rsd_60["sym"].isin(sym_set)]
        k_rd = 0
        if len(b_rsd):
            drs = pd.to_numeric(b_rsd["delta_rs"], errors="coerce") if "delta_rs" in b_rsd.columns else pd.Series(2.5, index=b_rsd.index)
            d52 = pd.to_numeric(b_rsd["dist_52w"], errors="coerce") if "dist_52w" in b_rsd.columns else pd.Series(-5.0, index=b_rsd.index)
            k_rd = int(b_rsd[(drs >= 2.0) & (d52 >= -15.0)]["sym"].nunique())
        rd_dens_eb = (k_rd + 6.0 * 0.28) / (n_liq + 6.0)

        # Expert 3 Cycle-Fall Tier-1 & Tier-2 + Cycle-Start 6-Gate + 6-State Stage Machine
        tier1_stealth_s3 = bool(
            np.isfinite(dist_dma200) and dist_dma200 > 0.0
            and np.isfinite(dd_52w) and dd_52w >= -12.0
            and np.isfinite(b50_now) and b50_now < 45.0
            and np.isfinite(b_spread) and b_spread <= -15.0
            and rs_above50 == 0
            and np.isfinite(rs_63) and rs_63 < 0.0
        )
        tier2_climax_s3 = bool(
            np.isfinite(dist_dma200) and dist_dma200 >= 20.0
            and rs_above50 == 0
            and np.isfinite(d21_mrs) and d21_mrs <= -4.0
            and (
                (np.isfinite(d21_b50) and d21_b50 <= -15.0)
                or (np.isfinite(b50_now) and b50_now < 50.0 and np.isfinite(d21_b200) and d21_b200 <= -10.0)
            )
        )
        is_true_s2a = bool(
            np.isfinite(dist_dma200) and (0.0 <= dist_dma200 <= 14.0)
            and np.isfinite(slope200_21d) and (slope200_21d >= -0.25)
            and (np.isfinite(slope200_63d) and slope200_21d > slope200_63d / 3.0)
            and np.isfinite(b200_now) and b200_now >= 50.0
            and np.isfinite(b200_thrust) and b200_thrust >= 20.0
            and np.isfinite(min_b200_180) and min_b200_180 <= 35.0 and washout_age <= 126
            and np.isfinite(b50_now) and b50_now >= 55.0
            and np.isfinite(b_spread) and b_spread >= -5.0
            and np.isfinite(mrs_now) and mrs_now > 0.0
            and rs_above50 == 1
            and np.isfinite(rs_63) and rs_63 > 0.0
            and np.isfinite(dd_52w) and dd_52w >= -10.0
            and np.isfinite(near15_now) and near15_now >= 35.0
        )

        # Strict precedence 6-state Weinstein machine (Expert 3)
        if np.isfinite(dist_dma200) and dist_dma200 < 0.0 and ((np.isfinite(b200_now) and b200_now < 40.0) or (np.isfinite(slope200_21d) and slope200_21d < -0.5)):
            stage_v2 = "STAGE_4_DOWNCYCLE"
        elif tier1_stealth_s3 or tier2_climax_s3 or (np.isfinite(dist_dma200) and dist_dma200 > 0 and np.isfinite(b200_now) and b200_now < 45.0) or (np.isfinite(dist_dma200) and dist_dma200 <= 0 and np.isfinite(b200_now) and b200_now >= 40.0 and np.isfinite(slope200_21d) and slope200_21d <= 0.0):
            stage_v2 = "STAGE_3_STEALTH_DISTRIBUTION"
        elif is_true_s2a:
            stage_v2 = "STAGE_2A_TRUE_INFLECTION"
        elif np.isfinite(dist_dma200) and dist_dma200 > 0 and np.isfinite(slope200_21d) and slope200_21d > 0 and np.isfinite(b200_now) and b200_now >= 55.0 and np.isfinite(b50_now) and b50_now >= 50.0 and rs_above50 == 1 and np.isfinite(mrs_now) and mrs_now > 0:
            stage_v2 = "STAGE_2B_HEALTHY_TREND"
        elif np.isfinite(dist_dma200) and (-6.0 <= dist_dma200 <= 3.0) and np.isfinite(slope200_21d) and slope200_21d >= -0.75 and np.isfinite(b50_now) and b50_now >= 45.0 and np.isfinite(b_spread) and b_spread >= 10.0 and (not np.isfinite(vol_ratio) or vol_ratio <= 0.95):
            stage_v2 = "STAGE_1B_BASE_TIGHTENING"
        elif np.isfinite(dist_dma200) and dist_dma200 > 0 and np.isfinite(b200_now) and b200_now >= 45.0:
            # Above 200DMA with breadth >=45% but missing one S2B gate (e.g. rs_above50==0 or b50 in 45-50) -> late/choppy S2/S3 watch
            stage_v2 = "STAGE_3_STEALTH_DISTRIBUTION" if (rs_above50 == 0 and np.isfinite(rs_63) and rs_63 < -2.0) else "STAGE_2B_HEALTHY_TREND"
        else:
            stage_v2 = "STAGE_1A_WASHOUT"

        # ================= PILLAR 4: MICROSTRUCTURE & INSTITUTIONAL FLOW (EXPERT 4) =================
        if len(eids) >= 1:
            deliv20 = m_deliv.reindex(columns=eids).iloc[-20:].mean(axis=0)
            deliv126 = m_deliv.reindex(columns=eids).iloc[-126:].mean(axis=0)
            ddeliv_20_126 = s_med((deliv20 - deliv126).values)

            dt20 = m_dturn.reindex(columns=eids).iloc[-20:]
            rt20 = m_ret.reindex(columns=eids).iloc[-20:]
            up_d = float(dt20.where(rt20 > 0).sum().sum())
            dn_d = float(dt20.where(rt20 < 0).sum().sum())
            deliv_ud_20 = clip(up_d / max(dn_d, 1e-6), 0.2, 4.0) if (up_d + dn_d) > 0 else np.nan

            clv20 = m_clv.reindex(columns=eids).iloc[-20:]
            signed_dacc_20 = float((clv20 * dt20).sum().sum() / max(float(dt20.sum().sum()), 1e-6)) if float(dt20.sum().sum()) > 0 else np.nan
            t20 = m_turn.reindex(columns=eids).iloc[-20:]
            clv_20_tw = float((clv20 * t20).sum().sum() / max(float(t20.sum().sum()), 1e-6)) if float(t20.sum().sum()) > 0 else np.nan

            # Churn / Distribution proxy: elevated turnover near highs with negative CLV
            tr_20 = float(m_turn.reindex(columns=eids).iloc[-20:].sum().sum())
            tr_63_avg20 = float(m_turn.reindex(columns=eids).iloc[-63:].sum().sum()) / 3.15
            vol_exp_ratio = tr_20 / max(tr_63_avg20, 1e-6)
            churn_dist_20 = float(max(0.0, vol_exp_ratio - 1.0) * max(0.0, -clv_20_tw) * (1.0 if (np.isfinite(dd_52w) and dd_52w >= -10.0) else 0.3))

            # T2T entry heat over trailing 63d
            t2t_now = m_t2t.reindex(columns=eids).iloc[-63:].max(axis=0)
            t2t_heat_63 = float(t2t_now.mean() * 100.0)

            # Symmetric PIT PEAD net shocks per stock over 90d
            p_sh = float(pos_shock.reindex(eids).fillna(0).sum())
            n_sh = float(neg_shock.reindex(eids).fillna(0).sum())
            pit_pead_net90 = (p_sh - n_sh) / max(len(eids), 1)
        else:
            ddeliv_20_126 = deliv_ud_20 = signed_dacc_20 = clv_20_tw = churn_dist_20 = t2t_heat_63 = pit_pead_net90 = np.nan

        # SHP & Handover_Idx from stock_fund (use mean + active % so median 0 doesn't hide retail handover clusters!)
        dinst_2q = s_med(sf_sub["dinst_2q"])
        b_inst_pct = float((sf_sub["dinst_2q"] > 0.1).mean() * 100.0) if (len(sf_sub) and sf_sub["dinst_2q"].notna().any()) else np.nan
        prom_sig = s_med(sf_sub["prom_sig"])
        handover_idx = s_mean(sf_sub["handover_idx"])
        handover_pct = float((sf_sub["handover_idx"] >= 0.15).mean() * 100.0) if (len(sf_sub) and sf_sub["handover_idx"].notna().any()) else np.nan
        dhold_2q_pct = s_med(sf_sub["dhold_2q_pct"])

        # Live PEAD & IAS logs
        b_es = es_90[es_90["sym"].isin(sym_set)]
        pead_drifter_dens = float(b_es[b_es["pead_action"].astype(str).str.contains("DRIFT|HOLD|BUY", case=False, na=False)]["sym"].nunique() / max(n_liq, 1)) if len(b_es) else 0.0
        pead_exh_ratio = float(b_es["pead_action"].astype(str).str.contains("FADE|EXHAUST|SELL|AVOID", case=False, na=False).mean()) if len(b_es) else 0.0

        b_ias63 = ias_63[ias_63["sym"].isin(sym_set)]
        ias_init_dens = float(b_ias63["sym"].nunique() / max(n_liq, 1)) if len(b_ias63) else 0.0
        b_ias_all = ias[ias["sym"].isin(sym_set)]
        n_grad = int((b_ias_all["status"] == "GRADUATED").sum()) if len(b_ias_all) else 0
        n_drop = int((b_ias_all["status"] == "DROPPED").sum()) if len(b_ias_all) else 0
        ias_conv_rate = (n_grad + 1.0) / (n_grad + n_drop + 2.0)

        # Macro modifier
        p5_mod, p5_note = macro_mods.get(b, (0.0, "Neutral global macro transmission"))

        records.append({
            "sub_industry": b,
            "family": fam,
            "is_target_8": b in TARGET_8,
            "n_liq": n_liq,
            "fq_cov_pct": round(fq_cov_pct, 1),
            "val_ok_pct": round(val_ok_pct, 1),
            "engine_mode": "BFSI_1F" if is_bfsi else ("REALTY_CFO" if is_realty else ("TELECOM_FCF" if is_telecom else "STD_1N")),
            # Pillar 1 raw
            "opm_med": opm_med, "dopm_yoy": dopm_yoy, "dopm_qoq": dopm_qoq, "opm_rank12": opm_rank12,
            "sales_yoy": sales_yoy, "sales_accel": sales_accel, "oplev_spread": oplev_spread, "oi_to_pbt": oi_to_pbt,
            "cwip_ratio": cwip_ratio, "dcwip_yoy": dcwip_yoy, "comm_pulse_pct": comm_pulse_pct,
            "org_capex_dep": org_capex_dep, "dfat_yoy": dfat_yoy, "bor_yoy_pct": bor_yoy_pct,
            "ccr_1y": ccr_1y, "ccr_3y": ccr_3y, "sloan_acc": sloan_acc, "dickinson_gm": dickinson_gm,
            "dinv_yoy": dinv_yoy, "dccc_yoy": dccc_yoy, "ddeb_yoy": ddeb_yoy,
            "cfo_mcap_pct": cfo_mcap_pct, "cfo_yoy_pos_pct": cfo_yoy_pos_pct,
            "debt_to_op": debt_to_op, "d_debt_to_op": d_debt_to_op,
            "roce_ttm": roce_ttm, "droce_ttm": droce_ttm,
            "bs_score_med": bs_score_med, "bs_net_dir": bs_net_dir,
            "nii_yoy": nii_yoy, "nim_proxy": nim_proxy, "dnim_bps": dnim_bps,
            "roa_ttm": roa_ttm, "roe_ttm": roe_ttm, "gnpa_med": gnpa_med,
            "dgnpa_yoy": dgnpa_yoy, "dnnpa_qoq": dnnpa_qoq, "pcr_med": pcr_med,
            "asset_dep_gap": asset_dep_gap, "cet1_med": cet1_med,
            "p1_false_veto": p1_false_veto, "p1_veto_reason": "; ".join(p1_veto_reasons),
            # Pillar 2 raw
            "oos_fallback": oos_fallback, "cmp_capw": cmp_capw, "stretch_med": stretch_med,
            "ex_cagr_med": ex_cagr_med, "derate_pct": derate_pct, "cc_pct": cc_pct,
            "med_pe": med_pe, "loss_pct": loss_pct, "med_pb": med_pb,
            "pb_roe_gap": pb_roe_gap, "pb_z6y": pb_z6y, "ev_op5y": ev_op5y, "ev_gb": ev_gb,
            "val_bubble_cap": val_bubble_cap, "cyc_trough_paradox": cyc_trough_paradox, "cyc_peak_trap": cyc_peak_trap,
            # Pillar 3 raw
            "old_stage": clk.get("live_stage_2026_12_02", ""),
            "stage_v2": stage_v2,
            "dist_dma200": dist_dma200, "slope200_21d": slope200_21d, "slope200_63d": slope200_63d,
            "gc_spread": gc_spread, "e_ext": e_ext,
            "b200_now": b200_now, "b50_now": b50_now, "min_b200_180": min_b200_180,
            "washout_age": washout_age, "b200_thrust": b200_thrust, "b_spread": b_spread,
            "d21_b50": d21_b50, "d21_b200": d21_b200, "near15_now": near15_now,
            "vol_ratio": vol_ratio, "atr_comp": atr_comp, "dd_52w": dd_52w, "dd_3y": dd_3y, "base_rec_gap": base_rec_gap,
            "mrs_now": mrs_now, "d21_mrs": d21_mrs, "rs_above50": rs_above50,
            "rs_63": rs_63, "rs_126": rs_126, "rs_252": rs_252, "rs_struct": rs_struct,
            "ad_bear_div": ad_bear_div, "ew_minus_tw_63": ew_minus_tw_63, "nh_nl_20": nh_nl_20,
            "bl_dens_eb": bl_dens_eb, "rd_dens_eb": rd_dens_eb,
            "tier1_stealth_s3": tier1_stealth_s3, "tier2_climax_s3": tier2_climax_s3,
            # Pillar 4 raw
            "ddeliv_20_126": ddeliv_20_126, "deliv_ud_20": deliv_ud_20, "signed_dacc_20": signed_dacc_20,
            "clv_20_tw": clv_20_tw, "churn_dist_20": churn_dist_20, "t2t_heat_63": t2t_heat_63,
            "pit_pead_net90": pit_pead_net90, "pead_drifter_dens": pead_drifter_dens, "pead_exh_ratio": pead_exh_ratio,
            "dinst_2q": dinst_2q, "b_inst_pct": b_inst_pct, "prom_sig": prom_sig,
            "handover_idx": handover_idx, "handover_pct": round(handover_pct, 1) if np.isfinite(handover_pct) else np.nan, "dhold_2q_pct": dhold_2q_pct,
            "ias_init_dens": ias_init_dens, "ias_conv_rate": ias_conv_rate,
            # Pillar 5 macro
            "p5_macro_mod": p5_mod, "p5_macro_note": p5_note,
            "is_sharpe_delta": clk.get("is_sharpe_delta", np.nan),
            "lb_sharpe_delta": clk.get("lb_sharpe_delta", np.nan),
            "top3_live_leaders": clk.get("top3_live_leaders", ""),
        })

    df = pd.DataFrame(records)

    # ================= CROSS-SECTIONAL SCORING (0-100) =================
    # --- Pillar 1 Score (routed cleanly by engine_mode) ---
    p1_std = (
        0.16 * pct_rank_series(df["dopm_yoy"], True)
        + 0.10 * pct_rank_series(df["dopm_qoq"], True)
        + 0.12 * pct_rank_series(df["sales_accel"], True)
        + 0.10 * pct_rank_series(df["oplev_spread"], True)
        + 0.10 * pct_rank_series(df["comm_pulse_pct"], True)
        + 0.08 * pct_rank_series(df["dfat_yoy"], True)
        + 0.08 * pct_rank_series(df["ccr_3y"], True)
        + 0.06 * pct_rank_series(df["dccc_yoy"], False)
        + 0.06 * pct_rank_series(df["d_debt_to_op"], False)
        + 0.08 * pct_rank_series(df["droce_ttm"], True)
        + 0.06 * pct_rank_series(df["bs_net_dir"], True)
    )
    # BFSI 1F score (computed in absolute/threshold + peer sense since only 4 BFSI buckets)
    p1_bfsi = pd.Series(50.0, index=df.index)
    for i, r in df.iterrows():
        if r["engine_mode"] == "BFSI_1F":
            s = 50.0
            if np.isfinite(r["nii_yoy"]):
                s += clip((r["nii_yoy"] - 10.0) * 1.0, -15.0, 15.0)
            if np.isfinite(r["dnim_bps"]):
                s += clip(r["dnim_bps"] / 20.0, -10.0, 10.0)
            if np.isfinite(r["roa_ttm"]):
                s += clip((r["roa_ttm"] - 1.2) * 10.0, -12.0, 12.0)
            if np.isfinite(r["dgnpa_yoy"]):
                s += clip(-r["dgnpa_yoy"] * 18.0, -18.0, 18.0)
            if np.isfinite(r["dnnpa_qoq"]):
                s += clip(-r["dnnpa_qoq"] * 25.0, -12.0, 12.0)
            if np.isfinite(r["bs_net_dir"]):
                s += clip(r["bs_net_dir"] * 0.20, -10.0, 10.0)
            p1_bfsi.loc[i] = clip(s, 5.0, 95.0)

    # Realty CFO score
    p1_realty = (
        0.35 * pct_rank_series(df["cfo_mcap_pct"], True)
        + 0.25 * pct_rank_series(df["cfo_yoy_pos_pct"], True)
        + 0.20 * pct_rank_series(df["bor_yoy_pct"], False)
        + 0.20 * pct_rank_series(df["bs_net_dir"], True)
    )
    # Telecom FCF/OPM score
    p1_telecom = (
        0.30 * pct_rank_series(df["dopm_yoy"], True)
        + 0.25 * pct_rank_series(df["sales_yoy"], True)
        + 0.25 * pct_rank_series(df["d_debt_to_op"], False)
        + 0.20 * pct_rank_series(df["bs_net_dir"], True)
    )

    df["P1_Fund"] = np.where(
        df["engine_mode"] == "BFSI_1F", p1_bfsi,
        np.where(df["engine_mode"] == "REALTY_CFO", p1_realty,
                 np.where(df["engine_mode"] == "TELECOM_FCF", p1_telecom, p1_std))
    )
    # Apply False-Start Veto penalty
    df["P1_Fund"] = np.where(df["p1_false_veto"], np.minimum(df["P1_Fund"] * 0.65, 38.0), df["P1_Fund"])

    # --- Pillar 2 Score (Standard + OOS Fallback + Paradox Immunity + Bubble/Peak Caps) ---
    r_cmp = pct_rank_series(df["cmp_capw"], False)
    r_str = pct_rank_series(df["stretch_med"], False)
    r_exc = pct_rank_series(df["ex_cagr_med"], True)
    r_der = pct_rank_series(df["derate_pct"], False)
    r_gap = pct_rank_series(df["pb_roe_gap"], False)
    r_pbz = pct_rank_series(df["pb_z6y"], False)
    r_ev5 = pct_rank_series(df["ev_op5y"], False)
    r_evg = pct_rank_series(df["ev_gb"], False)
    r_cc = pct_rank_series(df["cc_pct"], True)

    p2_std = 0.22 * r_cmp + 0.14 * r_str + 0.14 * r_exc + 0.08 * r_der + 0.18 * r_gap + 0.12 * r_pbz + 0.07 * r_ev5 + 0.05 * r_cc
    p2_oos = 0.30 * r_gap + 0.30 * r_pbz + 0.20 * r_ev5 + 0.20 * r_evg
    p2_trough = 0.35 * r_pbz + 0.35 * r_evg + 0.30 * r_ev5  # Trough High-P/E Immunity!

    df["P2_Val"] = np.where(df["cyc_trough_paradox"], np.maximum(p2_trough, 62.0),
                            np.where(df["oos_fallback"], p2_oos, p2_std))
    df["P2_Val"] = np.where(df["val_bubble_cap"], np.minimum(df["P2_Val"], 20.0), df["P2_Val"])
    df["P2_Val"] = np.where(df["cyc_peak_trap"], np.minimum(df["P2_Val"], 22.0), df["P2_Val"])

    # --- Pillar 3 Score (Exact Expert 3 Formula + Hard Stage Multipliers) ---
    b_mom = df["b_spread"].fillna(0.0) + 0.5 * df["d21_b50"].fillna(0.0)
    clust = 0.5 * df["bl_dens_eb"].fillna(0.16) + 0.5 * df["rd_dens_eb"].fillna(0.28)
    p3_raw = (
        0.25 * pct_rank_series(df["rs_struct"], True)
        + 0.20 * pct_rank_series(df["b200_now"], True)
        + 0.15 * pct_rank_series(b_mom, True)
        + 0.15 * pct_rank_series(df["slope200_21d"], True)
        + 0.15 * pct_rank_series(clust, True)
        + 0.10 * df["e_ext"].fillna(50.0)
    )
    stage_mult = df["stage_v2"].map({
        "STAGE_2A_TRUE_INFLECTION": 1.10,
        "STAGE_2B_HEALTHY_TREND": 1.00,
        "STAGE_1B_BASE_TIGHTENING": 0.80,
        "STAGE_1A_WASHOUT": 0.45,
        "STAGE_3_STEALTH_DISTRIBUTION": 0.35,
        "STAGE_4_DOWNCYCLE": 0.10,
    }).fillna(0.50)
    df["P3_Tech"] = (p3_raw * stage_mult).clip(0.0, 100.0)
    df["P3_Tech"] = np.where(df["stage_v2"] == "STAGE_3_STEALTH_DISTRIBUTION", np.minimum(df["P3_Tech"], 35.0), df["P3_Tech"])

    # --- Pillar 4 Score (Exact Expert 4 Microstructure & Institutional Flow) ---
    df["P4_Flow"] = (
        0.14 * pct_rank_series(df["ddeliv_20_126"], True)
        + 0.14 * pct_rank_series(df["deliv_ud_20"], True)
        + 0.12 * pct_rank_series(df["signed_dacc_20"], True)
        + 0.14 * pct_rank_series(df["pit_pead_net90"], True)
        + 0.14 * pct_rank_series(df["dinst_2q"], True)
        + 0.08 * pct_rank_series(df["b_inst_pct"], True)
        + 0.06 * pct_rank_series(df["prom_sig"], True)
        + 0.10 * pct_rank_series(df["handover_idx"], False)
        + 0.08 * pct_rank_series(df["ias_init_dens"] * df["ias_conv_rate"], True)
    )
    # Penalize severe churn / T2T retail mania
    df["P4_Flow"] = (df["P4_Flow"] - np.where(df["t2t_heat_63"] > 20.0, 8.0, 0.0) - np.where(df["churn_dist_20"] > 0.10, 8.0, 0.0)).clip(0.0, 100.0)

    # ================= PILLAR 5: FAMILY-WEIGHTED CYCLE START & CYCLE FALL RISK =================
    start_scores = []
    fall_scores = []
    verdicts = []
    flags_list = []

    for _, r in df.iterrows():
        wf, wv, wt, wfl = FAMILY_WEIGHTS.get(r["family"], (0.25, 0.25, 0.30, 0.20))
        if r["sub_industry"] == "Realty":
            wf, wv, wt, wfl = (0.15, 0.20, 0.40, 0.25)

        cs = wf * r["P1_Fund"] + wv * r["P2_Val"] + wt * r["P3_Tech"] + wfl * r["P4_Flow"] + r["p5_macro_mod"]

        # Structural Cycle-Start Synergy Bonus (only when NOT in S3/S4 or Bubble/False-Veto)
        if r["stage_v2"] == "STAGE_2A_TRUE_INFLECTION" and not r["p1_false_veto"] and not r["val_bubble_cap"]:
            cs += 6.0
        if np.isfinite(r["comm_pulse_pct"]) and r["comm_pulse_pct"] >= 15.0 and r["stage_v2"] in ("STAGE_2A_TRUE_INFLECTION", "STAGE_2B_HEALTHY_TREND", "STAGE_1B_BASE_TIGHTENING"):
            cs += 3.0
        if r["val_bubble_cap"] or r["cyc_peak_trap"]:
            cs = min(cs, 48.0)
        if r["stage_v2"] == "STAGE_4_DOWNCYCLE":
            cs = min(cs, 42.0)
        if r["stage_v2"] == "STAGE_3_STEALTH_DISTRIBUTION":
            cs = min(cs, 48.0)
        cs = clip(cs, 0.0, 100.0)

        # Orthogonal Cycle-Fall Risk Score (0-100): measures rollover / peak / distribution hazard
        fr = 15.0
        fl = []
        # Technical rollover hazards (0-35 pts)
        if r["tier2_climax_s3"]:
            fr += 32.0
            fl.append("TIER2_CLIMAX_S3")
        elif r["tier1_stealth_s3"]:
            fr += 26.0
            fl.append("TIER1_STEALTH_S3")
        elif r["stage_v2"] == "STAGE_3_STEALTH_DISTRIBUTION":
            fr += 20.0
            fl.append("STAGE3_DIST")
        elif r["stage_v2"] == "STAGE_4_DOWNCYCLE":
            fr += 24.0
            fl.append("STAGE4_BLEED")
        if r["ad_bear_div"] == 1:
            fr += 6.0
            fl.append("AD_BEAR_DIV")
        if np.isfinite(r["ew_minus_tw_63"]) and r["ew_minus_tw_63"] <= -5.0 and np.isfinite(r["dist_dma200"]) and r["dist_dma200"] > 0:
            fr += 5.0
            fl.append(f"NARROW_TOP(EW-TW={r['ew_minus_tw_63']:.1f}%)")

        # Valuation overheating hazards (0-25 pts)
        if r["val_bubble_cap"]:
            fr += 24.0
            fl.append(f"BUBBLE_CAP(PE={r['med_pe']:.0f}x,Gap={r['pb_roe_gap']:+.0f}pp)")
        if r["cyc_peak_trap"]:
            fr += 22.0
            fl.append(f"PEAK_LOW_PE_TRAP(PE={r['med_pe']:.1f}x,OPM_P={r['opm_rank12']:.0f}%)")
        if np.isfinite(r["pb_z6y"]) and r["pb_z6y"] >= 1.2:
            fr += 8.0
            fl.append(f"PB_Z6Y={r['pb_z6y']:+.2f}")
        if np.isfinite(r["derate_pct"]) and r["derate_pct"] >= 45.0:
            fr += 6.0
            fl.append(f"DERATE={r['derate_pct']:.0f}%")

        # Microstructure / Retail Handover hazards (0-22 pts)
        if np.isfinite(r["handover_idx"]) and r["handover_idx"] >= 0.20:
            fr += min(14.0, r["handover_idx"] * 22.0)
            fl.append(f"RETAIL_HANDOVER({r['handover_idx']:.2f})")
        if np.isfinite(r["dinst_2q"]) and r["dinst_2q"] <= -0.5:
            fr += 6.0
            fl.append(f"INST_SELL({r['dinst_2q']:+.1f}pp)")
        if np.isfinite(r["churn_dist_20"]) and r["churn_dist_20"] >= 0.08:
            fr += 6.0
            fl.append("CHURN_TOP")
        if np.isfinite(r["t2t_heat_63"]) and r["t2t_heat_63"] >= 20.0:
            fr += 5.0
            fl.append(f"T2T_HEAT({r['t2t_heat_63']:.0f}%)")

        # Fundamental Peak / Deterioration hazards (0-18 pts)
        if np.isfinite(r["opm_rank12"]) and r["opm_rank12"] >= 80.0 and np.isfinite(r["dopm_qoq"]) and r["dopm_qoq"] < -0.5:
            fr += 10.0
            fl.append("OPM_PEAK_ROLLOVER")
        if np.isfinite(r["dcwip_yoy"]) and r["dcwip_yoy"] >= 3.0 and np.isfinite(r["cwip_ratio"]) and r["cwip_ratio"] >= 15.0:
            fr += 6.0
            fl.append(f"CWIP_GLUT({r['cwip_ratio']:.0f}%)")
        if r["p1_false_veto"]:
            fr += 8.0
            fl.append(f"P1_VETO({r['p1_veto_reason']})")
        if r["p5_macro_mod"] <= -5.0:
            fr += 8.0
            fl.append(f"MACRO_HEADWIND({r['p5_macro_mod']:+.1f})")

        # Positive diagnostic badges
        if r["cyc_trough_paradox"]:
            fl.append("TROUGH_PE_IMMUNITY")
        if np.isfinite(r["comm_pulse_pct"]) and r["comm_pulse_pct"] >= 18.0:
            fl.append(f"COMM_PULSE({r['comm_pulse_pct']:.0f}%)")
        if np.isfinite(r["base_rec_gap"]) and r["base_rec_gap"] >= 12.0 and np.isfinite(r["dd_52w"]) and r["dd_52w"] >= -10.0:
            fl.append("MULTI_YR_BASE_BREAK")

        fr = clip(fr, 0.0, 100.0)

        # Actionable Cycle Verdict
        if r["stage_v2"] == "STAGE_2A_TRUE_INFLECTION" and cs >= 60.0 and fr < 52.0:
            vd = "PRIME_CYCLE_START"
        elif r["stage_v2"] in ("STAGE_2B_HEALTHY_TREND", "STAGE_2A_TRUE_INFLECTION") and fr >= 58.0:
            vd = "LATE_CYCLE_TRIM_ALERT"
        elif r["stage_v2"] == "STAGE_2B_HEALTHY_TREND" and cs >= 56.0 and fr < 58.0:
            vd = "RIDE_MID_UPCYCLE"
        elif r["stage_v2"] == "STAGE_3_STEALTH_DISTRIBUTION":
            vd = "LATE_CYCLE_TRIM_ALERT" if fr >= 48.0 else "NEUTRAL_MIXED"
        elif r["stage_v2"] == "STAGE_4_DOWNCYCLE":
            vd = "DEEP_TROUGH_WATCH" if (r["P1_Fund"] >= 52.0 and r["P2_Val"] >= 62.0 and not r["p1_false_veto"]) else "STAGE4_AVOID"
        elif r["stage_v2"] in ("STAGE_1B_BASE_TIGHTENING", "STAGE_1A_WASHOUT") and (r["P2_Val"] >= 58.0 or r["P1_Fund"] >= 55.0):
            vd = "DEEP_TROUGH_WATCH"
        else:
            vd = "NEUTRAL_MIXED"

        start_scores.append(round(cs, 1))
        fall_scores.append(round(fr, 1))
        verdicts.append(vd)
        flags_list.append(" | ".join(fl))

    df["Cycle_Start_Score"] = start_scores
    df["Cycle_Fall_Risk"] = fall_scores
    df["Cycle_Verdict"] = verdicts
    df["Diagnostic_Flags"] = flags_list

    # Round float columns cleanly
    for c in ["P1_Fund", "P2_Val", "P3_Tech", "P4_Flow", "opm_med", "dopm_yoy", "dopm_qoq", "opm_rank12",
              "sales_yoy", "sales_accel", "oplev_spread", "cwip_ratio", "dcwip_yoy", "comm_pulse_pct",
              "ccr_1y", "ccr_3y", "roce_ttm", "droce_ttm", "bs_score_med", "bs_net_dir",
              "cmp_capw", "stretch_med", "ex_cagr_med", "derate_pct", "med_pe", "med_pb", "pb_roe_gap", "pb_z6y", "ev_op5y", "ev_gb",
              "dist_dma200", "slope200_21d", "slope200_63d", "b200_now", "b50_now", "b_spread", "mrs_now", "rs_63", "rs_126", "rs_252",
              "bl_dens_eb", "rd_dens_eb", "ddeliv_20_126", "deliv_ud_20", "signed_dacc_20", "dinst_2q", "b_inst_pct", "handover_idx", "pit_pead_net90"]:
        if c in df.columns:
            df[c] = df[c].round(2)

    df = df.sort_values(["Cycle_Start_Score", "Cycle_Fall_Risk"], ascending=[False, True]).reset_index(drop=True)

    # Save CSV + JSON
    csv_out = os.path.join(STORE, "sub_industry_5pillar_pulse_2026_12_02.csv")
    json_out = os.path.join(STORE, "sub_industry_5pillar_pulse_2026_12_02.json")
    df.to_csv(csv_out, index=False)

    # Historical 2026 Trap Audit (verify Stage-V2 caught Apr/Jun/Sep 2026 Dashboard traps!)
    trap_audit = []
    trap_checks = [
        ("Power", "2026-04-30"),
        ("Power", "2026-06-30"),
        ("Construction", "2026-04-30"),
        ("Construction", "2026-06-30"),
        ("Ferrous Metals", "2026-06-30"),
        ("Electrical Equipment", "2026-09-30"),
    ]
    for tb, tdt in trap_checks:
        e_l = [e for e in bucket_eids_liq2.get(tb, []) if e in m_tr.columns]
        e_b = [e for e in bucket_eids_all.get(tb, []) if e in m_tr.columns]
        if not e_l:
            continue
        pos_i = int(dt_idx.searchsorted(pd.Timestamp(tdt), side="right") - 1)
        if pos_i < 210:
            continue
        r_ew = m_ret[e_l].iloc[:pos_i + 1].mean(axis=1).fillna(0.0)
        idx_ew = (1.0 + r_ew).cumprod() * 100.0
        dma200 = idx_ew.rolling(200, min_periods=120).mean()
        d200 = float((idx_ew.iloc[-1] / dma200.iloc[-1] - 1.0) * 100.0)
        sl21 = float((dma200.iloc[-1] / dma200.iloc[-22] - 1.0) * 100.0)
        sl63 = float((dma200.iloc[-1] / dma200.iloc[-64] - 1.0) * 100.0)
        b200_v = float(s_above200[e_b].iloc[pos_i].mean() * 100.0)
        b50_v = float(s_above50[e_b].iloc[pos_i].mean() * 100.0)
        rs_l = idx_ew / n500_al.iloc[:pos_i + 1]
        rs63_v = float((rs_l.iloc[-1] / rs_l.iloc[-64] - 1.0) * 100.0)
        # Forward 63d return (or to end)
        end_i = min(T - 1, pos_i + 63)
        r_fwd = m_ret[e_l].iloc[pos_i + 1:end_i + 1].mean(axis=1).fillna(0.0)
        fwd_ret = float(((1.0 + r_fwd).prod() - 1.0) * 100.0)
        caught_why = []
        if sl63 < -1.5 or sl21 < -0.25:
            caught_why.append(f"FALLING_DMA200(sl63={sl63:+.1f}%,sl21={sl21:+.2f}%)")
        if b200_v < 45.0:
            caught_why.append(f"WEAK_B200({b200_v:.1f}%)")
        if (b50_v - b200_v) <= -15.0 and b50_v < 48.0:
            caught_why.append(f"STEALTH_S3_BSPREAD({b50_v - b200_v:+.1f}pp)")
        trap_audit.append({
            "bucket": tb, "date": str(dt_idx[pos_i].date()),
            "dist_dma200": round(d200, 1), "slope200_21d": round(sl21, 2), "slope200_63d": round(sl63, 2),
            "b200": round(b200_v, 1), "b50": round(b50_v, 1), "b_spread": round(b50_v - b200_v, 1),
            "rs_63": round(rs63_v, 1), "fwd_63d_ret_pct": round(fwd_ret, 1),
            "v2_filter_caught": " | ".join(caught_why) if caught_why else "NOT_CAUGHT",
        })

    payload = {
        "as_of_date": str(max_dt.date()),
        "n_buckets": len(df),
        "median_fq_coverage_pct": round(float(df["fq_cov_pct"].median()), 1),
        "verdict_counts": df["Cycle_Verdict"].value_counts().to_dict(),
        "stage_v2_counts": df["stage_v2"].value_counts().to_dict(),
        "macro_snapshot": macro_snap,
        "historical_2026_trap_audit": trap_audit,
        "target_8": df[df["is_target_8"]].to_dict("records"),
        "top_15_cycle_start": df[df["n_liq"] >= 4].head(15).to_dict("records"),
        "top_15_cycle_fall_risk": df[df["n_liq"] >= 4].sort_values("Cycle_Fall_Risk", ascending=False).head(15).to_dict("records"),
        "deep_trough_watchlist": df[(df["n_liq"] >= 4) & (df["Cycle_Verdict"] == "DEEP_TROUGH_WATCH")].to_dict("records"),
    }
    with open(json_out, "w") as f:
        json.dump(payload, f, indent=2, default=str)

    # Console Executive Printout
    print(f"\nSaved {csv_out} & {json_out}")
    print(f"Median FQ Coverage: {payload['median_fq_coverage_pct']}% | Verdicts: {payload['verdict_counts']}")
    print(f"Stage V2 Counts: {payload['stage_v2_counts']}")

    cols_show = ["sub_industry", "n_liq", "stage_v2", "P1_Fund", "P2_Val", "P3_Tech", "P4_Flow", "p5_macro_mod", "Cycle_Start_Score", "Cycle_Fall_Risk", "Cycle_Verdict"]
    print("\n=== TARGET-8 SUB-INDUSTRIES (5-PILLAR SCOREBOARD) ===")
    print(df[df["is_target_8"]][cols_show].to_string(index=False))

    print("\n=== TOP 15 CYCLE START CANDIDATES (n_liq >= 4) ===")
    print(df[df["n_liq"] >= 4].head(15)[cols_show].to_string(index=False))

    print("\n=== TOP 15 HIGHEST CYCLE-FALL RISK WARNINGS (n_liq >= 4) ===")
    print(df[df["n_liq"] >= 4].sort_values("Cycle_Fall_Risk", ascending=False).head(15)[cols_show + ["Diagnostic_Flags"]].to_string(index=False))

    print("\n=== DEEP TROUGH WATCHLIST (Fundamentals/Val Inflecting, Awaiting Stage-2 Trigger) ===")
    dt_df = df[(df["n_liq"] >= 4) & (df["Cycle_Verdict"] == "DEEP_TROUGH_WATCH")]
    print(dt_df[cols_show + ["Diagnostic_Flags"]].to_string(index=False))

    print("\n=== 2026 DASHBOARD TRAP REPLAY AUDIT ===")
    print(pd.DataFrame(trap_audit).to_string(index=False))


if __name__ == "__main__":
    main()
