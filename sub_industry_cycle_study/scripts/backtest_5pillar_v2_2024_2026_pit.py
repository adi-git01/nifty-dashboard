"""Strictly Point-in-Time (PIT) Monthly Replay of Locked 15-Parameter V2 5-Pillar Cycle Pulse (2024-01 .. 2026-12).

Zero Lookahead Enforcement:
  - Quarterly fundamentals (FQ): visible only when period_end + 55 calendar days <= eval_date
  - Annual/Semi-annual BS & CF (FA): visible only when period_end + 60 calendar days <= eval_date
  - Shareholding (SHP): visible only when quarter_end + 45 calendar days <= eval_date
  - Valuation (P2): strictly PIT using historical adj_pr_close scaled mcap & lagged book/earnings/6Y PB_Z (NO static valuation_snapshot.csv!)
  - Technicals (P3) & Microstructure (P4): strictly trailing daily data <= eval_date
  - Macro (P5): strictly trailing pit_macro_daily + yf_macro_enrichment <= eval_date

Evaluates all 63 sub-industries at every month-end from 2024-01-31 through 2026-09-30 (33 checkpoints with full 63d fwd returns,
30 checkpoints with full 126d fwd returns through 2026-12-02), and audits:
  1. Verdict-level fwd 63d & 126d raw/excess returns and Nifty-500 beat rate vs naive Top-10 rs_63 momentum
  2. Biggest RIGHT calls (caught Cycle Starts & avoided Cycle Falls)
  3. Biggest MISSES (False Positives: bad buys; False Negatives: missed rallies / premature trim alerts)
  4. Target-8 chronological 2024-2026 timeline & hit/miss autopsy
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

TARGET_8 = [
    "Banks_Core",
    "MFI_Microfinance",
    "Dairy_Products",
    "Ferrous Metals",
    "Non_Ferrous_Expanded",
    "Chemicals & Petrochemicals",
    "Pharmaceuticals & Biotechnology",
    "Defense_Expanded",
]

BFSI_BUCKETS = {"Banks_Core", "MFI_Microfinance", "Finance", "Insurance"}
REALTY_BUCKETS = {"Realty"}
TELECOM_BUCKETS = {"Telecom - Services"}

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


def clip(v: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, v))) if np.isfinite(v) else np.nan


def s_med(vals) -> float:
    a = np.asarray(vals, dtype=float)
    a = a[np.isfinite(a)]
    return float(np.median(a)) if len(a) > 0 else np.nan


def s_mean(vals) -> float:
    a = np.asarray(vals, dtype=float)
    a = a[np.isfinite(a)]
    return float(np.mean(a)) if len(a) > 0 else np.nan


def pct_rank(s: pd.Series, higher_is_better: bool = True, neutral: float = 50.0) -> pd.Series:
    v = s.replace([np.inf, -np.inf], np.nan)
    if v.notna().sum() < 3:
        return pd.Series(neutral, index=s.index)
    r = v.rank(pct=True, method="average") * 100.0
    if not higher_is_better:
        r = 100.0 - r
    return r.fillna(neutral)


def load_fundamentals_indexed():
    fa1 = pd.read_csv(os.path.join(REPO, "fundamentals_annual.csv"))
    fa2 = pd.read_csv(os.path.join(REPO, "fundamentals_ext_annual.csv"))
    fa = pd.concat([fa1, fa2], ignore_index=True)
    fa["sym"] = fa["ticker"].map(norm_t)
    fa["basis_prio"] = np.where(fa["basis"].fillna("").str.lower() == "consolidated", 0, 1)
    fa = fa.sort_values(["sym", "field", "period", "basis_prio"]).drop_duplicates(["sym", "field", "period"], keep="first")
    fa["value"] = pd.to_numeric(fa["value"], errors="coerce")
    fa["dt"] = pd.to_datetime(fa["period"], errors="coerce")

    fq1 = pd.read_csv(os.path.join(REPO, "fundamentals_quarterly.csv"))
    fq2 = pd.read_csv(os.path.join(REPO, "fundamentals_ext_quarterly.csv"))
    fq = pd.concat([fq1, fq2], ignore_index=True)
    fq["sym"] = fq["ticker"].map(norm_t)
    fq = fq.drop_duplicates(["sym", "field", "period"], keep="first")
    fq["value"] = pd.to_numeric(fq["value"], errors="coerce")
    fq = fq[fq["period"].str.endswith(("-03-31", "-06-30", "-09-30", "-12-31"))].copy()
    fq["dt"] = pd.to_datetime(fq["period"], errors="coerce")

    # PIT anchor mcap_cr on latest date (2026-11-29) for back-projecting historical mcap via split-adjusted adj_pr_close
    pit_mcap = fa[fa["field"] == "mcap_cr"].sort_values("period").drop_duplicates("sym", keep="last").set_index("sym")["value"].to_dict()

    # Pre-index by (sym, field) -> (dates_ns_array, vals_array, periods_list) for ultra-fast PIT slicing
    def build_idx(df_in: pd.DataFrame, keep_fields: set) -> Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray, List[str]]]]:
        sub = df_in[df_in["field"].isin(keep_fields)].dropna(subset=["value", "dt"]).sort_values(["sym", "field", "dt"])
        out: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray, List[str]]]] = {}
        for (sym, fld), g in sub.groupby(["sym", "field"], sort=False):
            out.setdefault(sym, {})[fld] = (
                g["dt"].values.astype("datetime64[ns]"),
                g["value"].values.astype(float),
                g["period"].tolist(),
            )
        return out

    fa_bs_f = {"borrowings", "eq_cap", "reserves", "fixed_assets", "cwip", "total_liab"}
    fa_fy_f = {"cfo", "debtor_days", "dep", "op", "np", "pbt", "roce", "sales"}
    fq_f = {"sales", "op", "opm", "np", "interest", "other_income", "gnpa", "nnpa", "fii", "dii", "promoters", "holders"}

    idx_bs = build_idx(fa[fa["period"].str.endswith(("-03-31", "-09-30"))], fa_bs_f)
    idx_fy = build_idx(fa[fa["period"].str.endswith("-03-31")], fa_fy_f)
    idx_q = build_idx(fq, fq_f)
    return idx_bs, idx_fy, idx_q, pit_mcap


def get_pit_series(store: dict, sym: str, fld: str, cutoff_dt: np.datetime64) -> Tuple[np.ndarray, List[str]]:
    d = store.get(sym)
    if not d or fld not in d:
        return np.empty(0, dtype=float), []
    dts, vals, pers = d[fld]
    k = int(np.searchsorted(dts, cutoff_dt, side="right"))
    if k == 0:
        return np.empty(0, dtype=float), []
    return vals[:k], pers[:k]


def find_prev_year(vals: np.ndarray, pers: List[str], target_p: str) -> float:
    prev_p = f"{int(target_p[:4]) - 1}{target_p[4:]}"
    for i in range(len(pers) - 1, -1, -1):
        if pers[i] == prev_p:
            return float(vals[i])
    return np.nan


def compute_pit_stock_fundamentals(
    eval_dt: pd.Timestamp,
    syms: List[str],
    idx_bs: dict,
    idx_fy: dict,
    idx_q: dict,
    pit_mcap: dict,
    pr_ratio_map: Dict[str, float],
    mp_hist_map: Dict[str, Tuple[np.ndarray, np.ndarray]],
) -> pd.DataFrame:
    """Strictly PIT stock fundamental + valuation + SHP features as of eval_dt."""
    cut_q = np.datetime64(eval_dt - pd.Timedelta(days=55))
    cut_fa = np.datetime64(eval_dt - pd.Timedelta(days=60))
    cut_shp = np.datetime64(eval_dt - pd.Timedelta(days=45))
    eval_ns = np.datetime64(eval_dt)

    rows = []
    for sym in syms:
        # Estimated PIT market cap = latest mcap * (adj_pr_t / adj_pr_latest)
        m_now = pit_mcap.get(sym, np.nan)
        pr_rat = pr_ratio_map.get(sym, np.nan)
        mcap_t = m_now * pr_rat if (np.isfinite(m_now) and np.isfinite(pr_rat) and pr_rat > 0) else np.nan

        # Quarterly P&L
        q_opm_v, q_opm_p = get_pit_series(idx_q, sym, "opm", cut_q)
        q_sal_v, q_sal_p = get_pit_series(idx_q, sym, "sales", cut_q)
        q_op_v, q_op_p = get_pit_series(idx_q, sym, "op", cut_q)
        q_np_v, q_np_p = get_pit_series(idx_q, sym, "np", cut_q)
        q_int_v, q_int_p = get_pit_series(idx_q, sym, "interest", cut_q)
        q_oi_v, q_oi_p = get_pit_series(idx_q, sym, "other_income", cut_q)
        q_gnpa_v, q_gnpa_p = get_pit_series(idx_q, sym, "gnpa", cut_q)
        q_nnpa_v, q_nnpa_p = get_pit_series(idx_q, sym, "nnpa", cut_q)

        # OPM YoY, QoQ, 12Q rank
        dopm_yoy = dopm_qoq = opm_rank12 = np.nan
        if len(q_opm_v) >= 2:
            dopm_qoq = float(q_opm_v[-1] - q_opm_v[-2])
        if len(q_opm_v) >= 5:
            v_y1 = find_prev_year(q_opm_v, q_opm_p, q_opm_p[-1])
            if np.isfinite(v_y1):
                dopm_yoy = float(q_opm_v[-1] - v_y1)
            win12 = q_opm_v[-12:]
            if len(win12) >= 6:
                opm_rank12 = float(np.mean(win12 <= q_opm_v[-1]) * 100.0)

        # Sales YoY & Accel
        sales_yoy = sales_accel = np.nan
        if len(q_sal_v) >= 5:
            s_y1 = find_prev_year(q_sal_v, q_sal_p, q_sal_p[-1])
            if np.isfinite(s_y1) and abs(s_y1) > 1.0:
                sales_yoy = clip((q_sal_v[-1] / s_y1 - 1.0) * 100.0, -80.0, 200.0)
            if len(q_sal_v) >= 7 and np.isfinite(sales_yoy):
                s_p2_y1 = find_prev_year(q_sal_v, q_sal_p, q_sal_p[-3])
                if np.isfinite(s_p2_y1) and abs(s_p2_y1) > 1.0:
                    sales_accel = clip(sales_yoy - (q_sal_v[-3] / s_p2_y1 - 1.0) * 100.0, -100.0, 100.0)

        ttm_op = float(np.sum(q_op_v[-4:])) if len(q_op_v) >= 4 else np.nan
        ttm_op_prev = float(np.sum(q_op_v[-8:-4])) if len(q_op_v) >= 8 else np.nan
        ttm_np = float(np.sum(q_np_v[-4:])) if len(q_np_v) >= 4 else np.nan
        ttm_oi = float(np.sum(q_oi_v[-4:])) if len(q_oi_v) >= 4 else np.nan

        # Balance sheet & annual CF
        bor_v, bor_p = get_pit_series(idx_bs, sym, "borrowings", cut_fa)
        eq_v, eq_p = get_pit_series(idx_bs, sym, "eq_cap", cut_fa)
        res_v, res_p = get_pit_series(idx_bs, sym, "reserves", cut_fa)
        fa_v, fa_p = get_pit_series(idx_bs, sym, "fixed_assets", cut_fa)
        cw_v, cw_p = get_pit_series(idx_bs, sym, "cwip", cut_fa)
        tl_v, tl_p = get_pit_series(idx_bs, sym, "total_liab", cut_fa)

        cfo_v, _ = get_pit_series(idx_fy, sym, "cfo", cut_fa)
        op_fy_v, _ = get_pit_series(idx_fy, sym, "op", cut_fa)
        dep_fy_v, _ = get_pit_series(idx_fy, sym, "dep", cut_fa)
        pbt_fy_v, _ = get_pit_series(idx_fy, sym, "pbt", cut_fa)
        roce_fy_v, _ = get_pit_series(idx_fy, sym, "roce", cut_fa)
        deb_fy_v, _ = get_pit_series(idx_fy, sym, "debtor_days", cut_fa)

        bor_now = float(bor_v[-1]) if len(bor_v) else np.nan
        nw_now = float(eq_v[-1] + res_v[-1]) if (len(eq_v) and len(res_v)) else np.nan
        tl_now = float(tl_v[-1]) if len(tl_v) else np.nan
        gb_now = float(fa_v[-1] + (cw_v[-1] if len(cw_v) else 0.0)) if len(fa_v) else np.nan
        dep_1y = float(dep_fy_v[-1]) if len(dep_fy_v) else np.nan
        cfo_1y = float(cfo_v[-1]) if len(cfo_v) else np.nan

        ccr_1y = clip(cfo_1y / op_fy_v[-1], -2.0, 3.0) if (len(cfo_v) and len(op_fy_v) and op_fy_v[-1] > 1.0) else np.nan
        ddeb_yoy = float(deb_fy_v[-1] - deb_fy_v[-2]) if len(deb_fy_v) >= 2 else np.nan
        oi_to_pbt = clip((ttm_oi / pbt_fy_v[-1]) * 100.0, -50.0, 200.0) if (np.isfinite(ttm_oi) and len(pbt_fy_v) and pbt_fy_v[-1] > 1.0) else np.nan

        debt_to_op = clip(bor_now / ttm_op, -5.0, 20.0) if (np.isfinite(bor_now) and np.isfinite(ttm_op) and ttm_op > 1.0) else np.nan
        d_debt_to_op = np.nan
        if np.isfinite(debt_to_op) and len(bor_v) >= 2 and np.isfinite(ttm_op_prev) and ttm_op_prev > 1.0:
            bor_y1 = find_prev_year(bor_v, bor_p, bor_p[-1])
            if not np.isfinite(bor_y1):
                bor_y1 = float(bor_v[-2])
            d_debt_to_op = clip(debt_to_op - (bor_y1 / ttm_op_prev), -10.0, 10.0)

        bor_yoy_pct = np.nan
        if len(bor_v) >= 2:
            b_y1 = find_prev_year(bor_v, bor_p, bor_p[-1])
            if not np.isfinite(b_y1):
                b_y1 = float(bor_v[-2])
            if b_y1 > 1.0:
                bor_yoy_pct = clip((bor_now / b_y1 - 1.0) * 100.0, -90.0, 300.0)

        cfo_mcap_pct = clip((cfo_1y / mcap_t) * 100.0, -50.0, 50.0) if (np.isfinite(cfo_1y) and np.isfinite(mcap_t) and mcap_t > 10.0) else np.nan
        cfo_yoy_pos = 1.0 if (len(cfo_v) >= 2 and cfo_v[-1] > cfo_v[-2] and cfo_v[-1] > 0) else (0.0 if len(cfo_v) >= 2 else np.nan)

        # ROCE_TTM & delta
        droce_ttm = np.nan
        if np.isfinite(ttm_op) and np.isfinite(dep_1y) and np.isfinite(nw_now) and np.isfinite(bor_now):
            ce = nw_now + bor_now
            if ce > 5.0:
                roce_ttm = clip(((ttm_op - dep_1y) / ce) * 100.0, -50.0, 100.0)
                if len(roce_fy_v) >= 2:
                    droce_ttm = clip(roce_ttm - float(roce_fy_v[-2]), -40.0, 40.0)
                elif len(roce_fy_v) == 1:
                    droce_ttm = clip(roce_ttm - float(roce_fy_v[-1]), -40.0, 40.0)
        elif len(roce_fy_v) >= 2:
            droce_ttm = clip(float(roce_fy_v[-1] - roce_fy_v[-2]), -40.0, 40.0)

        # BFSI 1F
        nii_yoy = dnim_bps = roa_ttm = roe_ttm = dgnpa_yoy = dnnpa_qoq = np.nan
        if len(q_sal_v) >= 5 and len(q_int_v) >= 5:
            int_m = dict(zip(q_int_p, q_int_v))
            p0 = q_sal_p[-1]
            p_y1 = f"{int(p0[:4]) - 1}{p0[4:]}"
            if p0 in int_m and p_y1 in int_m:
                s_y1 = find_prev_year(q_sal_v, q_sal_p, p0)
                if np.isfinite(s_y1):
                    nii0 = float(q_sal_v[-1] - int_m[p0])
                    nii1 = float(s_y1 - int_m[p_y1])
                    if nii1 > 1.0:
                        nii_yoy = clip((nii0 / nii1 - 1.0) * 100.0, -60.0, 150.0)
                    if np.isfinite(tl_now) and tl_now > 10.0 and len(tl_v) >= 2:
                        tl_y1 = find_prev_year(tl_v, tl_p, tl_p[-1])
                        if not np.isfinite(tl_y1):
                            tl_y1 = float(tl_v[-2])
                        if tl_y1 > 10.0:
                            dnim_bps = clip(((4.0 * nii0 / tl_now) - (4.0 * nii1 / tl_y1)) * 10000.0, -500.0, 500.0)

        if np.isfinite(ttm_np) and np.isfinite(tl_now) and tl_now > 10.0:
            roa_ttm = clip((ttm_np / tl_now) * 100.0, -10.0, 20.0)
        if np.isfinite(ttm_np) and np.isfinite(nw_now) and nw_now > 5.0:
            roe_ttm = clip((ttm_np / nw_now) * 100.0, -60.0, 80.0)
        if len(q_gnpa_v) >= 5:
            g_y1 = find_prev_year(q_gnpa_v, q_gnpa_p, q_gnpa_p[-1])
            if np.isfinite(g_y1):
                dgnpa_yoy = float(q_gnpa_v[-1] - g_y1)
        if len(q_nnpa_v) >= 2:
            dnnpa_qoq = float(q_nnpa_v[-1] - q_nnpa_v[-2])

        # PIT Valuation (PE, PB, PB_ROE_GAP, EV_OP5Y, EV_GB, PIT PB_Z6Y!)
        ev_t = (mcap_t + (bor_now if np.isfinite(bor_now) else 0.0)) if np.isfinite(mcap_t) else np.nan
        pe_t = clip(mcap_t / ttm_np, 0.0, 300.0) if (np.isfinite(mcap_t) and np.isfinite(ttm_np) and ttm_np > 0.5) else np.nan
        loss_m = 1.0 if (np.isfinite(ttm_np) and ttm_np <= 0.0) else 0.0
        pb_t = clip(mcap_t / nw_now, 0.05, 60.0) if (np.isfinite(mcap_t) and np.isfinite(nw_now) and nw_now > 1.0) else np.nan
        pb_roe_gap = clip((0.06 + 0.065 * pb_t) * 100.0 - roe_ttm, -60.0, 150.0) if (np.isfinite(pb_t) and np.isfinite(roe_ttm)) else np.nan
        ev_op5y = np.nan
        if np.isfinite(ev_t) and len(op_fy_v) >= 3:
            mop5 = float(np.mean(op_fy_v[-5:]))
            if mop5 > 1.0:
                ev_op5y = clip(ev_t / mop5, 0.5, 150.0)
        ev_gb = clip(ev_t / gb_now, 0.1, 40.0) if (np.isfinite(ev_t) and np.isfinite(gb_now) and gb_now > 1.0) else np.nan

        # Strictly PIT PB_Z6Y using monthly_prices <= eval_dt and BS net worth <= eval_dt - 60d
        pb_z6y = np.nan
        if sym in mp_hist_map and np.isfinite(mcap_t) and len(eq_v) and len(res_v):
            mp_dts, mp_px = mp_hist_map[sym]
            k_m = int(np.searchsorted(mp_dts, eval_ns, side="right"))
            if k_m >= 18:
                m_dts_sub = mp_dts[:k_m]
                m_px_sub = mp_px[:k_m]
                p_cur = m_px_sub[-1]
                if p_cur > 0:
                    # Build historical NW lookup up to cut_fa
                    d_bs_s = idx_bs.get(sym, {})
                    eq_dts_all, eq_vals_all, _ = d_bs_s.get("eq_cap", (np.empty(0), np.empty(0), []))
                    rs_dts_all, rs_vals_all, _ = d_bs_s.get("reserves", (np.empty(0), np.empty(0), []))
                    if len(eq_dts_all) and len(rs_dts_all):
                        ke = int(np.searchsorted(eq_dts_all, cut_fa, side="right"))
                        kr = int(np.searchsorted(rs_dts_all, cut_fa, side="right"))
                        if ke >= 2 and kr >= 2:
                            # Align common dates
                            nw_m = {}
                            for dt_x, v_x in zip(eq_dts_all[:ke], eq_vals_all[:ke]):
                                nw_m[dt_x] = v_x
                            nw_dts_l, nw_vals_l = [], []
                            for dt_x, v_x in zip(rs_dts_all[:kr], rs_vals_all[:kr]):
                                if dt_x in nw_m and (nw_m[dt_x] + v_x) > 1.0:
                                    nw_dts_l.append(dt_x)
                                    nw_vals_l.append(nw_m[dt_x] + v_x)
                            if len(nw_dts_l) >= 2:
                                nw_dts_arr = np.array(nw_dts_l, dtype="datetime64[ns]")
                                nw_vals_arr = np.array(nw_vals_l, dtype=float)
                                lag_m_dts = m_dts_sub - np.timedelta64(60, "D")
                                j_idx = np.searchsorted(nw_dts_arr, lag_m_dts, side="right") - 1
                                ok_j = j_idx >= 0
                                if ok_j.sum() >= 18:
                                    est_mc = mcap_t * (m_px_sub[ok_j] / p_cur)
                                    pb_h = est_mc / nw_vals_arr[j_idx[ok_j]]
                                    pb_h = pb_h[np.isfinite(pb_h) & (pb_h > 0.05) & (pb_h < 80.0)]
                                    if len(pb_h) >= 18:
                                        lpb = np.log(pb_h)
                                        sd = float(np.std(lpb, ddof=1))
                                        if sd > 1e-4:
                                            pb_z6y = clip((lpb[-1] - float(np.mean(lpb))) / sd, -3.5, 3.5)

        # Strictly PIT SHP (45d lag)
        fii_v, fii_p = get_pit_series(idx_q, sym, "fii", cut_shp)
        dii_v, dii_p = get_pit_series(idx_q, sym, "dii", cut_shp)
        prm_v, prm_p = get_pit_series(idx_q, sym, "promoters", cut_shp)
        hld_v, hld_p = get_pit_series(idx_q, sym, "holders", cut_shp)

        dinst_2q = prom_sig = handover_idx = np.nan
        f_m = dict(zip(fii_p, fii_v))
        d_m = dict(zip(dii_p, dii_v))
        ip = sorted(set(f_m) | set(d_m))
        if len(ip) >= 3:
            dinst_2q = clip((f_m.get(ip[-1], 0.0) + d_m.get(ip[-1], 0.0)) - (f_m.get(ip[-3], 0.0) + d_m.get(ip[-3], 0.0)), -30.0, 30.0)
        if len(prm_v) >= 3:
            pr0, pr2 = float(prm_v[-1]), float(prm_v[-3])
            prom_sig = 0.0 if (pr2 > 74.9 and pr0 >= 73.5 and pr0 < pr2) else clip(pr0 - pr2, -30.0, 30.0)
        if len(hld_v) >= 3 and hld_v[-1] > 10 and hld_v[-3] > 10:
            ln_h = math.log(hld_v[-1] / hld_v[-3])
            ip_chg = (dinst_2q if np.isfinite(dinst_2q) else 0.0) + (prom_sig if np.isfinite(prom_sig) else 0.0)
            handover_idx = clip(ln_h * max(0.0, -ip_chg), 0.0, 20.0)

        rows.append({
            "sym": sym, "mcap_t": mcap_t,
            "dopm_yoy": dopm_yoy, "dopm_qoq": dopm_qoq, "opm_rank12": opm_rank12,
            "sales_yoy": sales_yoy, "sales_accel": sales_accel, "droce_ttm": droce_ttm,
            "d_debt_to_op": d_debt_to_op, "debt_to_op": debt_to_op, "bor_yoy_pct": bor_yoy_pct,
            "ccr_1y": ccr_1y, "ddeb_yoy": ddeb_yoy, "oi_to_pbt": oi_to_pbt,
            "cfo_mcap_pct": cfo_mcap_pct, "cfo_yoy_pos": cfo_yoy_pos,
            "nii_yoy": nii_yoy, "dnim_bps": dnim_bps, "roa_ttm": roa_ttm, "roe_ttm": roe_ttm,
            "dgnpa_yoy": dgnpa_yoy, "dnnpa_qoq": dnnpa_qoq,
            "pe_t": pe_t, "loss_m": loss_m, "pb_t": pb_t, "pb_roe_gap": pb_roe_gap,
            "pb_z6y": pb_z6y, "ev_op5y": ev_op5y, "ev_gb": ev_gb,
            "dinst_2q": dinst_2q, "handover_idx": handover_idx,
        })
    return pd.DataFrame(rows).set_index("sym")


def compute_pit_macro_mods(eval_dt: pd.Timestamp, macro_df: pd.DataFrame, yf_df: pd.DataFrame) -> Dict[str, float]:
    """Strictly causal PIT macro transmission modifiers as of eval_dt."""
    m_sub = macro_df[macro_df["date"] <= eval_dt]
    y_sub = yf_df[yf_df.index <= eval_dt]
    if len(m_sub) < 65:
        return {}
    last = m_sub.iloc[-1]
    prev63 = m_sub.iloc[-64]

    def m63(col: str) -> float:
        v1 = float(last[col]) if pd.notna(last[col]) else np.nan
        v0 = float(prev63[col]) if pd.notna(prev63[col]) else np.nan
        return (v1 / v0 - 1.0) * 100.0 if (np.isfinite(v1) and np.isfinite(v0) and abs(v0) > 1e-6) else 0.0

    def yret(col: str, days: int = 63) -> float:
        if col not in y_sub.columns:
            return 0.0
        s = y_sub[col].dropna()
        if len(s) <= days:
            return 0.0
        return float((s.iloc[-1] / s.iloc[-(days + 1)] - 1.0) * 100.0)

    brent = float(last["cmd_brent_usd"]) if pd.notna(last["cmd_brent_usd"]) else 80.0
    brent63 = m63("cmd_brent_usd")
    inr63 = m63("fx_inr_usd")
    spread = float(last["india_term_spread"]) if pd.notna(last["india_term_spread"]) else 0.8
    in10y = float(last["india_10y_gsec"]) if pd.notna(last["india_10y_gsec"]) else 7.0

    slx63 = yret("yf_steel_etf", 63)
    sil63 = yret("yf_silver_fut", 63)
    alu63 = yret("yf_alum_fut", 63)
    fxi63 = yret("yf_china_fxi", 63)
    xbi252 = yret("yf_us_biotech", 252)
    igv63 = yret("yf_us_software", 63)
    ita252 = yret("yf_global_def", 252)
    bdry63 = yret("yf_shipping", 63)
    soxx63 = yret("yf_semis_sox", 63)
    corn63 = yret("yf_corn_fut", 63)
    milk63 = yret("yf_milk_fut", 63)

    mods: Dict[str, float] = {}
    mods["Banks_Core"] = 4.5 if spread >= 1.0 else (-2.0 if spread < 0.2 else 1.0)
    mods["MFI_Microfinance"] = -2.0 if in10y >= 7.2 else (2.5 if in10y <= 6.7 else 0.0)
    mods["Finance"] = -1.5 if in10y >= 7.2 else (2.5 if in10y <= 6.7 else 0.0)
    mods["Insurance"] = 2.0 if in10y >= 7.0 else 0.0

    # Commodities (symmetric boom/bust!)
    nf_s = 0.5 * sil63 + 0.5 * alu63
    mods["Non_Ferrous_Expanded"] = clip(nf_s * 0.25 + (2.0 if fxi63 > 5 else (-2.0 if fxi63 < -5 else 0.0)), -7.5, 7.5)
    mods["Non - Ferrous Metals"] = clip(alu63 * 0.30 + (2.0 if fxi63 > 5 else (-2.0 if fxi63 < -5 else 0.0)), -7.5, 7.5)
    mods["Ferrous Metals"] = clip(slx63 * 0.25 + fxi63 * 0.15, -6.5, 6.5)
    mods["Oil"] = 5.0 if brent >= 85 else (-3.0 if brent <= 68 else 0.0)
    mods["Petroleum Products"] = -3.5 if brent >= 88 else (3.5 if brent <= 74 else 0.0)
    mods["Gas"] = -2.0 if brent >= 88 else (2.0 if brent <= 74 else 0.0)

    # Chemicals / Textiles / Pharma / IT / Defense / Dairy / Transport / Realty
    mods["Chemicals & Petrochemicals"] = clip((-3.0 if brent >= 88 else (2.5 if brent <= 74 else 0.0)) + (2.5 if fxi63 > 5 else (-2.5 if fxi63 < -5 else 0.0)), -6.5, 6.5)
    mods["Textiles & Apparels"] = 2.5 if inr63 > 1.5 else (-1.5 if inr63 < -1.5 else 0.0)
    mods["Pharmaceuticals & Biotechnology"] = clip((4.5 if xbi252 >= 15 else (-2.5 if xbi252 <= -10 else 1.0)) + (2.0 if inr63 > 1.0 else 0.0), -5.0, 7.0)
    mods["IT - Software"] = clip(igv63 * 0.20 + (1.5 if inr63 > 1.0 else 0.0), -5.0, 5.0)
    mods["IT - Services"] = clip(igv63 * 0.20 + (1.5 if inr63 > 1.0 else 0.0), -5.0, 5.0)
    mods["IT - Hardware"] = clip(soxx63 * 0.20, -4.5, 4.5)
    mods["Defense_Expanded"] = 3.5 if ita252 >= 10 else 1.0
    mods["Aerospace & Defense"] = 3.5 if ita252 >= 10 else 1.0
    mods["Dairy_Products"] = clip((milk63 - corn63) * 0.25, -4.5, 4.5)
    mods["Transport Services"] = clip((-3.0 if brent >= 88 else (2.0 if brent <= 74 else 0.0)) + bdry63 * 0.12, -6.0, 6.0)
    mods["Realty"] = -3.5 if in10y >= 7.2 else (3.5 if in10y <= 6.7 else 0.0)
    return mods


def main() -> None:
    print("=== STRICTLY PIT 2024-2026 TIME-MARCH REPLAY (LOCKED V2 15-PARAM ENGINE) ===")
    with open(os.path.join(STORE, "sub_industry_playbook_schema.json")) as f:
        schema = json.load(f)
    sub_to_family = {s: fam for fam, info in schema["family_templates"].items() for s in info["sub_industries"]}
    clock = pd.read_csv(os.path.join(STORE, "all_sub_industries_cycle_clock_2026_12_02.csv"))
    all_buckets = list(clock["sub_industry"].values)

    print("Loading PIT prices (2022-06 .. 2026-12), indices, taxonomy, macro, fundamentals...")
    px = pd.read_parquet(
        os.path.join(STORE, "pit_prices_2016_2026.parquet"),
        columns=[
            "date", "raw_symbol", "entity_id", "high", "low", "close",
            "adj_pr_close", "adj_tr_close", "ret_tr", "turn_cr", "med_turn_20d_cr",
            "deliv_pct", "is_t2t", "is_operating_equity", "inferred_uc", "inferred_lc",
        ],
    )
    px = px[(px["date"] >= pd.Timestamp("2022-06-01")) & (px["is_operating_equity"] == True)].copy()
    px["sym"] = px["raw_symbol"].map(norm_t)

    idx_df = pd.read_parquet(os.path.join(STORE, "pit_indices_2016_2026.parquet"))
    n500_names = [x for x in idx_df["index"].dropna().unique() if "500" in str(x)]
    n500_pick = next((x for x in n500_names if str(x).strip().lower() in ("nifty 500", "nifty500")), n500_names[0])
    n500_df = idx_df[idx_df["index"] == n500_pick].sort_values("date").drop_duplicates("date")
    n500_s = (1.0 + n500_df.set_index("date")["est_tri_ret"].fillna(0.0)).cumprod() * 100.0

    tax = pd.read_parquet(os.path.join(STORE, "pit_taxonomy.parquet"))[["entity_id", "sub_industry"]].copy()
    tax["sub_industry"] = tax["sub_industry"].replace(SUB_ALIAS)
    ent_to_sub = tax.set_index("entity_id")["sub_industry"].to_dict()

    # Map entity_id -> canonical sym (latest symbol)
    ent_to_sym = px.sort_values("date").drop_duplicates("entity_id", keep="last").set_index("entity_id")["sym"].to_dict()

    # Mask delivery on T2T/UC/LC
    bad_del = (px["is_t2t"] == True) | (px["inferred_uc"] == 1) | (px["inferred_lc"] == 1)
    px["dturn_cr"] = np.where(bad_del, np.nan, px["turn_cr"] * (px["deliv_pct"] / 100.0))
    rng = (px["high"] - px["low"]).replace(0, np.nan)
    px["clv"] = np.clip((2.0 * px["close"] - px["high"] - px["low"]) / rng, -1.0, 1.0)

    dates = np.sort(px["date"].unique())
    dt_idx = pd.DatetimeIndex(dates)
    T = len(dates)
    n500_al = n500_s.reindex(dt_idx).ffill()

    # Filter to entities with at least 1 day of >=0.5 Cr turnover to keep pivot fast & clean
    active_eids = px.groupby("entity_id")["med_turn_20d_cr"].max()
    keep_eids = active_eids[active_eids >= 0.5].index
    px = px[px["entity_id"].isin(keep_eids)]

    print(f"Pivoting {len(keep_eids)} operating equities across {T} sessions...")
    def piv(col: str) -> pd.DataFrame:
        return px.pivot_table(index="date", columns="entity_id", values=col, aggfunc="last").reindex(dt_idx)

    m_tr = piv("adj_tr_close")
    m_pr = piv("adj_pr_close")
    m_ret = piv("ret_tr")
    m_turn = piv("turn_cr")
    m_medt = piv("med_turn_20d_cr")
    m_dturn = piv("dturn_cr")
    m_clv = piv("clv")
    m_t2t = piv("is_t2t").fillna(False).astype(float)

    # Precompute daily stock technical booleans
    s_dma200 = m_tr.rolling(200, min_periods=120).mean()
    s_dma50 = m_tr.rolling(50, min_periods=35).mean()
    s_above200 = (m_tr > s_dma200).astype(float).where(m_tr.notna() & s_dma200.notna())
    s_above50 = (m_tr > s_dma50).astype(float).where(m_tr.notna() & s_dma50.notna())
    m_turn_rat = m_turn / m_medt.replace(0, np.nan)
    m_pos_sh = ((m_ret >= 0.04) & (m_turn_rat >= 2.5) & (m_clv >= 0.50)).astype(float)
    m_neg_sh = ((m_ret <= -0.04) & (m_turn_rat >= 2.5) & (m_clv <= -0.50)).astype(float)
    m_pos_sh90 = m_pos_sh.rolling(90, min_periods=20).sum()
    m_neg_sh90 = m_neg_sh.rolling(90, min_periods=20).sum()

    # Latest adj_pr_close per entity for PIT mcap back-projection
    latest_pr_by_eid = m_pr.ffill().iloc[-1].to_dict()

    # Load fundamentals & monthly prices for PIT PB_Z6Y
    idx_bs, idx_fy, idx_q, pit_mcap = load_fundamentals_indexed()
    mp = pd.read_csv(os.path.join(REPO, "monthly_prices.csv"))
    mp["sym"] = mp["ticker"].map(norm_t)
    mp["dt"] = pd.to_datetime(mp["date"])
    mp["close"] = pd.to_numeric(mp["close"], errors="coerce")
    mp = mp.dropna(subset=["close"]).sort_values(["sym", "dt"])
    mp_hist_map = {sym: (g["dt"].values.astype("datetime64[ns]"), g["close"].values.astype(float)) for sym, g in mp.groupby("sym", sort=False)}

    macro_df = pd.read_parquet(os.path.join(STORE, "pit_macro_daily_2016_2026.parquet")).sort_values("date")
    yf_df = pd.read_parquet(os.path.join(STORE, "yf_macro_enrichment.parquet")).sort_index()

    # Pre-assign static bucket membership sets (entity_id lists)
    eids_all = list(m_tr.columns)
    bucket_eid_pool: Dict[str, List[str]] = {}
    for b in all_buckets:
        if b == "Banks_Core":
            pool = [e for e in eids_all if ent_to_sub.get(e) == "Banks" and ent_to_sym.get(e) not in SFB_EXCLUDE_FROM_BANKS]
        elif b == "MFI_Microfinance":
            pool = [e for e in eids_all if ent_to_sym.get(e) in MFI_SYMBOLS]
        elif b == "Dairy_Products":
            pool = [e for e in eids_all if ent_to_sym.get(e) in DAIRY_SYMBOLS]
        elif b == "Non_Ferrous_Expanded":
            pool = [e for e in eids_all if ent_to_sub.get(e) == "Non - Ferrous Metals" or ent_to_sym.get(e) in NON_FERROUS_EXTRA]
        elif b == "Defense_Expanded":
            pool = [e for e in eids_all if ent_to_sub.get(e) == "Aerospace & Defense" or ent_to_sym.get(e) in DEFENSE_EXTRA]
        else:
            pool = [e for e in eids_all if ent_to_sub.get(e) == b]
        bucket_eid_pool[b] = pool

    # Precompute daily EW & TW indices, DMA200, RS200/50, breadth, A/D line ONCE (100% causal rolling using t-1 liquidity!)
    print("Precomputing strictly causal daily bucket indices & rolling technical arrays...")
    b_idx_ew: Dict[str, pd.Series] = {}
    b_idx_tw: Dict[str, pd.Series] = {}
    b_dma200: Dict[str, pd.Series] = {}
    b_rsl: Dict[str, pd.Series] = {}
    b_rs200: Dict[str, pd.Series] = {}
    b_rs50: Dict[str, pd.Series] = {}
    b_dd52: Dict[str, pd.Series] = {}
    b_vr: Dict[str, pd.Series] = {}
    b_b200: Dict[str, pd.Series] = {}
    b_b50: Dict[str, pd.Series] = {}
    b_ad: Dict[str, pd.Series] = {}
    b_ad_max63: Dict[str, pd.Series] = {}

    for b in all_buckets:
        pool = bucket_eid_pool[b]
        if not pool:
            continue
        sub_ret = m_ret[pool]
        sub_mt = m_medt[pool].shift(1)
        liq_mask = sub_mt >= 2.0
        cnt2 = liq_mask.sum(axis=1)
        use_mask = liq_mask.where(cnt2 >= 2, sub_mt >= 0.25)
        r_ew = sub_ret.where(use_mask).mean(axis=1).fillna(0.0)
        idx_e = (1.0 + r_ew).cumprod() * 100.0
        b_idx_ew[b] = idx_e
        b_dma200[b] = idx_e.rolling(200, min_periods=120).mean()
        b_dd52[b] = (idx_e / idx_e.rolling(252, min_periods=120).max() - 1.0) * 100.0
        b_vr[b] = r_ew.rolling(20, min_periods=15).std() / r_ew.rolling(63, min_periods=40).std().replace(0, np.nan)
        rsl = idx_e / n500_al
        b_rsl[b] = rsl
        b_rs200[b] = rsl.rolling(200, min_periods=120).mean()
        b_rs50[b] = rsl.rolling(50, min_periods=35).mean()

        w_tw = sub_mt.where(use_mask, 0.0).fillna(0.0)
        w_sum = w_tw.sum(axis=1).replace(0, np.nan)
        r_tw = (sub_ret.fillna(0.0) * w_tw).sum(axis=1) / w_sum
        b_idx_tw[b] = (1.0 + r_tw.fillna(r_ew)).cumprod() * 100.0

        b_mask = sub_mt >= 0.25
        b_b200[b] = s_above200[pool].where(b_mask).mean(axis=1) * 100.0
        b_b50[b] = s_above50[pool].where(b_mask).mean(axis=1) * 100.0
        adv = (sub_ret.where(b_mask) > 0).sum(axis=1)
        dec = (sub_ret.where(b_mask) < 0).sum(axis=1)
        act = sub_ret.where(b_mask).notna().sum(axis=1).replace(0, np.nan)
        ad_s = ((adv - dec) / act).fillna(0.0).cumsum()
        b_ad[b] = ad_s
        b_ad_max63[b] = ad_s.rolling(63, min_periods=20).max()

    # Build monthly checkpoint indices from 2024-01 through 2026-09 (last trading day of each month with >=42d fwd)
    dt_s = pd.Series(dt_idx, index=dt_idx)
    month_ends = dt_s[(dt_s >= pd.Timestamp("2024-01-01")) & (dt_s <= pd.Timestamp("2026-09-30"))].groupby(
        [dt_s[(dt_s >= pd.Timestamp("2024-01-01")) & (dt_s <= pd.Timestamp("2026-09-30"))].dt.year,
         dt_s[(dt_s >= pd.Timestamp("2024-01-01")) & (dt_s <= pd.Timestamp("2026-09-30"))].dt.month]
    ).max().tolist()
    print(f"Running {len(month_ends)} monthly PIT checkpoints ({month_ends[0].date()} .. {month_ends[-1].date()})...")

    all_panel_rows = []
    for mi, eval_dt in enumerate(month_ends):
        if mi % 6 == 0 or mi == len(month_ends) - 1:
            print(f"  checkpoint {mi + 1}/{len(month_ends)}: {eval_dt.date()}", flush=True)
        t_pos = int(dt_idx.searchsorted(eval_dt))
        if t_pos < 260:
            continue

        # PIT active liquid entities at t_pos
        mt_row = m_medt.iloc[t_pos]
        pr_row = m_pr.iloc[t_pos]
        pr_ratio_map = {}
        active_syms_t = set()
        for e in eids_all:
            if pd.notna(mt_row[e]) and mt_row[e] >= 0.25:
                sym = ent_to_sym[e]
                active_syms_t.add(sym)
                p_t = pr_row[e]
                p_last = latest_pr_by_eid.get(e, np.nan)
                if pd.notna(p_t) and pd.notna(p_last) and p_last > 0:
                    pr_ratio_map[sym] = float(p_t / p_last)

        sf_t = compute_pit_stock_fundamentals(eval_dt, sorted(active_syms_t), idx_bs, idx_fy, idx_q, pit_mcap, pr_ratio_map, mp_hist_map)
        macro_mods_t = compute_pit_macro_mods(eval_dt, macro_df, yf_df)

        # Forward Nifty500 returns
        n500_0 = float(n500_al.iloc[t_pos])
        n500_fwd63 = float((n500_al.iloc[t_pos + 63] / n500_0 - 1.0) * 100.0) if (t_pos + 63 < T) else np.nan
        n500_fwd126 = float((n500_al.iloc[t_pos + 126] / n500_0 - 1.0) * 100.0) if (t_pos + 126 < T) else np.nan

        recs = []
        for b in all_buckets:
            if b not in b_idx_ew or b == "Unclassified (Historical)":
                continue
            pool = bucket_eid_pool[b]
            e_liq = [e for e in pool if pd.notna(mt_row[e]) and mt_row[e] >= 2.0]
            n_liq = len(e_liq)
            if n_liq < 2:
                e_liq = [e for e in pool if pd.notna(mt_row[e]) and mt_row[e] >= 0.25]
            if not e_liq:
                continue
            syms_b = list({ent_to_sym[e] for e in e_liq})
            sf_b = sf_t.reindex([s for s in syms_b if s in sf_t.index])

            is_bfsi = b in BFSI_BUCKETS
            is_realty = b in REALTY_BUCKETS
            is_tel = b in TELECOM_BUCKETS
            is_ins = b == "Insurance"
            mode = "BFSI_1F" if is_bfsi else ("REALTY_CFO" if is_realty else ("TELECOM_FCF" if is_tel else "STD_1N"))

            # P1 raw
            dopm_yoy = s_med(sf_b["dopm_yoy"]) if not is_bfsi else np.nan
            dopm_qoq = s_med(sf_b["dopm_qoq"]) if not is_bfsi else np.nan
            opm_rank12 = s_med(sf_b["opm_rank12"]) if not is_bfsi else np.nan
            sales_yoy = s_med(sf_b["sales_yoy"])
            sales_accel = s_med(sf_b["sales_accel"])
            droce_ttm = s_med(sf_b["droce_ttm"]) if (not is_bfsi and not is_tel) else np.nan
            d_debt_to_op = s_med(sf_b["d_debt_to_op"]) if not is_bfsi else np.nan
            debt_to_op = s_med(sf_b["debt_to_op"]) if not is_bfsi else np.nan
            bor_yoy_pct = s_med(sf_b["bor_yoy_pct"])
            ccr_1y = s_med(sf_b["ccr_1y"]) if not is_bfsi else np.nan
            ddeb_yoy = s_med(sf_b["ddeb_yoy"]) if not is_bfsi else np.nan
            oi_to_pbt = s_med(sf_b["oi_to_pbt"]) if not is_bfsi else np.nan
            cfo_mcap_pct = s_med(sf_b["cfo_mcap_pct"])
            cfo_yoy_pos = float(sf_b["cfo_yoy_pos"].mean() * 100.0) if (len(sf_b) and sf_b["cfo_yoy_pos"].notna().any()) else np.nan
            nii_yoy = s_med(sf_b["nii_yoy"]) if (is_bfsi and not is_ins) else np.nan
            dnim_bps = s_med(sf_b["dnim_bps"]) if (is_bfsi and not is_ins) else np.nan
            roa_ttm = s_med(sf_b["roa_ttm"]) if is_bfsi else np.nan
            dgnpa_yoy = s_med(sf_b["dgnpa_yoy"]) if is_bfsi else np.nan
            dnnpa_qoq = s_med(sf_b["dnnpa_qoq"]) if is_bfsi else np.nan

            # P2 raw (strictly PIT!)
            med_pe = s_med(sf_b["pe_t"])
            loss_pct = float(sf_b["loss_m"].mean() * 100.0) if len(sf_b) else np.nan
            med_pb = s_med(sf_b["pb_t"])
            pb_roe_gap = s_med(sf_b["pb_roe_gap"])
            pb_z6y = s_med(sf_b["pb_z6y"])
            ev_op5y = s_med(sf_b["ev_op5y"]) if not is_bfsi else np.nan
            ev_gb = s_med(sf_b["ev_gb"]) if not is_bfsi else np.nan

            val_bubble = bool(np.isfinite(med_pe) and med_pe >= 55.0 and np.isfinite(pb_roe_gap) and pb_roe_gap >= 25.0)
            cyc_trough = bool((not is_bfsi) and ((np.isfinite(med_pe) and med_pe > 35.0) or (np.isfinite(loss_pct) and loss_pct >= 25.0)) and (np.isfinite(opm_rank12) and opm_rank12 <= 30.0) and ((np.isfinite(med_pb) and med_pb <= 2.2) or (np.isfinite(ev_gb) and ev_gb <= 1.6)))
            cyc_peak = bool((not is_bfsi) and np.isfinite(med_pe) and med_pe <= 15.0 and np.isfinite(opm_rank12) and opm_rank12 >= 75.0 and ((np.isfinite(pb_z6y) and pb_z6y >= 0.8) or (np.isfinite(med_pb) and med_pb >= 2.5)))

            # P3 raw (O(1) lookup from precomputed strictly causal rolling series!)
            idx_e = b_idx_ew[b]
            idx_w = b_idx_tw[b]
            dma200 = b_dma200[b]
            dist_dma200 = float((idx_e.iloc[t_pos] / dma200.iloc[t_pos] - 1.0) * 100.0) if np.isfinite(dma200.iloc[t_pos]) else np.nan
            sl21 = float((dma200.iloc[t_pos] / dma200.iloc[t_pos - 21] - 1.0) * 100.0) if np.isfinite(dma200.iloc[t_pos - 21]) else np.nan
            b200_ts = b_b200[b]
            b50_ts = b_b50[b]
            b200 = float(b200_ts.iloc[t_pos]) if np.isfinite(b200_ts.iloc[t_pos]) else np.nan
            b50 = float(b50_ts.iloc[t_pos]) if np.isfinite(b50_ts.iloc[t_pos]) else np.nan
            b_spread = b50 - b200 if (np.isfinite(b50) and np.isfinite(b200)) else np.nan
            d21_b200 = float(b200_ts.iloc[t_pos] - b200_ts.iloc[t_pos - 21]) if np.isfinite(b200_ts.iloc[t_pos - 21]) else np.nan
            d21_b50 = float(b50_ts.iloc[t_pos] - b50_ts.iloc[t_pos - 21]) if np.isfinite(b50_ts.iloc[t_pos - 21]) else np.nan
            bwin = b200_ts.iloc[max(0, t_pos - 179):t_pos + 1].dropna()
            min180 = float(bwin.min()) if len(bwin) else np.nan
            wage = int(len(bwin) - 1 - int(np.argmin(bwin.values))) if len(bwin) else 180
            thrust = (b200 - min180) if (np.isfinite(b200) and np.isfinite(min180)) else np.nan

            vr = float(b_vr[b].iloc[t_pos]) if np.isfinite(b_vr[b].iloc[t_pos]) else np.nan
            dd52 = float(b_dd52[b].iloc[t_pos]) if np.isfinite(b_dd52[b].iloc[t_pos]) else np.nan

            rsl = b_rsl[b]
            rs200 = b_rs200[b]
            rs50 = b_rs50[b]
            mrs = float((rsl.iloc[t_pos] / rs200.iloc[t_pos] - 1.0) * 100.0) if np.isfinite(rs200.iloc[t_pos]) else np.nan
            d21_mrs = float(((rsl.iloc[t_pos] / rs200.iloc[t_pos]) - (rsl.iloc[t_pos - 21] / rs200.iloc[t_pos - 21])) * 100.0) if (np.isfinite(rs200.iloc[t_pos]) and np.isfinite(rs200.iloc[t_pos - 21])) else np.nan
            rs_above50 = 1 if (np.isfinite(rs50.iloc[t_pos]) and rsl.iloc[t_pos] > rs50.iloc[t_pos]) else 0
            rs63 = float((rsl.iloc[t_pos] / rsl.iloc[t_pos - 63] - 1.0) * 100.0)
            rs126 = float((rsl.iloc[t_pos] / rsl.iloc[t_pos - 126] - 1.0) * 100.0)
            rs_struct = 0.25 * clip(rs63, -30, 30) + 0.45 * clip(rs126, -40, 40) + 0.30 * clip(mrs, -25, 25) if np.isfinite(mrs) else np.nan

            ad_ts = b_ad[b]
            ad_bear = int((dd52 >= -8.0) and (ad_ts.iloc[t_pos] < b_ad_max63[b].iloc[t_pos] - 0.15) and (ad_ts.iloc[t_pos] - ad_ts.iloc[t_pos - 21] < 0))
            ew_tw_63 = float(((idx_e.iloc[t_pos] / idx_e.iloc[t_pos - 63]) - (idx_w.iloc[t_pos] / idx_w.iloc[t_pos - 63])) * 100.0)

            t1_s3 = bool(np.isfinite(dist_dma200) and dist_dma200 > 0 and dd52 >= -12.0 and np.isfinite(b50) and b50 < 45.0 and np.isfinite(b_spread) and b_spread <= -15.0 and rs_above50 == 0 and rs63 < 0)
            t2_s3 = bool(np.isfinite(dist_dma200) and dist_dma200 >= 20.0 and rs_above50 == 0 and np.isfinite(d21_mrs) and d21_mrs <= -4.0 and ((np.isfinite(d21_b50) and d21_b50 <= -15.0) or (np.isfinite(b50) and b50 < 50.0 and np.isfinite(d21_b200) and d21_b200 <= -10.0)))

            is_s2a = bool(np.isfinite(dist_dma200) and 0 <= dist_dma200 <= 14.0 and np.isfinite(sl21) and sl21 >= -0.25 and np.isfinite(b200) and b200 >= 50.0 and np.isfinite(b50) and b50 >= 55.0 and np.isfinite(b_spread) and b_spread >= -5.0 and rs_above50 == 1 and np.isfinite(mrs) and mrs > 0 and rs63 > 0 and dd52 >= -10.0 and np.isfinite(min180) and min180 <= 35.0 and ((wage <= 126 and np.isfinite(thrust) and thrust >= 20.0) or (wage <= 180 and np.isfinite(d21_b200) and d21_b200 >= 15.0)))
            is_s1b = bool(np.isfinite(dist_dma200) and -6.0 <= dist_dma200 <= 3.0 and np.isfinite(sl21) and sl21 >= -0.75 and np.isfinite(b50) and b50 >= 45.0 and np.isfinite(b_spread) and b_spread >= 10.0 and (not np.isfinite(vr) or vr <= 0.95) and not t1_s3)

            if is_s2a:
                st = "STAGE_2A_FRESH"
            elif is_s1b:
                st = "STAGE_1B_BASE_TIGHTENING"
            elif np.isfinite(dist_dma200) and dist_dma200 < 0 and ((np.isfinite(b200) and b200 < 40.0) or (np.isfinite(sl21) and sl21 < -0.50)):
                st = "STAGE_4_DOWNCYCLE"
            elif t1_s3 or t2_s3 or (np.isfinite(dist_dma200) and dist_dma200 > 0 and ((np.isfinite(b200) and b200 < 45.0) or (np.isfinite(b50) and b50 < 45.0) or (np.isfinite(b_spread) and b_spread <= -15.0))) or (np.isfinite(dist_dma200) and dist_dma200 <= 0 and np.isfinite(b200) and b200 >= 40.0 and np.isfinite(sl21) and sl21 <= 0.0):
                st = "STAGE_3_STEALTH_DISTRIBUTION"
            elif np.isfinite(dist_dma200) and dist_dma200 > 0 and np.isfinite(sl21) and sl21 > 0 and np.isfinite(b200) and b200 >= 50.0 and np.isfinite(b50) and b50 >= 48.0 and np.isfinite(b_spread) and b_spread > -15.0 and (rs_above50 == 1 or rs63 >= 0.0):
                st = "STAGE_2B_RUNWAY"
            elif np.isfinite(dist_dma200) and dist_dma200 > 0 and np.isfinite(b200) and b200 >= 50.0 and np.isfinite(b50) and b50 >= 50.0:
                st = "STAGE_2_CONSOLIDATING"
            else:
                st = "STAGE_1A_WASHOUT"

            # P4 raw (strictly <= t_pos)
            dt20 = m_dturn.reindex(columns=e_liq).iloc[t_pos - 19:t_pos + 1]
            cl20 = m_clv.reindex(columns=e_liq).iloc[t_pos - 19:t_pos + 1]
            d_sum = float(dt20.sum().sum())
            signed_dacc = float((cl20 * dt20).sum().sum() / d_sum) if d_sum > 1e-6 else np.nan
            t2t_heat = float(m_t2t.reindex(columns=e_liq).iloc[t_pos - 62:t_pos + 1].max(axis=0).mean() * 100.0)
            pead_net = float((m_pos_sh90.reindex(columns=e_liq).iloc[t_pos].fillna(0).sum() - m_neg_sh90.reindex(columns=e_liq).iloc[t_pos].fillna(0).sum()) / max(len(e_liq), 1))
            dinst_2q = s_med(sf_b["dinst_2q"])
            handover = s_mean(sf_b["handover_idx"])

            # Forward 63d & 126d returns on EW index!
            px0 = float(b_idx_ew[b].iloc[t_pos])
            fwd63 = float((b_idx_ew[b].iloc[t_pos + 63] / px0 - 1.0) * 100.0) if (t_pos + 63 < T) else np.nan
            fwd126 = float((b_idx_ew[b].iloc[t_pos + 126] / px0 - 1.0) * 100.0) if (t_pos + 126 < T) else np.nan

            recs.append({
                "date": str(eval_dt.date()), "sub_industry": b, "family": sub_to_family.get(b, "Dairy, Staples, Telecom & Diversified"),
                "n_liq": n_liq, "mode": mode,
                "dopm_yoy": dopm_yoy, "dopm_qoq": dopm_qoq, "opm_rank12": opm_rank12,
                "sales_yoy": sales_yoy, "sales_accel": sales_accel, "droce_ttm": droce_ttm,
                "d_debt_to_op": d_debt_to_op, "debt_to_op": debt_to_op, "bor_yoy_pct": bor_yoy_pct,
                "ccr_1y": ccr_1y, "ddeb_yoy": ddeb_yoy, "oi_to_pbt": oi_to_pbt,
                "cfo_mcap_pct": cfo_mcap_pct, "cfo_yoy_pos": cfo_yoy_pos,
                "nii_yoy": nii_yoy, "dnim_bps": dnim_bps, "roa_ttm": roa_ttm, "dgnpa_yoy": dgnpa_yoy, "dnnpa_qoq": dnnpa_qoq,
                "med_pe": med_pe, "pb_roe_gap": pb_roe_gap, "pb_z6y": pb_z6y, "ev_op5y": ev_op5y, "ev_gb": ev_gb,
                "val_bubble": val_bubble, "cyc_trough": cyc_trough, "cyc_peak": cyc_peak,
                "stage": st, "dist_dma200": dist_dma200, "sl21": sl21, "b200": b200, "b50": b50, "b_spread": b_spread,
                "rs63": rs63, "rs126": rs126, "rs_struct": rs_struct, "rs_above50": rs_above50,
                "t1_s3": t1_s3, "t2_s3": t2_s3, "ad_bear": ad_bear, "ew_tw_63": ew_tw_63,
                "signed_dacc": signed_dacc, "dinst_2q": dinst_2q, "handover": handover, "pead_net": pead_net, "t2t_heat": t2t_heat,
                "p5_mod": macro_mods_t.get(b, 0.0),
                "fwd63": fwd63, "fwd126": fwd126,
                "ex63": fwd63 - n500_fwd63 if np.isfinite(fwd63) else np.nan,
                "ex126": fwd126 - n500_fwd126 if np.isfinite(fwd126) else np.nan,
                "n500_fwd63": n500_fwd63, "n500_fwd126": n500_fwd126,
            })

        mdf = pd.DataFrame(recs)
        if len(mdf) < 10:
            continue

        # Cross-sectional locked V2 scoring on date t (zero lookahead!)
        p1_std = 0.35 * pct_rank(mdf["dopm_yoy"], True) + 0.25 * pct_rank(mdf["droce_ttm"], True) + 0.20 * pct_rank(mdf["sales_accel"], True) + 0.20 * pct_rank(mdf["d_debt_to_op"], False)
        p1_real = 0.45 * pct_rank(mdf["cfo_mcap_pct"], True) + 0.30 * pct_rank(mdf["cfo_yoy_pos"], True) + 0.25 * pct_rank(mdf["bor_yoy_pct"], False)
        p1_tel = 0.40 * pct_rank(mdf["dopm_yoy"], True) + 0.30 * pct_rank(mdf["sales_yoy"], True) + 0.30 * pct_rank(mdf["d_debt_to_op"], False)
        p1_bfsi = pd.Series(50.0, index=mdf.index)
        for idx_i, r in mdf.iterrows():
            if r["mode"] == "BFSI_1F":
                roa_0 = 2.2 if r["sub_industry"] in ("Finance", "MFI_Microfinance") else 1.1
                terms = []
                if np.isfinite(r["nii_yoy"]): terms.append((0.25, clip((r["nii_yoy"] - 12.0) / 18.0, -1, 1)))
                if np.isfinite(r["dnim_bps"]): terms.append((0.18, clip(r["dnim_bps"] / 30.0, -1, 1)))
                if np.isfinite(r["roa_ttm"]): terms.append((0.18, clip((r["roa_ttm"] - roa_0) / 1.0, -1, 1)))
                if np.isfinite(r["dgnpa_yoy"]): terms.append((0.27, clip(-r["dgnpa_yoy"] / 1.0, -1, 1)))
                if np.isfinite(r["dnnpa_qoq"]): terms.append((0.12, clip(-r["dnnpa_qoq"] / 0.30, -1, 1)))
                ws = sum(w for w, _ in terms)
                p1_bfsi.loc[idx_i] = clip(50.0 + 28.0 * (sum(w * v for w, v in terms) / ws if ws > 0 else 0.0), 20.0, 80.0)

        p1_raw = np.where(mdf["mode"] == "BFSI_1F", p1_bfsi, np.where(mdf["mode"] == "REALTY_CFO", p1_real, np.where(mdf["mode"] == "TELECOM_FCF", p1_tel, p1_std)))
        p1_veto = np.zeros(len(mdf), dtype=bool)
        oi_warn = np.zeros(len(mdf), dtype=bool)
        for k_i, (_, r) in enumerate(mdf.iterrows()):
            if r["mode"] == "STD_1N":
                if np.isfinite(r["ccr_1y"]) and r["ccr_1y"] < 0.55 and np.isfinite(r["ddeb_yoy"]) and r["ddeb_yoy"] >= 10.0:
                    p1_veto[k_i] = True
                if np.isfinite(r["oi_to_pbt"]) and r["oi_to_pbt"] > 30.0:
                    if (np.isfinite(r["ccr_1y"]) and r["ccr_1y"] < 0.55) or (np.isfinite(r["debt_to_op"]) and r["debt_to_op"] >= 2.0):
                        p1_veto[k_i] = True
                    else:
                        oi_warn[k_i] = True
                if np.isfinite(r["sales_yoy"]) and r["sales_yoy"] < -5.0 and (not np.isfinite(r["dopm_yoy"]) or r["dopm_yoy"] <= 0):
                    p1_veto[k_i] = True
            elif r["mode"] == "BFSI_1F":
                if (np.isfinite(r["dgnpa_yoy"]) and r["dgnpa_yoy"] > 0.50) or (np.isfinite(r["dnnpa_qoq"]) and r["dnnpa_qoq"] > 0.20):
                    p1_veto[k_i] = True
        mdf["p1_veto"] = p1_veto
        mdf["P1"] = np.where(p1_veto, np.minimum(p1_raw * 0.70, 38.0), np.where(oi_warn, np.maximum(p1_raw - 5.0, 15.0), p1_raw))

        # P2 PIT (PB_ROE_GAP + PB_Z6Y + EV_OP5Y, with trough immunity & bubble/peak caps)
        p2_core = 0.45 * pct_rank(mdf["pb_roe_gap"], False) + 0.35 * pct_rank(mdf["pb_z6y"], False) + 0.20 * pct_rank(mdf["ev_op5y"], False)
        p2_trough = 0.40 * pct_rank(mdf["pb_z6y"], False) + 0.30 * pct_rank(mdf["ev_gb"], False) + 0.30 * pct_rank(mdf["ev_op5y"], False)
        mdf["P2"] = np.where(mdf["cyc_trough"], np.maximum(p2_trough, 62.0), p2_core)
        mdf["P2"] = np.where(mdf["val_bubble"], np.minimum(mdf["P2"], 20.0), mdf["P2"])
        mdf["P2"] = np.where(mdf["cyc_peak"], np.minimum(mdf["P2"], 22.0), mdf["P2"])

        # P3
        p3_raw = 0.35 * pct_rank(mdf["rs_struct"], True) + 0.25 * pct_rank(mdf["b200"], True) + 0.20 * pct_rank(mdf["b_spread"], True) + 0.20 * pct_rank(mdf["sl21"], True)
        st_m = mdf["stage"].map({
            "STAGE_2A_FRESH": 1.10, "STAGE_2B_RUNWAY": 1.00, "STAGE_2_CONSOLIDATING": 0.85,
            "STAGE_1B_BASE_TIGHTENING": 0.80, "STAGE_1A_WASHOUT": 0.45,
            "STAGE_3_STEALTH_DISTRIBUTION": 0.35, "STAGE_4_DOWNCYCLE": 0.10,
        }).fillna(0.50)
        mdf["P3"] = (p3_raw * st_m).clip(0.0, 100.0)
        mdf["P3"] = np.where(mdf["stage"] == "STAGE_3_STEALTH_DISTRIBUTION", np.minimum(mdf["P3"], 35.0), mdf["P3"])

        # P4
        mdf["P4"] = 0.25 * pct_rank(mdf["signed_dacc"], True) + 0.25 * pct_rank(mdf["dinst_2q"], True) + 0.25 * pct_rank(mdf["handover"], False) + 0.25 * pct_rank(mdf["pead_net"], True)

        # P5 composite, decoupled Fall Risk & Verdict
        cs_l, fr_l, vd_l = [], [], []
        for _, r in mdf.iterrows():
            wf, wv, wt, wfl = FAMILY_WEIGHTS.get(r["family"], (0.25, 0.25, 0.30, 0.20))
            if r["sub_industry"] == "Realty":
                wf, wv, wt, wfl = (0.15, 0.20, 0.40, 0.25)
            pm = clip(float(r["p5_mod"]), -7.5, 7.5)
            st = r["stage"]
            cs = wf * r["P1"] + wv * r["P2"] + wt * r["P3"] + wfl * r["P4"] + pm
            if st == "STAGE_2A_FRESH" and not r["p1_veto"] and not r["val_bubble"]:
                cs += 5.0
            if r["val_bubble"] or r["cyc_peak"] or st == "STAGE_3_STEALTH_DISTRIBUTION":
                cs = min(cs, 48.0)
            if st == "STAGE_4_DOWNCYCLE":
                cs = min(cs, 42.0)
            cs = clip(cs, 0.0, 100.0)

            fr = 10.0
            if r["t2_s3"]: fr += 30.0
            elif r["t1_s3"]: fr += 24.0
            elif st == "STAGE_3_STEALTH_DISTRIBUTION": fr += 18.0
            if r["ad_bear"] == 1: fr += 6.0
            if np.isfinite(r["ew_tw_63"]) and r["ew_tw_63"] <= -5.0 and np.isfinite(r["dist_dma200"]) and r["dist_dma200"] > 0: fr += 5.0
            if r["val_bubble"]: fr += 24.0
            elif np.isfinite(r["med_pe"]) and r["med_pe"] >= 48.0 and np.isfinite(r["pb_roe_gap"]) and r["pb_roe_gap"] >= 30.0: fr += 14.0
            if r["cyc_peak"]: fr += 20.0
            if np.isfinite(r["pb_z6y"]) and r["pb_z6y"] >= 1.2: fr += 8.0
            if np.isfinite(r["handover"]) and r["handover"] >= 0.20: fr += min(14.0, r["handover"] * 22.0)
            if np.isfinite(r["dinst_2q"]) and r["dinst_2q"] <= -0.15 and np.isfinite(r["dist_dma200"]) and r["dist_dma200"] > 0: fr += 6.0
            if np.isfinite(r["t2t_heat"]) and r["t2t_heat"] >= 20.0: fr += 5.0
            if np.isfinite(r["opm_rank12"]) and r["opm_rank12"] >= 80.0 and np.isfinite(r["dopm_qoq"]) and r["dopm_qoq"] <= 0.0: fr += 7.0
            if pm <= -5.0: fr += 6.0
            fr = clip(fr, 0.0, 100.0)

            n_ok = int(r["n_liq"]) >= 4
            if r["val_bubble"] or r["cyc_peak"] or (st in ("STAGE_2A_FRESH", "STAGE_2B_RUNWAY") and fr >= 52.0) or (st == "STAGE_3_STEALTH_DISTRIBUTION" and fr >= 44.0):
                vd = "LATE_CYCLE_TRIM_ALERT"
            elif n_ok and st == "STAGE_2A_FRESH" and cs >= 58.0 and r["P1"] >= 50.0 and (not r["p1_veto"]) and fr < 45.0:
                vd = "PRIME_CYCLE_START"
            elif n_ok and st in ("STAGE_2A_FRESH", "STAGE_2B_RUNWAY", "STAGE_2_CONSOLIDATING") and cs >= 55.0 and r["P1"] >= 45.0 and (not r["p1_veto"]) and fr < 52.0:
                vd = "RIDE_MID_UPCYCLE"
            elif n_ok and st in ("STAGE_1B_BASE_TIGHTENING", "STAGE_1A_WASHOUT", "STAGE_4_DOWNCYCLE") and (not r["p1_veto"]) and ((r["P1"] >= 48.0 and r["P2"] >= 60.0) or (st == "STAGE_1B_BASE_TIGHTENING" and r["P2"] >= 55.0)):
                vd = "DEEP_TROUGH_WATCH"
            elif st == "STAGE_4_DOWNCYCLE":
                vd = "STAGE4_AVOID"
            else:
                vd = "NEUTRAL_MIXED"

            cs_l.append(round(cs, 1))
            fr_l.append(round(fr, 1))
            vd_l.append(vd)

        mdf["Start_Score"] = cs_l
        mdf["Fall_Risk"] = fr_l
        mdf["Verdict"] = vd_l
        # Mark naive dashboard Top-10 rs63 on this date (for direct apples-to-apples benchmark!)
        liq4 = mdf[mdf["n_liq"] >= 4]
        top10_rs = set(liq4.nlargest(10, "rs63")["sub_industry"])
        mdf["is_naive_top10_rs63"] = mdf["sub_industry"].isin(top10_rs)
        all_panel_rows.append(mdf)

    panel = pd.concat(all_panel_rows, ignore_index=True)
    panel_path = os.path.join(STORE, "pit_replay_2024_2026_v2_locked.csv")
    panel.to_csv(panel_path, index=False)

    # ================= EVALUATION SCORECARDS (n_liq >= 4) =================
    p4 = panel[panel["n_liq"] >= 4].copy()
    print(f"\nSaved {panel_path}: {len(panel)} total rows ({len(p4)} with n_liq>=4 across {panel['date'].nunique()} monthly checkpoints)\n")

    print("=== 1. VERDICT-BY-VERDICT EMPIRICAL SCORECARD (2024-01 .. 2026-09, n_liq >= 4) ===")
    v_order = ["PRIME_CYCLE_START", "RIDE_MID_UPCYCLE", "DEEP_TROUGH_WATCH", "NEUTRAL_MIXED", "LATE_CYCLE_TRIM_ALERT", "STAGE4_AVOID"]
    v_stats = []
    for vd in v_order:
        sub = p4[p4["Verdict"] == vd]
        s63 = sub.dropna(subset=["ex63"])
        s126 = sub.dropna(subset=["ex126"])
        v_stats.append({
            "Verdict": vd, "n_63d": len(s63),
            "raw63_med": round(s63["fwd63"].median(), 2) if len(s63) else np.nan,
            "ex63_med": round(s63["ex63"].median(), 2) if len(s63) else np.nan,
            "ex63_mean": round(s63["ex63"].mean(), 2) if len(s63) else np.nan,
            "hit63_pct": round((s63["ex63"] > 0).mean() * 100, 1) if len(s63) else np.nan,
            "n_126d": len(s126),
            "raw126_med": round(s126["fwd126"].median(), 2) if len(s126) else np.nan,
            "ex126_med": round(s126["ex126"].median(), 2) if len(s126) else np.nan,
            "ex126_mean": round(s126["ex126"].mean(), 2) if len(s126) else np.nan,
            "hit126_pct": round((s126["ex126"] > 0).mean() * 100, 1) if len(s126) else np.nan,
        })
    # Add Naive Top-10 rs63 benchmark row & Combined Positive Calls row
    for label, sub in [
        (">> BUY CALLS (PRIME + RIDE)", p4[p4["Verdict"].isin(["PRIME_CYCLE_START", "RIDE_MID_UPCYCLE"])]),
        (">> NAIVE TOP-10 RS_63 (OLD DASH)", p4[p4["is_naive_top10_rs63"]]),
        (">> AVOID / TRIM (TRIM + S4)", p4[p4["Verdict"].isin(["LATE_CYCLE_TRIM_ALERT", "STAGE4_AVOID"])]),
    ]:
        s63, s126 = sub.dropna(subset=["ex63"]), sub.dropna(subset=["ex126"])
        v_stats.append({
            "Verdict": label, "n_63d": len(s63),
            "raw63_med": round(s63["fwd63"].median(), 2), "ex63_med": round(s63["ex63"].median(), 2),
            "ex63_mean": round(s63["ex63"].mean(), 2), "hit63_pct": round((s63["ex63"] > 0).mean() * 100, 1),
            "n_126d": len(s126),
            "raw126_med": round(s126["fwd126"].median(), 2), "ex126_med": round(s126["ex126"].median(), 2),
            "ex126_mean": round(s126["ex126"].mean(), 2), "hit126_pct": round((s126["ex126"] > 0).mean() * 100, 1),
        })
    print(pd.DataFrame(v_stats).to_string(index=False))

    # Year-by-year breakdown (2024 vs 2025 vs 2026)
    print("\n=== 2. YEAR-BY-YEAR BREAKDOWN: BUY CALLS (PRIME+RIDE) vs NAIVE TOP-10 RS63 vs TRIM/AVOID ===")
    p4["yr"] = p4["date"].str[:4]
    y_rows = []
    for yr in ["2024", "2025", "2026"]:
        sub_y = p4[p4["yr"] == yr]
        for lbl, mask in [
            ("BUY (PRIME+RIDE)", sub_y["Verdict"].isin(["PRIME_CYCLE_START", "RIDE_MID_UPCYCLE"])),
            ("NAIVE TOP-10 RS63", sub_y["is_naive_top10_rs63"]),
            ("DEEP_TROUGH_WATCH", sub_y["Verdict"] == "DEEP_TROUGH_WATCH"),
            ("TRIM_ALERT", sub_y["Verdict"] == "LATE_CYCLE_TRIM_ALERT"),
            ("STAGE4_AVOID", sub_y["Verdict"] == "STAGE4_AVOID"),
        ]:
            s = sub_y[mask].dropna(subset=["ex63"])
            y_rows.append({
                "yr": yr, "group": lbl, "n": len(s),
                "raw63_med": round(s["fwd63"].median(), 2) if len(s) else np.nan,
                "ex63_med": round(s["ex63"].median(), 2) if len(s) else np.nan,
                "hit63_pct": round((s["ex63"] > 0).mean() * 100, 1) if len(s) else np.nan,
            })
    print(pd.DataFrame(y_rows).to_string(index=False))

    # Target-8 Detailed Timeline & Performance
    print("\n=== 3. TARGET-8 SUB-INDUSTRIES: 2024-2026 PREDICTIVE ACCURACY ===")
    t8_sum = []
    for tb in TARGET_8:
        sub = p4[p4["sub_industry"] == tb].dropna(subset=["ex63"])
        buys = sub[sub["Verdict"].isin(["PRIME_CYCLE_START", "RIDE_MID_UPCYCLE"])]
        trims = sub[sub["Verdict"].isin(["LATE_CYCLE_TRIM_ALERT", "STAGE4_AVOID"])]
        watch = sub[sub["Verdict"] == "DEEP_TROUGH_WATCH"]
        t8_sum.append({
            "sub_industry": tb,
            "n_buy": len(buys), "buy_ex63_med": round(buys["ex63"].median(), 1) if len(buys) else np.nan,
            "buy_hit63": round((buys["ex63"] > 0).mean() * 100, 0) if len(buys) else np.nan,
            "n_trim_s4": len(trims), "trim_ex63_med": round(trims["ex63"].median(), 1) if len(trims) else np.nan,
            "trim_avoided_pct": round((trims["ex63"] < 0).mean() * 100, 0) if len(trims) else np.nan,
            "n_watch": len(watch), "watch_ex63_med": round(watch["ex63"].median(), 1) if len(watch) else np.nan,
            "spread_buy_minus_trim": round((buys["ex63"].median() - trims["ex63"].median()), 1) if (len(buys) and len(trims)) else np.nan,
        })
    print(pd.DataFrame(t8_sum).to_string(index=False))

    # Print quarterly snapshot timeline for Target-8
    print("\n=== 4. TARGET-8 QUARTERLY VERDICT TIMELINE (Mar/Jun/Sep/Dec 2024-2026, Verdict -> Fwd 63d Raw / Excess) ===")
    q_dates = [d for d in sorted(panel["date"].unique()) if d[5:7] in ("01", "04", "07", "10") or d == "2026-09-30"]
    for tb in TARGET_8:
        sub = p4[(p4["sub_industry"] == tb) & (p4["date"].isin(q_dates))].sort_values("date")
        items = []
        for _, r in sub.iterrows():
            v_short = {"PRIME_CYCLE_START": "PRIME", "RIDE_MID_UPCYCLE": "RIDE", "DEEP_TROUGH_WATCH": "WATCH",
                       "LATE_CYCLE_TRIM_ALERT": "TRIM", "STAGE4_AVOID": "S4_AVD", "NEUTRAL_MIXED": "NEUT"}[r["Verdict"]]
            items.append(f"{r['date'][:7]}:{v_short}({r['fwd63']:+.0f}%/ex{r['ex63']:+.0f}%)")
        print(f"  {tb:32s} | " + " | ".join(items))

    # Top Hits & Worst Misses across ALL 63 buckets (deduplicated per bucket-quarter)
    print("\n=== 5A. BEST CYCLE-START / RIDE CALLS (RIGHT — Top 12 by Fwd 126d Excess) ===")
    buys_all = p4[p4["Verdict"].isin(["PRIME_CYCLE_START", "RIDE_MID_UPCYCLE"])].dropna(subset=["ex126"])
    print(buys_all.sort_values("ex126", ascending=False).drop_duplicates("sub_industry").head(12)[
        ["date", "sub_industry", "Verdict", "stage", "Start_Score", "Fall_Risk", "fwd63", "ex63", "fwd126", "ex126"]
    ].to_string(index=False))

    print("\n=== 5B. WORST FALSE-POSITIVE BUY CALLS (MISSES — Buy Calls That Crashed, Top 12) ===")
    print(buys_all.sort_values("ex126", ascending=True).drop_duplicates("sub_industry").head(12)[
        ["date", "sub_industry", "Verdict", "stage", "P1", "P2", "P3", "p5_mod", "fwd63", "ex63", "fwd126", "ex126"]
    ].to_string(index=False))

    print("\n=== 5C. BEST CYCLE-FALL / TRIM WARNINGS (RIGHT — Flagged TRIM/S4 Before Crash, Top 12) ===")
    trims_all = p4[p4["Verdict"].isin(["LATE_CYCLE_TRIM_ALERT", "STAGE4_AVOID"])].dropna(subset=["ex126"])
    print(trims_all.sort_values("ex126", ascending=True).drop_duplicates("sub_industry").head(12)[
        ["date", "sub_industry", "Verdict", "stage", "Start_Score", "Fall_Risk", "val_bubble", "cyc_peak", "t1_s3", "fwd63", "ex63", "fwd126", "ex126"]
    ].to_string(index=False))

    print("\n=== 5D. WORST FALSE-NEGATIVE MISSES (Flagged TRIM/S4/WATCH Yet Rallied Hard Over Next 6M, Top 12) ===")
    non_buy = p4[p4["Verdict"].isin(["LATE_CYCLE_TRIM_ALERT", "STAGE4_AVOID", "DEEP_TROUGH_WATCH"])].dropna(subset=["ex126"])
    print(non_buy.sort_values("ex126", ascending=False).drop_duplicates("sub_industry").head(12)[
        ["date", "sub_industry", "Verdict", "stage", "P1", "P2", "P3", "val_bubble", "cyc_peak", "fwd63", "ex63", "fwd126", "ex126"]
    ].to_string(index=False))

    # Sub-industry-level hit-rate table (which sub-industries the system reads BEST vs WORST)
    print("\n=== 6. SUB-INDUSTRY SEPARATION LEADERBOARD (Buy Excess minus Trim/Avoid Excess over 63d, min 3 calls each) ===")
    sep_rows = []
    for b, g in p4.dropna(subset=["ex63"]).groupby("sub_industry"):
        gb = g[g["Verdict"].isin(["PRIME_CYCLE_START", "RIDE_MID_UPCYCLE"])]
        gt = g[g["Verdict"].isin(["LATE_CYCLE_TRIM_ALERT", "STAGE4_AVOID"])]
        if len(gb) >= 2 and len(gt) >= 2:
            sep_rows.append({
                "sub_industry": b, "n_buy": len(gb), "buy_ex63": round(gb["ex63"].median(), 1),
                "n_avoid": len(gt), "avoid_ex63": round(gt["ex63"].median(), 1),
                "timing_spread_pp": round(gb["ex63"].median() - gt["ex63"].median(), 1),
            })
    sep_df = pd.DataFrame(sep_rows).sort_values("timing_spread_pp", ascending=False)
    print("  --- TOP 10 BEST-PREDICTED SUB-INDUSTRIES ---")
    print(sep_df.head(10).to_string(index=False))
    print("  --- BOTTOM 10 WORST-PREDICTED SUB-INDUSTRIES (WHERE SYSTEM MISSED / WHIPSAWED) ---")
    print(sep_df.tail(10).to_string(index=False))

    # Save summary JSON
    summary_out = {
        "verdict_scorecard": v_stats,
        "year_breakdown": y_rows,
        "target8_accuracy": t8_sum,
        "best_predicted_subs": sep_df.head(10).to_dict("records"),
        "worst_predicted_subs": sep_df.tail(10).to_dict("records"),
    }
    with open(os.path.join(STORE, "pit_replay_2024_2026_v2_summary.json"), "w") as f:
        json.dump(summary_out, f, indent=2, default=str)


if __name__ == "__main__":
    main()
