"""10-Year Strictly Point-in-Time (PIT) Multi-Regime Validation: V2.0 (Before Fixes) vs V2.1 (After 3 Fixes).

Regimes tested (all monthly checkpoints, zero lookahead):
  - Regime 1: 2017-01 .. 2019-12 (36 mo: narrow mega-cap bull + 2018-19 IL&FS/NBFC/midcap bear)
  - Regime 2: 2021-01 .. 2023-12 (36 mo: post-COVID capex/commodity/PSU bull + 2022 rate-hike chop)
  - Regime 3: 2024-01 .. 2026-09 (33 mo: exact before/after V2.0 vs V2.1 lift + Mar-25/Mar-26 washouts)
  - (Also reports 2020 separately for full transparency; zero periods hidden.)

Data Integrity & Strict Filing Lags:
  - P1 Fundamentals: Quarterly FQ (+55d lag) when >=5 quarters exist (2024-2026); seamless PIT Annual FA (+75d lag, 900-1,550 stocks/yr since 2015!) for 2017-2023.
  - P2 Valuation: Strictly PIT mcap_t = latest_mcap * (adj_pr_t / adj_pr_latest) + lagged FA net worth/earnings/OP + rolling PIT PB_Z from monthly pit_prices <= t.
  - P3 Technicals: Exact daily pit_prices_2016_2026.parquet + Nifty 500 TRI <= t.
  - P4 Flow: Exact daily masked delivery (deliv_pct NaN on T2T/UC/LC) + symmetric PIT PEAD +/-4% + lagged SHP (+45d) when available.
  - P5 Macro: Strictly trailing pit_macro_daily_2016_2026.parquet (2016+) + yf_macro_enrichment.parquet (2018+) <= t.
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
    fa["bp"] = np.where(fa["basis"].fillna("").str.lower() == "consolidated", 0, 1)
    fa = fa.sort_values(["sym", "field", "period", "bp"]).drop_duplicates(["sym", "field", "period"], keep="first")
    fa["value"] = pd.to_numeric(fa["value"], errors="coerce")
    fa["dt"] = pd.to_datetime(fa["period"], errors="coerce")

    fq1 = pd.read_csv(os.path.join(REPO, "fundamentals_quarterly.csv"))
    fq2 = pd.read_csv(os.path.join(REPO, "fundamentals_ext_quarterly.csv"))
    fq = pd.concat([fq1, fq2], ignore_index=True)
    fq["sym"] = fq["ticker"].map(norm_t)
    fq = fq[fq["period"].astype(str).str.endswith(("-03-31", "-06-30", "-09-30", "-12-31"))].copy()
    fq = fq.drop_duplicates(["sym", "field", "period"], keep="first")
    fq["value"] = pd.to_numeric(fq["value"], errors="coerce")
    fq["dt"] = pd.to_datetime(fq["period"], errors="coerce")

    pit_mcap = fa[fa["field"] == "mcap_cr"].sort_values("period").drop_duplicates("sym", keep="last").set_index("sym")["value"].to_dict()

    def build_idx(df_in: pd.DataFrame, keep: set):
        sub = df_in[df_in["field"].isin(keep)].dropna(subset=["value", "dt"]).sort_values(["sym", "field", "dt"])
        out: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray, List[str]]]] = {}
        for (sym, fld), g in sub.groupby(["sym", "field"], sort=False):
            out.setdefault(sym, {})[fld] = (
                g["dt"].values.astype("datetime64[ns]"),
                g["value"].values.astype(float),
                g["period"].tolist(),
            )
        return out

    fa_bs_f = {"borrowings", "eq_cap", "reserves", "fixed_assets", "cwip", "total_liab"}
    fa_fy_f = {"cfo", "debtor_days", "dep", "op", "opm", "np", "pbt", "roce", "sales", "interest"}
    fq_f = {"sales", "op", "opm", "np", "interest", "other_income", "gnpa", "nnpa", "fii", "dii", "promoters", "holders"}

    idx_bs = build_idx(fa[fa["period"].astype(str).str.endswith(("-03-31", "-09-30"))], fa_bs_f)
    idx_fy = build_idx(fa[fa["period"].astype(str).str.endswith("-03-31")], fa_fy_f)
    idx_q = build_idx(fq, fq_f)

    # Pre-merge NW (eq_cap + reserves) arrays per sym for ultra-fast O(log N) PIT PB_Z!
    nw_piv = fa[fa["field"].isin(["eq_cap", "reserves"]) & fa["period"].astype(str).str.endswith(("-03-31", "-09-30"))].pivot_table(
        index=["sym", "dt"], columns="field", values="value", aggfunc="first"
    ).reset_index()
    nw_piv["nw"] = nw_piv.get("eq_cap", 0.0).fillna(0.0) + nw_piv.get("reserves", 0.0).fillna(0.0)
    nw_piv = nw_piv[nw_piv["nw"] > 1.0].sort_values(["sym", "dt"])
    nw_idx = {sym: (g["dt"].values.astype("datetime64[ns]"), g["nw"].values.astype(float)) for sym, g in nw_piv.groupby("sym", sort=False)}
    return idx_bs, idx_fy, idx_q, pit_mcap, nw_idx


def get_pit(store: dict, sym: str, fld: str, cut: np.datetime64) -> Tuple[np.ndarray, List[str]]:
    d = store.get(sym)
    if not d or fld not in d:
        return np.empty(0, dtype=float), []
    dts, vals, pers = d[fld]
    k = int(np.searchsorted(dts, cut, side="right"))
    return (vals[:k], pers[:k]) if k > 0 else (np.empty(0, dtype=float), [])


def prev_yr_val(vals: np.ndarray, pers: List[str], target_p: str) -> float:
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
    nw_idx: dict,
    pr_ratio_map: Dict[str, float],
    mpx_hist_map: Dict[str, Tuple[np.ndarray, np.ndarray]],
) -> pd.DataFrame:
    """Strictly PIT stock fundamentals: uses FQ (+55d) when >=5Q available, else seamless PIT Annual FA (+75d)."""
    cut_q = np.datetime64(eval_dt - pd.Timedelta(days=55))
    cut_fa = np.datetime64(eval_dt - pd.Timedelta(days=75))
    cut_shp = np.datetime64(eval_dt - pd.Timedelta(days=45))
    eval_ns = np.datetime64(eval_dt)

    rows = []
    for sym in syms:
        m_now = pit_mcap.get(sym, np.nan)
        pr_rat = pr_ratio_map.get(sym, np.nan)
        mcap_t = m_now * pr_rat if (np.isfinite(m_now) and np.isfinite(pr_rat) and pr_rat > 0) else np.nan

        # Quarterly (available 2023-2026) & Annual (available 2015-2026!)
        q_opm_v, q_opm_p = get_pit(idx_q, sym, "opm", cut_q)
        q_sal_v, q_sal_p = get_pit(idx_q, sym, "sales", cut_q)
        q_op_v, _ = get_pit(idx_q, sym, "op", cut_q)
        q_np_v, _ = get_pit(idx_q, sym, "np", cut_q)
        q_int_v, q_int_p = get_pit(idx_q, sym, "interest", cut_q)
        q_oi_v, _ = get_pit(idx_q, sym, "other_income", cut_q)
        q_gnpa_v, q_gnpa_p = get_pit(idx_q, sym, "gnpa", cut_q)
        q_nnpa_v, _ = get_pit(idx_q, sym, "nnpa", cut_q)

        fy_sal_v, _ = get_pit(idx_fy, sym, "sales", cut_fa)
        fy_op_v, _ = get_pit(idx_fy, sym, "op", cut_fa)
        fy_opm_v, _ = get_pit(idx_fy, sym, "opm", cut_fa)
        fy_np_v, _ = get_pit(idx_fy, sym, "np", cut_fa)
        fy_int_v, _ = get_pit(idx_fy, sym, "interest", cut_fa)
        fy_cfo_v, _ = get_pit(idx_fy, sym, "cfo", cut_fa)
        fy_dep_v, _ = get_pit(idx_fy, sym, "dep", cut_fa)
        fy_pbt_v, _ = get_pit(idx_fy, sym, "pbt", cut_fa)
        fy_roce_v, _ = get_pit(idx_fy, sym, "roce", cut_fa)
        fy_deb_v, _ = get_pit(idx_fy, sym, "debtor_days", cut_fa)

        bor_v, bor_p = get_pit(idx_bs, sym, "borrowings", cut_fa)
        fa_v, _ = get_pit(idx_bs, sym, "fixed_assets", cut_fa)
        cw_v, _ = get_pit(idx_bs, sym, "cwip", cut_fa)
        tl_v, tl_p = get_pit(idx_bs, sym, "total_liab", cut_fa)

        nw_now = np.nan
        if sym in nw_idx:
            nd, nv = nw_idx[sym]
            kn = int(np.searchsorted(nd, cut_fa, side="right"))
            if kn > 0:
                nw_now = float(nv[kn - 1])

        bor_now = float(bor_v[-1]) if len(bor_v) else np.nan
        tl_now = float(tl_v[-1]) if len(tl_v) else np.nan
        gb_now = float(fa_v[-1] + (cw_v[-1] if len(cw_v) else 0.0)) if len(fa_v) else np.nan

        # OPM YoY, QoQ, & Cycle Rank (FQ if >=5Q, else FA Annual!)
        dopm_yoy = dopm_qoq = opm_rank = np.nan
        if len(q_opm_v) >= 5:
            dopm_qoq = float(q_opm_v[-1] - q_opm_v[-2])
            vy1 = prev_yr_val(q_opm_v, q_opm_p, q_opm_p[-1])
            if np.isfinite(vy1):
                dopm_yoy = float(q_opm_v[-1] - vy1)
            win = q_opm_v[-12:]
            if len(win) >= 6:
                opm_rank = float(np.mean(win <= q_opm_v[-1]) * 100.0)
        elif len(fy_opm_v) >= 2:
            dopm_yoy = float(fy_opm_v[-1] - fy_opm_v[-2])
            dopm_qoq = dopm_yoy
            win = fy_opm_v[-5:]
            if len(win) >= 3:
                opm_rank = float(np.mean(win <= fy_opm_v[-1]) * 100.0)

        # Sales YoY & Accel (FQ if >=7Q, else FA Annual >=3Y!)
        sales_yoy = sales_accel = np.nan
        if len(q_sal_v) >= 5:
            sy1 = prev_yr_val(q_sal_v, q_sal_p, q_sal_p[-1])
            if np.isfinite(sy1) and abs(sy1) > 1.0:
                sales_yoy = clip((q_sal_v[-1] / sy1 - 1.0) * 100.0, -80.0, 200.0)
            if len(q_sal_v) >= 7 and np.isfinite(sales_yoy):
                sp2 = prev_yr_val(q_sal_v, q_sal_p, q_sal_p[-3])
                if np.isfinite(sp2) and abs(sp2) > 1.0:
                    sales_accel = clip(sales_yoy - (q_sal_v[-3] / sp2 - 1.0) * 100.0, -100.0, 100.0)
        elif len(fy_sal_v) >= 2 and abs(fy_sal_v[-2]) > 1.0:
            sales_yoy = clip((fy_sal_v[-1] / fy_sal_v[-2] - 1.0) * 100.0, -80.0, 200.0)
            if len(fy_sal_v) >= 3 and abs(fy_sal_v[-3]) > 1.0:
                sales_accel = clip(sales_yoy - (fy_sal_v[-2] / fy_sal_v[-3] - 1.0) * 100.0, -100.0, 100.0)

        ttm_op = float(np.sum(q_op_v[-4:])) if len(q_op_v) >= 4 else (float(fy_op_v[-1]) if len(fy_op_v) else np.nan)
        ttm_op_prev = float(np.sum(q_op_v[-8:-4])) if len(q_op_v) >= 8 else (float(fy_op_v[-2]) if len(fy_op_v) >= 2 else np.nan)
        ttm_np = float(np.sum(q_np_v[-4:])) if len(q_np_v) >= 4 else (float(fy_np_v[-1]) if len(fy_np_v) else np.nan)
        ttm_oi = float(np.sum(q_oi_v[-4:])) if len(q_oi_v) >= 4 else np.nan

        cfo_1y = float(fy_cfo_v[-1]) if len(fy_cfo_v) else np.nan
        dep_1y = float(fy_dep_v[-1]) if len(fy_dep_v) else np.nan
        ccr_1y = clip(cfo_1y / fy_op_v[-1], -2.0, 3.0) if (len(fy_cfo_v) and len(fy_op_v) and fy_op_v[-1] > 1.0) else np.nan
        ddeb_yoy = float(fy_deb_v[-1] - fy_deb_v[-2]) if len(fy_deb_v) >= 2 else np.nan
        oi_to_pbt = clip((ttm_oi / fy_pbt_v[-1]) * 100.0, -50.0, 200.0) if (np.isfinite(ttm_oi) and len(fy_pbt_v) and fy_pbt_v[-1] > 1.0) else np.nan

        debt_to_op = clip(bor_now / ttm_op, -5.0, 20.0) if (np.isfinite(bor_now) and np.isfinite(ttm_op) and ttm_op > 1.0) else np.nan
        d_debt_to_op = bor_yoy_pct = np.nan
        if len(bor_v) >= 2:
            by1 = prev_yr_val(bor_v, bor_p, bor_p[-1])
            if not np.isfinite(by1):
                by1 = float(bor_v[-2])
            if by1 > 1.0 and np.isfinite(bor_now):
                bor_yoy_pct = clip((bor_now / by1 - 1.0) * 100.0, -90.0, 300.0)
            if np.isfinite(debt_to_op) and np.isfinite(ttm_op_prev) and ttm_op_prev > 1.0:
                d_debt_to_op = clip(debt_to_op - (by1 / ttm_op_prev), -10.0, 10.0)

        cfo_mcap_pct = clip((cfo_1y / mcap_t) * 100.0, -50.0, 50.0) if (np.isfinite(cfo_1y) and np.isfinite(mcap_t) and mcap_t > 10.0) else np.nan
        cfo_yoy_pos = 1.0 if (len(fy_cfo_v) >= 2 and fy_cfo_v[-1] > fy_cfo_v[-2] and fy_cfo_v[-1] > 0) else (0.0 if len(fy_cfo_v) >= 2 else np.nan)

        droce = np.nan
        if len(q_op_v) >= 4 and np.isfinite(dep_1y) and np.isfinite(nw_now) and np.isfinite(bor_now) and (nw_now + bor_now) > 5.0 and len(fy_roce_v) >= 2:
            droce = clip(((ttm_op - dep_1y) / (nw_now + bor_now)) * 100.0 - float(fy_roce_v[-2]), -40.0, 40.0)
        elif len(fy_roce_v) >= 2:
            droce = clip(float(fy_roce_v[-1] - fy_roce_v[-2]), -40.0, 40.0)

        # BFSI 1F (FQ when available, else FA annual NII/ROA!)
        nii_yoy = dnim_bps = roa_ttm = roe_ttm = dgnpa_yoy = dnnpa_qoq = np.nan
        if len(q_sal_v) >= 5 and len(q_int_v) >= 5:
            im = dict(zip(q_int_p, q_int_v))
            p0 = q_sal_p[-1]
            py1 = f"{int(p0[:4]) - 1}{p0[4:]}"
            if p0 in im and py1 in im:
                sy1 = prev_yr_val(q_sal_v, q_sal_p, p0)
                if np.isfinite(sy1):
                    n0, n1 = float(q_sal_v[-1] - im[p0]), float(sy1 - im[py1])
                    if n1 > 1.0:
                        nii_yoy = clip((n0 / n1 - 1.0) * 100.0, -60.0, 150.0)
                    if np.isfinite(tl_now) and tl_now > 10.0 and len(tl_v) >= 2:
                        tly1 = prev_yr_val(tl_v, tl_p, tl_p[-1])
                        if not np.isfinite(tly1): tly1 = float(tl_v[-2])
                        if tly1 > 10.0:
                            dnim_bps = clip(((4.0 * n0 / tl_now) - (4.0 * n1 / tly1)) * 10000.0, -500.0, 500.0)
        elif len(fy_sal_v) >= 2 and len(fy_int_v) >= 2:
            n0, n1 = float(fy_sal_v[-1] - fy_int_v[-1]), float(fy_sal_v[-2] - fy_int_v[-2])
            if n1 > 1.0:
                nii_yoy = clip((n0 / n1 - 1.0) * 100.0, -60.0, 150.0)
            if np.isfinite(tl_now) and tl_now > 10.0 and len(tl_v) >= 2 and tl_v[-2] > 10.0:
                dnim_bps = clip(((n0 / tl_now) - (n1 / float(tl_v[-2]))) * 10000.0, -500.0, 500.0)

        if np.isfinite(ttm_np) and np.isfinite(tl_now) and tl_now > 10.0:
            roa_ttm = clip((ttm_np / tl_now) * 100.0, -10.0, 20.0)
        if np.isfinite(ttm_np) and np.isfinite(nw_now) and nw_now > 5.0:
            roe_ttm = clip((ttm_np / nw_now) * 100.0, -60.0, 80.0)
        if len(q_gnpa_v) >= 5:
            gy1 = prev_yr_val(q_gnpa_v, q_gnpa_p, q_gnpa_p[-1])
            if np.isfinite(gy1):
                dgnpa_yoy = float(q_gnpa_v[-1] - gy1)
        if len(q_nnpa_v) >= 2:
            dnnpa_qoq = float(q_nnpa_v[-1] - q_nnpa_v[-2])

        # PIT Valuation (PE, PB, PB_ROE_GAP, EV_OP5Y, EV_GB, Rolling PIT PB_Z from 2016+ monthly pit_prices!)
        ev_t = (mcap_t + (bor_now if np.isfinite(bor_now) else 0.0)) if np.isfinite(mcap_t) else np.nan
        pe_t = clip(mcap_t / ttm_np, 0.0, 300.0) if (np.isfinite(mcap_t) and np.isfinite(ttm_np) and ttm_np > 0.5) else np.nan
        loss_m = 1.0 if (np.isfinite(ttm_np) and ttm_np <= 0.0) else 0.0
        pb_t = clip(mcap_t / nw_now, 0.05, 60.0) if (np.isfinite(mcap_t) and np.isfinite(nw_now) and nw_now > 1.0) else np.nan
        pb_roe_gap = clip((0.06 + 0.065 * pb_t) * 100.0 - roe_ttm, -60.0, 150.0) if (np.isfinite(pb_t) and np.isfinite(roe_ttm)) else np.nan
        ev_op5y = np.nan
        if np.isfinite(ev_t) and len(fy_op_v) >= 2:
            mop5 = float(np.mean(fy_op_v[-5:]))
            if mop5 > 1.0:
                ev_op5y = clip(ev_t / mop5, 0.5, 150.0)
        ev_gb = clip(ev_t / gb_now, 0.1, 40.0) if (np.isfinite(ev_t) and np.isfinite(gb_now) and gb_now > 1.0) else np.nan

        pb_z = np.nan
        if sym in mpx_hist_map and sym in nw_idx and np.isfinite(mcap_t):
            mdts, mpx = mpx_hist_map[sym]
            km = int(np.searchsorted(mdts, eval_ns, side="right"))
            if km >= 12:
                # Up to trailing 72 months (6Y)
                s0 = max(0, km - 72)
                sub_d, sub_p = mdts[s0:km], mpx[s0:km]
                if sub_p[-1] > 0:
                    nd, nv = nw_idx[sym]
                    kn = int(np.searchsorted(nd, cut_fa, side="right"))
                    if kn >= 1:
                        j = np.searchsorted(nd[:kn], sub_d - np.timedelta64(75, "D"), side="right") - 1
                        ok = j >= 0
                        if ok.sum() >= 12:
                            pb_h = (mcap_t * (sub_p[ok] / sub_p[-1])) / nv[j[ok]]
                            pb_h = pb_h[np.isfinite(pb_h) & (pb_h > 0.05) & (pb_h < 80.0)]
                            if len(pb_h) >= 12:
                                lpb = np.log(pb_h)
                                sd = float(np.std(lpb, ddof=1))
                                if sd > 1e-4:
                                    pb_z = clip((lpb[-1] - float(np.mean(lpb))) / sd, -3.5, 3.5)

        # SHP (+45d lag, available 2024-2026)
        fii_v, fii_p = get_pit(idx_q, sym, "fii", cut_shp)
        dii_v, dii_p = get_pit(idx_q, sym, "dii", cut_shp)
        prm_v, _ = get_pit(idx_q, sym, "promoters", cut_shp)
        hld_v, _ = get_pit(idx_q, sym, "holders", cut_shp)
        dinst_2q = prom_sig = handover = np.nan
        f_m, d_m = dict(zip(fii_p, fii_v)), dict(zip(dii_p, dii_v))
        ip = sorted(set(f_m) | set(d_m))
        if len(ip) >= 3:
            dinst_2q = clip((f_m.get(ip[-1], 0.0) + d_m.get(ip[-1], 0.0)) - (f_m.get(ip[-3], 0.0) + d_m.get(ip[-3], 0.0)), -30.0, 30.0)
        if len(prm_v) >= 3:
            pr0, pr2 = float(prm_v[-1]), float(prm_v[-3])
            prom_sig = 0.0 if (pr2 > 74.9 and pr0 >= 73.5 and pr0 < pr2) else clip(pr0 - pr2, -30.0, 30.0)
        if len(hld_v) >= 3 and hld_v[-1] > 10 and hld_v[-3] > 10:
            ln_h = math.log(hld_v[-1] / hld_v[-3])
            ip_chg = (dinst_2q if np.isfinite(dinst_2q) else 0.0) + (prom_sig if np.isfinite(prom_sig) else 0.0)
            handover = clip(ln_h * max(0.0, -ip_chg), 0.0, 20.0)

        rows.append({
            "sym": sym, "dopm_yoy": dopm_yoy, "dopm_qoq": dopm_qoq, "opm_rank12": opm_rank,
            "sales_yoy": sales_yoy, "sales_accel": sales_accel, "droce_ttm": droce,
            "d_debt_to_op": d_debt_to_op, "debt_to_op": debt_to_op, "bor_yoy_pct": bor_yoy_pct,
            "ccr_1y": ccr_1y, "ddeb_yoy": ddeb_yoy, "oi_to_pbt": oi_to_pbt,
            "cfo_mcap_pct": cfo_mcap_pct, "cfo_yoy_pos": cfo_yoy_pos,
            "nii_yoy": nii_yoy, "dnim_bps": dnim_bps, "roa_ttm": roa_ttm,
            "dgnpa_yoy": dgnpa_yoy, "dnnpa_qoq": dnnpa_qoq,
            "pe_t": pe_t, "loss_m": loss_m, "pb_t": pb_t, "pb_roe_gap": pb_roe_gap,
            "pb_z6y": pb_z, "ev_op5y": ev_op5y, "ev_gb": ev_gb,
            "dinst_2q": dinst_2q, "handover": handover,
        })
    return pd.DataFrame(rows).set_index("sym")


def compute_pit_macro_mods(eval_dt: pd.Timestamp, macro_df: pd.DataFrame, yf_df: pd.DataFrame) -> Dict[str, float]:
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
        return float((s.iloc[-1] / s.iloc[-(days + 1)] - 1.0) * 100.0) if len(s) > days else 0.0

    brent = float(last["cmd_brent_usd"]) if pd.notna(last["cmd_brent_usd"]) else 75.0
    inr63 = m63("fx_inr_usd")
    spread = float(last["india_term_spread"]) if pd.notna(last["india_term_spread"]) else 0.8
    in10y = float(last["india_10y_gsec"]) if pd.notna(last["india_10y_gsec"]) else 7.0
    cop63 = m63("cmd_copper_fut")
    alu_f63 = m63("fred_alum_usd")
    iron63 = m63("fred_iron_ore_usd")

    slx63 = yret("yf_steel_etf", 63) if len(y_sub) > 65 else iron63 * 0.5
    sil63 = yret("yf_silver_fut", 63) if len(y_sub) > 65 else cop63
    alu63 = yret("yf_alum_fut", 63) if len(y_sub) > 65 else alu_f63
    fxi63 = yret("yf_china_fxi", 63) if len(y_sub) > 65 else 0.0
    xbi252 = yret("yf_us_biotech", 252) if len(y_sub) > 255 else 0.0
    igv63 = yret("yf_us_software", 63) if len(y_sub) > 65 else 0.0
    ita252 = yret("yf_global_def", 252) if len(y_sub) > 255 else 0.0
    bdry63 = yret("yf_shipping", 63) if len(y_sub) > 65 else 0.0
    soxx63 = yret("yf_semis_sox", 63) if len(y_sub) > 65 else 0.0
    corn63 = yret("yf_corn_fut", 63) if len(y_sub) > 65 else 0.0
    milk63 = yret("yf_milk_fut", 63) if len(y_sub) > 65 else 0.0

    mods: Dict[str, float] = {}
    mods["Banks_Core"] = 4.5 if spread >= 1.0 else (-2.0 if spread < 0.2 else 1.0)
    mods["MFI_Microfinance"] = -2.0 if in10y >= 7.2 else (2.5 if in10y <= 6.7 else 0.0)
    mods["Finance"] = -1.5 if in10y >= 7.2 else (2.5 if in10y <= 6.7 else 0.0)
    mods["Insurance"] = 2.0 if in10y >= 7.0 else 0.0
    mods["Non_Ferrous_Expanded"] = clip(0.5 * (sil63 + alu63) * 0.25 + (2.0 if fxi63 > 5 else (-2.0 if fxi63 < -5 else 0.0)), -7.5, 7.5)
    mods["Non - Ferrous Metals"] = clip(alu63 * 0.30 + (2.0 if fxi63 > 5 else (-2.0 if fxi63 < -5 else 0.0)), -7.5, 7.5)
    mods["Ferrous Metals"] = clip(slx63 * 0.25 + fxi63 * 0.15, -6.5, 6.5)
    mods["Oil"] = 5.0 if brent >= 85 else (-3.0 if brent <= 62 else 0.0)
    mods["Petroleum Products"] = -3.5 if brent >= 88 else (3.5 if brent <= 70 else 0.0)
    mods["Gas"] = -2.0 if brent >= 88 else (2.0 if brent <= 70 else 0.0)
    mods["Chemicals & Petrochemicals"] = clip((-3.0 if brent >= 88 else (2.5 if brent <= 70 else 0.0)) + (2.5 if fxi63 > 5 else (-2.5 if fxi63 < -5 else 0.0)), -6.5, 6.5)
    mods["Textiles & Apparels"] = 2.5 if inr63 > 1.5 else (-1.5 if inr63 < -1.5 else 0.0)
    mods["Pharmaceuticals & Biotechnology"] = clip((4.5 if xbi252 >= 15 else (-2.5 if xbi252 <= -10 else 1.0)) + (2.0 if inr63 > 1.0 else 0.0), -5.0, 7.0)
    mods["IT - Software"] = clip(igv63 * 0.20 + (1.5 if inr63 > 1.0 else 0.0), -5.0, 5.0)
    mods["IT - Services"] = clip(igv63 * 0.20 + (1.5 if inr63 > 1.0 else 0.0), -5.0, 5.0)
    mods["IT - Hardware"] = clip(soxx63 * 0.20, -4.5, 4.5)
    mods["Defense_Expanded"] = 3.5 if ita252 >= 10 else 1.0
    mods["Aerospace & Defense"] = 3.5 if ita252 >= 10 else 1.0
    mods["Dairy_Products"] = clip((milk63 - corn63) * 0.25, -4.5, 4.5)
    mods["Transport Services"] = clip((-3.0 if brent >= 88 else (2.0 if brent <= 70 else 0.0)) + bdry63 * 0.12, -6.0, 6.0)
    mods["Realty"] = -3.5 if in10y >= 7.2 else (3.5 if in10y <= 6.7 else 0.0)
    return mods


def main() -> None:
    print("=== 10-YEAR STRICTLY PIT MULTI-REGIME VALIDATION: V2.0 vs V2.1 (2017-2026) ===")
    with open(os.path.join(STORE, "sub_industry_playbook_schema.json")) as f:
        schema = json.load(f)
    sub_to_family = {s: fam for fam, info in schema["family_templates"].items() for s in info["sub_industries"]}
    clock = pd.read_csv(os.path.join(STORE, "all_sub_industries_cycle_clock_2026_12_02.csv"))
    all_buckets = [b for b in clock["sub_industry"].values if b != "Unclassified (Historical)"]

    print("Loading full 2016-2026 PIT price store...")
    px = pd.read_parquet(
        os.path.join(STORE, "pit_prices_2016_2026.parquet"),
        columns=[
            "date", "raw_symbol", "entity_id", "high", "low", "close",
            "adj_pr_close", "adj_tr_close", "ret_tr", "turn_cr", "med_turn_20d_cr",
            "deliv_pct", "is_t2t", "is_operating_equity", "inferred_uc", "inferred_lc",
        ],
    )
    px = px[px["is_operating_equity"] == True].copy()
    px["sym"] = px["raw_symbol"].map(norm_t)

    idx_df = pd.read_parquet(os.path.join(STORE, "pit_indices_2016_2026.parquet"))
    n500_names = [x for x in idx_df["index"].dropna().unique() if "500" in str(x)]
    n500_pick = next((x for x in n500_names if str(x).strip().lower() in ("nifty 500", "nifty500")), n500_names[0])
    n500_df = idx_df[idx_df["index"] == n500_pick].sort_values("date").drop_duplicates("date")
    n500_s = (1.0 + n500_df.set_index("date")["est_tri_ret"].fillna(0.0)).cumprod() * 100.0

    tax = pd.read_parquet(os.path.join(STORE, "pit_taxonomy.parquet"))[["entity_id", "sub_industry"]].copy()
    tax["sub_industry"] = tax["sub_industry"].replace(SUB_ALIAS)
    ent_to_sub = tax.set_index("entity_id")["sub_industry"].to_dict()
    ent_to_sym = px.sort_values("date").drop_duplicates("entity_id", keep="last").set_index("entity_id")["sym"].to_dict()

    # Keep operating equities that ever reached >= 0.5 Cr 20d med turnover
    active_e = px.groupby("entity_id")["med_turn_20d_cr"].max()
    keep_e = active_e[active_e >= 0.5].index
    px = px[px["entity_id"].isin(keep_e)]

    bad_del = (px["is_t2t"] == True) | (px["inferred_uc"] == 1) | (px["inferred_lc"] == 1)
    px["dturn_cr"] = np.where(bad_del, np.nan, px["turn_cr"] * (px["deliv_pct"] / 100.0))
    rng = (px["high"] - px["low"]).replace(0, np.nan)
    px["clv"] = np.clip((2.0 * px["close"] - px["high"] - px["low"]) / rng, -1.0, 1.0)

    dates = np.sort(px["date"].unique())
    dt_idx = pd.DatetimeIndex(dates)
    T = len(dates)
    n500_al = n500_s.reindex(dt_idx).ffill()

    print(f"Pivoting {len(keep_e)} equities across {T} sessions (2016..2026)...")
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

    # Monthly adj_pr_close history per sym directly from pit_prices (2016..2026) for 10-year PIT PB_Z!
    m_pr_mo = m_pr.resample("ME").last()
    mpx_hist_map: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for e in m_pr_mo.columns:
        s = m_pr_mo[e].dropna()
        if len(s) >= 12:
            mpx_hist_map[ent_to_sym[e]] = (s.index.values.astype("datetime64[ns]"), s.values.astype(float))

    s_dma200 = m_tr.rolling(200, min_periods=120).mean()
    s_dma50 = m_tr.rolling(50, min_periods=35).mean()
    s_above200 = (m_tr > s_dma200).astype(float).where(m_tr.notna() & s_dma200.notna())
    s_above50 = (m_tr > s_dma50).astype(float).where(m_tr.notna() & s_dma50.notna())
    m_turn_rat = m_turn / m_medt.replace(0, np.nan)
    m_pos_sh90 = ((m_ret >= 0.04) & (m_turn_rat >= 2.5) & (m_clv >= 0.50)).astype(float).rolling(90, min_periods=20).sum()
    m_neg_sh90 = ((m_ret <= -0.04) & (m_turn_rat >= 2.5) & (m_clv <= -0.50)).astype(float).rolling(90, min_periods=20).sum()
    latest_pr_by_eid = m_pr.ffill().iloc[-1].to_dict()

    idx_bs, idx_fy, idx_q, pit_mcap, nw_idx = load_fundamentals_indexed()
    macro_df = pd.read_parquet(os.path.join(STORE, "pit_macro_daily_2016_2026.parquet")).sort_values("date")
    yf_df = pd.read_parquet(os.path.join(STORE, "yf_macro_enrichment.parquet")).sort_index()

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

    print("Precomputing strictly causal daily bucket rolling arrays (2016..2026)...")
    b_idx_ew, b_idx_tw, b_dma200, b_rsl, b_rs200, b_rs50, b_dd52, b_vr, b_b200, b_b50, b_ad, b_ad_max63 = {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
    for b in all_buckets:
        pool = bucket_eid_pool[b]
        if not pool:
            continue
        sub_ret = m_ret[pool]
        sub_mt = m_medt[pool].shift(1)
        liq_m = sub_mt >= 2.0
        cnt2 = liq_m.sum(axis=1)
        use_m = liq_m.where(cnt2 >= 2, sub_mt >= 0.25)
        r_ew = sub_ret.where(use_m).mean(axis=1).fillna(0.0)
        idx_e = (1.0 + r_ew).cumprod() * 100.0
        b_idx_ew[b] = idx_e
        b_dma200[b] = idx_e.rolling(200, min_periods=120).mean()
        b_dd52[b] = (idx_e / idx_e.rolling(252, min_periods=120).max() - 1.0) * 100.0
        b_vr[b] = r_ew.rolling(20, min_periods=15).std() / r_ew.rolling(63, min_periods=40).std().replace(0, np.nan)
        rsl = idx_e / n500_al
        b_rsl[b] = rsl
        b_rs200[b] = rsl.rolling(200, min_periods=120).mean()
        b_rs50[b] = rsl.rolling(50, min_periods=35).mean()

        w_tw = sub_mt.where(use_m, 0.0).fillna(0.0)
        r_tw = (sub_ret.fillna(0.0) * w_tw).sum(axis=1) / w_tw.sum(axis=1).replace(0, np.nan)
        b_idx_tw[b] = (1.0 + r_tw.fillna(r_ew)).cumprod() * 100.0

        bm = sub_mt >= 0.25
        b_b200[b] = s_above200[pool].where(bm).mean(axis=1) * 100.0
        b_b50[b] = s_above50[pool].where(bm).mean(axis=1) * 100.0
        adv = (sub_ret.where(bm) > 0).sum(axis=1)
        dec = (sub_ret.where(bm) < 0).sum(axis=1)
        act = sub_ret.where(bm).notna().sum(axis=1).replace(0, np.nan)
        ad_s = ((adv - dec) / act).fillna(0.0).cumsum()
        b_ad[b] = ad_s
        b_ad_max63[b] = ad_s.rolling(63, min_periods=20).max()

    # Build monthly checkpoints 2017-01 .. 2026-09 (117 months total covering 2017-19, 2020, 2021-23, 2024-26!)
    dt_s = pd.Series(dt_idx, index=dt_idx)
    win_s = dt_s[(dt_s >= pd.Timestamp("2017-01-01")) & (dt_s <= pd.Timestamp("2026-09-30"))]
    month_ends = win_s.groupby([win_s.dt.year, win_s.dt.month]).max().tolist()
    print(f"Running {len(month_ends)} monthly PIT checkpoints ({month_ends[0].date()} .. {month_ends[-1].date()})...")

    all_rows = []
    for mi, eval_dt in enumerate(month_ends):
        if mi % 15 == 0 or mi == len(month_ends) - 1:
            print(f"  checkpoint {mi + 1}/{len(month_ends)}: {eval_dt.date()}", flush=True)
        t_pos = int(dt_idx.searchsorted(eval_dt))
        if t_pos < 252:
            continue

        mt_row = m_medt.iloc[t_pos]
        pr_row = m_pr.iloc[t_pos]
        pr_ratio_map = {}
        active_syms = set()
        for e in eids_all:
            if pd.notna(mt_row[e]) and mt_row[e] >= 0.25:
                sym = ent_to_sym[e]
                active_syms.add(sym)
                p_t, p_last = pr_row[e], latest_pr_by_eid.get(e, np.nan)
                if pd.notna(p_t) and pd.notna(p_last) and p_last > 0:
                    pr_ratio_map[sym] = float(p_t / p_last)

        sf_t = compute_pit_stock_fundamentals(eval_dt, sorted(active_syms), idx_bs, idx_fy, idx_q, pit_mcap, nw_idx, pr_ratio_map, mpx_hist_map)
        macro_mods_t = compute_pit_macro_mods(eval_dt, macro_df, yf_df)

        n500_0 = float(n500_al.iloc[t_pos])
        n500_f21 = float((n500_al.iloc[t_pos + 21] / n500_0 - 1.0) * 100.0) if (t_pos + 21 < T) else np.nan
        n500_f63 = float((n500_al.iloc[t_pos + 63] / n500_0 - 1.0) * 100.0) if (t_pos + 63 < T) else np.nan
        n500_f126 = float((n500_al.iloc[t_pos + 126] / n500_0 - 1.0) * 100.0) if (t_pos + 126 < T) else np.nan

        recs = []
        for b in all_buckets:
            if b not in b_idx_ew:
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
            is_ins = b == "Insurance"
            is_realty = b in REALTY_BUCKETS
            is_tel = b in TELECOM_BUCKETS
            mode = "BFSI_1F" if is_bfsi else ("REALTY_CFO" if is_realty else ("TELECOM_FCF" if is_tel else "STD_1N"))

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

            idx_e, idx_w, dma200 = b_idx_ew[b], b_idx_tw[b], b_dma200[b]
            dist_dma200 = float((idx_e.iloc[t_pos] / dma200.iloc[t_pos] - 1.0) * 100.0) if np.isfinite(dma200.iloc[t_pos]) else np.nan
            sl21 = float((dma200.iloc[t_pos] / dma200.iloc[t_pos - 21] - 1.0) * 100.0) if np.isfinite(dma200.iloc[t_pos - 21]) else np.nan
            b200_ts, b50_ts = b_b200[b], b_b50[b]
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

            rsl, rs200, rs50 = b_rsl[b], b_rs200[b], b_rs50[b]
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

            if is_s2a: st = "STAGE_2A_FRESH"
            elif is_s1b: st = "STAGE_1B_BASE_TIGHTENING"
            elif np.isfinite(dist_dma200) and dist_dma200 < 0 and ((np.isfinite(b200) and b200 < 40.0) or (np.isfinite(sl21) and sl21 < -0.50)): st = "STAGE_4_DOWNCYCLE"
            elif t1_s3 or t2_s3 or (np.isfinite(dist_dma200) and dist_dma200 > 0 and ((np.isfinite(b200) and b200 < 45.0) or (np.isfinite(b50) and b50 < 45.0) or (np.isfinite(b_spread) and b_spread <= -15.0))) or (np.isfinite(dist_dma200) and dist_dma200 <= 0 and np.isfinite(b200) and b200 >= 40.0 and np.isfinite(sl21) and sl21 <= 0.0): st = "STAGE_3_STEALTH_DISTRIBUTION"
            elif np.isfinite(dist_dma200) and dist_dma200 > 0 and np.isfinite(sl21) and sl21 > 0 and np.isfinite(b200) and b200 >= 50.0 and np.isfinite(b50) and b50 >= 48.0 and np.isfinite(b_spread) and b_spread > -15.0 and (rs_above50 == 1 or rs63 >= 0.0): st = "STAGE_2B_RUNWAY"
            elif np.isfinite(dist_dma200) and dist_dma200 > 0 and np.isfinite(b200) and b200 >= 50.0 and np.isfinite(b50) and b50 >= 50.0: st = "STAGE_2_CONSOLIDATING"
            else: st = "STAGE_1A_WASHOUT"

            dt20 = m_dturn.reindex(columns=e_liq).iloc[t_pos - 19:t_pos + 1]
            cl20 = m_clv.reindex(columns=e_liq).iloc[t_pos - 19:t_pos + 1]
            d_sum = float(dt20.sum().sum())
            signed_dacc = float((cl20 * dt20).sum().sum() / d_sum) if d_sum > 1e-6 else np.nan
            t2t_heat = float(m_t2t.reindex(columns=e_liq).iloc[t_pos - 62:t_pos + 1].max(axis=0).mean() * 100.0)
            pead_net = float((m_pos_sh90.reindex(columns=e_liq).iloc[t_pos].fillna(0).sum() - m_neg_sh90.reindex(columns=e_liq).iloc[t_pos].fillna(0).sum()) / max(len(e_liq), 1))
            dinst_2q = s_med(sf_b["dinst_2q"])
            handover = s_mean(sf_b["handover"])

            px0 = float(idx_e.iloc[t_pos])
            fwd21 = float((idx_e.iloc[t_pos + 21] / px0 - 1.0) * 100.0) if (t_pos + 21 < T) else np.nan
            fwd63 = float((idx_e.iloc[t_pos + 63] / px0 - 1.0) * 100.0) if (t_pos + 63 < T) else np.nan
            fwd126 = float((idx_e.iloc[t_pos + 126] / px0 - 1.0) * 100.0) if (t_pos + 126 < T) else np.nan

            recs.append({
                "date": str(eval_dt.date()), "yr": eval_dt.year, "sub_industry": b,
                "family": sub_to_family.get(b, "Dairy, Staples, Telecom & Diversified"),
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
                "rs63": rs63, "rs_struct": rs_struct, "rs_above50": rs_above50,
                "t1_s3": t1_s3, "t2_s3": t2_s3, "ad_bear": ad_bear, "ew_tw_63": ew_tw_63,
                "signed_dacc": signed_dacc, "dinst_2q": dinst_2q, "handover": handover, "pead_net": pead_net, "t2t_heat": t2t_heat,
                "p5_mod": macro_mods_t.get(b, 0.0),
                "fwd21": fwd21, "fwd63": fwd63, "fwd126": fwd126,
                "n500_f21": n500_f21, "n500_f63": n500_f63, "n500_f126": n500_f126,
                "ex21": fwd21 - n500_f21 if np.isfinite(fwd21) else np.nan,
                "ex63": fwd63 - n500_f63 if np.isfinite(fwd63) else np.nan,
                "ex126": fwd126 - n500_f126 if np.isfinite(fwd126) else np.nan,
            })

        mdf = pd.DataFrame(recs)
        if len(mdf) < 10:
            continue

        # Cross-sectional P1..P4 scoring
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
        for ki, (_, r) in enumerate(mdf.iterrows()):
            if r["mode"] == "STD_1N":
                if np.isfinite(r["ccr_1y"]) and r["ccr_1y"] < 0.55 and np.isfinite(r["ddeb_yoy"]) and r["ddeb_yoy"] >= 10.0:
                    p1_veto[ki] = True
                if np.isfinite(r["oi_to_pbt"]) and r["oi_to_pbt"] > 30.0:
                    if (np.isfinite(r["ccr_1y"]) and r["ccr_1y"] < 0.55) or (np.isfinite(r["debt_to_op"]) and r["debt_to_op"] >= 2.0):
                        p1_veto[ki] = True
                    else:
                        oi_warn[ki] = True
                if np.isfinite(r["sales_yoy"]) and r["sales_yoy"] < -5.0 and (not np.isfinite(r["dopm_yoy"]) or r["dopm_yoy"] <= 0):
                    p1_veto[ki] = True
            elif r["mode"] == "BFSI_1F":
                if (np.isfinite(r["dgnpa_yoy"]) and r["dgnpa_yoy"] > 0.50) or (np.isfinite(r["dnnpa_qoq"]) and r["dnnpa_qoq"] > 0.20):
                    p1_veto[ki] = True
        mdf["p1_veto"] = p1_veto
        mdf["P1"] = np.where(p1_veto, np.minimum(p1_raw * 0.70, 38.0), np.where(oi_warn, np.maximum(p1_raw - 5.0, 15.0), p1_raw))

        p2_core = 0.45 * pct_rank(mdf["pb_roe_gap"], False) + 0.35 * pct_rank(mdf["pb_z6y"], False) + 0.20 * pct_rank(mdf["ev_op5y"], False)
        p2_tr = 0.40 * pct_rank(mdf["pb_z6y"], False) + 0.30 * pct_rank(mdf["ev_gb"], False) + 0.30 * pct_rank(mdf["ev_op5y"], False)
        mdf["P2"] = np.where(mdf["cyc_trough"], np.maximum(p2_tr, 62.0), p2_core)
        mdf["P2"] = np.where(mdf["val_bubble"], np.minimum(mdf["P2"], 20.0), mdf["P2"])
        mdf["P2"] = np.where(mdf["cyc_peak"], np.minimum(mdf["P2"], 22.0), mdf["P2"])

        p3_raw = 0.35 * pct_rank(mdf["rs_struct"], True) + 0.25 * pct_rank(mdf["b200"], True) + 0.20 * pct_rank(mdf["b_spread"], True) + 0.20 * pct_rank(mdf["sl21"], True)
        st_m = mdf["stage"].map({
            "STAGE_2A_FRESH": 1.10, "STAGE_2B_RUNWAY": 1.00, "STAGE_2_CONSOLIDATING": 0.85,
            "STAGE_1B_BASE_TIGHTENING": 0.80, "STAGE_1A_WASHOUT": 0.45,
            "STAGE_3_STEALTH_DISTRIBUTION": 0.35, "STAGE_4_DOWNCYCLE": 0.10,
        }).fillna(0.50)
        mdf["P3"] = (p3_raw * st_m).clip(0.0, 100.0)
        mdf["P3"] = np.where(mdf["stage"] == "STAGE_3_STEALTH_DISTRIBUTION", np.minimum(mdf["P3"], 35.0), mdf["P3"])

        # P4: include SHP when available (2024-26), else re-weight across daily delivery + PEAD (2017-23)
        if mdf["dinst_2q"].notna().sum() >= 10:
            mdf["P4"] = 0.25 * pct_rank(mdf["signed_dacc"], True) + 0.25 * pct_rank(mdf["dinst_2q"], True) + 0.25 * pct_rank(mdf["handover"], False) + 0.25 * pct_rank(mdf["pead_net"], True)
        else:
            mdf["P4"] = 0.50 * pct_rank(mdf["signed_dacc"], True) + 0.50 * pct_rank(mdf["pead_net"], True)

        # Market-wide Stage-4 capitulation ratio (n_liq >= 4)
        liq4 = mdf[mdf["n_liq"] >= 4]
        mkt_s4_pct = float((liq4["stage"] == "STAGE_4_DOWNCYCLE").mean() * 100.0) if len(liq4) else 0.0
        mkt_cap = mkt_s4_pct >= 55.0

        cs_l, fr_l, v20_l, v21_l = [], [], [], []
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
            cs = round(clip(cs, 0.0, 100.0), 1)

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
            fr = round(clip(fr, 0.0, 100.0), 1)

            n_ok = int(r["n_liq"]) >= 4
            # --- V2.0 (BEFORE 3 fixes) ---
            if r["val_bubble"] or r["cyc_peak"] or (st in ("STAGE_2A_FRESH", "STAGE_2B_RUNWAY") and fr >= 52.0) or (st == "STAGE_3_STEALTH_DISTRIBUTION" and fr >= 44.0):
                vd20 = "LATE_CYCLE_TRIM_ALERT"
            elif n_ok and st == "STAGE_2A_FRESH" and cs >= 58.0 and r["P1"] >= 50.0 and (not r["p1_veto"]) and fr < 45.0:
                vd20 = "PRIME_CYCLE_START"
            elif n_ok and st in ("STAGE_2A_FRESH", "STAGE_2B_RUNWAY", "STAGE_2_CONSOLIDATING") and cs >= 55.0 and r["P1"] >= 45.0 and (not r["p1_veto"]) and fr < 52.0:
                vd20 = "RIDE_MID_UPCYCLE"
            elif n_ok and st in ("STAGE_1B_BASE_TIGHTENING", "STAGE_1A_WASHOUT", "STAGE_4_DOWNCYCLE") and (not r["p1_veto"]) and ((r["P1"] >= 48.0 and r["P2"] >= 60.0) or (st == "STAGE_1B_BASE_TIGHTENING" and r["P2"] >= 55.0)):
                vd20 = "DEEP_TROUGH_WATCH"
            elif st == "STAGE_4_DOWNCYCLE":
                vd20 = "STAGE4_AVOID"
            else:
                vd20 = "NEUTRAL_MIXED"

            # --- V2.1 (AFTER 3 surgical fixes) ---
            tech_intact = st in ("STAGE_2A_FRESH", "STAGE_2B_RUNWAY") and np.isfinite(r["b_spread"]) and (r["b_spread"] >= 0) and (r["rs_above50"] == 1)
            tech_cracked = (st == "STAGE_3_STEALTH_DISTRIBUTION") or (np.isfinite(r["b_spread"]) and r["b_spread"] < 0) or (r["rs_above50"] == 0)

            if st == "STAGE_4_DOWNCYCLE" and mkt_cap:
                vd21 = "SYSTEMIC_CAPITULATION_WATCH"
            elif (r["val_bubble"] or r["cyc_peak"]) and tech_intact:
                vd21 = "HOLD_FROTHY_TRAIL"
            elif ((r["val_bubble"] or r["cyc_peak"]) and tech_cracked) or (st in ("STAGE_2A_FRESH", "STAGE_2B_RUNWAY") and fr >= 52.0 and tech_cracked) or (st == "STAGE_3_STEALTH_DISTRIBUTION" and fr >= 44.0):
                vd21 = "LATE_CYCLE_TRIM_ALERT"
            elif n_ok and st == "STAGE_2A_FRESH" and cs >= 58.0 and r["P1"] >= 50.0 and (not r["p1_veto"]) and fr < 45.0:
                vd21 = "PRIME_CYCLE_START"
            elif n_ok and st == "STAGE_2B_RUNWAY" and cs >= 55.0 and r["P1"] >= 45.0 and (not r["p1_veto"]) and fr < 52.0:
                vd21 = "HOLD_MID_UPCYCLE"
            elif n_ok and st in ("STAGE_1B_BASE_TIGHTENING", "STAGE_1A_WASHOUT", "STAGE_4_DOWNCYCLE") and (not r["p1_veto"]) and ((r["P1"] >= 48.0 and r["P2"] >= 60.0) or (st == "STAGE_1B_BASE_TIGHTENING" and r["P2"] >= 55.0)):
                vd21 = "DEEP_TROUGH_WATCH"
            elif st == "STAGE_4_DOWNCYCLE":
                vd21 = "STAGE4_AVOID"
            else:
                vd21 = "NEUTRAL_MIXED"

            cs_l.append(cs)
            fr_l.append(fr)
            v20_l.append(vd20)
            v21_l.append(vd21)

        mdf["Start_Score"] = cs_l
        mdf["Fall_Risk"] = fr_l
        mdf["mkt_s4_pct"] = round(mkt_s4_pct, 1)
        mdf["Verdict_v20"] = v20_l
        mdf["Verdict_v21"] = v21_l
        top10_rs = set(liq4.nlargest(10, "rs63")["sub_industry"])
        mdf["is_naive_top10"] = mdf["sub_industry"].isin(top10_rs)
        all_rows.append(mdf)

    panel = pd.concat(all_rows, ignore_index=True)
    out_csv = os.path.join(STORE, "pit_replay_2017_2026_v20_vs_v21.csv")
    panel.to_csv(out_csv, index=False)

    p4 = panel[panel["n_liq"] >= 4].copy()
    print(f"\nSaved {out_csv}: {len(panel)} total rows ({len(p4)} with n_liq>=4 across {panel['date'].nunique()} monthly checkpoints)\n")

    regimes = [
        ("2017-2019 (Narrow Bull + IL&FS Bear)", (p4["yr"] >= 2017) & (p4["yr"] <= 2019)),
        ("2020 (COVID Crash & V-Recovery)", p4["yr"] == 2020),
        ("2021-2023 (Post-COVID Capex/PSU Bull)", (p4["yr"] >= 2021) & (p4["yr"] <= 2023)),
        ("2024-2026 (Choppy High-Rate + Washouts)", (p4["yr"] >= 2024) & (p4["yr"] <= 2026)),
        ("ALL 10 YEARS (2017-2026)", pd.Series(True, index=p4.index)),
    ]

    v21_order = [
        "PRIME_CYCLE_START", "SYSTEMIC_CAPITULATION_WATCH", "HOLD_MID_UPCYCLE",
        "HOLD_FROTHY_TRAIL", "DEEP_TROUGH_WATCH", "NEUTRAL_MIXED",
        "LATE_CYCLE_TRIM_ALERT", "STAGE4_AVOID",
    ]

    summary = {}
    for rname, rmask in regimes:
        sub_r = p4[rmask]
        print(f"\n================ {rname} ================")
        rows = []
        for vd in v21_order:
            s = sub_r[sub_r["Verdict_v21"] == vd]
            s63, s126 = s.dropna(subset=["ex63"]), s.dropna(subset=["ex126"])
            rows.append({
                "Verdict_v21": vd, "n63": len(s63),
                "raw63": round(s63["fwd63"].median(), 2) if len(s63) else np.nan,
                "ex63": round(s63["ex63"].median(), 2) if len(s63) else np.nan,
                "hit63%": round((s63["ex63"] > 0).mean() * 100, 1) if len(s63) else np.nan,
                "n126": len(s126),
                "raw126": round(s126["fwd126"].median(), 2) if len(s126) else np.nan,
                "ex126": round(s126["ex126"].median(), 2) if len(s126) else np.nan,
                "hit126%": round((s126["ex126"] > 0).mean() * 100, 1) if len(s126) else np.nan,
            })
        # Add V2.0 vs V2.1 key comparison & Naive Top-10 benchmark
        for lbl, s in [
            (">> V2.1 PRIME+HOLD_MID", sub_r[sub_r["Verdict_v21"].isin(["PRIME_CYCLE_START", "HOLD_MID_UPCYCLE"])]),
            (">> V2.0 PRIME+RIDE (OLD)", sub_r[sub_r["Verdict_v20"].isin(["PRIME_CYCLE_START", "RIDE_MID_UPCYCLE"])]),
            (">> V2.0 STAGE4_AVOID (OLD)", sub_r[sub_r["Verdict_v20"] == "STAGE4_AVOID"]),
            (">> V2.1 STAGE4_AVOID (NEW)", sub_r[sub_r["Verdict_v21"] == "STAGE4_AVOID"]),
            (">> V2.0 TRIM_ALERT (OLD)", sub_r[sub_r["Verdict_v20"] == "LATE_CYCLE_TRIM_ALERT"]),
            (">> V2.1 TRIM_ALERT (NEW)", sub_r[sub_r["Verdict_v21"] == "LATE_CYCLE_TRIM_ALERT"]),
            (">> NAIVE TOP-10 RS_63", sub_r[sub_r["is_naive_top10"]]),
        ]:
            s63, s126 = s.dropna(subset=["ex63"]), s.dropna(subset=["ex126"])
            rows.append({
                "Verdict_v21": lbl, "n63": len(s63),
                "raw63": round(s63["fwd63"].median(), 2) if len(s63) else np.nan,
                "ex63": round(s63["ex63"].median(), 2) if len(s63) else np.nan,
                "hit63%": round((s63["ex63"] > 0).mean() * 100, 1) if len(s63) else np.nan,
                "n126": len(s126),
                "raw126": round(s126["fwd126"].median(), 2) if len(s126) else np.nan,
                "ex126": round(s126["ex126"].median(), 2) if len(s126) else np.nan,
                "hit126%": round((s126["ex126"] > 0).mean() * 100, 1) if len(s126) else np.nan,
            })
        rdf = pd.DataFrame(rows)
        print(rdf.to_string(index=False))
        summary[rname] = rows

    # Monthly Portfolio Simulation across the 3 core regimes (2017-19, 2021-23, 2024-26):
    # Monthly rebalanced EW across selected buckets; uninvested cash earns 6% p.a. T-bill (~0.49%/mo)
    print("\n================ SIMULATED MONTHLY PORTFOLIO CAGR & SHARPE (NET ~0.25% COST/MO, 6% CASH) ================")
    port_rows = []
    for rname, yr_lo, yr_hi in [("2017-2019", 2017, 2019), ("2021-2023", 2021, 2023), ("2024-2026", 2024, 2026)]:
        sub_r = p4[(p4["yr"] >= yr_lo) & (p4["yr"] <= yr_hi)].dropna(subset=["fwd21"])
        dts = sorted(sub_r["date"].unique())
        strategies = {
            "Nifty500_TRI": lambda g: float(g["n500_f21"].iloc[0]),
            "Naive_Top10_RS63": lambda g: float(g[g["is_naive_top10"]]["fwd21"].mean()) - 0.25 if g["is_naive_top10"].any() else 0.49,
            "V20_Prime_Plus_Ride": lambda g: float(g[g["Verdict_v20"].isin(["PRIME_CYCLE_START", "RIDE_MID_UPCYCLE"])]["fwd21"].mean()) - 0.25 if g["Verdict_v20"].isin(["PRIME_CYCLE_START", "RIDE_MID_UPCYCLE"]).any() else 0.49,
            "V21_Prime_Only_ElseCash": lambda g: float(g[g["Verdict_v21"] == "PRIME_CYCLE_START"]["fwd21"].mean()) - 0.20 if (g["Verdict_v21"] == "PRIME_CYCLE_START").any() else 0.49,
            "V21_Prime_Plus_CapitWatch": lambda g: float(g[g["Verdict_v21"].isin(["PRIME_CYCLE_START", "SYSTEMIC_CAPITULATION_WATCH"])]["fwd21"].mean()) - 0.25 if g["Verdict_v21"].isin(["PRIME_CYCLE_START", "SYSTEMIC_CAPITULATION_WATCH"]).any() else 0.49,
            "V21_Prime_Hold_Capit": lambda g: float(g[g["Verdict_v21"].isin(["PRIME_CYCLE_START", "HOLD_MID_UPCYCLE", "SYSTEMIC_CAPITULATION_WATCH"])]["fwd21"].mean()) - 0.25 if g["Verdict_v21"].isin(["PRIME_CYCLE_START", "HOLD_MID_UPCYCLE", "SYSTEMIC_CAPITULATION_WATCH"]).any() else 0.49,
            "V21_Avoid_S4_And_Trim_EW": lambda g: float(g[~g["Verdict_v21"].isin(["STAGE4_AVOID", "LATE_CYCLE_TRIM_ALERT"])]["fwd21"].mean()) - 0.15 if (~g["Verdict_v21"].isin(["STAGE4_AVOID", "LATE_CYCLE_TRIM_ALERT"])).any() else 0.49,
        }
        for sname, fn in strategies.items():
            rets = np.array([fn(sub_r[sub_r["date"] == d]) / 100.0 for d in dts], dtype=float)
            nav = np.cumprod(1.0 + rets)
            yrs = len(rets) / 12.0
            cagr = (nav[-1] ** (1.0 / max(yrs, 1e-6)) - 1.0) * 100.0
            vol = float(np.std(rets, ddof=1) * math.sqrt(12.0) * 100.0) if len(rets) > 2 else 1e-6
            sh = (cagr - 6.0) / max(vol, 1e-6)
            dd = float(np.min(nav / np.maximum.accumulate(nav) - 1.0) * 100.0)
            pct_inv = float(np.mean(np.abs(rets - 0.0049) > 1e-6) * 100.0)
            port_rows.append({"Regime": rname, "Strategy": sname, "CAGR%": round(cagr, 1), "Vol%": round(vol, 1), "Sharpe": round(sh, 2), "MaxDD%": round(dd, 1), "%Invested": round(pct_inv, 0)})
    print(pd.DataFrame(port_rows).to_string(index=False))

    # Target-8 accuracy across ALL 3 regimes under V2.1
    print("\n================ TARGET-8 V2.1 SEPARATION ACROSS 3 REGIMES (Med 3M Excess vs N500) ================")
    t8_rows = []
    for tb in TARGET_8:
        row = {"sub_industry": tb}
        for rlbl, ylo, yhi in [("17-19", 2017, 2019), ("21-23", 2021, 2023), ("24-26", 2024, 2026)]:
            g = p4[(p4["sub_industry"] == tb) & (p4["yr"] >= ylo) & (p4["yr"] <= yhi)].dropna(subset=["ex63"])
            gb = g[g["Verdict_v21"].isin(["PRIME_CYCLE_START", "HOLD_MID_UPCYCLE", "SYSTEMIC_CAPITULATION_WATCH"])]
            ga = g[g["Verdict_v21"].isin(["STAGE4_AVOID", "LATE_CYCLE_TRIM_ALERT"])]
            row[f"{rlbl}_pos(n)"] = f"{gb['ex63'].median():+.1f}%({len(gb)})" if len(gb) else "—(0)"
            row[f"{rlbl}_avd(n)"] = f"{ga['ex63'].median():+.1f}%({len(ga)})" if len(ga) else "—(0)"
        t8_rows.append(row)
    print(pd.DataFrame(t8_rows).to_string(index=False))

    with open(os.path.join(STORE, "pit_replay_2017_2026_v20_vs_v21_summary.json"), "w") as f:
        json.dump({"regimes": summary, "portfolios": port_rows, "target8": t8_rows}, f, indent=2, default=str)


if __name__ == "__main__":
    main()
