"""Track 2: Universal Multi-Quarter Sub-Industry Cycle Timing Engine (2016-2026 PIT).

Covers all ~63 normalized NSE sub-industries PLUS 4 narrow value-chain carve-outs:
  - MFI_Microfinance (separate from Banks_Core)
  - Dairy_Products (separate from Food Products)
  - Non_Ferrous_Expanded (Non-Ferrous Metals + VEDL, HINDZINC, GRAVITA)
  - Defense_Expanded (Aerospace & Defense + MAZDOCK, SOLARINDS)

Evaluates separately over:
  - In-Sample (IS): 2017-01-02 .. 2023-12-29
  - Out-of-Sample Lockbox (LB): 2024-01-01 .. 2026-12-02

Outputs:
  - all_sub_industries_cycle_clock_2026_12_02.csv
  - target8_cycle_anatomy_2016_2026.json
  - track2_cycle_engine_results.json
"""
from __future__ import annotations

import json
import math
import os
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata

import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parent) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parent))
from _paths import PIT_DIR  # noqa: E402
TBILL_DAILY = (1.06 ** (1.0 / 252.0)) - 1.0
INIT_CAP = 10_000_000.0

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


def gaussian_rank_z(values: np.ndarray) -> np.ndarray:
    n = len(values)
    out = np.full(n, np.nan, dtype=np.float64)
    valid = np.isfinite(values)
    nv = int(valid.sum())
    if nv < 8:
        return out
    ranks = rankdata(values[valid], method="average")
    out[valid] = ndtri(ranks / (nv + 1.0))
    return out


def portfolio_metrics(nav: np.ndarray, bench_nav: np.ndarray, total_to: float = 0.0) -> Dict[str, Any]:
    r = nav[1:] / nav[:-1] - 1.0
    n_days = len(r)
    yrs = n_days / 252.0
    tot = nav[-1] / nav[0] - 1.0
    cagr = (nav[-1] / nav[0]) ** (1.0 / max(yrs, 1e-6)) - 1.0
    sd = float(np.std(r, ddof=1)) if n_days > 2 else 1e-9
    ann_vol = sd * math.sqrt(252.0)
    sharpe = (cagr - 0.06) / max(ann_vol, 1e-9)
    down = r[r < 0]
    sortino = (cagr - 0.06) / max(float(np.std(down, ddof=1) * math.sqrt(252.0)) if len(down) > 2 else ann_vol, 1e-9)
    peak = np.maximum.accumulate(nav)
    dd = nav / peak - 1.0
    max_dd = float(np.min(dd))
    calmar = cagr / max(abs(max_dd), 1e-6)
    ulcer = float(math.sqrt(np.mean((dd * 100.0) ** 2)))
    b_cagr = (bench_nav[-1] / bench_nav[0]) ** (1.0 / max(yrs, 1e-6)) - 1.0
    to_x = (total_to / max(float(np.mean(nav)), 1.0)) / max(yrs, 1e-6) / 2.0
    return {
        "total_ret_pct": round(tot * 100.0, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "excess_vs_n500_pct": round((cagr - b_cagr) * 100.0, 2),
        "ann_vol_pct": round(ann_vol * 100.0, 2),
        "sharpe_rf6": round(sharpe, 3),
        "sortino_rf6": round(sortino, 3),
        "max_dd_pct": round(max_dd * 100.0, 2),
        "calmar": round(calmar, 3),
        "ulcer_idx": round(ulcer, 2),
        "one_way_ann_to_x": round(to_x, 2),
        "end_nav_cr": round(nav[-1] / 1e7, 4),
    }


def simulate_b1_v3lean(
    start_t: int,
    end_t: int,
    T: int,
    N: int,
    df_tr: np.ndarray,
    df_open_tr: np.ndarray,
    med_turn20: np.ndarray,
    traded: np.ndarray,
    uc_arr: np.ndarray,
    lc_arr: np.ndarray,
    elig_v3: np.ndarray,
    v3_score: np.ndarray,
    vix_arr: np.ndarray,
    ent_last_t: np.ndarray,
) -> Tuple[np.ndarray, float]:
    """Frozen B1 V3-Lean 4-tranche x 12-slot engine over arbitrary [start_t, end_t]."""
    n_sim = end_t - start_t + 1
    n_tr = 4
    cash = [INIT_CAP / n_tr] * n_tr
    pos: List[Dict[int, Dict[str, Any]]] = [{} for _ in range(n_tr)]
    pend_lc: List[Dict[int, int]] = [{} for _ in range(n_tr)]
    nav = np.zeros(n_sim, dtype=np.float64)
    nav[0] = INIT_CAP
    total_to = 0.0

    def _cr(val: float, j: int, ts: int, extra_bps: float = 0.0) -> float:
        adv = max(float(med_turn20[ts, j]) * 1e7, 2e7) if np.isfinite(med_turn20[ts, j]) else 2e7
        return 0.0050 + min(0.5 * (val / (0.05 * adv)) * 0.0040, 0.0050) + extra_bps / 10000.0

    for dk in range(n_sim):
        t = start_t + dk
        if dk > 0:
            ts = t - 1
            vx = float(vix_arr[ts]) if np.isfinite(vix_arr[ts]) else 16.0
            for tr in range(n_tr):
                cash[tr] *= (1.0 + TBILL_DAILY)
                for j in list(pos[tr].keys()):
                    if ent_last_t[j] < t and t < T - 1:
                        pxd = float(df_tr[ent_last_t[j], j]) if np.isfinite(df_tr[ent_last_t[j], j]) else pos[tr][j]["epx"]
                        cash[tr] += pos[tr].pop(j)["sh"] * pxd * 0.70
                        pend_lc[tr].pop(j, None)
                for j in list(pend_lc[tr].keys()):
                    if j not in pos[tr]:
                        pend_lc[tr].pop(j, None)
                        continue
                    if not traded[t, j]:
                        continue
                    age = pend_lc[tr][j]
                    if lc_arr[t, j] == 1 and age < 2:
                        pend_lc[tr][j] = age + 1
                    else:
                        p = pos[tr].pop(j)
                        pend_lc[tr].pop(j, None)
                        pxo = float(df_open_tr[t, j])
                        val = p["sh"] * pxo
                        cash[tr] += val * (1.0 - _cr(val, j, ts, min(age * 75.0, 150.0)))
                        total_to += val

                if (dk - 1) % 20 == tr * 5:
                    if vx >= 30.25:
                        for j in list(pos[tr].keys()):
                            if not traded[t, j]:
                                continue
                            if lc_arr[t, j] == 1:
                                pend_lc[tr].setdefault(j, 0)
                            else:
                                p = pos[tr].pop(j)
                                pxo = float(df_open_tr[t, j])
                                val = p["sh"] * pxo
                                cash[tr] += val * (1.0 - _cr(val, j, ts))
                                total_to += val
                        continue
                    if vx >= 25.0:
                        continue
                    el = elig_v3[ts] & traded[ts] & traded[t] & np.isfinite(v3_score[ts])
                    pool = np.where(el)[0]
                    if len(pool) == 0:
                        continue
                    order = pool[np.argsort(v3_score[ts, pool])[::-1]]
                    top12 = order[:12]
                    keep54 = set(int(j) for j in order[:54])
                    tnav = cash[tr] + sum(p["sh"] * (float(df_open_tr[t, j]) if np.isfinite(df_open_tr[t, j]) else p["epx"]) for j, p in pos[tr].items())
                    for j in list(pos[tr].keys()):
                        if j not in keep54 and traded[t, j]:
                            if lc_arr[t, j] == 1:
                                pend_lc[tr].setdefault(j, 0)
                            else:
                                p = pos[tr].pop(j)
                                pxo = float(df_open_tr[t, j])
                                val = p["sh"] * pxo
                                cash[tr] += val * (1.0 - _cr(val, j, ts))
                                total_to += val
                    for j, p in list(pos[tr].items()):
                        pxo = float(df_open_tr[t, j]) if np.isfinite(df_open_tr[t, j]) else p["epx"]
                        if (p["sh"] * pxo) / max(tnav, 1.0) > 0.25 and traded[t, j] and lc_arr[t, j] == 0:
                            exv = p["sh"] * pxo - 0.20 * tnav
                            p["sh"] -= exv / pxo
                            cash[tr] += exv * (1.0 - _cr(exv, j, ts))
                            total_to += exv
                    sbud = tnav / 12.0
                    for ji in top12:
                        j = int(ji)
                        if len(pos[tr]) >= 12:
                            break
                        if j in pos[tr] or not traded[t, j] or uc_arr[t, j] == 1:
                            continue
                        pxo = float(df_open_tr[t, j])
                        if not np.isfinite(pxo) or pxo <= 0:
                            continue
                        adv = float(med_turn20[ts, j]) * 1e7 if np.isfinite(med_turn20[ts, j]) else 2e7
                        want = min(sbud, cash[tr] / 1.01, 0.05 * adv / n_tr)
                        if want < 5000.0:
                            continue
                        cr = _cr(want, j, ts)
                        cash[tr] -= want
                        gross = want / (1.0 + cr)
                        total_to += gross
                        pos[tr][j] = {"sh": gross / pxo, "epx": pxo * (1.0 + cr)}
        nav[dk] = sum(cash[tr] + sum(p["sh"] * (float(df_tr[t, j]) if np.isfinite(df_tr[t, j]) else p["epx"]) for j, p in pos[tr].items()) for tr in range(n_tr))
    return nav, total_to


def simulate_cycle_portfolio(
    mode: str,
    start_t: int,
    end_t: int,
    T: int,
    N: int,
    df_tr: np.ndarray,
    df_open_tr: np.ndarray,
    raw_close: np.ndarray,
    med_turn20: np.ndarray,
    traded: np.ndarray,
    is_eq_arr: np.ndarray,
    is_t2t_arr: np.ndarray,
    uc_arr: np.ndarray,
    lc_arr: np.ndarray,
    rs126_stock: np.ndarray,
    dma100_stock: np.ndarray,
    ent_last_t: np.ndarray,
    bucket_defs: Dict[str, np.ndarray],
    sub_idx_mat: np.ndarray,
    sub_dma200_mat: np.ndarray,
    sub_b200_mat: np.ndarray,
    sub_min_b200_180_mat: np.ndarray,
    sub_max_dd180_mat: np.ndarray,
    sub_rs63_mat: np.ndarray,
    sub_rs126_mat: np.ndarray,
    sub_liq_cnt_mat: np.ndarray,
    bucket_names: List[str],
) -> Tuple[np.ndarray, float, int]:
    """Simulate orthogonal multi-quarter sub-industry cycle portfolios C1 & C2.
    Max 5 active sub-industries x Top 3 liquid stocks = 15 equal-weight slots (6.67% target each).
    Unallocated slots earn 6% p.a. T-Bill cash yield.
    """
    n_sim = end_t - start_t + 1
    S = len(bucket_names)
    cash = INIT_CAP
    # Active positions: key = ent_idx -> {"sh", "epx", "sub_i", "entry_dk"}
    pos: Dict[int, Dict[str, Any]] = {}
    pend_lc: Dict[int, int] = {}
    # For C1: track active sub-industries: sub_i -> entry_dk
    active_subs: Dict[int, int] = {}
    nav = np.zeros(n_sim, dtype=np.float64)
    nav[0] = INIT_CAP
    total_to = 0.0
    n_entries = 0

    def _cr(val: float, j: int, ts: int, extra_bps: float = 0.0) -> float:
        adv = max(float(med_turn20[ts, j]) * 1e7, 2e7) if np.isfinite(med_turn20[ts, j]) else 2e7
        return 0.0050 + min(0.5 * (val / (0.05 * adv)) * 0.0040, 0.0050) + extra_bps / 10000.0

    for dk in range(n_sim):
        t = start_t + dk
        if dk > 0:
            ts = t - 1
            cash *= (1.0 + TBILL_DAILY)

            # Permanent delistings
            for j in list(pos.keys()):
                if ent_last_t[j] < t and t < T - 1:
                    pxd = float(df_tr[ent_last_t[j], j]) if np.isfinite(df_tr[ent_last_t[j], j]) else pos[j]["epx"]
                    cash += pos.pop(j)["sh"] * pxd * 0.70
                    pend_lc.pop(j, None)

            # Check sub-industry cycle signals on ts
            trigger_rebal = False
            if mode == "C1":
                # Check daily for Cycle Exit or Cycle Inflection Entry (multi-quarter hold, >= 63d min hold unless severe collapse)
                for si in list(active_subs.keys()):
                    age_days = (dk - 1) - active_subs[si]
                    in_s4 = (
                        np.isfinite(sub_idx_mat[ts, si])
                        and np.isfinite(sub_dma200_mat[ts, si])
                        and (sub_idx_mat[ts, si] < sub_dma200_mat[ts, si])
                        and (sub_b200_mat[ts, si] < 40.0)
                    )
                    if in_s4 and (age_days >= 63 or sub_b200_mat[ts, si] < 25.0):
                        active_subs.pop(si)
                        for j, p in pos.items():
                            if p["sub_i"] == si:
                                pend_lc.setdefault(j, 0)

                # Fill open sub-industry slots (up to 5) with Trough-to-Thrust inflections
                if len(active_subs) < 5 and (dk - 1) % 5 == 0:
                    cands = []
                    for si, sn in enumerate(bucket_names):
                        if si in active_subs or sn == "Unclassified (Historical)":
                            continue
                        if sub_liq_cnt_mat[ts, si] < 4:
                            continue
                        washed = (sub_min_b200_180_mat[ts, si] <= 35.0) or (sub_max_dd180_mat[ts, si] <= -0.20)
                        thrust = (
                            np.isfinite(sub_idx_mat[ts, si])
                            and np.isfinite(sub_dma200_mat[ts, si])
                            and (sub_idx_mat[ts, si] > sub_dma200_mat[ts, si])
                            and (sub_b200_mat[ts, si] >= 50.0)
                            and (sub_rs63_mat[ts, si] > 0.0)
                        )
                        if washed and thrust:
                            cands.append((si, float(sub_rs63_mat[ts, si])))
                    cands.sort(key=lambda x: x[1], reverse=True)
                    for si, _ in cands[: max(0, 5 - len(active_subs))]:
                        active_subs[si] = dk - 1
                        trigger_rebal = True

            elif mode == "C2":
                # Quarterly 63-session rotator across Top-5 Stage-2 sub-industries
                if (dk - 1) % 63 == 0:
                    stage2_ok = []
                    rs_vals = []
                    b_vals = []
                    ok_si = []
                    for si, sn in enumerate(bucket_names):
                        if sn == "Unclassified (Historical)":
                            continue
                        if sub_liq_cnt_mat[ts, si] < 4:
                            continue
                        if (
                            np.isfinite(sub_idx_mat[ts, si])
                            and np.isfinite(sub_dma200_mat[ts, si])
                            and (sub_idx_mat[ts, si] > sub_dma200_mat[ts, si])
                            and (sub_b200_mat[ts, si] >= 50.0)
                            and np.isfinite(sub_rs126_mat[ts, si])
                        ):
                            ok_si.append(si)
                            rs_vals.append(sub_rs126_mat[ts, si])
                            b_vals.append(sub_b200_mat[ts, si])
                    if len(ok_si) >= 1:
                        rr = rankdata(rs_vals) / (len(ok_si) + 1.0)
                        rb = rankdata(b_vals) / (len(ok_si) + 1.0)
                        sc = 0.5 * rr + 0.5 * rb
                        ord_si = [ok_si[k] for k in np.argsort(sc)[::-1][:5]]
                        new_subs = set(ord_si)
                        for j, p in pos.items():
                            if p["sub_i"] not in new_subs:
                                pend_lc.setdefault(j, 0)
                        active_subs = {si: dk - 1 for si in ord_si}
                        trigger_rebal = True
                    else:
                        for j in list(pos.keys()):
                            pend_lc.setdefault(j, 0)
                        active_subs = {}

            # Execute exits at Open
            for j in list(pend_lc.keys()):
                if j not in pos:
                    pend_lc.pop(j, None)
                    continue
                if not traded[t, j]:
                    continue
                age = pend_lc[j]
                if lc_arr[t, j] == 1 and age < 2:
                    pend_lc[j] = age + 1
                else:
                    p = pos.pop(j)
                    pend_lc.pop(j, None)
                    pxo = float(df_open_tr[t, j])
                    val = p["sh"] * pxo
                    cash += val * (1.0 - _cr(val, j, ts, min(age * 75.0, 150.0)))
                    total_to += val

            # Fill up to 3 liquid stocks per active sub-industry (never exceeding 15 slots x 6.67% target weight)
            if trigger_rebal and active_subs:
                cur_nav = cash + sum(p["sh"] * (float(df_open_tr[t, j]) if np.isfinite(df_open_tr[t, j]) else p["epx"]) for j, p in pos.items())
                slot_val = cur_nav / 15.0
                for si in list(active_subs.keys()):
                    sn = bucket_names[si]
                    cur_in_si = [j for j, p in pos.items() if p["sub_i"] == si]
                    need = 3 - len(cur_in_si)
                    if need <= 0:
                        continue
                    bm = (
                        bucket_defs[sn]
                        & traded[ts]
                        & traded[t]
                        & is_eq_arr[ts]
                        & (~is_t2t_arr[ts])
                        & (raw_close[ts] >= 20.0)
                        & (med_turn20[ts] >= 2.0)
                        & (df_tr[ts] > dma100_stock[ts])
                        & np.isfinite(rs126_stock[ts])
                    )
                    pool = np.where(bm)[0]
                    if len(pool) == 0:
                        continue
                    pool = pool[np.argsort(rs126_stock[ts, pool])[::-1]]
                    for ji in pool:
                        if need <= 0 or len(pos) >= 15:
                            break
                        j = int(ji)
                        if j in pos or uc_arr[t, j] == 1:
                            continue
                        pxo = float(df_open_tr[t, j])
                        if not np.isfinite(pxo) or pxo <= 0:
                            continue
                        adv = float(med_turn20[ts, j]) * 1e7 if np.isfinite(med_turn20[ts, j]) else 2e7
                        want = min(slot_val, cash / 1.01, 0.05 * adv)
                        if want < 5000.0:
                            continue
                        cr = _cr(want, j, ts)
                        cash -= want
                        gross = want / (1.0 + cr)
                        total_to += gross
                        pos[j] = {"sh": gross / pxo, "epx": pxo * (1.0 + cr), "sub_i": si, "entry_dk": dk}
                        need -= 1
                        n_entries += 1

        nav[dk] = cash + sum(p["sh"] * (float(df_tr[t, j]) if np.isfinite(df_tr[t, j]) else p["epx"]) for j, p in pos.items())
    return nav, total_to, n_entries


def eval_single_subindustry_timing(
    idx_tr: np.ndarray,
    dma200: np.ndarray,
    b200: np.ndarray,
    n500_idx: np.ndarray,
    s_t: int,
    e_t: int,
) -> Dict[str, Any]:
    """Compare Cycle Timing (Stage 2 enter -> Stage 4 exit to 6% T-Bill, 100 bps RT) vs Buy-and-Hold over [s_t, e_t]."""
    n = e_t - s_t + 1
    bh_sub = idx_tr[s_t : e_t + 1]
    n5_sub = n500_idx[s_t : e_t + 1]
    if not np.isfinite(bh_sub[0]) or bh_sub[0] <= 0 or np.sum(np.isfinite(b200[s_t : e_t + 1])) < 20:
        return {"valid": False}

    bh_nav = INIT_CAP * (bh_sub / bh_sub[0])
    n5_nav = INIT_CAP * (n5_sub / n5_sub[0])

    # Simulate realistic timing switch with t-1 signal -> t return minus 50 bps one-way cost
    t_nav = np.zeros(n, dtype=np.float64)
    t_nav[0] = INIT_CAP
    in_mkt = False
    n_trades = 0
    days_in = 0
    ep_rets = []
    cur_ep_mult = 1.0

    for dk in range(1, n):
        t = s_t + dk
        ts = t - 1
        cur = t_nav[dk - 1]
        sig_enter = np.isfinite(idx_tr[ts]) and np.isfinite(dma200[ts]) and np.isfinite(b200[ts]) and (idx_tr[ts] > dma200[ts]) and (b200[ts] >= 50.0)
        sig_exit = (not np.isfinite(idx_tr[ts])) or (not np.isfinite(dma200[ts])) or (not np.isfinite(b200[ts])) or ((idx_tr[ts] < dma200[ts]) and (b200[ts] < 40.0))

        cost = 0.0
        if (not in_mkt) and sig_enter:
            in_mkt = True
            cost = 0.0050
            n_trades += 1
            cur_ep_mult = 1.0
        elif in_mkt and sig_exit:
            in_mkt = False
            cost = 0.0050
            ep_rets.append(cur_ep_mult - 1.0)

        if in_mkt and np.isfinite(idx_tr[t]) and np.isfinite(idx_tr[t - 1]) and idx_tr[t - 1] > 0:
            dr = idx_tr[t] / idx_tr[t - 1] - 1.0
            days_in += 1
            cur_ep_mult *= (1.0 + dr)
            t_nav[dk] = cur * (1.0 - cost) * (1.0 + dr)
        else:
            t_nav[dk] = cur * (1.0 - cost) * (1.0 + TBILL_DAILY)
    if in_mkt:
        ep_rets.append(cur_ep_mult - 1.0)

    tm = portfolio_metrics(t_nav, n5_nav)
    bm = portfolio_metrics(bh_nav, n5_nav)
    win_rate = float(np.mean(np.array(ep_rets) > 0) * 100.0) if ep_rets else np.nan
    return {
        "valid": True,
        "timing_cagr": tm["cagr_pct"],
        "bh_cagr": bm["cagr_pct"],
        "timing_sharpe": tm["sharpe_rf6"],
        "bh_sharpe": bm["sharpe_rf6"],
        "timing_maxdd": tm["max_dd_pct"],
        "bh_maxdd": bm["max_dd_pct"],
        "sharpe_delta": round(tm["sharpe_rf6"] - bm["sharpe_rf6"], 3),
        "cagr_delta": round(tm["cagr_pct"] - bm["cagr_pct"], 2),
        "n_cycles": n_trades,
        "pct_time_in": round(days_in / max(n - 1, 1) * 100.0, 1),
        "win_rate_pct": round(win_rate, 1) if np.isfinite(win_rate) else None,
    }


def extract_episodes(dates: pd.DatetimeIndex, idx_tr: np.ndarray, dma200: np.ndarray, b200: np.ndarray, s_t: int, e_t: int) -> List[Dict[str, Any]]:
    episodes = []
    in_s2 = False
    st_t = s_t
    for t in range(s_t, e_t + 1):
        enter = np.isfinite(idx_tr[t]) and np.isfinite(dma200[t]) and np.isfinite(b200[t]) and (idx_tr[t] > dma200[t]) and (b200[t] >= 50.0)
        exit_c = (not np.isfinite(idx_tr[t])) or (not np.isfinite(dma200[t])) or (not np.isfinite(b200[t])) or ((idx_tr[t] < dma200[t]) and (b200[t] < 40.0))
        if (not in_s2) and enter:
            in_s2 = True
            st_t = t
        elif in_s2 and exit_c:
            in_s2 = False
            if t - st_t >= 20:
                sub_slice = idx_tr[st_t : t + 1]
                pk = np.maximum.accumulate(sub_slice)
                episodes.append({
                    "state": "UPCYCLE_STAGE2",
                    "start": str(dates[st_t].date()),
                    "end": str(dates[t].date()),
                    "sessions": int(t - st_t),
                    "total_ret_pct": round((idx_tr[t] / idx_tr[st_t] - 1.0) * 100.0, 1),
                    "intra_maxdd_pct": round(float(np.min(sub_slice / pk - 1.0) * 100.0), 1),
                })
    if in_s2 and (e_t - st_t >= 20):
        sub_slice = idx_tr[st_t : e_t + 1]
        pk = np.maximum.accumulate(sub_slice)
        episodes.append({
            "state": "UPCYCLE_ONGOING",
            "start": str(dates[st_t].date()),
            "end": str(dates[e_t].date()),
            "sessions": int(e_t - st_t),
            "total_ret_pct": round((idx_tr[e_t] / idx_tr[st_t] - 1.0) * 100.0, 1),
            "intra_maxdd_pct": round(float(np.min(sub_slice / pk - 1.0) * 100.0), 1),
        })
    return episodes


def main() -> None:
    print("[1/6] Loading PIT Store (2016-2026) & building 63 sub-industry value-chain buckets...", flush=True)
    px = pd.read_parquet(os.path.join(PIT_DIR, "pit_prices_2016_2026.parquet"))
    px["date"] = pd.to_datetime(px["date"])
    ix = pd.read_parquet(os.path.join(PIT_DIR, "pit_indices_2016_2026.parquet"))
    ix["date"] = pd.to_datetime(ix["date"])
    tax = pd.read_parquet(os.path.join(PIT_DIR, "pit_taxonomy.parquet"))
    tax["sub_industry"] = tax["sub_industry"].replace(SUB_ALIAS)

    px_op = px[px["is_operating_equity"]].sort_values(["date", "entity_id"]).copy()
    dates = pd.DatetimeIndex(sorted(px_op["date"].unique()))
    entities = sorted(px_op["entity_id"].unique())
    ent_to_idx = {e: i for i, e in enumerate(entities)}
    T, N = len(dates), len(entities)
    date_to_t = {d: i for i, d in enumerate(dates)}

    # Historical & latest symbols per entity_id for carve-outs
    ent_syms = px_op.groupby("entity_id")["raw_symbol"].unique().apply(set).to_dict()
    last_sym_map = px_op.groupby("entity_id")["raw_symbol"].last().to_dict()
    sub_map = dict(zip(tax["entity_id"], tax["sub_industry"]))

    d_idx = px_op["date"].map(date_to_t).to_numpy(dtype=np.int32)
    e_idx = px_op["entity_id"].map(ent_to_idx).to_numpy(dtype=np.int32)
    last_date_per_ent = px_op.groupby("entity_id")["date"].max()
    ent_last_t = np.array([date_to_t.get(last_date_per_ent.get(e, dates[0]), 0) for e in entities], dtype=np.int32)

    adj_tr = np.full((T, N), np.nan)
    adj_pr = np.full((T, N), np.nan)
    adj_tr_open = np.full((T, N), np.nan)
    raw_close = np.full((T, N), np.nan)
    med_turn20 = np.full((T, N), np.nan)
    ret_tr = np.full((T, N), np.nan)
    traded = np.zeros((T, N), dtype=bool)
    is_eq_arr = np.zeros((T, N), dtype=bool)
    is_t2t_arr = np.zeros((T, N), dtype=bool)
    uc_arr = np.zeros((T, N), dtype=np.int8)
    lc_arr = np.zeros((T, N), dtype=np.int8)

    c_v = px_op["close"].to_numpy(dtype=np.float64)
    o_v = px_op["open"].to_numpy(dtype=np.float64)
    tr_v = px_op["adj_tr_close"].to_numpy(dtype=np.float64)
    pr_v = px_op["adj_pr_close"].to_numpy(dtype=np.float64)
    rat = np.divide(tr_v, c_v, out=np.full_like(c_v, np.nan), where=np.isfinite(c_v) & (c_v > 0))
    open_tr_v = np.where(np.isfinite(o_v) & (o_v > 0), o_v * rat, tr_v)

    adj_tr[d_idx, e_idx] = tr_v
    adj_pr[d_idx, e_idx] = pr_v
    adj_tr_open[d_idx, e_idx] = open_tr_v
    raw_close[d_idx, e_idx] = c_v
    med_turn20[d_idx, e_idx] = px_op["med_turn_20d_cr"].to_numpy(dtype=np.float64)
    ret_tr[d_idx, e_idx] = px_op["ret_tr"].to_numpy(dtype=np.float64)
    traded[d_idx, e_idx] = True
    is_eq_arr[d_idx, e_idx] = px_op["is_eq"].to_numpy(dtype=bool)
    is_t2t_arr[d_idx, e_idx] = px_op["is_t2t"].to_numpy(dtype=bool)
    uc_arr[d_idx, e_idx] = px_op["inferred_uc"].to_numpy(dtype=np.int8)
    lc_arr[d_idx, e_idx] = px_op["inferred_lc"].to_numpy(dtype=np.int8)

    df_tr = pd.DataFrame(adj_tr).ffill().to_numpy(dtype=np.float64, copy=True)
    df_open_tr = pd.DataFrame(adj_tr_open).ffill().to_numpy(dtype=np.float64, copy=True)
    for j in range(N):
        lt = ent_last_t[j]
        if lt + 1 < T:
            df_tr[lt + 1 :, j] = np.nan
            df_open_tr[lt + 1 :, j] = np.nan

    # Precompute daily DMA50, DMA100, DMA200, High252, RS126 for all N stocks vectorized!
    print("[2/6] Precomputing vectorized stock DMAs, V3-Lean scores, & Nifty 500 Est. TRI...", flush=True)
    df_tr_pd = pd.DataFrame(df_tr)
    dma50_stock = df_tr_pd.rolling(50, min_periods=35).mean().to_numpy(dtype=np.float64)
    dma100_stock = df_tr_pd.rolling(100, min_periods=70).mean().to_numpy(dtype=np.float64)
    dma200_stock = df_tr_pd.rolling(200, min_periods=130).mean().to_numpy(dtype=np.float64)
    high252_stock = df_tr_pd.rolling(252, min_periods=120).max().to_numpy(dtype=np.float64)

    n500_df = ix[ix["index"] == "Nifty 500"].sort_values("date").set_index("date").reindex(dates)
    vix_df = ix[ix["index"] == "India VIX"].sort_values("date").set_index("date").reindex(dates).ffill()
    n500_idx = np.cumprod(1.0 + n500_df["est_tri_ret"].fillna(0.0).to_numpy(dtype=np.float64))
    vix_arr = vix_df["close"].to_numpy(dtype=np.float64)

    rs126_stock = np.full((T, N), np.nan)
    rs126_stock[126:, :] = (df_tr[126:, :] / df_tr[:-126, :] - 1.0) - (n500_idx[126:] / n500_idx[:-126] - 1.0)[:, None]

    # Build bucket masks (63 total: normalized sub-industries replacing Banks with Banks_Core + 4 value-chain carve-outs)
    all_raw_subs = sorted({sub_map.get(e, "Unclassified (Historical)") for e in entities})
    bucket_defs: Dict[str, np.ndarray] = {}
    for s in all_raw_subs:
        if s == "Banks":
            mask = np.array([(sub_map.get(e) == "Banks") and len(ent_syms.get(e, set()) & SFB_EXCLUDE_FROM_BANKS) == 0 for e in entities], dtype=bool)
            bucket_defs["Banks_Core"] = mask
        else:
            mask = np.array([sub_map.get(e, "Unclassified (Historical)") == s for e in entities], dtype=bool)
            bucket_defs[s] = mask

    bucket_defs["MFI_Microfinance"] = np.array([len(ent_syms.get(e, set()) & MFI_SYMBOLS) > 0 for e in entities], dtype=bool)
    bucket_defs["Dairy_Products"] = np.array([len(ent_syms.get(e, set()) & DAIRY_SYMBOLS) > 0 for e in entities], dtype=bool)
    bucket_defs["Non_Ferrous_Expanded"] = np.array([(sub_map.get(e) == "Non - Ferrous Metals") or (len(ent_syms.get(e, set()) & NON_FERROUS_EXTRA) > 0) for e in entities], dtype=bool)
    bucket_defs["Defense_Expanded"] = np.array([(sub_map.get(e) == "Aerospace & Defense") or (len(ent_syms.get(e, set()) & DEFENSE_EXTRA) > 0) for e in entities], dtype=bool)

    bucket_names = sorted(bucket_defs.keys())
    S = len(bucket_names)
    print(f"    Total sub-industry cycle buckets: {S}", flush=True)

    # -----------------------------------------------------------------------
    # [3/6] Construct Equal-Weight TR Index, Breadth & Cycle Stage per Bucket
    # -----------------------------------------------------------------------
    print("[3/6] Building daily causal sub-industry indices, breadth_200/50, RS & cycle stages...", flush=True)
    sub_idx_mat = np.full((T, S), np.nan)
    sub_dma50_mat = np.full((T, S), np.nan)
    sub_dma200_mat = np.full((T, S), np.nan)
    sub_b200_mat = np.full((T, S), np.nan)
    sub_b50_mat = np.full((T, S), np.nan)
    sub_min_b200_180_mat = np.full((T, S), np.nan)
    sub_max_dd180_mat = np.full((T, S), np.nan)
    sub_dd52_mat = np.full((T, S), np.nan)
    sub_dd3y_mat = np.full((T, S), np.nan)
    sub_rs63_mat = np.full((T, S), np.nan)
    sub_rs126_mat = np.full((T, S), np.nan)
    sub_rs252_mat = np.full((T, S), np.nan)
    sub_liq_cnt_mat = np.zeros((T, S), dtype=np.int32)

    above200_all = df_tr > dma200_stock
    above50_all = df_tr > dma50_stock

    for si, sn in enumerate(bucket_names):
        bm = bucket_defs[sn]
        idx_e = np.where(bm)[0]
        if len(idx_e) == 0:
            continue
        tr_b = traded[:, idx_e]
        mt_b = med_turn20[:, idx_e]
        r_b = ret_tr[:, idx_e]
        liq2_cnt = np.sum(tr_b & (mt_b >= 2.0), axis=1)
        sub_liq_cnt_mat[:, si] = liq2_cnt

        # Index inclusion: >= 1 Cr/d when >= 2 available, else >= 0.25 Cr/d
        m_hi = tr_b & np.isfinite(r_b) & (mt_b >= 1.0)
        m_lo = tr_b & np.isfinite(r_b) & (mt_b >= 0.25)
        cnt_hi = np.sum(m_hi, axis=1)
        use_m = np.where(cnt_hi[:, None] >= 2, m_hi, m_lo)
        r_clean = np.clip(np.where(use_m, r_b, 0.0), -0.50, 1.00)
        c_day = np.sum(use_m, axis=1)
        # Apply -30% delisting shock if member permanently exits inside sample
        ew_r = np.where(c_day > 0, np.sum(r_clean, axis=1) / np.maximum(c_day, 1), 0.0)
        idx_series = 100.0 * np.cumprod(1.0 + ew_r)
        # Invalidate leading flat days before bucket has >= 1 active constituent
        first_valid_t = int(np.argmax(c_day > 0)) if np.any(c_day > 0) else T
        if first_valid_t > 0:
            idx_series[:first_valid_t] = np.nan

        s_pd = pd.Series(idx_series)
        s_d50 = s_pd.rolling(50, min_periods=35).mean().to_numpy()
        s_d200 = s_pd.rolling(200, min_periods=130).mean().to_numpy()
        s_h180 = s_pd.rolling(180, min_periods=60).max().to_numpy()
        s_h252 = s_pd.rolling(252, min_periods=120).max().to_numpy()
        s_h756 = s_pd.rolling(756, min_periods=200).max().to_numpy()

        # Breadth across active traded names with valid DMA200 / DMA50
        v200 = tr_b & np.isfinite(dma200_stock[:, idx_e]) & (mt_b >= 0.25)
        c200 = np.sum(v200, axis=1)
        b200 = np.where(c200 > 0, np.sum(above200_all[:, idx_e] & v200, axis=1) / np.maximum(c200, 1) * 100.0, np.nan)
        v50 = tr_b & np.isfinite(dma50_stock[:, idx_e]) & (mt_b >= 0.25)
        c50 = np.sum(v50, axis=1)
        b50 = np.where(c50 > 0, np.sum(above50_all[:, idx_e] & v50, axis=1) / np.maximum(c50, 1) * 100.0, np.nan)

        sub_idx_mat[:, si] = idx_series
        sub_dma50_mat[:, si] = s_d50
        sub_dma200_mat[:, si] = s_d200
        sub_b200_mat[:, si] = b200
        sub_b50_mat[:, si] = b50
        sub_min_b200_180_mat[:, si] = pd.Series(b200).rolling(180, min_periods=30).min().to_numpy()
        dd180 = idx_series / s_h180 - 1.0
        sub_max_dd180_mat[:, si] = pd.Series(dd180).rolling(180, min_periods=30).min().to_numpy()
        sub_dd52_mat[:, si] = (idx_series / s_h252 - 1.0) * 100.0
        sub_dd3y_mat[:, si] = (idx_series / s_h756 - 1.0) * 100.0

        for win, dst in [(63, sub_rs63_mat), (126, sub_rs126_mat), (252, sub_rs252_mat)]:
            ret_s = np.full(T, np.nan)
            ret_s[win:] = (idx_series[win:] / idx_series[:-win] - 1.0) - (n500_idx[win:] / n500_idx[:-win] - 1.0)
            dst[:, si] = ret_s

    # -----------------------------------------------------------------------
    # [4/6] B1 V3-Lean Daily Signals & Benchmark Dates for IS (2017-2023) & LB (2024-2026)
    # -----------------------------------------------------------------------
    print("[4/6] Computing B1 V3-Lean baseline scores & running C1, C2, B1 over IS and Lockbox...", flush=True)
    is_start_t = int(np.searchsorted(dates, pd.Timestamp("2017-01-02")))
    is_end_t = int(np.searchsorted(dates, pd.Timestamp("2023-12-31")) - 1)
    lb_start_t = int(np.searchsorted(dates, pd.Timestamp("2024-01-01")))
    lb_end_t = T - 1

    elig_v3 = np.zeros((T, N), dtype=bool)
    v3_score = np.full((T, N), np.nan)
    lock_any = ((uc_arr == 1) | (lc_arr == 1)).astype(np.float32)

    for t in range(max(260, is_start_t - 5), T):
        r63 = ret_tr[t - 62 : t + 1, :]
        n_ok = np.sum(np.isfinite(r63), axis=0)
        vol63 = np.nanstd(r63, axis=0) * math.sqrt(252.0)
        lock63 = np.nanmean(lock_any[t - 62 : t + 1, :], axis=0)
        ra, rb = r63[:-1, :], r63[1:, :]
        both = np.isfinite(ra) & np.isfinite(rb)
        cab = np.sum(both, axis=0)
        ra0, rb0 = np.where(both, ra, 0.0), np.where(both, rb, 0.0)
        ma, mb = np.sum(ra0, axis=0) / np.maximum(cab, 1), np.sum(rb0, axis=0) / np.maximum(cab, 1)
        da, db = np.where(both, ra0 - ma[None, :], 0.0), np.where(both, rb0 - mb[None, :], 0.0)
        den = np.sqrt(np.sum(da * da, axis=0) * np.sum(db * db, axis=0))
        rho1 = np.where((cab >= 20) & (den > 1e-12), np.sum(da * db, axis=0) / np.maximum(den, 1e-12), 0.0)

        el = (
            traded[t, :]
            & is_eq_arr[t, :]
            & (~is_t2t_arr[t, :])
            & (raw_close[t, :] >= 20.0)
            & (med_turn20[t, :] >= 2.0)
            & (n_ok >= 40)
            & (vol63 >= 0.12)
            & (lock63 <= 0.10)
            & (rho1 <= 0.35)
            & (df_tr[t, :] > dma100_stock[t, :])
            & (df_tr[t - 252, :] > 0)
        )
        elig_v3[t, :] = el
        r12_10 = df_tr[t - 10, :] / df_tr[t - 252, :] - 1.0
        fw = ret_tr[t - 130 : t - 4, :]
        fc = np.sum(np.isfinite(fw), axis=0)
        pos_d = np.sum(fw > 0, axis=0) / np.maximum(fc, 1)
        po = np.where(fw > 0, fw, 0.0)
        sp = np.sum(po, axis=0)
        t3 = np.sum(np.sort(po, axis=0)[-3:, :], axis=0)
        t3_sh = np.where(sp > 1e-8, t3 / np.maximum(sp, 1e-8), 1.0)
        vsc = el & (fc >= 60) & np.isfinite(r12_10)
        if vsc.sum() >= 8:
            z12 = gaussian_rank_z(np.where(vsc, r12_10, np.nan))
            zp = gaussian_rank_z(np.where(vsc, pos_d, np.nan))
            zt = gaussian_rank_z(np.where(vsc, t3_sh, np.nan))
            zf = gaussian_rank_z(np.where(vsc, zp - zt, np.nan))
            v3_score[t, :] = np.where(vsc, 0.5 * z12 + 0.5 * zf, np.nan)

    def _run_window(label: str, s_t: int, e_t: int) -> Dict[str, Any]:
        n5_w = INIT_CAP * (n500_idx[s_t : e_t + 1] / n500_idx[s_t])
        b1_nav, b1_to = simulate_b1_v3lean(s_t, e_t, T, N, df_tr, df_open_tr, med_turn20, traded, uc_arr, lc_arr, elig_v3, v3_score, vix_arr, ent_last_t)
        c1_nav, c1_to, c1_n = simulate_cycle_portfolio(
            "C1", s_t, e_t, T, N, df_tr, df_open_tr, raw_close, med_turn20, traded, is_eq_arr, is_t2t_arr, uc_arr, lc_arr,
            rs126_stock, dma100_stock, ent_last_t, bucket_defs, sub_idx_mat, sub_dma200_mat, sub_b200_mat,
            sub_min_b200_180_mat, sub_max_dd180_mat, sub_rs63_mat, sub_rs126_mat, sub_liq_cnt_mat, bucket_names,
        )
        c2_nav, c2_to, c2_n = simulate_cycle_portfolio(
            "C2", s_t, e_t, T, N, df_tr, df_open_tr, raw_close, med_turn20, traded, is_eq_arr, is_t2t_arr, uc_arr, lc_arr,
            rs126_stock, dma100_stock, ent_last_t, bucket_defs, sub_idx_mat, sub_dma200_mat, sub_b200_mat,
            sub_min_b200_180_mat, sub_max_dd180_mat, sub_rs63_mat, sub_rs126_mat, sub_liq_cnt_mat, bucket_names,
        )

        def _corr_and_dd_corr(a_nav: np.ndarray, b_nav: np.ndarray) -> Dict[str, float]:
            ra = a_nav[1:] / a_nav[:-1] - 1.0
            rb = b_nav[1:] / b_nav[:-1] - 1.0
            # Monthly returns (every 21 sessions)
            idx21 = np.arange(0, len(a_nav), 21)
            if idx21[-1] != len(a_nav) - 1:
                idx21 = np.append(idx21, len(a_nav) - 1)
            ma = a_nav[idx21[1:]] / a_nav[idx21[:-1]] - 1.0
            mb = b_nav[idx21[1:]] / b_nav[idx21[:-1]] - 1.0
            neg_m = mb < 0
            return {
                "daily_corr_vs_b1": round(float(np.corrcoef(ra, rb)[0, 1]), 3),
                "monthly_corr_vs_b1": round(float(np.corrcoef(ma, mb)[0, 1]), 3),
                "down_month_corr_vs_b1": round(float(np.corrcoef(ma[neg_m], mb[neg_m])[0, 1]), 3) if neg_m.sum() >= 3 else None,
            }

        def _blend(w1: float, nav1: np.ndarray, nav2: np.ndarray) -> np.ndarray:
            r1 = nav1[1:] / nav1[:-1] - 1.0
            r2 = nav2[1:] / nav2[:-1] - 1.0
            return INIT_CAP * np.concatenate([[1.0], np.cumprod(1.0 + w1 * r1 + (1.0 - w1) * r2)])

        b1_c1_70_30 = _blend(0.70, b1_nav, c1_nav)
        b1_c2_70_30 = _blend(0.70, b1_nav, c2_nav)
        b1_c2_50_50 = _blend(0.50, b1_nav, c2_nav)

        return {
            "window": f"{dates[s_t].date()}..{dates[e_t].date()} ({e_t - s_t + 1}d)",
            "B1_V3_Lean": portfolio_metrics(b1_nav, n5_w, b1_to),
            "C1_Trough_Thrust_Cycle": {**portfolio_metrics(c1_nav, n5_w, c1_to), "entries": c1_n, **_corr_and_dd_corr(c1_nav, b1_nav)},
            "C2_Top5_Stage2_Rotator": {**portfolio_metrics(c2_nav, n5_w, c2_to), "entries": c2_n, **_corr_and_dd_corr(c2_nav, b1_nav)},
            "Blend_70B1_30C1": portfolio_metrics(b1_c1_70_30, n5_w),
            "Blend_70B1_30C2": portfolio_metrics(b1_c2_70_30, n5_w),
            "Blend_50B1_50C2": portfolio_metrics(b1_c2_50_50, n5_w),
            "Nifty500_TRI": portfolio_metrics(n5_w, n5_w),
        }

    is_port = _run_window("IS_2017_2023", is_start_t, is_end_t)
    lb_port = _run_window("LB_2024_2026", lb_start_t, lb_end_t)

    # -----------------------------------------------------------------------
    # [5/6] Per-Sub-Industry Timing Scorecard (C3) + Live Dec 2026 Cycle Clock
    # -----------------------------------------------------------------------
    print("[5/6] Evaluating per-subindustry cycle timing C3 & live 2026-12-02 Cycle Clock across all 63 buckets...", flush=True)
    clock_rows: List[Dict[str, Any]] = []
    t_now = T - 1

    for si, sn in enumerate(bucket_names):
        bm = bucket_defs[sn]
        is_c3 = eval_single_subindustry_timing(sub_idx_mat[:, si], sub_dma200_mat[:, si], sub_b200_mat[:, si], n500_idx, is_start_t, is_end_t)
        lb_c3 = eval_single_subindustry_timing(sub_idx_mat[:, si], sub_dma200_mat[:, si], sub_b200_mat[:, si], n500_idx, lb_start_t, lb_end_t)

        idx_cur = float(sub_idx_mat[t_now, si]) if np.isfinite(sub_idx_mat[t_now, si]) else np.nan
        d200_cur = float(sub_dma200_mat[t_now, si]) if np.isfinite(sub_dma200_mat[t_now, si]) else np.nan
        d50_cur = float(sub_dma50_mat[t_now, si]) if np.isfinite(sub_dma50_mat[t_now, si]) else np.nan
        b200_cur = float(sub_b200_mat[t_now, si]) if np.isfinite(sub_b200_mat[t_now, si]) else np.nan
        b50_cur = float(sub_b50_mat[t_now, si]) if np.isfinite(sub_b50_mat[t_now, si]) else np.nan
        min_b180 = float(sub_min_b200_180_mat[t_now, si]) if np.isfinite(sub_min_b200_180_mat[t_now, si]) else np.nan

        # Current stage determination + days since entering Stage 2
        if np.isfinite(idx_cur) and np.isfinite(d200_cur) and np.isfinite(b200_cur):
            if idx_cur > d200_cur and b200_cur >= 50.0:
                # Count trailing days continuously in Stage 2
                d_in = 0
                for bk in range(t_now, max(t_now - 252, 0), -1):
                    if sub_idx_mat[bk, si] > sub_dma200_mat[bk, si] and sub_b200_mat[bk, si] >= 50.0:
                        d_in += 1
                    else:
                        break
                if (min_b180 <= 35.0) or (idx_cur / d200_cur - 1.0 <= 0.10) or (d_in <= 63):
                    stage = "STAGE_2A_EARLY_INFLECTION"
                elif b50_cur >= 50.0:
                    stage = "STAGE_2B_MID_UPCYCLE"
                else:
                    stage = "STAGE_3_LATE_TOPPING"
            elif (idx_cur > d200_cur and b200_cur < 50.0) or (idx_cur <= d200_cur and b200_cur >= 40.0):
                stage = "STAGE_3_LATE_TOPPING"
            elif np.isfinite(d50_cur) and idx_cur >= d50_cur:
                stage = "STAGE_1_TROUGH_BASE"
            else:
                stage = "STAGE_4_DOWNCYCLE"
        else:
            stage = "INSUFFICIENT_HISTORY"

        # Top-3 live liquid stocks in bucket
        el_now = bm & traded[t_now] & is_eq_arr[t_now] & (med_turn20[t_now] >= 2.0) & np.isfinite(rs126_stock[t_now])
        idx_now = np.where(el_now)[0]
        top3_syms = [last_sym_map.get(entities[int(j)], entities[int(j)]) for j in idx_now[np.argsort(rs126_stock[t_now, idx_now])[::-1][:3]]]

        clock_rows.append({
            "sub_industry": sn,
            "is_target_8": sn in TARGET_8,
            "n_liq2_now": int(sub_liq_cnt_mat[t_now, si]),
            "live_stage_2026_12_02": stage,
            "dist_dma200_pct": round((idx_cur / d200_cur - 1.0) * 100.0, 1) if (np.isfinite(idx_cur) and np.isfinite(d200_cur) and d200_cur > 0) else None,
            "breadth_200_pct": round(b200_cur, 1) if np.isfinite(b200_cur) else None,
            "breadth_50_pct": round(b50_cur, 1) if np.isfinite(b50_cur) else None,
            "min_b200_180d": round(min_b180, 1) if np.isfinite(min_b180) else None,
            "rs_63d_pct": round(float(sub_rs63_mat[t_now, si]) * 100.0, 1) if np.isfinite(sub_rs63_mat[t_now, si]) else None,
            "rs_126d_pct": round(float(sub_rs126_mat[t_now, si]) * 100.0, 1) if np.isfinite(sub_rs126_mat[t_now, si]) else None,
            "rs_252d_pct": round(float(sub_rs252_mat[t_now, si]) * 100.0, 1) if np.isfinite(sub_rs252_mat[t_now, si]) else None,
            "dd_52w_pct": round(float(sub_dd52_mat[t_now, si]), 1) if np.isfinite(sub_dd52_mat[t_now, si]) else None,
            "dd_3y_pct": round(float(sub_dd3y_mat[t_now, si]), 1) if np.isfinite(sub_dd3y_mat[t_now, si]) else None,
            "is_timing_cagr": is_c3.get("timing_cagr"),
            "is_bh_cagr": is_c3.get("bh_cagr"),
            "is_timing_sharpe": is_c3.get("timing_sharpe"),
            "is_bh_sharpe": is_c3.get("bh_sharpe"),
            "is_sharpe_delta": is_c3.get("sharpe_delta"),
            "is_maxdd_timing": is_c3.get("timing_maxdd"),
            "is_maxdd_bh": is_c3.get("bh_maxdd"),
            "lb_timing_cagr": lb_c3.get("timing_cagr"),
            "lb_bh_cagr": lb_c3.get("bh_cagr"),
            "lb_timing_sharpe": lb_c3.get("timing_sharpe"),
            "lb_bh_sharpe": lb_c3.get("bh_sharpe"),
            "lb_sharpe_delta": lb_c3.get("sharpe_delta"),
            "lb_maxdd_timing": lb_c3.get("timing_maxdd"),
            "lb_maxdd_bh": lb_c3.get("bh_maxdd"),
            "timing_beats_bh_both": bool(is_c3.get("valid") and lb_c3.get("valid") and (is_c3["sharpe_delta"] > 0) and (lb_c3["sharpe_delta"] >= 0)),
            "top3_live_leaders": ", ".join(top3_syms),
        })

    clock_df = pd.DataFrame(clock_rows).sort_values(["n_liq2_now", "rs_126d_pct"], ascending=[False, False])
    clock_df.to_csv(os.path.join(PIT_DIR, "all_sub_industries_cycle_clock_2026_12_02.csv"), index=False)

    # -----------------------------------------------------------------------
    # [6/6] Detailed Cycle Anatomy & Live Constituents for the 8 Target Desks
    # -----------------------------------------------------------------------
    print("[6/6] Writing detailed 2016-2026 Cycle Anatomy for Target 8 Sub-Industries...", flush=True)
    target8_anatomy: Dict[str, Any] = {}
    name_to_si = {sn: i for i, sn in enumerate(bucket_names)}
    for sn in TARGET_8:
        si = name_to_si[sn]
        bm = bucket_defs[sn]
        eps = extract_episodes(dates, sub_idx_mat[:, si], sub_dma200_mat[:, si], sub_b200_mat[:, si], is_start_t, lb_end_t)
        clk = next(r for r in clock_rows if r["sub_industry"] == sn)

        # Live constituent breakdown sorted by 20d turnover
        const_rows = []
        for j in np.where(bm & traded[t_now])[0]:
            eid = entities[int(j)]
            sym = last_sym_map.get(eid, eid)
            r252 = (df_tr[t_now, int(j)] / df_tr[t_now - 252, int(j)] - 1.0) * 100.0 if (np.isfinite(df_tr[t_now - 252, int(j)]) and df_tr[t_now - 252, int(j)] > 0) else None
            d200_p = (df_tr[t_now, int(j)] / dma200_stock[t_now, int(j)] - 1.0) * 100.0 if (np.isfinite(dma200_stock[t_now, int(j)]) and dma200_stock[t_now, int(j)] > 0) else None
            dd52_s = (df_tr[t_now, int(j)] / high252_stock[t_now, int(j)] - 1.0) * 100.0 if (np.isfinite(high252_stock[t_now, int(j)]) and high252_stock[t_now, int(j)] > 0) else None
            const_rows.append({
                "symbol": sym,
                "close_rs": round(float(raw_close[t_now, int(j)]), 2),
                "med_turn_20d_cr": round(float(med_turn20[t_now, int(j)]), 2) if np.isfinite(med_turn20[t_now, int(j)]) else 0.0,
                "ret_1y_pct": round(float(r252), 1) if r252 is not None else None,
                "dist_dma200_pct": round(float(d200_p), 1) if d200_p is not None else None,
                "dd_52w_pct": round(float(dd52_s), 1) if dd52_s is not None else None,
                "rs_6m_pct": round(float(rs126_stock[t_now, int(j)] * 100.0), 1) if np.isfinite(rs126_stock[t_now, int(j)]) else None,
            })
        const_rows.sort(key=lambda x: x["med_turn_20d_cr"], reverse=True)
        target8_anatomy[sn] = {
            "summary_clock": clk,
            "is_timing_audit_2017_2023": eval_single_subindustry_timing(sub_idx_mat[:, si], sub_dma200_mat[:, si], sub_b200_mat[:, si], n500_idx, is_start_t, is_end_t),
            "lb_timing_audit_2024_2026": eval_single_subindustry_timing(sub_idx_mat[:, si], sub_dma200_mat[:, si], sub_b200_mat[:, si], n500_idx, lb_start_t, lb_end_t),
            "stage2_upcycle_episodes_2017_2026": eps,
            "top_constituents_2026_12_02": const_rows[:20],
        }

    with open(os.path.join(PIT_DIR, "target8_cycle_anatomy_2016_2026.json"), "w", encoding="utf-8") as fh:
        json.dump(target8_anatomy, fh, indent=2)

    valid_c3 = clock_df[(clock_df["n_liq2_now"] >= 4) & clock_df["is_sharpe_delta"].notna() & clock_df["lb_sharpe_delta"].notna()].copy()
    valid_c3["avg_sharpe_delta"] = 0.5 * valid_c3["is_sharpe_delta"] + 0.5 * valid_c3["lb_sharpe_delta"]

    results = {
        "n_sub_industries_evaluated": int(S),
        "is_portfolios_2017_2023": is_port,
        "lb_portfolios_2024_2026": lb_port,
        "c3_summary_liq4": {
            "total_liq4_buckets": int(len(valid_c3)),
            "timing_beats_bh_is_pct": round(float((valid_c3["is_sharpe_delta"] > 0).mean() * 100.0), 1) if len(valid_c3) else 0.0,
            "timing_beats_bh_lb_pct": round(float((valid_c3["lb_sharpe_delta"] > 0).mean() * 100.0), 1) if len(valid_c3) else 0.0,
            "timing_beats_bh_both_count": int(valid_c3["timing_beats_bh_both"].sum()),
            "top10_cycle_timable": valid_c3.sort_values("avg_sharpe_delta", ascending=False).head(10)[["sub_industry", "is_sharpe_delta", "lb_sharpe_delta", "is_maxdd_timing", "is_maxdd_bh", "live_stage_2026_12_02"]].to_dict(orient="records"),
            "bottom5_non_cyclical": valid_c3.sort_values("avg_sharpe_delta", ascending=True).head(5)[["sub_industry", "is_sharpe_delta", "lb_sharpe_delta", "live_stage_2026_12_02"]].to_dict(orient="records"),
        },
        "live_stage_counts_2026_12_02": clock_df["live_stage_2026_12_02"].value_counts().to_dict(),
    }
    with open(os.path.join(PIT_DIR, "track2_cycle_engine_results.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    print("\n=== TRACK 2 UNIVERSAL CYCLE ENGINE COMPLETE ===", flush=True)
    for w_k, w_d in [("IS 2017-2023", is_port), ("LOCKBOX 2024-2026", lb_port)]:
        print(f"\n[{w_k}]")
        for k in ["B1_V3_Lean", "C1_Trough_Thrust_Cycle", "C2_Top5_Stage2_Rotator", "Blend_70B1_30C1", "Blend_70B1_30C2", "Blend_50B1_50C2", "Nifty500_TRI"]:
            v = w_d[k]
            extra = f" | dCorr={v.get('daily_corr_vs_b1')} | mCorr={v.get('monthly_corr_vs_b1')}" if "daily_corr_vs_b1" in v else ""
            print(f"  {k:24s} | CAGR={v['cagr_pct']:+6.2f}% | SR={v['sharpe_rf6']:+5.3f} | MaxDD={v['max_dd_pct']:6.2f}% | Calmar={v['calmar']:5.3f} | TO={v['one_way_ann_to_x']:4.2f}x{extra}")

    print("\n[Target 8 Live Cycle Clock on 2026-12-02]")
    print(clock_df[clock_df["is_target_8"]][["sub_industry", "n_liq2_now", "live_stage_2026_12_02", "breadth_200_pct", "rs_63d_pct", "rs_126d_pct", "is_sharpe_delta", "lb_sharpe_delta", "top3_live_leaders"]].to_string(index=False))


if __name__ == "__main__":
    main()
