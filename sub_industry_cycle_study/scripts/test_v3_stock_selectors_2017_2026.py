"""Test Intra-Sector Stock Selectors Inside FROZEN V3.0 Sectors (2017-2026, Strictly PIT).

STRICT CONSTRAINT:
  - ZERO modifications to the V3.0 sector engine (`compute_trinity_signals` & `simulate_sector_strategy`
    are imported verbatim from `backtest_v3_trinity_tournament_2017_2026.py`).
  - Evaluates replacing raw 126d-RS Top-3 stock picking (`V3_F1/F2`) with frozen V3-Lean & Quality-Momentum
    stock selectors (Top-3, Top-5, Hysteresis, and Pooled Top-15/Hold-25 across active V3.0 sectors).
  - Identical realistic NSE execution: T+1 open fills, med_turn_20d >= Rs 2 Cr/d, close >= Rs 20,
    no BE/BZ T2T at entry, no UC at entry, lock_frac_63d <= 10%, 0.55% 1-way (1.10% RT) cost,
    1.0% LC exit penalty, 30% delisting haircut, 6% T-Bill yield on uninvested throttle cash.
  - Full regime audit: 2024-2026 (Chop/Washouts), 2017-2019 (IL&FS Bear), 2020 (COVID),
    2021-2023 (Capex Bull), and ALL 10Y (2017-2026).
"""
from __future__ import annotations

import math
import os
import sys
import warnings
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm

warnings.filterwarnings("ignore")

import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parent) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parent))
from _paths import STORE  # noqa: E402
sys.path.insert(0, str(_Path(__file__).resolve().parent))

from backtest_v3_trinity_tournament_2017_2026 import (  # noqa: E402
    DAIRY_SYMBOLS,
    DEFENSE_EXTRA,
    MFI_SYMBOLS,
    NON_FERROUS_EXTRA,
    SFB_EXCLUDE_FROM_BANKS,
    SUB_ALIAS,
    TREND5_FAMILIES,
    compute_trinity_signals,
    metrics_from_series,
    norm_t,
    simulate_sector_strategy,
)


def gaussian_rank_z(arr: np.ndarray) -> np.ndarray:
    out = np.full(arr.shape, np.nan, dtype=np.float64)
    mask = np.isfinite(arr)
    n = int(mask.sum())
    if n < 3:
        return out
    vals = arr[mask]
    order = np.argsort(vals, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(1, n + 1, dtype=np.float64)
    u = np.clip(ranks / (n + 1.0), 0.002, 0.998)
    out[mask] = norm.ppf(u)
    return out


def load_stock_panel() -> Dict[str, object]:
    print("Loading pit_prices_2016_2026.parquet & precomputing causal stock signals...")
    px = pd.read_parquet(
        os.path.join(STORE, "pit_prices_2016_2026.parquet"),
        columns=[
            "date", "raw_symbol", "entity_id", "open", "close",
            "adj_tr_close", "med_turn_20d_cr", "is_t2t",
            "is_operating_equity", "inferred_uc", "inferred_lc",
        ],
    )
    px = px[px["is_operating_equity"] == True].copy()
    px["sym"] = px["raw_symbol"].map(norm_t)
    px["adj_tr_open"] = px["adj_tr_close"] * (px["open"] / px["close"].replace(0, np.nan))

    tax = pd.read_parquet(os.path.join(STORE, "pit_taxonomy.parquet"))[["entity_id", "sub_industry"]].copy()
    tax["sub_industry"] = tax["sub_industry"].replace(SUB_ALIAS)
    ent_to_sub = tax.set_index("entity_id")["sub_industry"].to_dict()
    ent_to_sym = px.sort_values("date").drop_duplicates("entity_id", keep="last").set_index("entity_id")["sym"].to_dict()

    active_e = px.groupby("entity_id")["med_turn_20d_cr"].max()
    px = px[px["entity_id"].isin(active_e[active_e >= 2.0].index)]

    dates = np.sort(px["date"].unique())
    dt_idx = pd.DatetimeIndex(dates)
    m_tr = px.pivot_table(index="date", columns="entity_id", values="adj_tr_close", aggfunc="last").reindex(dt_idx)
    m_cl = px.pivot_table(index="date", columns="entity_id", values="close", aggfunc="last").reindex(dt_idx)
    m_op = px.pivot_table(index="date", columns="entity_id", values="adj_tr_open", aggfunc="last").reindex(dt_idx)
    m_mt = px.pivot_table(index="date", columns="entity_id", values="med_turn_20d_cr", aggfunc="last").reindex(dt_idx)
    m_t2t = px.pivot_table(index="date", columns="entity_id", values="is_t2t", aggfunc="last").reindex(dt_idx).fillna(False)
    m_uc = px.pivot_table(index="date", columns="entity_id", values="inferred_uc", aggfunc="last").reindex(dt_idx).fillna(0)
    m_lc = px.pivot_table(index="date", columns="entity_id", values="inferred_lc", aggfunc="last").reindex(dt_idx).fillna(0)

    tr_arr = m_tr.values.astype(np.float64)
    ret_1d = np.full_like(tr_arr, np.nan)
    ret_1d[1:] = tr_arr[1:] / tr_arr[:-1] - 1.0
    ret_1d = np.where(np.isfinite(ret_1d) & (ret_1d > -0.9) & (ret_1d < 2.0), ret_1d, np.nan)

    lock_arr = ((m_uc.values > 0) | (m_lc.values > 0)).astype(np.float64)
    m_r126 = m_tr / m_tr.shift(126) - 1.0
    m_dma50 = m_tr.rolling(50, min_periods=35).mean()
    m_dma200 = m_tr.rolling(200, min_periods=120).mean()

    return {
        "dt_idx": dt_idx,
        "eids": list(m_tr.columns),
        "eid_to_col": {e: i for i, e in enumerate(m_tr.columns)},
        "ent_to_sub": ent_to_sub,
        "ent_to_sym": ent_to_sym,
        "m_tr": m_tr,
        "m_cl": m_cl,
        "m_op": m_op,
        "m_mt": m_mt,
        "m_t2t": m_t2t,
        "m_uc": m_uc,
        "m_lc": m_lc,
        "tr_arr": tr_arr,
        "ret_1d": ret_1d,
        "lock_arr": lock_arr,
        "m_r126": m_r126,
        "m_dma50": m_dma50,
        "m_dma200": m_dma200,
    }


def build_bucket_pools(panel: Dict[str, object], all_subs: set) -> Dict[str, List[str]]:
    eids_all = panel["eids"]
    ent_to_sub = panel["ent_to_sub"]
    ent_to_sym = panel["ent_to_sym"]
    b_pool: Dict[str, List[str]] = {}
    for b in all_subs:
        if b == "Banks_Core":
            b_pool[b] = [e for e in eids_all if ent_to_sub.get(e) == "Banks" and ent_to_sym.get(e) not in SFB_EXCLUDE_FROM_BANKS]
        elif b == "MFI_Microfinance":
            b_pool[b] = [e for e in eids_all if ent_to_sym.get(e) in MFI_SYMBOLS]
        elif b == "Dairy_Products":
            b_pool[b] = [e for e in eids_all if ent_to_sym.get(e) in DAIRY_SYMBOLS]
        elif b == "Non_Ferrous_Expanded":
            b_pool[b] = [e for e in eids_all if ent_to_sub.get(e) == "Non - Ferrous Metals" or ent_to_sym.get(e) in NON_FERROUS_EXTRA]
        elif b == "Defense_Expanded":
            b_pool[b] = [e for e in eids_all if ent_to_sub.get(e) == "Aerospace & Defense" or ent_to_sym.get(e) in DEFENSE_EXTRA]
        else:
            b_pool[b] = [e for e in eids_all if ent_to_sub.get(e) == b]
    return b_pool


def precompute_monthly_stock_scores(panel: Dict[str, object], dts_h: List[str]) -> Dict[str, Dict[str, np.ndarray]]:
    """Compute strictly causal monthly stock scores at each checkpoint t0 (once, reused across all selectors)."""
    dt_idx = panel["dt_idx"]
    tr_arr = panel["tr_arr"]
    ret_1d = panel["ret_1d"]
    lock_arr = panel["lock_arr"]
    m_cl = panel["m_cl"].values
    m_mt = panel["m_mt"].values
    m_t2t = panel["m_t2t"].values.astype(bool)
    m_uc = panel["m_uc"].values
    m_op = panel["m_op"].values
    m_r126 = panel["m_r126"].values
    m_dma50 = panel["m_dma50"].values
    m_dma200 = panel["m_dma200"].values
    T, N = tr_arr.shape

    cache: Dict[str, Dict[str, np.ndarray]] = {}
    for d_str in dts_h:
        t0 = int(dt_idx.searchsorted(pd.Timestamp(d_str)))
        t_exec = min(t0 + 1, T - 1)

        # Canonical V3-Lean raw components (100% identical to phase3_decomposed_walkforward.py)
        r12_10 = tr_arr[max(0, t0 - 10), :] / tr_arr[max(0, t0 - 252), :] - 1.0
        fip_win = ret_1d[max(0, t0 - 130):max(1, t0 - 4), :]
        fip_cnt = np.sum(np.isfinite(fip_win), axis=0)
        pos_days = np.sum(fip_win > 0, axis=0) / np.maximum(fip_cnt, 1)
        pos_only = np.where(fip_win > 0, fip_win, 0.0)
        sum_pos = np.sum(pos_only, axis=0)
        top3_pos = np.sum(np.sort(pos_only, axis=0)[-3:, :], axis=0)
        top3_sh = np.where(sum_pos > 1e-8, top3_pos / np.maximum(sum_pos, 1e-8), 1.0)

        # 63d realized volatility & circuit lock fraction
        vol_win = ret_1d[max(0, t0 - 63):t0 + 1, :]
        vol63 = np.nanstd(vol_win, axis=0, ddof=1) * math.sqrt(252.0)
        lock63 = np.nanmean(lock_arr[max(0, t0 - 63):t0 + 1, :], axis=0)

        # Baseline eligibility (same as V3_F1) vs Clean V3-Lean hygiene eligibility
        base_ok = (
            np.isfinite(m_mt[t0]) & (m_mt[t0] >= 2.0)
            & (~m_t2t[t0])
            & np.isfinite(m_r126[t0])
            & np.isfinite(m_op[t_exec]) & (m_op[t_exec] > 0)
            & (m_uc[t_exec] == 0)
        )
        clean_ok = (
            base_ok
            & np.isfinite(m_cl[t0]) & (m_cl[t0] >= 20.0)
            & (fip_cnt >= 60) & np.isfinite(r12_10)
            & np.isfinite(vol63) & (vol63 >= 0.12)
            & (lock63 <= 0.10)
        )

        # Global cross-sectional V3-Lean & Quality-Momentum z-scores across clean_ok universe
        z_r12 = gaussian_rank_z(np.where(clean_ok, r12_10, np.nan))
        z_pos = gaussian_rank_z(np.where(clean_ok, pos_days, np.nan))
        z_t3 = gaussian_rank_z(np.where(clean_ok, top3_sh, np.nan))
        z_fip = gaussian_rank_z(np.where(clean_ok, z_pos - z_t3, np.nan))
        z_lowvol = gaussian_rank_z(np.where(clean_ok, -vol63, np.nan))

        v3_lean = 0.50 * z_r12 + 0.50 * z_fip
        qual_mom = (z_r12 + z_fip + z_lowvol) / 3.0

        cache[d_str] = {
            "t0": t0,
            "t_exec": t_exec,
            "base_ok": base_ok,
            "clean_ok": clean_ok,
            "r126": m_r126[t0],
            "above50": tr_arr[t0] > m_dma50[t0],
            "above200": tr_arr[t0] > m_dma200[t0],
            "v3_lean": v3_lean,
            "qual_mom": qual_mom,
            "r12_10": r12_10,
            "vol63": vol63,
            "mt": m_mt[t0],
        }
    return cache


def run_stock_selector(
    holdings_log: Dict[str, List[Tuple[str, float]]],
    panel: Dict[str, object],
    b_pool: Dict[str, List[str]],
    score_cache: Dict[str, Dict[str, np.ndarray]],
    *,
    mode: str,
    n_per_sec: int = 3,
    hold_per_sec: int = 3,
    pooled_top_n: int = 15,
    pooled_hold_n: int = 25,
    max_per_sec: int = 4,
    require_above200: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Simulate a specific stock-picking rule inside FROZEN monthly sector allocations."""
    dt_idx = panel["dt_idx"]
    eid_to_col = panel["eid_to_col"]
    m_op = panel["m_op"].values
    m_tr = panel["m_tr"].values
    m_lc = panel["m_lc"].values
    T = len(dt_idx)

    dts_h = sorted(holdings_log.keys())
    prev_sh_w: Dict[str, float] = {}
    prev_sec_stocks: Dict[str, List[str]] = {}
    prev_pooled: List[str] = []
    rows = []

    for i, d_str in enumerate(dts_h):
        sc = score_cache[d_str]
        t0 = int(sc["t0"])
        t_exec = int(sc["t_exec"])
        if i + 1 < len(dts_h):
            t_next = min(int(dt_idx.searchsorted(pd.Timestamp(dts_h[i + 1]))) + 1, T - 1)
        else:
            t_next = min(t0 + 22, T - 1)
        if t_next <= t_exec:
            continue

        sec_list = holdings_log[d_str]
        w_eq_target = sum(w for _, w in sec_list)
        stock_w: Dict[str, float] = {}
        new_sec_stocks: Dict[str, List[str]] = {}

        if mode in ("pooled_v3lean", "pooled_qualmom"):
            score_vec = sc["v3_lean"] if mode == "pooled_v3lean" else sc["qual_mom"]
            # Pool ALL clean_ok stocks across active frozen V3.0 sectors (track which sector(s) they belong to)
            cand_map: Dict[str, Tuple[float, str]] = {}
            for sec, w_sec in sec_list:
                for e in b_pool.get(sec, []):
                    ci = eid_to_col[e]
                    if sc["clean_ok"][ci] and np.isfinite(score_vec[ci]):
                        if require_above200 and (not bool(sc["above200"][ci])):
                            continue
                        if e not in cand_map or score_vec[ci] > cand_map[e][0]:
                            cand_map[e] = (float(score_vec[ci]), sec)

            # Fallback without above200 if too sparse (e.g., capitulation bottom)
            if require_above200 and len(cand_map) < 8:
                for sec, w_sec in sec_list:
                    for e in b_pool.get(sec, []):
                        ci = eid_to_col[e]
                        if sc["clean_ok"][ci] and np.isfinite(score_vec[ci]):
                            if e not in cand_map:
                                cand_map[e] = (float(score_vec[ci]), sec)

            ranked = sorted(cand_map.items(), key=lambda x: -x[1][0])
            rk_pos = {e: idx + 1 for idx, (e, _) in enumerate(ranked)}
            sec_cnt: Dict[str, int] = {}
            chosen: List[str] = []

            # Hysteresis: keep prior holdings still inside active sectors & within pooled_hold_n
            for e in prev_pooled:
                if e in rk_pos and rk_pos[e] <= pooled_hold_n:
                    sec_e = cand_map[e][1]
                    if sec_cnt.get(sec_e, 0) < max_per_sec and len(chosen) < pooled_top_n:
                        chosen.append(e)
                        sec_cnt[sec_e] = sec_cnt.get(sec_e, 0) + 1

            # Fill remaining slots from top-ranked pooled stocks respecting max_per_sec
            for e, (_, sec_e) in ranked:
                if len(chosen) >= pooled_top_n:
                    break
                if e not in chosen and sec_cnt.get(sec_e, 0) < max_per_sec:
                    chosen.append(e)
                    sec_cnt[sec_e] = sec_cnt.get(sec_e, 0) + 1

            if chosen and w_eq_target > 0:
                w_each = w_eq_target / len(chosen)
                for e in chosen:
                    stock_w[e] = w_each
            prev_pooled = chosen
        else:
            for sec, w_sec in sec_list:
                pool = b_pool.get(sec, [])
                cands: List[Tuple[str, float]] = []
                for e in pool:
                    ci = eid_to_col[e]
                    if mode == "raw_rs126":
                        if sc["base_ok"][ci]:
                            bonus = 10.0 if bool(sc["above50"][ci]) else 0.0
                            cands.append((e, bonus + float(sc["r126"][ci])))
                    elif mode == "ew_all_clean":
                        if sc["clean_ok"][ci]:
                            cands.append((e, float(sc["v3_lean"][ci]) if np.isfinite(sc["v3_lean"][ci]) else 0.0))
                    elif mode in ("v3lean", "qualmom"):
                        svec = sc["v3_lean"] if mode == "v3lean" else sc["qual_mom"]
                        if sc["clean_ok"][ci] and np.isfinite(svec[ci]):
                            if require_above200 and (not bool(sc["above200"][ci])):
                                continue
                            cands.append((e, float(svec[ci])))

                # Graceful fallback if clean_ok / above200 too strict on a tiny sector or crash month
                if len(cands) == 0:
                    for e in pool:
                        ci = eid_to_col[e]
                        if sc["base_ok"][ci]:
                            cands.append((e, float(sc["r126"][ci])))

                cands.sort(key=lambda x: -x[1])
                if mode == "ew_all_clean":
                    chosen_e = [e for e, _ in cands]
                else:
                    rk_pos = {e: idx + 1 for idx, (e, _) in enumerate(cands)}
                    kept = [e for e in prev_sec_stocks.get(sec, []) if e in rk_pos and rk_pos[e] <= hold_per_sec]
                    chosen_e = kept[:n_per_sec]
                    for e, _ in cands:
                        if len(chosen_e) >= n_per_sec:
                            break
                        if e not in chosen_e:
                            chosen_e.append(e)

                new_sec_stocks[sec] = chosen_e
                if chosen_e:
                    for e in chosen_e:
                        stock_w[e] = stock_w.get(e, 0.0) + (w_sec / len(chosen_e))
            prev_sec_stocks = new_sec_stocks

        # Exact identical execution cost & return accounting as backtest_v3_trinity_tournament_2017_2026.py
        all_e = set(prev_sh_w) | set(stock_w)
        to_1way = 0.5 * sum(abs(stock_w.get(e, 0.0) - prev_sh_w.get(e, 0.0)) for e in all_e)
        w_eq = sum(stock_w.values())
        w_cash = max(0.0, 1.0 - w_eq)

        port_r = w_cash * 0.49
        for e, w in stock_w.items():
            ci = eid_to_col[e]
            p_in = float(m_op[t_exec, ci])
            p_out = float(m_op[t_next, ci]) if np.isfinite(m_op[t_next, ci]) else float(m_tr[t_next, ci])
            if not np.isfinite(p_out) or p_out <= 0:
                col_slice = m_tr[t_exec:t_next + 1, ci]
                valid = col_slice[np.isfinite(col_slice)]
                p_out = (float(valid[-1]) * 0.70) if len(valid) else (p_in * 0.70)
            lc_pen = 0.010 if m_lc[t_next, ci] == 1 else 0.0
            r_stk = ((p_out / p_in) - 1.0 - lc_pen) * 100.0
            port_r += w * r_stk

        net_r = port_r - (0.55 * to_1way)
        prev_sh_w = stock_w
        rows.append({
            "date": d_str, "yr": int(d_str[:4]), "net_ret": net_r,
            "w_eq": w_eq, "to": to_1way, "n_stocks": len(stock_w),
        })

    return pd.DataFrame(rows), prev_sh_w


def main() -> None:
    print("=== FROZEN V3.0 SECTORS + STOCK-SELECTOR TOURNAMENT (2017-2026 STRICT PIT) ===")
    p = pd.read_csv(os.path.join(STORE, "pit_replay_2017_2026_v20_vs_v21.csv"))
    p4 = p[p["n_liq"] >= 4].copy()
    df, mkt = compute_trinity_signals(p4)

    # Frozen V3.0 Sector Engines (100% untouched)
    sec_e_df, hold_e = simulate_sector_strategy(
        df, mkt, trend5_only=True, drop_typea_veto=True, rank_col="rank_ew4",
        use_capit_flush=True, use_start_latch=True, top_k=5, hold_buf=10,
    )
    sec_a_df, hold_a = simulate_sector_strategy(
        df, mkt, trend5_only=False, drop_typea_veto=False, rank_col="rank_r3",
        use_capit_flush=True, use_start_latch=True, top_k=5, hold_buf=10,
    )
    sec_c_df, hold_c = simulate_sector_strategy(
        df, mkt, trend5_only=True, drop_typea_veto=True, rank_col="rank_r3",
        use_capit_flush=True, use_start_latch=True, top_k=5, hold_buf=10,
    )

    panel = load_stock_panel()
    all_subs = {s for h in (hold_e, hold_a, hold_c) for lst in h.values() for s, _ in lst}
    b_pool = build_bucket_pools(panel, all_subs)
    dts_h = sorted(hold_e.keys())
    score_cache = precompute_monthly_stock_scores(panel, dts_h)

    selectors = [
        ("S0_RawRS126_Top3 (Old V3_F)", dict(mode="raw_rs126", n_per_sec=3, hold_per_sec=3)),
        ("S1_V3Lean_Top3", dict(mode="v3lean", n_per_sec=3, hold_per_sec=3)),
        ("S2_V3Lean_Top5", dict(mode="v3lean", n_per_sec=5, hold_per_sec=5)),
        ("S3_V3Lean_Top3_Hyst(6)", dict(mode="v3lean", n_per_sec=3, hold_per_sec=6)),
        ("S4_V3Lean_Top5_Hyst(8)", dict(mode="v3lean", n_per_sec=5, hold_per_sec=8)),
        ("S5_QualMom_Top5_Hyst(8)", dict(mode="qualmom", n_per_sec=5, hold_per_sec=8)),
        ("S6_Pooled_V3Lean_Top15_H25", dict(mode="pooled_v3lean", pooled_top_n=15, pooled_hold_n=25, max_per_sec=4)),
        ("S7_Pooled_QualMom_Top15_H25", dict(mode="pooled_qualmom", pooled_top_n=15, pooled_hold_n=25, max_per_sec=4)),
        ("S8_EW_AllClean_InSec (Ceiling)", dict(mode="ew_all_clean")),
    ]

    all_records = []
    for eng_name, sec_df, hold_log in [
        ("V3_E (PureCSV EW4 Trend5)", sec_e_df, hold_e),
        ("V3_A (VolRS All8)", sec_a_df, hold_a),
    ]:
        print(f"\n==================== FROZEN SECTOR ENGINE: {eng_name} ====================")
        res_map: Dict[str, pd.DataFrame] = {"SECTOR_BASKET_REF": sec_df}
        for sname, kw in selectors:
            sdf, _ = run_stock_selector(hold_log, panel, b_pool, score_cache, **kw)
            res_map[sname] = sdf

        for rname, ylo, yhi in [("2024-2026", 2024, 2026), ("2017-2019", 2017, 2019), ("2021-2023", 2021, 2023), ("2020", 2020, 2020), ("ALL 10Y (17-26)", 2017, 2026)]:
            rows_r = []
            for sname, sdf in res_map.items():
                sub = sdf[(sdf["yr"] >= ylo) & (sdf["yr"] <= yhi)]
                m = metrics_from_series(sub["net_ret"].values)
                avg_to = round(float(sub["to"].mean() * 100.0), 0) if "to" in sub.columns else np.nan
                avg_n = round(float(sub["n_stocks"].mean()), 1) if "n_stocks" in sub.columns else np.nan
                row = {"Engine": eng_name, "Regime": rname, "Selector": sname, **m, "AvgStk": avg_n, "TO%/mo": avg_to}
                rows_r.append(row)
                all_records.append(row)
            if rname != "2020":
                print(f"\n--- {eng_name} | {rname} ---")
                print(pd.DataFrame(rows_r).drop(columns=["Engine", "Regime"]).to_string(index=False))

    out_csv = os.path.join(STORE, "v3_stock_selector_tournament_2017_2026.csv")
    pd.DataFrame(all_records).to_csv(out_csv, index=False)
    print(f"\nSaved {out_csv}")


if __name__ == "__main__":
    main()
