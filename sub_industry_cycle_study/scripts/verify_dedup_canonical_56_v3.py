"""Verify Clean Deduplicated Canonical Universe (Zero Duplicate Slots + Liquidity Hold Hysteresis)
on FROZEN V3.0 Sector Engines (V3_A & V3_E) + Frozen V3-Lean Stock Selectors (2017-2026, Strictly PIT).

Zero parameter tuning — tests ONLY two pure data-hygiene fixes identified by the All-62 audit:
  1. Deduplicate overlapping container buckets:
     - Drop raw `Aerospace & Defense` (keep `Defense_Expanded`)
     - Drop thin raw `Non - Ferrous Metals` (keep `Non_Ferrous_Expanded`)
     - Drop 4 permanently illiquid non-dashboard buckets (0-3 months n>=4):
       `Cigarettes & Tobacco Products`, `Engineering Services`, `Household Products`, `Metals & Minerals Trading`
     => Exactly 56 mutually exclusive canonical buckets!
  2. Liquidity Hold Hysteresis:
     - Enter only when `n_liq >= 4`, HOLD an already-held bucket while `n_liq >= 3`
       (eliminates forced `UNIVERSE_DROP` liquidations on 1-stock volume dips in Dairy / Agri Vehicles / Oil).
"""
from __future__ import annotations

import os
import sys
import warnings
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parent) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parent))
from _paths import STORE, resolve_replay_csv  # noqa: E402
sys.path.insert(0, str(_Path(__file__).resolve().parent))

from backtest_v3_trinity_tournament_2017_2026 import (  # noqa: E402
    TREND5_FAMILIES,
    TYPE_A_FAMILIES,
    compute_trinity_signals,
    metrics_from_series,
    simulate_sector_strategy,
)
from test_v3_stock_selectors_2017_2026 import (  # noqa: E402
    build_bucket_pools,
    load_stock_panel,
    precompute_monthly_stock_scores,
    run_stock_selector,
)

DROP_DUPLICATES_AND_DEAD = {
    "Aerospace & Defense",
    "Non - Ferrous Metals",
    "Cigarettes & Tobacco Products",
    "Engineering Services",
    "Household Products",
    "Metals & Minerals Trading",
}


def simulate_sector_strategy_clean56(
    df_all: pd.DataFrame,
    mkt: pd.DataFrame,
    *,
    trend5_only: bool = False,
    drop_typea_veto: bool = False,
    rank_col: str = "rank_r3",
    use_capit_flush: bool = True,
    use_start_latch: bool = True,
    top_k: int = 5,
    hold_buf: int = 10,
    liq_hold_min: int = 3,
) -> Tuple[pd.DataFrame, Dict[str, List[Tuple[str, float]]], int]:
    """Identical frozen V3.0 sector engine, with liquidity hold hysteresis (Enter n>=4, Hold n>=3)."""
    dts = sorted(df_all.dropna(subset=["fwd21"])["date"].unique())
    prev_weights: Dict[str, float] = {}
    start_latch: Dict[str, int] = {}
    holdings_log: Dict[str, List[Tuple[str, float]]] = {}
    rec_rows = []
    universe_drops = 0

    for d in dts:
        g_all = df_all[df_all["date"] == d].copy()
        # Enter requires n_liq >= 4; held positions stay eligible down to n_liq >= liq_hold_min
        is_held = g_all["sub_industry"].isin(prev_weights)
        g = g_all[(g_all["n_liq"] >= 4) | (is_held & (g_all["n_liq"] >= liq_hold_min))].copy()

        # Recompute cross-sectional rank cleanly on the active month universe (same formula)
        g["rank_r3"] = (
            g["rs63_v"].rank(pct=True) / 3.0
            + g["rs_st_v"].rank(pct=True) / 3.0
            + g["signed_dacc"].rank(pct=True).fillna(0.5) / 3.0
        )
        g["rank_ew4"] = (
            g["rs_struct"].rank(pct=True) * 0.25
            + g["rs63"].rank(pct=True) * 0.25
            + g["signed_dacc"].rank(pct=True).fillna(0.5) * 0.25
            + g["b50"].rank(pct=True) * 0.25
        )

        # Count forced drops (previously held bucket fell below liq_hold_min)
        avail_set = set(g["sub_industry"])
        for ps in prev_weights:
            if ps not in avail_set:
                universe_drops += 1

        mr = mkt.loc[d]
        exp_target = float(mr["mkt_exp"])
        regime = str(mr["mkt_regime"])
        n500_r = float(mr["n500_f21"])

        start_latch = {k: v - 1 for k, v in start_latch.items() if v > 1}
        if use_start_latch:
            for _, r in g[(g["start_v3"]) & (g["n_liq"] >= 4)].iterrows():
                start_latch[r["sub_industry"]] = 3

        target_w: Dict[str, float] = {}

        if use_capit_flush and regime in ("CAPIT_FLUSH", "CAPIT_THRUST"):
            pool = g[g["n_liq"] >= 4].copy()
            if not drop_typea_veto:
                pool = pool[~pool["p1_veto"]]
            if trend5_only:
                t5p = pool[pool["family"].isin(TREND5_FAMILIES)]
                if len(t5p) >= 4:
                    pool = t5p
            pool["cap_rk"] = 0.40 * pool["P1"].rank(pct=True) + 0.30 * pool["P2"].rank(pct=True) + 0.30 * pool[rank_col]
            picks = pool.nlargest(max(top_k, 6), "cap_rk")
            if len(picks):
                w_each = exp_target / len(picks)
                for s in picks["sub_industry"]:
                    target_w[s] = w_each
        else:
            veto_mask = (~g["p1_veto"]) if not drop_typea_veto else (~(g["p1_veto"] & (~g["family"].isin(TYPE_A_FAMILIES))))
            fam_mask = g["family"].isin(TREND5_FAMILIES) if trend5_only else pd.Series(True, index=g.index)
            in_latch = g["sub_industry"].isin(start_latch)
            held_mask = g["sub_industry"].isin(prev_weights)
            liq_enter_or_held = (g["n_liq"] >= 4) | held_mask

            elig_s2 = (g["dist_dma200"] > 0.0) & (~g["hard_exit_v3"]) & veto_mask & fam_mask & liq_enter_or_held
            elig_start = (g["start_v3"] | (in_latch & (~g["hard_exit_v3"]))) & veto_mask & liq_enter_or_held
            elig = g[elig_s2 | elig_start].copy()

            if len(elig) > 0:
                elig = elig.sort_values(rank_col, ascending=False).reset_index(drop=True)
                elig["ord_rk"] = np.arange(1, len(elig) + 1)
                elig_map = elig.set_index("sub_industry")

                kept: List[str] = []
                for s in prev_weights:
                    if s in elig_map.index:
                        rk = int(elig_map.loc[s, "ord_rk"])
                        if rk <= hold_buf or (use_start_latch and s in start_latch):
                            kept.append(s)

                chosen = list(kept)[:top_k]
                if len(chosen) < top_k:
                    for s in elig[(elig["start_v3"]) & (elig["n_liq"] >= 4)]["sub_industry"]:
                        if s not in chosen and len(chosen) < top_k:
                            chosen.append(s)
                if len(chosen) < top_k:
                    for s in elig[elig["n_liq"] >= 4]["sub_industry"]:
                        if s not in chosen and len(chosen) < top_k:
                            chosen.append(s)

                raw_slots = {}
                for s in chosen:
                    is_soft = bool(elig_map.loc[s, "soft_trim_v3"]) and (not bool(elig_map.loc[s, "start_v3"]))
                    raw_slots[s] = 0.5 if is_soft else 1.0
                for s, mult in raw_slots.items():
                    target_w[s] = (exp_target / float(top_k)) * mult

        all_keys = set(prev_weights) | set(target_w)
        one_way_to = 0.5 * sum(abs(target_w.get(k, 0.0) - prev_weights.get(k, 0.0)) for k in all_keys)
        ret_map = g.set_index("sub_industry")["fwd21"].to_dict()
        w_eq = sum(target_w.values())
        w_cash = max(0.0, 1.0 - w_eq)
        gross_ret = sum(w * ret_map.get(s, 0.0) for s, w in target_w.items()) + w_cash * 0.49
        tx_cost = (0.10 * w_eq + 0.30 * one_way_to) if w_eq > 0 else 0.0
        net_ret = gross_ret - tx_cost

        holdings_log[d] = sorted(target_w.items(), key=lambda x: -x[1])
        prev_weights = target_w
        rec_rows.append({
            "date": d, "yr": int(d[:4]), "net_ret": net_ret, "n500_ret": n500_r,
            "w_eq": w_eq, "to": one_way_to, "n_pos": len(target_w), "regime": regime,
        })

    return pd.DataFrame(rec_rows), holdings_log, universe_drops


def count_overlap_months(holdings_log: Dict[str, List[Tuple[str, float]]]) -> int:
    cnt = 0
    for _, lst in holdings_log.items():
        ss = {s for s, _ in lst}
        if ("Aerospace & Defense" in ss and "Defense_Expanded" in ss) or ("Non - Ferrous Metals" in ss and "Non_Ferrous_Expanded" in ss):
            cnt += 1
    return cnt


def main() -> None:
    p_all = pd.read_csv(resolve_replay_csv())

    # BEFORE: Raw 62-bucket universe (n_liq >= 4 hard filter)
    p4_raw = p_all[p_all["n_liq"] >= 4].copy()
    df_raw, mkt_raw = compute_trinity_signals(p4_raw)

    # AFTER: Deduplicated Canonical 56-bucket universe
    p_dedup = p_all[~p_all["sub_industry"].isin(DROP_DUPLICATES_AND_DEAD)].copy()
    print(f"Raw unique buckets: {p_all['sub_industry'].nunique()} -> Clean Canonical unique buckets: {p_dedup['sub_industry'].nunique()}")

    # Compute signals on clean 56 buckets (market regime throttle computed strictly on n_liq >= 4 clean buckets!)
    _, mkt_clean = compute_trinity_signals(p_dedup[p_dedup["n_liq"] >= 4].copy())
    df_clean_all, _ = compute_trinity_signals(p_dedup)
    # Replace mkt columns on df_clean_all with mkt_clean (computed strictly on n_liq >= 4 liquid buckets)
    df_clean_all = df_clean_all.drop(columns=["mkt_s4_max6m", "rot_6m", "mkt_exp", "mkt_regime"]).merge(
        mkt_clean[["mkt_s4_max6m", "rot_6m", "mkt_exp", "mkt_regime"]], left_on="date", right_index=True, how="left"
    )

    # Run BEFORE vs AFTER sector simulations
    raw_a_df, raw_a_hold = simulate_sector_strategy(df_raw, mkt_raw, trend5_only=False, drop_typea_veto=False, rank_col="rank_r3")
    raw_e_df, raw_e_hold = simulate_sector_strategy(df_raw, mkt_raw, trend5_only=True, drop_typea_veto=True, rank_col="rank_ew4")

    cln_a_df, cln_a_hold, drops_a = simulate_sector_strategy_clean56(df_clean_all, mkt_clean, trend5_only=False, drop_typea_veto=False, rank_col="rank_r3", liq_hold_min=3)
    cln_e_df, cln_e_hold, drops_e = simulate_sector_strategy_clean56(df_clean_all, mkt_clean, trend5_only=True, drop_typea_veto=True, rank_col="rank_ew4", liq_hold_min=3)

    # Count raw forced drops
    raw_a_drops = sum(1 for i in range(1, len(raw_a_hold)) for s, _ in raw_a_hold[sorted(raw_a_hold)[i - 1]] if s not in set(df_raw[df_raw["date"] == sorted(raw_a_hold)[i]]["sub_industry"]))
    print(f"V3_A Duplicate-Theme Overlap Months : BEFORE = {count_overlap_months(raw_a_hold)} -> AFTER = {count_overlap_months(cln_a_hold)}")
    print(f"V3_E Duplicate-Theme Overlap Months : BEFORE = {count_overlap_months(raw_e_hold)} -> AFTER = {count_overlap_months(cln_e_hold)}")
    print(f"V3_A Forced UNIVERSE_DROP Exits     : BEFORE = {raw_a_drops} -> AFTER (Hold n>=3) = {drops_a}")
    print(f"V3_E Forced UNIVERSE_DROP Exits     : AFTER (Hold n>=3) = {drops_e}")

    # Load stock panel once and run real-money V3-Lean selectors on BOTH Before & After
    panel = load_stock_panel()
    all_subs = {s for h in (raw_a_hold, raw_e_hold, cln_a_hold, cln_e_hold) for lst in h.values() for s, _ in lst}
    b_pool = build_bucket_pools(panel, all_subs)
    dts_h = sorted(cln_a_hold.keys())
    score_cache = precompute_monthly_stock_scores(panel, dts_h)

    series_map = {
        "V3_A Sector (BEFORE Raw62)": raw_a_df,
        "V3_A Sector (AFTER Clean56)": cln_a_df,
        "V3_A + S3_V3Lean_Top3_H6 (BEFORE Raw62)": run_stock_selector(raw_a_hold, panel, b_pool, score_cache, mode="v3lean", n_per_sec=3, hold_per_sec=6)[0],
        "V3_A + S3_V3Lean_Top3_H6 (AFTER Clean56)": run_stock_selector(cln_a_hold, panel, b_pool, score_cache, mode="v3lean", n_per_sec=3, hold_per_sec=6)[0],
        "V3_A + S6_Pooled_Top15_H25 (BEFORE Raw62)": run_stock_selector(raw_a_hold, panel, b_pool, score_cache, mode="pooled_v3lean", pooled_top_n=15, pooled_hold_n=25, max_per_sec=4)[0],
        "V3_A + S6_Pooled_Top15_H25 (AFTER Clean56)": run_stock_selector(cln_a_hold, panel, b_pool, score_cache, mode="pooled_v3lean", pooled_top_n=15, pooled_hold_n=25, max_per_sec=4)[0],
        "V3_A + S7_QualMom_Top15_H25 (BEFORE Raw62)": run_stock_selector(raw_a_hold, panel, b_pool, score_cache, mode="pooled_qualmom", pooled_top_n=15, pooled_hold_n=25, max_per_sec=4)[0],
        "V3_A + S7_QualMom_Top15_H25 (AFTER Clean56)": run_stock_selector(cln_a_hold, panel, b_pool, score_cache, mode="pooled_qualmom", pooled_top_n=15, pooled_hold_n=25, max_per_sec=4)[0],
        "V3_E Sector (BEFORE Raw62)": raw_e_df,
        "V3_E Sector (AFTER Clean56)": cln_e_df,
        "V3_E + S4_V3Lean_Top5_H8 (BEFORE Raw62)": run_stock_selector(raw_e_hold, panel, b_pool, score_cache, mode="v3lean", n_per_sec=5, hold_per_sec=8)[0],
        "V3_E + S4_V3Lean_Top5_H8 (AFTER Clean56)": run_stock_selector(cln_e_hold, panel, b_pool, score_cache, mode="v3lean", n_per_sec=5, hold_per_sec=8)[0],
    }

    rows = []
    for rname, ylo, yhi in [("2024-2026", 2024, 2026), ("2017-2019", 2017, 2019), ("2021-2023", 2021, 2023), ("ALL 10Y (17-26)", 2017, 2026)]:
        for sname, sdf in series_map.items():
            sub = sdf[(sdf["yr"] >= ylo) & (sdf["yr"] <= yhi)]
            m = metrics_from_series(sub["net_ret"].values)
            avg_to = round(float(sub["to"].mean() * 100.0), 0) if "to" in sub.columns else np.nan
            rows.append({"Regime": rname, "Strategy": sname, **m, "TO%/mo": avg_to})

    res_df = pd.DataFrame(rows)
    for rname in ["2024-2026", "2017-2019", "2021-2023", "ALL 10Y (17-26)"]:
        print(f"\n================ {rname} ================")
        print(res_df[res_df["Regime"] == rname].drop(columns=["Regime"]).to_string(index=False))

    out_csv = os.path.join(STORE, "v3_clean56_verification_2017_2026.csv")
    res_df.to_csv(out_csv, index=False)
    print(f"\nSaved {out_csv}")


if __name__ == "__main__":
    main()
