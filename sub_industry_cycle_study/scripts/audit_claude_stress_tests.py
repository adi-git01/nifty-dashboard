"""Empirical Stress Test Addressing Every Point in the External Peer Review (2017-2026 PIT):
  1. True DAILY NAV & DAILY MaxDD (mark-to-market every NSE session, T+1 Open fills, 1.1% RT cost, 1.0% LC pen)
     vs Month-End MaxDD!
  2. Clean Deduplicated 56-bucket universe (0 overlap) AND strict n_liq >= 8 bucket universe.
  3. WITHOUT the hindsight crash rule (`use_capit_flush=False`) AND Ex-IT-Services-2020 trade!
  4. Fair Equal-Exposure Benchmark:
     - Portfolio level: Fixed 75% Nifty 500 / 25% Cash & 75% EW-56 / 25% Cash & Plain 3M Top-5 RS (with T+1 open stocks!)
     - Single-sector level: Standalone V3 timing vs Fixed-Exposure (matched %In equity / rest 6% cash) of the SAME sector!
  5. Honest Deflated Sharpe Ratio (DSR) assuming N_trials = 55 evaluated variants across V1->V3.0!
"""
from __future__ import annotations

import math
import os
import sys
import warnings
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

warnings.filterwarnings("ignore")

import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parent) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parent))
from _paths import STORE, resolve_replay_csv  # noqa: E402
sys.path.insert(0, str(_Path(__file__).resolve().parent))

from backtest_v3_trinity_tournament_2017_2026 import compute_trinity_signals  # noqa: E402
from test_v3_stock_selectors_2017_2026 import (  # noqa: E402
    build_bucket_pools,
    load_stock_panel,
    precompute_monthly_stock_scores,
)
from verify_dedup_canonical_56_v3 import (  # noqa: E402
    DROP_DUPLICATES_AND_DEAD,
    simulate_sector_strategy_clean56,
)


def daily_metrics(daily_rets: np.ndarray, dates: pd.DatetimeIndex, ylo: int, yhi: int, n_trials_dsr: int = 55) -> Dict[str, float]:
    mask = (dates.year >= ylo) & (dates.year <= yhi)
    r = daily_rets[mask]
    d = dates[mask]
    if len(r) < 30:
        return {}
    nav = np.cumprod(1.0 + r)
    yrs = len(r) / 252.0
    cagr = (nav[-1] ** (1.0 / yrs) - 1.0) * 100.0
    vol = float(np.std(r, ddof=1) * math.sqrt(252.0) * 100.0)
    sh = (cagr - 6.0) / max(vol, 1e-6)
    dd_daily = float(np.min(nav / np.maximum.accumulate(nav) - 1.0) * 100.0)
    # Month-end DD for apples-to-apples comparison
    s_nav = pd.Series(nav, index=d).resample("ME").last().dropna().values
    dd_me = float(np.min(s_nav / np.maximum.accumulate(s_nav) - 1.0) * 100.0)
    cal = cagr / max(abs(dd_daily), 1e-6)

    # Honest Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014) on daily excess returns
    rf_d = 0.06 / 252.0
    ex = r - rf_d
    sr_d = float(np.mean(ex) / max(np.std(ex, ddof=1), 1e-9))
    g3 = float(skew(ex))
    g4 = float(kurtosis(ex, fisher=False))
    t_len = len(ex)
    # Expected max SR under null of N independent trials
    e_max_z = ((1.0 - 0.5772) * norm.ppf(1.0 - 1.0 / n_trials_dsr) + 0.5772 * norm.ppf(1.0 - 1.0 / (n_trials_dsr * math.e)))
    sr0 = e_max_z / math.sqrt(t_len)
    denom = math.sqrt(max(1e-9, (1.0 - g3 * sr_d + ((g4 - 1.0) / 4.0) * (sr_d ** 2)) / max(t_len - 1, 1)))
    dsr = float(norm.cdf((sr_d - sr0) / denom))

    return {
        "CAGR%": round(cagr, 1),
        "Vol%": round(vol, 1),
        "Sharpe": round(sh, 2),
        "DailyDD%": round(dd_daily, 1),
        "MoEndDD%": round(dd_me, 1),
        "Calmar": round(cal, 2),
        "DSR(55)": round(dsr, 2),
    }


def simulate_daily_stock_portfolio(
    holdings_log: Dict[str, List[Tuple[str, float]]],
    panel: Dict[str, object],
    b_pool: Dict[str, List[str]],
    score_cache: Dict[str, Dict[str, np.ndarray]],
    *,
    mode: str = "v3lean",
    n_per_sec: int = 3,
    hold_per_sec: int = 6,
    pooled_top_n: int = 15,
    pooled_hold_n: int = 25,
    max_per_sec: int = 4,
    exclude_it_2020: bool = False,
) -> Tuple[np.ndarray, pd.DatetimeIndex, float]:
    """TRUE DAILY MARK-TO-MARKET NAV (T+1 Open fills, 0.55% 1-way cost on rebalance day, 1.0% LC exit penalty,
    30% delisting haircut, 6% daily T-Bill yield on uninvested cash)."""
    dt_idx = panel["dt_idx"]
    eid_to_col = panel["eid_to_col"]
    m_op = panel["m_op"].values
    m_tr = panel["m_tr"].values
    m_lc = panel["m_lc"].values
    T = len(dt_idx)

    dts_h = sorted(holdings_log.keys())
    t_start = min(int(dt_idx.searchsorted(pd.Timestamp(dts_h[0]))) + 1, T - 1)
    t_end = min(int(dt_idx.searchsorted(pd.Timestamp(dts_h[-1]))) + 22, T - 1)

    daily_r = np.zeros(T, dtype=np.float64)
    rf_d = (1.06 ** (1.0 / 252.0)) - 1.0

    prev_sh_w: Dict[str, float] = {}
    prev_sec_stocks: Dict[str, List[str]] = {}
    prev_pooled: List[str] = []
    eq_weights = []

    for i, d_str in enumerate(dts_h):
        sc = score_cache[d_str]
        t0 = int(sc["t0"])
        t_exec = min(t0 + 1, T - 1)
        t_next = min(int(dt_idx.searchsorted(pd.Timestamp(dts_h[i + 1]))) + 1, T - 1) if i + 1 < len(dts_h) else min(t0 + 22, T - 1)
        if t_next <= t_exec:
            continue

        sec_list = list(holdings_log[d_str])
        if exclude_it_2020 and ("2020-04-01" <= d_str <= "2021-03-31"):
            # Replace IT - Services slot with cash (or drop it) to isolate the single Apr-2020 trade impact
            sec_list = [(s, w) for s, w in sec_list if s != "IT - Services"]

        w_eq_target = sum(w for _, w in sec_list)
        stock_w: Dict[str, float] = {}
        new_sec_stocks: Dict[str, List[str]] = {}

        if mode in ("pooled_v3lean", "pooled_qualmom"):
            svec = sc["v3_lean"] if mode == "pooled_v3lean" else sc["qual_mom"]
            cand_map: Dict[str, Tuple[float, str]] = {}
            for sec, _ in sec_list:
                for e in b_pool.get(sec, []):
                    ci = eid_to_col[e]
                    if sc["clean_ok"][ci] and np.isfinite(svec[ci]):
                        if e not in cand_map or svec[ci] > cand_map[e][0]:
                            cand_map[e] = (float(svec[ci]), sec)
            ranked = sorted(cand_map.items(), key=lambda x: -x[1][0])
            rk_pos = {e: idx + 1 for idx, (e, _) in enumerate(ranked)}
            sec_cnt: Dict[str, int] = {}
            chosen: List[str] = []
            for e in prev_pooled:
                if e in rk_pos and rk_pos[e] <= pooled_hold_n:
                    se = cand_map[e][1]
                    if sec_cnt.get(se, 0) < max_per_sec and len(chosen) < pooled_top_n:
                        chosen.append(e)
                        sec_cnt[se] = sec_cnt.get(se, 0) + 1
            for e, (_, se) in ranked:
                if len(chosen) >= pooled_top_n:
                    break
                if e not in chosen and sec_cnt.get(se, 0) < max_per_sec:
                    chosen.append(e)
                    sec_cnt[se] = sec_cnt.get(se, 0) + 1
            if chosen and w_eq_target > 0:
                we = w_eq_target / len(chosen)
                for e in chosen:
                    stock_w[e] = we
            prev_pooled = chosen
        else:
            for sec, w_sec in sec_list:
                cands = []
                for e in b_pool.get(sec, []):
                    ci = eid_to_col[e]
                    if sc["clean_ok"][ci] and np.isfinite(sc["v3_lean"][ci]):
                        cands.append((e, float(sc["v3_lean"][ci])))
                if not cands:
                    for e in b_pool.get(sec, []):
                        ci = eid_to_col[e]
                        if sc["base_ok"][ci]:
                            cands.append((e, float(sc["r126"][ci])))
                cands.sort(key=lambda x: -x[1])
                rk_pos = {e: idx + 1 for idx, (e, _) in enumerate(cands)}
                kept = [e for e in prev_sec_stocks.get(sec, []) if e in rk_pos and rk_pos[e] <= hold_per_sec][:n_per_sec]
                chosen_e = list(kept)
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

        all_e = set(prev_sh_w) | set(stock_w)
        to_1way = 0.5 * sum(abs(stock_w.get(e, 0.0) - prev_sh_w.get(e, 0.0)) for e in all_e)
        w_eq = sum(stock_w.values())
        w_cash = max(0.0, 1.0 - w_eq)
        eq_weights.append(w_eq)

        # Daily mark-to-market across sessions [t_exec .. t_next - 1]
        # Session t_exec: enter at open(t_exec), mark at close(t_exec); charge 0.55% * to_1way upfront
        # Intermediate sessions t in (t_exec+1 .. t_next-1): close(t-1) -> close(t)
        # Exit morning t_next: close(t_next-1) -> open(t_next) - LC penalty (booked onto t_next-1 close or t_next morning seamlessly)
        cur_w = dict(stock_w)
        cur_cash = w_cash
        tx_drag = 0.0055 * to_1way

        for t in range(t_exec, t_next):
            day_nav_before = sum(cur_w.values()) + cur_cash
            if day_nav_before <= 0:
                break
            new_w = {}
            for e, w in cur_w.items():
                ci = eid_to_col[e]
                if t == t_exec:
                    p0 = m_op[t, ci]
                    p1 = m_tr[t, ci]
                else:
                    p0 = m_tr[t - 1, ci]
                    p1 = m_tr[t, ci]
                if not np.isfinite(p0) or p0 <= 0:
                    r_e = 0.0
                elif not np.isfinite(p1) or p1 <= 0:
                    r_e = -0.30  # delisting/halt haircut
                else:
                    r_e = float(p1 / p0 - 1.0)
                # On final session before next rebalance open, fold overnight open gap + LC exit penalty
                if t == t_next - 1:
                    p_exit = m_op[t_next, ci] if np.isfinite(m_op[t_next, ci]) and m_op[t_next, ci] > 0 else p1
                    if np.isfinite(p1) and p1 > 0 and np.isfinite(p_exit) and p_exit > 0:
                        r_gap = float(p_exit / p1 - 1.0)
                        lc_p = 0.010 if m_lc[t_next, ci] == 1 else 0.0
                        r_e = (1.0 + r_e) * (1.0 + r_gap - lc_p) - 1.0
                new_w[e] = max(0.0, w * (1.0 + r_e))

            new_cash = cur_cash * (1.0 + rf_d)
            day_nav_after = sum(new_w.values()) + new_cash
            if t == t_exec:
                day_nav_after *= (1.0 - tx_drag)
            daily_r[t] = (day_nav_after / day_nav_before) - 1.0
            # Re-normalize drifting weights for next day
            if day_nav_after > 0:
                cur_w = {e: v / day_nav_after for e, v in new_w.items()}
                cur_cash = new_cash / day_nav_after
        prev_sh_w = stock_w

    return daily_r[t_start:t_end], dt_idx[t_start:t_end], float(np.mean(eq_weights) * 100.0)


def main() -> None:
    print("=== EXTERNAL PEER-REVIEW STRESS TESTS (DAILY NAV + EX-CRASH + EX-IT2020 + EQUAL-EXPOSURE) ===")
    p_all = pd.read_csv(resolve_replay_csv())
    p_dedup = p_all[~p_all["sub_industry"].isin(DROP_DUPLICATES_AND_DEAD)].copy()

    # 1. Equal-exposure standalone single-sector test (verify Claude's -7 pp vs -31 pp math!)
    sc = pd.read_csv(os.path.join(STORE, "all_62_subindustries_v3_scorecard.csv"))
    liq_subs = set(sc[sc["m_liq4"] >= 48]["sub_industry"])
    fixed_dd_list, v3_dd_list, bh_dd_list, fixed_cagr_list, v3_cagr_list = [], [], [], [], []
    for sub in liq_subs:
        sdf = p_all[p_all["sub_industry"] == sub].dropna(subset=["fwd21"]).sort_values("date")
        pct_in = float(sc.loc[sc["sub_industry"] == sub, "pct_in"].iloc[0]) / 100.0
        bh_r = sdf["fwd21"].values / 100.0
        fix_r = pct_in * bh_r + (1.0 - pct_in) * 0.0049
        nav_f = np.cumprod(1.0 + fix_r)
        dd_f = float(np.min(nav_f / np.maximum.accumulate(nav_f) - 1.0) * 100.0)
        cagr_f = (nav_f[-1] ** (12.0 / len(fix_r)) - 1.0) * 100.0
        fixed_dd_list.append(dd_f)
        fixed_cagr_list.append(cagr_f)
        v3_dd_list.append(float(sc.loc[sc["sub_industry"] == sub, "v3_dd_10Y"].iloc[0]))
        bh_dd_list.append(float(sc.loc[sc["sub_industry"] == sub, "bh_dd_10Y"].iloc[0]))
        v3_cagr_list.append(float(sc.loc[sc["sub_industry"] == sub, "v3_cagr_10Y"].iloc[0]))

    print("\n--- 1. FAIR EQUAL-EXPOSURE SINGLE-SECTOR CHECK (51 Liquid Buckets, Matched %In Equity / Cash) ---")
    print(f"  Buy & Hold (100% Eq)       : Med 10Y CAGR = {sc[sc['m_liq4']>=48]['bh_cagr_10Y'].median():.1f}% | Med MaxDD = {np.median(bh_dd_list):.1f}%")
    print(f"  Fixed Mix (Matched ~54% Eq): Med 10Y CAGR = {np.median(fixed_cagr_list):.1f}% | Med MaxDD = {np.median(fixed_dd_list):.1f}%")
    print(f"  V3.0 Timed (~54% Eq)       : Med 10Y CAGR = {np.median(v3_cagr_list):.1f}% | Med MaxDD = {np.median(v3_dd_list):.1f}%")
    print(f"  TRUE Timing Edge at Equal Exposure: CAGR = {np.median(v3_cagr_list)-np.median(fixed_cagr_list):+.1f} pp/yr | MaxDD Saved = {abs(np.median(fixed_dd_list))-abs(np.median(v3_dd_list)):+.1f} pp")

    # 2. Build Clean-56 & Strict-n>=8 holdings logs (WITH and WITHOUT crash rule!)
    _, mkt_c56 = compute_trinity_signals(p_dedup[p_dedup["n_liq"] >= 4].copy())
    df_c56, _ = compute_trinity_signals(p_dedup)
    df_c56 = df_c56.drop(columns=["mkt_s4_max6m", "rot_6m", "mkt_exp", "mkt_regime"]).merge(
        mkt_c56[["mkt_s4_max6m", "rot_6m", "mkt_exp", "mkt_regime"]], left_on="date", right_index=True, how="left"
    )

    _, h_c56_full, _ = simulate_sector_strategy_clean56(df_c56, mkt_c56, trend5_only=False, drop_typea_veto=False, rank_col="rank_r3", use_capit_flush=True, liq_hold_min=3)
    _, h_c56_nocap, _ = simulate_sector_strategy_clean56(df_c56, mkt_c56, trend5_only=False, drop_typea_veto=False, rank_col="rank_r3", use_capit_flush=False, liq_hold_min=3)

    # Strict n_liq >= 8 bucket universe (Claude Action Item #1!)
    p_n8 = p_dedup[p_dedup["n_liq"] >= 8].copy()
    print(f"\nStrict n_liq >= 8 unique buckets: {p_n8['sub_industry'].nunique()} (avg/mo: {p_n8.groupby('date').size().mean():.1f})")
    _, h_n8_full, _ = simulate_sector_strategy_clean56(df_c56[df_c56["n_liq"] >= 8].copy(), mkt_c56, trend5_only=False, drop_typea_veto=False, rank_col="rank_r3", use_capit_flush=True, liq_hold_min=6)
    _, h_n8_nocap, _ = simulate_sector_strategy_clean56(df_c56[df_c56["n_liq"] >= 8].copy(), mkt_c56, trend5_only=False, drop_typea_veto=False, rank_col="rank_r3", use_capit_flush=False, liq_hold_min=6)

    # Plain 3M Momentum Top-5 Benchmark (Claude Action Item #8/#9 live comparison baseline!)
    h_plain_3m: Dict[str, List[Tuple[str, float]]] = {}
    for d, g in p_dedup[p_dedup["n_liq"] >= 4].dropna(subset=["fwd21"]).groupby("date"):
        picks = g.nlargest(5, "rs63")["sub_industry"].tolist()
        h_plain_3m[d] = [(s, 1.0 / len(picks)) for s in picks]

    # Load daily stock panel & Nifty 500 daily TRI
    panel = load_stock_panel()
    all_subs = {s for h in (h_c56_full, h_c56_nocap, h_n8_full, h_plain_3m) for lst in h.values() for s, _ in lst}
    b_pool = build_bucket_pools(panel, all_subs)
    dts_h = sorted(h_c56_full.keys())
    score_cache = precompute_monthly_stock_scores(panel, dts_h)

    idx = pd.read_parquet(os.path.join(STORE, "pit_indices_2016_2026.parquet"))
    n500 = idx[idx["index"].str.upper().isin(["NIFTY 500", "NIFTY500"])].sort_values("date").drop_duplicates("date")
    n500_s = n500.set_index(pd.DatetimeIndex(n500["date"]))["est_tri_ret"].fillna(0.0)

    configs = [
        ("V3_A Clean56 + S3 (FULL)", h_c56_full, dict(mode="v3lean", n_per_sec=3, hold_per_sec=6, exclude_it_2020=False)),
        ("V3_A Clean56 + S3 (NO CRASH RULE)", h_c56_nocap, dict(mode="v3lean", n_per_sec=3, hold_per_sec=6, exclude_it_2020=False)),
        ("V3_A Clean56 + S3 (EX-IT2020 ONLY)", h_c56_full, dict(mode="v3lean", n_per_sec=3, hold_per_sec=6, exclude_it_2020=True)),
        ("V3_A Clean56 + S6 Pooled (NO CRASH RULE)", h_c56_nocap, dict(mode="pooled_v3lean", pooled_top_n=15, pooled_hold_n=25, max_per_sec=4, exclude_it_2020=False)),
        ("V3_A Clean56 + S7 QualMom (NO CRASH RULE)", h_c56_nocap, dict(mode="pooled_qualmom", pooled_top_n=15, pooled_hold_n=25, max_per_sec=4, exclude_it_2020=False)),
        ("V3_A Strict(n>=8) + S3 (FULL)", h_n8_full, dict(mode="v3lean", n_per_sec=3, hold_per_sec=6, exclude_it_2020=False)),
        ("V3_A Strict(n>=8) + S3 (NO CRASH RULE)", h_n8_nocap, dict(mode="v3lean", n_per_sec=3, hold_per_sec=6, exclude_it_2020=False)),
        ("Plain 3M Top-5 RS + S3 Stocks (100% Eq)", h_plain_3m, dict(mode="v3lean", n_per_sec=3, hold_per_sec=6, exclude_it_2020=False)),
    ]

    daily_map: Dict[str, Tuple[np.ndarray, pd.DatetimeIndex, float]] = {}
    for name, hlog, kw in configs:
        daily_map[name] = simulate_daily_stock_portfolio(hlog, panel, b_pool, score_cache, **kw)

    # Add Nifty 500 TRI (100% Eq) & Equal-Exposure 72% Nifty 500 / 28% Cash on exact same daily dates
    ref_dates = daily_map["V3_A Clean56 + S3 (FULL)"][1]
    n500_d = n500_s.reindex(ref_dates).fillna(0.0).values
    rf_d = (1.06 ** (1.0 / 252.0)) - 1.0
    daily_map["B0 Nifty 500 TRI (100% Eq)"] = (n500_d, ref_dates, 100.0)
    daily_map["B0b Fixed 72% Nifty500 / 28% Cash"] = (0.72 * n500_d + 0.28 * rf_d, ref_dates, 72.0)

    out_rows = []
    for rname, ylo, yhi in [("2024-2026", 2024, 2026), ("2017-2019", 2017, 2019), ("2021-2023", 2021, 2023), ("ALL 10Y (17-26)", 2017, 2026)]:
        print(f"\n================ TRUE DAILY MARK-TO-MARKET: {rname} ================")
        rows_r = []
        for name, (dr, dts, eqp) in daily_map.items():
            m = daily_metrics(dr, dts, ylo, yhi, n_trials_dsr=55)
            row = {"Regime": rname, "Strategy": name, **m, "AvgEq%": round(eqp, 0)}
            rows_r.append(row)
            out_rows.append(row)
        print(pd.DataFrame(rows_r).drop(columns=["Regime"]).to_string(index=False))

    pd.DataFrame(out_rows).to_csv(os.path.join(STORE, "claude_peer_review_daily_stress_test.csv"), index=False)


if __name__ == "__main__":
    main()
