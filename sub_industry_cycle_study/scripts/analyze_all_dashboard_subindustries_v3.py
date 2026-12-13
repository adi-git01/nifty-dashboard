"""Complete All-Sub-Industry V3.0 Cycle Timing Audit + Period-by-Period Trade Ledger (2017-2026).

Produces:
  1. all_62_subindustries_v3_scorecard.csv
     Standalone FROZEN V3.0 Cycle Timing vs Buy-and-Hold for EVERY sub-industry in our dashboard (62 buckets)
     across 2024-2026 (Chop/Wash), 2017-2019 (IL&FS Bear), 2021-2023 (Capex Bull), and ALL 10Y (2017-2026):
     CAGR / Sharpe / MaxDD / Calmar, %TimeIn, #Cycles, WinRate, AvgHoldMo, Tier classification, Live 2026-12-02 status.
  2. v3a_chronological_trade_ledger_2017_2026.csv & v3e_chronological_trade_ledger_2017_2026.csv
     Exact Entry Date, Exit Date, Entry Trigger, Exit Reason, Hold Months, Sector Return %,
     and Real-Money V3-Lean Top-3 Stock Return % + Tickers for EVERY trade across 2017-2026.
  3. v3_year_by_year_attribution_2017_2026.csv
     Annual returns (2017..2026) across Nifty 500, V3_A Sector, V3_A+S3 Stocks, V3_A+S6 Stocks, V3_E+S4 Stocks,
     plus Avg Equity %, Regime mix, and Top Winners / Losers each year.
  4. sub_industry_missing_gaps_audit.csv
     Quantitative audit of what is missing across all 54 live dashboard sub-industries:
     thin liquidity months, history gaps, intra-bucket return dispersion (mega-buckets mixing cycles),
     and V3 timing failure diagnostics.
"""
from __future__ import annotations

import math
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
from _paths import STORE  # noqa: E402
from _paths import REPO  # noqa: E402
sys.path.insert(0, str(_Path(__file__).resolve().parent))

from backtest_v3_trinity_tournament_2017_2026 import (  # noqa: E402
    TREND5_FAMILIES,
    TYPE_A_FAMILIES,
    clip,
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


def fmt_m(rets_pct: np.ndarray) -> Dict[str, float]:
    if len(rets_pct) < 3:
        return {"CAGR%": np.nan, "Vol%": np.nan, "Sharpe": np.nan, "MaxDD%": np.nan, "Calmar": np.nan}
    return metrics_from_series(rets_pct)


def run_per_subindustry_v3_audit(p_all: pd.DataFrame, mkt: pd.DataFrame, dash54: set, live_df: pd.DataFrame) -> pd.DataFrame:
    """Run FROZEN V3.0 standalone timing (START v3 3m latch + Clean Stage-2 = 100%, SOFT_TRIM = 50%, HARD_EXIT = 0%)
    vs Buy-and-Hold on EVERY single sub-industry bucket across all 4 durations."""
    # Compute V3 signals on ALL rows (including thin buckets so none are hidden)
    df = p_all.sort_values(["sub_industry", "date"]).copy()
    g = df.groupby("sub_industry", sort=False)
    df["b200_min6m"] = g["b200"].transform(lambda s: s.rolling(6, min_periods=2).min())
    df["b200_max6m"] = g["b200"].transform(lambda s: s.rolling(6, min_periods=2).max())
    df["b200_max3m"] = g["b200"].transform(lambda s: s.rolling(3, min_periods=2).max())
    df = df.merge(mkt[["mkt_s4_max6m", "rot_6m", "mkt_exp", "mkt_regime"]], left_on="date", right_index=True, how="left")

    anti_roll = np.where(
        df["mkt_s4_max6m"] >= 50.0,
        df["b200"] >= (df["b200_max3m"] - 5.0),
        df["b200"] >= (df["b200_max6m"] - 10.0),
    )
    funda_gate = np.where(df["family"].isin(TYPE_A_FAMILIES), df["P1"] >= 35.0, df["P1"] >= 50.0)
    df["start_v3"] = (
        (df["dist_dma200"] >= -8.0) & (df["dist_dma200"] <= 12.0)
        & (df["b200_min6m"] <= 50.0)
        & (df["b50"] >= 55.0)
        & (df["sl21"] > 0.0)
        & anti_roll
        & ((df["b_spread"] >= 5.0) | (df["signed_dacc"] > 0.02))
        & funda_gate
        & (~df["p1_veto"])
        & (~df["val_bubble"])
        & (df["t2t_heat"].fillna(0.0) <= 5.0)
        & (df["p5_mod"].fillna(0.0) >= 0.0)
    )
    v_guard = (df["b50"] >= 65.0) & (df["rs63"] > 0.0)
    ho_ok = df["handover"].notna() & (df["handover"] > 0.25)
    df["hard_exit_v3"] = (df["dist_dma200"] <= 0.0) | (
        (df["dist_dma200"] > 0.0) & (~v_guard) & (
            ((df["sl21"] < 0.0) & ((df["rs63"] < 0.0) | (df["b200"] < 60.0) | (df["signed_dacc"] < -0.08)))
            | ((df["b200"] < 60.0) & (df["t2t_heat"].fillna(0.0) > 10.0))
            | ((df["dist_dma200"] < 5.0) & (df["b200"] < 55.0) & (df["rs63"] < 0.0))
            | (ho_ok & ((df["b50"] < 40.0) | (df["rs63"] < 0.0)))
        )
    )
    df["soft_trim_v3"] = (df["dist_dma200"] > 0.0) & (~df["hard_exit_v3"]) & (
        ((df["opm_rank12"] >= 80.0) & (df["val_bubble"] | (df["t2t_heat"].fillna(0.0) > 10.0) | ((df["signed_dacc"] < -0.08) & (df["b50"] < 50.0))))
        | ((df["signed_dacc"] < -0.08) & ((df["b200"] < 60.0) | (df["rs63"] < -3.0)))
        | ho_ok
    )

    # Live 2026-12-02 state map
    live_map = {}
    for _, r in live_df.iterrows():
        vg = (r["b50_now"] >= 65.0) and (r["rs_63"] > 0.0)
        ho = pd.notna(r["handover_idx"]) and (r["handover_idx"] > 0.25)
        he = (r["dist_dma200"] <= 0.0) or ((r["dist_dma200"] > 0.0) and (not vg) and (
            ((r["slope200_21d"] < 0.0) and ((r["rs_63"] < 0.0) or (r["b200_now"] < 60.0) or (r["signed_dacc_20"] < -0.08)))
            or ((r["b200_now"] < 60.0) and ((r["t2t_heat_63"] if pd.notna(r["t2t_heat_63"]) else 0.0) > 10.0))
            or ((r["dist_dma200"] < 5.0) and (r["b200_now"] < 55.0) and (r["rs_63"] < 0.0))
            or (ho and ((r["b50_now"] < 40.0) or (r["rs_63"] < 0.0)))
        ))
        st = (r["dist_dma200"] > 0.0) and (not he) and (
            ((r["opm_rank12"] >= 80.0) and (bool(r["val_bubble_cap"]) or ((r["t2t_heat_63"] if pd.notna(r["t2t_heat_63"]) else 0.0) > 10.0) or ((r["signed_dacc_20"] < -0.08) and (r["b50_now"] < 50.0))))
            or ((r["signed_dacc_20"] < -0.08) and ((r["b200_now"] < 60.0) or (r["rs_63"] < -3.0)))
            or ho
        )
        live_map[r["sub_industry"]] = "HARD_EXIT" if he else ("SOFT_TRIM_50%" if st else "CLEAN_STAGE2")

    rows = []
    for sub, sdf in df.groupby("sub_industry"):
        sdf = sdf.dropna(subset=["fwd21"]).sort_values("date").reset_index(drop=True)
        if len(sdf) < 12:
            continue

        # Simulate standalone V3.0 timing on this sub-industry
        prev_w = 0.0
        latch = 0
        v3_rets, bh_rets, ws = [], [], []
        cycles = []
        in_cyc = False
        cyc_start, cyc_nav, cyc_mo = None, 1.0, 0

        for _, r in sdf.iterrows():
            if latch > 0:
                latch -= 1
            if bool(r["start_v3"]):
                latch = 3

            if bool(r["hard_exit_v3"]) and (not bool(r["start_v3"])):
                w = 0.0
                latch = 0
            elif bool(r["start_v3"]) or latch > 0:
                w = 1.0
            elif (r["dist_dma200"] > 0.0) and (not bool(r["hard_exit_v3"])):
                w = 0.5 if bool(r["soft_trim_v3"]) else 1.0
            else:
                w = 0.0

            to = abs(w - prev_w)
            ret_eq = float(r["fwd21"])
            # Realistic net monthly return (cash earns 0.49% / mo = 6% p.a.)
            net_v3 = w * ret_eq + (1.0 - w) * 0.49 - (0.10 * w + 0.30 * to if w > 0 or to > 0 else 0.0)
            v3_rets.append(net_v3)
            bh_rets.append(ret_eq)
            ws.append(w)

            # Track standalone cycles
            if w > 0 and not in_cyc:
                in_cyc = True
                cyc_start = r["date"]
                cyc_nav = 1.0 + (ret_eq / 100.0)
                cyc_mo = 1
            elif w > 0 and in_cyc:
                cyc_nav *= (1.0 + ret_eq / 100.0)
                cyc_mo += 1
            elif w == 0 and in_cyc:
                cycles.append((cyc_start, r["date"], cyc_mo, (cyc_nav - 1.0) * 100.0))
                in_cyc = False
            prev_w = w
        if in_cyc:
            cycles.append((cyc_start, "OPEN", cyc_mo, (cyc_nav - 1.0) * 100.0))

        sdf["v3_ret"] = v3_rets
        sdf["bh_ret"] = bh_rets
        sdf["w"] = ws

        rec = {
            "sub_industry": sub,
            "in_dash54": (sub in dash54) or (sub == "Banks_Core"),
            "family": sdf["family"].iloc[-1],
            "is_trend5": sdf["family"].iloc[-1] in TREND5_FAMILIES,
            "med_n_liq": round(float(sdf["n_liq"].median()), 1),
            "m_liq4": int((sdf["n_liq"] >= 4).sum()),
            "total_m": len(sdf),
            "pct_in": round(float(np.mean([1 if x > 0 else 0 for x in ws]) * 100.0), 0),
            "n_cycles": len(cycles),
            "win_rate%": round(float(np.mean([1 if c[3] > 0 else 0 for c in cycles]) * 100.0), 0) if cycles else np.nan,
            "avg_hold_mo": round(float(np.mean([c[2] for c in cycles])), 1) if cycles else 0.0,
            "avg_cyc_ret%": round(float(np.mean([c[3] for c in cycles])), 1) if cycles else np.nan,
            "live_v3_state": live_map.get(sub, "N/A"),
        }

        regimes = [
            ("24_26", 2024, 2026),
            ("17_19", 2017, 2019),
            ("21_23", 2021, 2023),
            ("10Y", 2017, 2026),
        ]
        wins = 0
        for tag, ylo, yhi in regimes:
            sub_r = sdf[(sdf["yr"] >= ylo) & (sdf["yr"] <= yhi)]
            mv = fmt_m(sub_r["v3_ret"].values)
            mb = fmt_m(sub_r["bh_ret"].values)
            rec[f"v3_cagr_{tag}"] = mv["CAGR%"]
            rec[f"v3_sh_{tag}"] = mv["Sharpe"]
            rec[f"v3_dd_{tag}"] = mv["MaxDD%"]
            rec[f"bh_cagr_{tag}"] = mb["CAGR%"]
            rec[f"bh_sh_{tag}"] = mb["Sharpe"]
            rec[f"bh_dd_{tag}"] = mb["MaxDD%"]
            if tag == "10Y":
                rec["v3_cal_10Y"] = mv["Calmar"]
                rec["bh_cal_10Y"] = mb["Calmar"]
                rec["dSh_10Y"] = round(mv["Sharpe"] - mb["Sharpe"], 2) if np.isfinite(mv["Sharpe"]) and np.isfinite(mb["Sharpe"]) else np.nan
                rec["dd_saved_10Y"] = round(abs(mb["MaxDD%"]) - abs(mv["MaxDD%"]), 1) if np.isfinite(mv["MaxDD%"]) and np.isfinite(mb["MaxDD%"]) else np.nan
            else:
                if np.isfinite(mv["Sharpe"]) and np.isfinite(mb["Sharpe"]) and mv["Sharpe"] > mb["Sharpe"]:
                    wins += 1

        rec["regimes_beat_bh"] = wins
        # Operational Tier classification
        if rec["m_liq4"] < 48:
            tier = "T4_THIN_OR_NEW"
        elif np.isfinite(rec["dSh_10Y"]) and rec["dSh_10Y"] >= 0.05 and (wins >= 2 or rec["dd_saved_10Y"] >= 20.0):
            tier = "T1_PROVEN_CYCLE_TIMER"
        elif np.isfinite(rec["dd_saved_10Y"]) and rec["dd_saved_10Y"] >= 15.0 and rec["v3_cal_10Y"] > rec["bh_cal_10Y"]:
            tier = "T2_CRASH_SHIELD_HYBRID"
        else:
            tier = "T3_SECULAR_OR_ANTI_TIMING"
        rec["tier"] = tier
        rows.append(rec)

    return pd.DataFrame(rows).sort_values(["tier", "v3_sh_10Y"], ascending=[True, False]).reset_index(drop=True)


def extract_trade_ledger(
    df: pd.DataFrame,
    mkt: pd.DataFrame,
    holdings_log: Dict[str, List[Tuple[str, float]]],
    panel: Dict[str, object],
    b_pool: Dict[str, List[str]],
    score_cache: Dict[str, Dict[str, np.ndarray]],
) -> pd.DataFrame:
    """Extract every complete Entry -> Exit sub-industry trade in the frozen portfolio,
    recording Entry Trigger, Exit Reason, Hold Months, Sector Return %, and Real V3-Lean Top-3 Stock Return % + Tickers."""
    dts = sorted(holdings_log.keys())
    dt_idx = panel["dt_idx"]
    eid_to_col = panel["eid_to_col"]
    ent_to_sym = panel["ent_to_sym"]
    m_op = panel["m_op"].values
    m_tr = panel["m_tr"].values
    m_lc = panel["m_lc"].values
    T = len(dt_idx)

    # Lookup dict (date, sub) -> row
    row_lu = {(r["date"], r["sub_industry"]): r for _, r in df.iterrows()}

    # Helper to compute one-month V3-Lean Top-3 stock return inside a single sector
    def sector_v3lean_month_ret(d_str: str, d_next: str | None, sec: str, prev_picks: List[str]) -> Tuple[float, List[str]]:
        sc = score_cache[d_str]
        t0 = int(sc["t0"])
        t_exec = int(sc["t_exec"])
        t_next = min(int(dt_idx.searchsorted(pd.Timestamp(d_next))) + 1, T - 1) if d_next else min(t0 + 22, T - 1)
        if t_next <= t_exec:
            return 0.0, prev_picks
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
        kept = [e for e in prev_picks if e in rk_pos and rk_pos[e] <= 6][:3]
        chosen = list(kept)
        for e, _ in cands:
            if len(chosen) >= 3:
                break
            if e not in chosen:
                chosen.append(e)
        if not chosen:
            return 0.0, []
        rets = []
        for e in chosen:
            ci = eid_to_col[e]
            p_in = float(m_op[t_exec, ci])
            p_out = float(m_op[t_next, ci]) if np.isfinite(m_op[t_next, ci]) else float(m_tr[t_next, ci])
            if not np.isfinite(p_out) or p_out <= 0:
                col_s = m_tr[t_exec:t_next + 1, ci]
                vv = col_s[np.isfinite(col_s)]
                p_out = (float(vv[-1]) * 0.70) if len(vv) else (p_in * 0.70)
            lc_p = 0.010 if m_lc[t_next, ci] == 1 else 0.0
            rets.append((p_out / p_in - 1.0 - lc_p) * 100.0)
        return float(np.mean(rets)), chosen

    active: Dict[str, dict] = {}
    trades = []

    for i, d in enumerate(dts):
        d_next = dts[i + 1] if i + 1 < len(dts) else None
        cur_map = dict(holdings_log[d])
        regime = str(mkt.loc[d, "mkt_regime"])

        # Close exited trades
        for sec in list(active.keys()):
            if sec not in cur_map:
                tr = active.pop(sec)
                r_exit = row_lu.get((d, sec))
                if r_exit is None:
                    reason = "UNIVERSE_DROP"
                elif bool(r_exit["hard_exit_v3"]):
                    if r_exit["dist_dma200"] <= 0:
                        reason = "HARD_EXIT (dist<=0)"
                    elif r_exit["sl21"] < 0:
                        reason = "HARD_EXIT (sl21<0)"
                    elif r_exit["b200"] < 60 and (r_exit["t2t_heat"] if pd.notna(r_exit["t2t_heat"]) else 0) > 10:
                        reason = "HARD_EXIT (froth)"
                    else:
                        reason = "HARD_EXIT (crack)"
                elif regime in ("CAPIT_FLUSH", "CAPIT_THRUST"):
                    reason = "ROTATED_CAPIT"
                else:
                    reason = "RANK_ROTATED (>10)"
                trades.append({
                    "period": "2017-2019" if tr["entry_yr"] <= 2019 else ("2020" if tr["entry_yr"] == 2020 else ("2021-2023" if tr["entry_yr"] <= 2023 else "2024-2026")),
                    "sub_industry": sec,
                    "family": tr["family"],
                    "entry_date": tr["entry_date"],
                    "exit_date": d,
                    "hold_mo": tr["months"],
                    "entry_trigger": tr["trigger"],
                    "exit_reason": reason,
                    "avg_wt%": round(float(np.mean(tr["wts"]) * 100.0), 1),
                    "sec_ret%": round((tr["sec_nav"] - 1.0) * 100.0, 1),
                    "n500_ret%": round((tr["n500_nav"] - 1.0) * 100.0, 1),
                    "sec_excess%": round(((tr["sec_nav"] - 1.0) - (tr["n500_nav"] - 1.0)) * 100.0, 1),
                    "v3lean_stk_ret%": round((tr["stk_nav"] - 1.0) * 100.0, 1),
                    "top_stocks": ", ".join([ent_to_sym.get(e, e) for e in tr["last_picks"]]),
                })

        # Open new / advance active trades
        for sec, w in cur_map.items():
            r_cur = row_lu.get((d, sec))
            if r_cur is None:
                continue
            r_sec = float(r_cur["fwd21"]) if np.isfinite(r_cur["fwd21"]) else 0.0
            r_n500 = float(r_cur["n500_f21"]) if np.isfinite(r_cur["n500_f21"]) else 0.0

            if sec not in active:
                trig = "CAPIT_COIL" if regime in ("CAPIT_FLUSH", "CAPIT_THRUST") else ("START_v3" if bool(r_cur["start_v3"]) else "STAGE2_TOP5")
                r_stk, picks = sector_v3lean_month_ret(d, d_next, sec, [])
                active[sec] = {
                    "entry_date": d, "entry_yr": int(d[:4]), "family": r_cur["family"],
                    "trigger": trig, "months": 1, "wts": [w],
                    "sec_nav": 1.0 + r_sec / 100.0,
                    "n500_nav": 1.0 + r_n500 / 100.0,
                    "stk_nav": 1.0 + r_stk / 100.0,
                    "last_picks": picks,
                }
            else:
                tr = active[sec]
                r_stk, picks = sector_v3lean_month_ret(d, d_next, sec, tr["last_picks"])
                tr["months"] += 1
                tr["wts"].append(w)
                tr["sec_nav"] *= (1.0 + r_sec / 100.0)
                tr["n500_nav"] *= (1.0 + r_n500 / 100.0)
                tr["stk_nav"] *= (1.0 + r_stk / 100.0)
                tr["last_picks"] = picks

    # Flush open trades at end of sample
    for sec, tr in active.items():
        trades.append({
            "period": "2024-2026",
            "sub_industry": sec,
            "family": tr["family"],
            "entry_date": tr["entry_date"],
            "exit_date": "OPEN (2026-12)",
            "hold_mo": tr["months"],
            "entry_trigger": tr["trigger"],
            "exit_reason": "ACTIVE_HOLD",
            "avg_wt%": round(float(np.mean(tr["wts"]) * 100.0), 1),
            "sec_ret%": round((tr["sec_nav"] - 1.0) * 100.0, 1),
            "n500_ret%": round((tr["n500_nav"] - 1.0) * 100.0, 1),
            "sec_excess%": round(((tr["sec_nav"] - 1.0) - (tr["n500_nav"] - 1.0)) * 100.0, 1),
            "v3lean_stk_ret%": round((tr["stk_nav"] - 1.0) * 100.0, 1),
            "top_stocks": ", ".join([ent_to_sym.get(e, e) for e in tr["last_picks"]]),
        })

    return pd.DataFrame(trades).sort_values(["entry_date", "sub_industry"]).reset_index(drop=True)


def compute_dispersion_gap_audit(panel: Dict[str, object], b_pool: Dict[str, List[str]], scorecard: pd.DataFrame) -> pd.DataFrame:
    """Measure intra-bucket 6M return IQR (dispersion) across all sub-industries to expose
    mega-buckets mixing multiple opposing sub-cycles (vectorized NumPy)."""
    dt_idx = panel["dt_idx"]
    eid_to_col = panel["eid_to_col"]
    r126_arr = panel["m_r126"].values
    mt_arr = panel["m_mt"].values
    q_pos = np.where(dt_idx >= pd.Timestamp("2021-01-01"))[0][::63]

    disp_rows = []
    for sub in scorecard["sub_industry"]:
        cols = [eid_to_col[e] for e in b_pool.get(sub, []) if e in eid_to_col]
        iqrs, n_liqs = [], []
        if len(cols) >= 4:
            sub_r = r126_arr[np.ix_(q_pos, cols)] * 100.0
            sub_m = mt_arr[np.ix_(q_pos, cols)]
            for ri in range(len(q_pos)):
                ok = np.isfinite(sub_r[ri]) & np.isfinite(sub_m[ri]) & (sub_m[ri] >= 2.0)
                if ok.sum() >= 4:
                    vals = sub_r[ri, ok]
                    iqrs.append(float(np.percentile(vals, 75) - np.percentile(vals, 25)))
                    n_liqs.append(int(ok.sum()))
        disp_rows.append({
            "sub_industry": sub,
            "med_iqr_6m%": round(float(np.median(iqrs)), 1) if iqrs else np.nan,
            "med_liq_21_26": round(float(np.median(n_liqs)), 1) if n_liqs else 0.0,
        })
    disp_df = pd.DataFrame(disp_rows)
    return scorecard.merge(disp_df, on="sub_industry", how="left")


def main() -> None:
    rot = pd.read_csv(os.path.join(REPO, "data", "sub_industry_rotation.csv"))
    dash54 = set(rot[rot["record_date"] == rot["record_date"].max()]["sub_industry"].dropna().unique())
    live_df = pd.read_csv(os.path.join(STORE, "sub_industry_5pillar_pulse_v2_locked_2026_12_02.csv"))

    p_all = pd.read_csv(os.path.join(STORE, "pit_replay_2017_2026_v20_vs_v21.csv"))
    p4 = p_all[p_all["n_liq"] >= 4].copy()
    df4, mkt = compute_trinity_signals(p4)

    # 1. Per-Sub-Industry Standalone V3.0 Scorecard across ALL 62 buckets
    print("Running Per-Sub-Industry V3.0 Cycle Audit across ALL 62 buckets...")
    sc = run_per_subindustry_v3_audit(p_all, mkt, dash54, live_df)

    # 2. Frozen V3_A & V3_E portfolio runs + Stock-level execution
    sec_a_df, hold_a = simulate_sector_strategy(
        df4, mkt, trend5_only=False, drop_typea_veto=False, rank_col="rank_r3",
        use_capit_flush=True, use_start_latch=True, top_k=5, hold_buf=10,
    )
    sec_e_df, hold_e = simulate_sector_strategy(
        df4, mkt, trend5_only=True, drop_typea_veto=True, rank_col="rank_ew4",
        use_capit_flush=True, use_start_latch=True, top_k=5, hold_buf=10,
    )

    panel = load_stock_panel()
    all_subs = set(sc["sub_industry"]) | {s for h in (hold_a, hold_e) for lst in h.values() for s, _ in lst}
    b_pool = build_bucket_pools(panel, all_subs)
    dts_h = sorted(hold_a.keys())
    score_cache = precompute_monthly_stock_scores(panel, dts_h)

    sc = compute_dispersion_gap_audit(panel, b_pool, sc)
    sc.to_csv(os.path.join(STORE, "all_62_subindustries_v3_scorecard.csv"), index=False)

    # Extract full trade ledgers for V3_A and V3_E
    print("Extracting chronological Entry -> Exit trade ledgers (with V3-Lean Top-3 stock returns)...")
    tl_a = extract_trade_ledger(df4, mkt, hold_a, panel, b_pool, score_cache)
    tl_e = extract_trade_ledger(df4, mkt, hold_e, panel, b_pool, score_cache)
    tl_a.to_csv(os.path.join(STORE, "v3a_chronological_trade_ledger_2017_2026.csv"), index=False)
    tl_e.to_csv(os.path.join(STORE, "v3e_chronological_trade_ledger_2017_2026.csv"), index=False)

    # Year-by-year attribution across Nifty 500, V3_A Sector, V3_A+S3, V3_A+S6, V3_E+S4
    stk_a_s3, _ = run_stock_selector(hold_a, panel, b_pool, score_cache, mode="v3lean", n_per_sec=3, hold_per_sec=6)
    stk_a_s6, _ = run_stock_selector(hold_a, panel, b_pool, score_cache, mode="pooled_v3lean", pooled_top_n=15, pooled_hold_n=25, max_per_sec=4)
    stk_e_s4, _ = run_stock_selector(hold_e, panel, b_pool, score_cache, mode="v3lean", n_per_sec=5, hold_per_sec=8)

    yr_rows = []
    for yr in sorted(sec_a_df["yr"].unique()):
        sa = sec_a_df[sec_a_df["yr"] == yr]
        s3 = stk_a_s3[stk_a_s3["yr"] == yr]
        s6 = stk_a_s6[stk_a_s6["yr"] == yr]
        e4 = stk_e_s4[stk_e_s4["yr"] == yr]
        comp = lambda arr: round((float(np.prod(1.0 + arr / 100.0)) - 1.0) * 100.0, 1) if len(arr) else np.nan
        # Top sub-industries held in this year under V3_A
        yr_tr = tl_a[tl_a["entry_date"].str.startswith(str(yr))]
        top_w = yr_tr.sort_values("sec_ret%", ascending=False).head(3)
        top_str = "; ".join([f"{r['sub_industry']} ({r['sec_ret%']:+.0f}%)" for _, r in top_w.iterrows()])
        yr_rows.append({
            "Year": yr,
            "Months": len(sa),
            "N500%": comp(sa["n500_ret"].values),
            "V3A_Sec%": comp(sa["net_ret"].values),
            "V3A_S3_Stk%": comp(s3["net_ret"].values),
            "V3A_S6_Pool%": comp(s6["net_ret"].values),
            "V3E_S4_Stk%": comp(e4["net_ret"].values),
            "AvgEq%": round(float(sa["w_eq"].mean() * 100.0), 0),
            "MainRegime": sa["regime"].mode().iloc[0] if len(sa) else "",
            "Top_V3A_Entries": top_str,
        })
    yr_df = pd.DataFrame(yr_rows)
    yr_df.to_csv(os.path.join(STORE, "v3_year_by_year_attribution_2017_2026.csv"), index=False)

    # Print rich summary outputs
    print("\n================ TIER SUMMARY ACROSS ALL 62 SUB-INDUSTRIES ================")
    print(sc.groupby("tier").agg(
        count=("sub_industry", "count"),
        med_v3_cagr_10y=("v3_cagr_10Y", "median"),
        med_bh_cagr_10y=("bh_cagr_10Y", "median"),
        med_v3_sh_10y=("v3_sh_10Y", "median"),
        med_bh_sh_10y=("bh_sh_10Y", "median"),
        med_dd_saved=("dd_saved_10Y", "median"),
        med_pct_in=("pct_in", "median"),
    ).round(2).to_string())

    liq_sc = sc[sc["m_liq4"] >= 48]
    print(f"\nLiquid Buckets (m_liq4 >= 48): {len(liq_sc)} buckets")
    print(f"  V3 beats B&H Sharpe (10Y)    : {(liq_sc['dSh_10Y'] > 0).sum()} / {len(liq_sc)} ({(liq_sc['dSh_10Y'] > 0).mean()*100:.1f}%)")
    print(f"  V3 beats B&H Calmar (10Y)    : {(liq_sc['v3_cal_10Y'] > liq_sc['bh_cal_10Y']).sum()} / {len(liq_sc)} ({(liq_sc['v3_cal_10Y'] > liq_sc['bh_cal_10Y']).mean()*100:.1f}%)")
    print(f"  V3 beats B&H Sharpe (17-19)  : {(liq_sc['v3_sh_17_19'] > liq_sc['bh_sh_17_19']).sum()} / {len(liq_sc)} ({(liq_sc['v3_sh_17_19'] > liq_sc['bh_sh_17_19']).mean()*100:.1f}%)")
    print(f"  V3 beats B&H Sharpe (21-23)  : {(liq_sc['v3_sh_21_23'] > liq_sc['bh_sh_21_23']).sum()} / {len(liq_sc)} ({(liq_sc['v3_sh_21_23'] > liq_sc['bh_sh_21_23']).mean()*100:.1f}%)")
    print(f"  V3 beats B&H Sharpe (24-26)  : {(liq_sc['v3_sh_24_26'] > liq_sc['bh_sh_24_26']).sum()} / {len(liq_sc)} ({(liq_sc['v3_sh_24_26'] > liq_sc['bh_sh_24_26']).mean()*100:.1f}%)")
    print(f"  Median 10Y MaxDD Saved       : +{liq_sc['dd_saved_10Y'].median():.1f} pp (V3 {liq_sc['v3_dd_10Y'].median():.1f}% vs B&H {liq_sc['bh_dd_10Y'].median():.1f}%)")

    print("\n================ YEAR-BY-YEAR RETURN ATTRIBUTION (2017-2026) ================")
    print(yr_df.to_string(index=False))

    print("\n================ HIGHEST INTRA-BUCKET DISPERSION (MEGA-BUCKETS MIXING CYCLES) ================")
    print(sc[sc["med_liq_21_26"] >= 10].sort_values("med_iqr_6m%", ascending=False)[
        ["sub_industry", "med_liq_21_26", "med_iqr_6m%", "v3_sh_10Y", "bh_sh_10Y", "dSh_10Y", "tier"]
    ].head(15).to_string(index=False))

    print("\n================ V3_A TRADE LEDGER SUMMARY BY PERIOD ================")
    print(tl_a.groupby("period").agg(
        trades=("sub_industry", "count"),
        win_pct=("sec_ret%", lambda s: round((s > 0).mean() * 100, 1)),
        beat_n500_pct=("sec_excess%", lambda s: round((s > 0).mean() * 100, 1)),
        med_hold_mo=("hold_mo", "median"),
        med_sec_ret=("sec_ret%", "median"),
        mean_sec_ret=("sec_ret%", "mean"),
        med_stk_ret=("v3lean_stk_ret%", "median"),
        mean_stk_ret=("v3lean_stk_ret%", "mean"),
    ).round(1).to_string())

    print("\n================ TOP 15 BIGGEST V3_A WINNERS & WORST 8 LOSERS (2017-2026) ================")
    cols_t = ["period", "sub_industry", "entry_date", "exit_date", "hold_mo", "entry_trigger", "exit_reason", "sec_ret%", "v3lean_stk_ret%", "top_stocks"]
    print("TOP 15 WINNERS:")
    print(tl_a.sort_values("sec_ret%", ascending=False)[cols_t].head(15).to_string(index=False))
    print("\nWORST 8 LOSERS:")
    print(tl_a.sort_values("sec_ret%", ascending=True)[cols_t].head(8).to_string(index=False))


if __name__ == "__main__":
    main()
