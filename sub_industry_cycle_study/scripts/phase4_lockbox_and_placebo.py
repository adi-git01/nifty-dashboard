"""Sprint 2 — Phase 4 (Single-Shot 2024-01-01..2026-12-02 Lockbox + 1,000x Placebo + Forward Log).

STRICT EPISTEMIC RULES:
  - Executes ONCE on frozen_phase3_survivors.json (no re-tuning of thresholds or rules).
  - Full realistic daily NSE MTM simulator:
      * 100 bps base round-trip cost (50 bps/side) + ADV-scaled slippage (+0.5 * notional / (0.05 * ADV))
      * Hard 5% of 20d median daily turnover notional cap per order
      * T+1 Open fills; skip entry if inferred_uc == 1 on entry bar
      * Defer exit on inferred_lc == 1 with +75 bps/day haircut (max +150 bps)
      * BE/BZ (T2T) entry exclusion
      * 80% Equity Participation Index (EPI) on tranche cash during VIX > 25 pause; 6% p.a. T-Bill on idle cash
      * -30% delisting/suspension haircut if entity permanently disappears mid-hold
  - Compares B1 (V3-Lean), B2 (OptComp V2.2), S1 (Phase 3 Playbook), S2 (Industry-Neutral V3), S3 (V3 Overlay)
  - Evaluates B1 simulated trade-log overlay Rank IC & top-half vs bottom-half spread
  - Runs 1,000-iteration shuffled-industry-label placebo on IS & Lockbox
  - Outputs 15-prior final scorecard + Live Forward Paper-Tracking Protocol starting 2026-12-03.
"""
from __future__ import annotations

import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import norm, rankdata, spearmanr

import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parent) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parent))
from _paths import PIT_DIR  # noqa: E402
LOCKBOX_START = pd.Timestamp("2024-01-01")
TBILL_DAILY = (1.06 ** (1.0 / 252.0)) - 1.0
INIT_CAPITAL = 10_000_000.0  # Rs 1 Cr realistic retail/HNI book

SUB_ALIAS = {
    "Telecom -  Equipment & Accessories": "Telecom - Equipment & Accessories",
    "Auto Components & Equipments": "Auto Components",
}


# ---------------------------------------------------------------------------
# Causal Helpers (Identical to Phase 2/3)
# ---------------------------------------------------------------------------
def gaussian_rank_z(values: np.ndarray) -> np.ndarray:
    """Rank-based Gaussian score inside a cross-section (no clipping ties)."""
    n = len(values)
    out = np.full(n, np.nan, dtype=np.float64)
    valid = np.isfinite(values)
    nv = int(valid.sum())
    if nv < 8:
        return out
    ranks = rankdata(values[valid], method="average")
    out[valid] = ndtri(ranks / (nv + 1.0))
    return out


def newey_west_mean_test(series: np.ndarray, max_lag: int = 3) -> Tuple[float, float, float]:
    x = series[np.isfinite(series)]
    T = len(x)
    if T < 4:
        return float(np.mean(x)) if T else np.nan, 0.0, 1.0
    mu = float(np.mean(x))
    e = x - mu
    gamma0 = float(np.dot(e, e) / T)
    var = gamma0
    L = min(max_lag, max(1, T // 4))
    for k in range(1, L + 1):
        w = 1.0 - k / (L + 1.0)
        gk = float(np.dot(e[k:], e[:-k]) / T)
        var += 2.0 * w * gk
    se = math.sqrt(max(var, 1e-18) / T)
    t_stat = mu / se if se > 0 else 0.0
    p_val = float(2.0 * norm.sf(abs(t_stat)))
    return mu, float(t_stat), p_val


def build_causal_macro_states(dates: pd.DatetimeIndex, ix: pd.DataFrame, macro: pd.DataFrame) -> pd.DataFrame:
    n500 = ix[ix["index"] == "Nifty 500"].sort_values("date").set_index("date")["close"].reindex(dates).ffill()
    n50 = ix[ix["index"] == "Nifty 50"].sort_values("date").set_index("date")["close"].reindex(dates).ffill()
    vix = ix[ix["index"] == "India VIX"].sort_values("date").set_index("date")["close"].reindex(dates).ffill()
    vix_p = vix.rolling(252, min_periods=60).apply(lambda a: float(np.mean(a <= a[-1]) * 100.0), raw=True)
    n500_dma200 = n500.rolling(200, min_periods=100).mean()
    n50_dma200 = n50.rolling(200, min_periods=100).mean()
    n50_high252 = n50.rolling(252, min_periods=60).max()

    mc = macro.sort_values("date").set_index("date").reindex(dates).ffill()
    d6_r = mc["india_short_rate"] - mc["india_short_rate"].shift(126)
    sp = mc["india_term_spread"]
    rate_cycle = np.where(
        (d6_r <= -0.25) | (sp >= 1.25),
        "EASING_STEEPENING",
        np.where((d6_r >= 0.25) | (sp <= 0.35), "TIGHTENING_FLAT", "NEUTRAL_RATES"),
    )

    brent_6m = mc["cmd_brent_usd"] / mc["cmd_brent_usd"].shift(126) - 1.0
    metals_6m = (
        (mc["fred_copper_usd"] / mc["fred_copper_usd"].shift(126) - 1.0)
        + (mc["fred_alum_usd"] / mc["fred_alum_usd"].shift(126) - 1.0)
        + (mc["fred_iron_ore_usd"] / mc["fred_iron_ore_usd"].shift(126) - 1.0)
    ) / 3.0
    cmd_basket = 0.5 * brent_6m + 0.5 * metals_6m
    commodity_cycle = np.where(
        cmd_basket >= 0.10,
        "COMMODITY_UPCYCLE",
        np.where(cmd_basket <= -0.10, "COMMODITY_DOWNCYCLE", "COMMODITY_RANGE"),
    )

    fx_6m = mc["fx_inr_usd"] / mc["fx_inr_usd"].shift(126) - 1.0
    fx_cycle = np.where(
        fx_6m >= 0.025,
        "INR_DEPRECIATION",
        np.where(fx_6m <= -0.015, "INR_APPRECIATION", "INR_STABLE"),
    )

    macro_risk_cycle = np.where(
        (vix_p >= 75.0) | (n500 <= n500_dma200),
        "RISK_OFF_STRESS",
        np.where((vix_p <= 45.0) & (n500 > n500_dma200), "RISK_ON_CALM", "NORMAL_EXPANSION"),
    )

    return pd.DataFrame(
        {
            "rate_cycle": rate_cycle,
            "commodity_cycle": commodity_cycle,
            "fx_cycle": fx_cycle,
            "macro_risk_cycle": macro_risk_cycle,
            "vix": vix.values,
            "n50_close": n50.values,
            "n50_dma200": n50_dma200.values,
            "n50_high252": n50_high252.values,
            "n500_close": n500.values,
            "n500_dma200": n500_dma200.values,
        },
        index=dates,
    )


def eval_condition_mask(df_m: pd.DataFrame, cond_key: str) -> np.ndarray:
    if cond_key == "ALL_REGIMES":
        return np.ones(len(df_m), dtype=bool)
    if cond_key == "rate_cycle == EASING_STEEPENING AND macro_risk_cycle == RISK_ON_CALM":
        return ((df_m["rate_cycle"] == "EASING_STEEPENING") & (df_m["macro_risk_cycle"] == "RISK_ON_CALM")).to_numpy()
    if cond_key == "rate_cycle == TIGHTENING_FLAT OR macro_risk_cycle == RISK_OFF_STRESS":
        return ((df_m["rate_cycle"] == "TIGHTENING_FLAT") | (df_m["macro_risk_cycle"] == "RISK_OFF_STRESS")).to_numpy()
    if cond_key == "commodity_cycle == COMMODITY_UPCYCLE":
        return (df_m["commodity_cycle"] == "COMMODITY_UPCYCLE").to_numpy()
    if cond_key == "commodity_cycle != COMMODITY_DOWNCYCLE":
        return (df_m["commodity_cycle"] != "COMMODITY_DOWNCYCLE").to_numpy()
    if cond_key == "commodity_cycle == COMMODITY_DOWNCYCLE":
        return (df_m["commodity_cycle"] == "COMMODITY_DOWNCYCLE").to_numpy()
    if cond_key == "commodity_cycle == COMMODITY_DOWNCYCLE AND macro_risk_cycle != RISK_OFF_STRESS":
        return ((df_m["commodity_cycle"] == "COMMODITY_DOWNCYCLE") & (df_m["macro_risk_cycle"] != "RISK_OFF_STRESS")).to_numpy()
    if cond_key == "macro_risk_cycle == NORMAL_EXPANSION OR RISK_ON_CALM":
        return (df_m["macro_risk_cycle"] != "RISK_OFF_STRESS").to_numpy()
    if cond_key == "macro_risk_cycle == RISK_OFF_STRESS":
        return (df_m["macro_risk_cycle"] == "RISK_OFF_STRESS").to_numpy()
    if cond_key == "macro_risk_cycle == RISK_ON_CALM":
        return (df_m["macro_risk_cycle"] == "RISK_ON_CALM").to_numpy()
    if cond_key == "fx_cycle == INR_DEPRECIATION OR macro_risk_cycle == RISK_OFF_STRESS":
        return ((df_m["fx_cycle"] == "INR_DEPRECIATION") | (df_m["macro_risk_cycle"] == "RISK_OFF_STRESS")).to_numpy()
    if cond_key == "fx_cycle == INR_DEPRECIATION":
        return (df_m["fx_cycle"] == "INR_DEPRECIATION").to_numpy()
    if cond_key == "macro_risk_cycle == RISK_OFF_STRESS OR rate_cycle == TIGHTENING_FLAT":
        return ((df_m["macro_risk_cycle"] == "RISK_OFF_STRESS") | (df_m["rate_cycle"] == "TIGHTENING_FLAT")).to_numpy()
    if cond_key == "macro_risk_cycle == RISK_ON_CALM AND commodity_cycle == COMMODITY_UPCYCLE":
        return ((df_m["macro_risk_cycle"] == "RISK_ON_CALM") & (df_m["commodity_cycle"] == "COMMODITY_UPCYCLE")).to_numpy()
    if " == " in cond_key:
        col, val = cond_key.split(" == ", 1)
        return (df_m[col.strip()] == val.strip()).to_numpy()
    raise ValueError(cond_key)


def optcomp_regime_on_day(row: pd.Series) -> str:
    nc, ma200, h52 = row["n50_close"], row["n50_dma200"], row["n50_high252"]
    if pd.isna(nc) or pd.isna(ma200) or pd.isna(h52) or h52 <= 0:
        return "CAUTION"
    dd = nc / h52 - 1.0
    if dd <= -0.30:
        return "CRISIS"
    if (dd <= -0.20 and nc < ma200 * 0.95) or nc < ma200 * 0.95:
        return "BEAR"
    if dd <= -0.10 or abs(nc / ma200 - 1.0) <= 0.05:
        return "CAUTION"
    return "BULL"


# ---------------------------------------------------------------------------
# Realistic Daily NSE Portfolio MTM Simulator (T+1 Open Fills, LC/UC/ADV Cap)
# ---------------------------------------------------------------------------
def compute_portfolio_stats(nav_series: np.ndarray, dates: pd.DatetimeIndex, n500_nav: np.ndarray, total_turnover_val: float) -> Dict[str, Any]:
    r = nav_series[1:] / nav_series[:-1] - 1.0
    n_days = len(r)
    years = n_days / 252.0
    tot_ret = nav_series[-1] / nav_series[0] - 1.0
    cagr = (nav_series[-1] / nav_series[0]) ** (1.0 / max(years, 1e-6)) - 1.0
    sd = float(np.std(r, ddof=1)) if n_days > 2 else 1e-9
    ann_vol = sd * math.sqrt(252.0)
    sharpe = (cagr - 0.06) / max(ann_vol, 1e-9)
    raw_sr = float(np.mean(r) / max(sd, 1e-9) * math.sqrt(252.0))
    down = r[r < 0]
    sortino = (cagr - 0.06) / max(float(np.std(down, ddof=1) * math.sqrt(252.0)) if len(down) > 2 else ann_vol, 1e-9)
    peak = np.maximum.accumulate(nav_series)
    dd = nav_series / peak - 1.0
    max_dd = float(np.min(dd))
    calmar = cagr / max(abs(max_dd), 1e-6)
    ulcer = float(math.sqrt(np.mean((dd * 100.0) ** 2)))
    n5_cagr = (n500_nav[-1] / n500_nav[0]) ** (1.0 / max(years, 1e-6)) - 1.0
    avg_nav = float(np.mean(nav_series))
    ann_to = (total_turnover_val / max(avg_nav, 1.0)) / max(years, 1e-6) / 2.0  # one-way annual turnover
    return {
        "total_ret_pct": round(tot_ret * 100.0, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "excess_vs_n500_pct": round((cagr - n5_cagr) * 100.0, 2),
        "ann_vol_pct": round(ann_vol * 100.0, 2),
        "sharpe_rf6": round(sharpe, 3),
        "raw_sharpe": round(raw_sr, 3),
        "sortino_rf6": round(sortino, 3),
        "max_dd_pct": round(max_dd * 100.0, 2),
        "calmar": round(calmar, 3),
        "ulcer_idx": round(ulcer, 2),
        "one_way_ann_turnover_x": round(ann_to, 2),
        "final_nav_cr": round(nav_series[-1] / 1e7, 4),
    }


def simulate_tranche_system(
    mode: str,
    sim_start_t: int,
    T: int,
    N: int,
    df_tr: np.ndarray,
    df_open_tr: np.ndarray,
    raw_close: np.ndarray,
    med_turn20: np.ndarray,
    traded: np.ndarray,
    uc_arr: np.ndarray,
    lc_arr: np.ndarray,
    elig_daily: np.ndarray,
    v3_score_daily: np.ndarray,
    within_mom_daily: np.ndarray,
    ent_arch_arr: np.ndarray,
    ent_sub_arr: np.ndarray,
    macro_df: pd.DataFrame,
    ent_last_t: np.ndarray,
    entities: List[str],
    record_trades: bool = False,
) -> Tuple[np.ndarray, float, List[Dict[str, Any]], int, int]:
    """Run 4-tranche (12 slots/tranche) daily NSE MTM engine for B1, S1, S2, S3."""
    n_sim = T - sim_start_t
    n_tranches = 4
    tranche_cap = INIT_CAPITAL / n_tranches
    tranche_cash = [tranche_cap] * n_tranches
    # Each tranche holds dict: ent_idx -> {"shares": float, "entry_cost_px": float, "entry_t": int, "entry_within_z": float, "entry_overlay": float}
    tranche_pos: List[Dict[int, Dict[str, Any]]] = [{} for _ in range(n_tranches)]
    # Pending LC deferred exits per tranche: set[int] with day counter
    pending_lc_exit: List[Dict[int, int]] = [{} for _ in range(n_tranches)]
    tranche_epi: List[float] = [1.0] * n_tranches

    nav_curve = np.zeros(n_sim, dtype=np.float64)
    total_to = 0.0
    uc_skips = 0
    lc_defers = 0
    trade_log: List[Dict[str, Any]] = []

    # Rebalance cadence: tranche k rebalances every 20 trading sessions staggered by 5 days
    rebal_offsets = {k: k * 5 for k in range(n_tranches)}

    def _cost_rate(order_notional: float, ent_j: int, t_sig: int, extra_bps: float = 0.0) -> float:
        adv_rs = max(float(med_turn20[t_sig, ent_j]) * 1e7, 2e7) if np.isfinite(med_turn20[t_sig, ent_j]) else 2e7
        slip = 0.5 * (order_notional / (0.05 * adv_rs)) * 0.0040  # up to +40 bps impact at 5% ADV cap
        return 0.0050 + min(slip, 0.0050) + extra_bps / 10000.0

    # Mark day 0
    nav_curve[0] = INIT_CAPITAL

    for day_k in range(n_sim):
        t = sim_start_t + day_k  # current trading day
        if day_k > 0:
            # 1) Execute T+1 Open orders decided on t-1 close, and accrue overnight T-Bill on cash
            t_sig = t - 1
            sig_row = macro_df.iloc[t_sig]
            vix_sig = float(sig_row["vix"]) if np.isfinite(sig_row["vix"]) else 16.0
            rc_sig = str(sig_row["rate_cycle"])
            cc_sig = str(sig_row["commodity_cycle"])
            mr_sig = str(sig_row["macro_risk_cycle"])

            for tr in range(n_tranches):
                # Daily T-Bill on idle cash
                tranche_cash[tr] *= (1.0 + TBILL_DAILY)

                # First handle permanent delistings or pending LC deferred exits
                to_drop_perm = []
                for j, pos in list(tranche_pos[tr].items()):
                    if ent_last_t[j] < t and t < T - 1:
                        # Last traded yesterday or earlier & vanishes permanently inside sample
                        px_del = float(df_tr[ent_last_t[j], j]) if np.isfinite(df_tr[ent_last_t[j], j]) else pos["entry_cost_px"]
                        proceeds = pos["shares"] * px_del * 0.70  # -30% permanent delisting/suspension haircut
                        tranche_cash[tr] += proceeds
                        if record_trades:
                            trade_log.append({
                                "entity_id": entities[j],
                                "archetype_id": str(ent_arch_arr[j]),
                                "sub_industry": str(ent_sub_arr[j]),
                                "entry_t": pos["entry_t"],
                                "exit_t": t,
                                "net_ret": (proceeds / (pos["shares"] * pos["entry_cost_px"])) - 1.0,
                                "within_z": pos["entry_within_z"],
                                "overlay_flag": pos["entry_overlay"],
                                "delisted": True,
                            })
                        to_drop_perm.append(j)
                for j in to_drop_perm:
                    tranche_pos[tr].pop(j, None)
                    pending_lc_exit[tr].pop(j, None)

                # Process pending LC exits today at Open (or defer up to 2 days)
                for j in list(pending_lc_exit[tr].keys()):
                    if j not in tranche_pos[tr]:
                        pending_lc_exit[tr].pop(j, None)
                        continue
                    if not traded[t, j]:
                        continue
                    age = pending_lc_exit[tr][j]
                    if lc_arr[t, j] == 1 and age < 2:
                        pending_lc_exit[tr][j] = age + 1
                        lc_defers += 1
                    else:
                        extra = min(age * 75.0, 150.0)
                        px_o = float(df_open_tr[t, j])
                        pos = tranche_pos[tr].pop(j)
                        pending_lc_exit[tr].pop(j, None)
                        notional = pos["shares"] * px_o
                        cr = _cost_rate(notional, j, t_sig, extra_bps=extra)
                        proceeds = notional * (1.0 - cr)
                        tranche_cash[tr] += proceeds
                        total_to += notional
                        if record_trades:
                            trade_log.append({
                                "entity_id": entities[j],
                                "archetype_id": str(ent_arch_arr[j]),
                                "sub_industry": str(ent_sub_arr[j]),
                                "entry_t": pos["entry_t"],
                                "exit_t": t,
                                "net_ret": (proceeds / (pos["shares"] * pos["entry_cost_px"])) - 1.0,
                                "within_z": pos["entry_within_z"],
                                "overlay_flag": pos["entry_overlay"],
                                "delisted": False,
                            })

                # Check if tranche tr is scheduled to rebalance based on signal date t_sig (which is day_k - 1)
                sig_day_k = day_k - 1
                if sig_day_k % 20 == rebal_offsets[tr]:
                    # Crisis liquidation
                    if vix_sig >= 30.25:
                        tranche_epi[tr] = 0.0
                        for j in list(tranche_pos[tr].keys()):
                            if not traded[t, j]:
                                continue
                            if lc_arr[t, j] == 1:
                                pending_lc_exit[tr][j] = pending_lc_exit[tr].get(j, 0) + 1
                                lc_defers += 1
                            else:
                                px_o = float(df_open_tr[t, j])
                                pos = tranche_pos[tr].pop(j)
                                notional = pos["shares"] * px_o
                                cr = _cost_rate(notional, j, t_sig)
                                proceeds = notional * (1.0 - cr)
                                tranche_cash[tr] += proceeds
                                total_to += notional
                        continue

                    if vix_sig >= 25.0:
                        # Pause new buys; 80% EPI retention on existing holdings
                        tranche_epi[tr] = 0.80
                        continue
                    tranche_epi[tr] = 1.0

                    # Build ranked candidates at t_sig
                    el = elig_daily[t_sig] & traded[t_sig] & traded[t]
                    cand_idx = np.where(el)[0]
                    if len(cand_idx) == 0:
                        continue

                    sc_base = v3_score_daily[t_sig, cand_idx]
                    sc_within = within_mom_daily[t_sig, cand_idx]

                    # Mode-specific selection & Phase 3 frozen rulebook
                    arch_c = ent_arch_arr[cand_idx]
                    sub_c = ent_sub_arr[cand_idx]
                    # Phase 3 frozen Tier-2 rules active on t_sig
                    fav_mask = (
                        ((arch_c == "A4_Export_Tech_Healthcare") & (cc_sig != "COMMODITY_DOWNCYCLE"))
                        | ((arch_c == "A3_Capex_Infra_Discretionary") & (cc_sig != "COMMODITY_DOWNCYCLE"))
                        | ((arch_c == "A1_BFSI_Credit") & (mr_sig == "RISK_OFF_STRESS"))
                        | (sub_c == "Consumer Durables")
                    )
                    disfav_mask = (
                        ((arch_c == "A2_Commodities_Deep_Cyclicals") & (cc_sig == "COMMODITY_DOWNCYCLE"))
                    )
                    overlay_vals = np.where(fav_mask, 1.0, np.where(disfav_mask, -1.0, 0.0))

                    if mode == "B1":
                        valid_m = np.isfinite(sc_base)
                        pool = cand_idx[valid_m]
                        pool_scores = sc_base[valid_m]
                        order = pool[np.argsort(pool_scores)[::-1]]
                        target_top = order[:12]
                        hold_keep = set(int(j) for j in order[:54])
                    elif mode == "S1":
                        # Standalone Phase 3 Tier-2 Playbook: ONLY invest in stocks matching currently active favored Phase 3 rules
                        # Rank strictly by Within-Archetype momentum_leader!
                        valid_m = fav_mask & np.isfinite(sc_within)
                        pool = cand_idx[valid_m]
                        pool_scores = sc_within[valid_m]
                        order = pool[np.argsort(pool_scores)[::-1]]
                        target_top = order[:12]
                        hold_keep = set(int(j) for j in order[:36])
                    elif mode == "S2":
                        # Industry-Neutral V3: Rank within-archetype momentum (or global V3) with HARD max 3 slots per archetype!
                        valid_m = np.isfinite(sc_base)
                        pool = cand_idx[valid_m]
                        pool_scores = sc_base[valid_m]
                        order = pool[np.argsort(pool_scores)[::-1]]
                        chosen = []
                        arch_counts: Dict[str, int] = {}
                        for j in order:
                            a = str(ent_arch_arr[j])
                            if arch_counts.get(a, 0) < 3:
                                chosen.append(int(j))
                                arch_counts[a] = arch_counts.get(a, 0) + 1
                            if len(chosen) >= 12:
                                break
                        target_top = np.array(chosen, dtype=int)
                        hold_keep = set(int(j) for j in order[:54])
                    elif mode == "S3":
                        # V3-Lean + Archetype/Cycle Tilt: boost score +0.50 z on Phase-3 favored buckets, -0.50 z on disfavored inside top-54 V3 pool
                        valid_m = np.isfinite(sc_base)
                        pool = cand_idx[valid_m]
                        ov_p = overlay_vals[valid_m]
                        adj_scores = sc_base[valid_m] + 0.50 * ov_p
                        order = pool[np.argsort(adj_scores)[::-1]]
                        target_top = order[:12]
                        hold_keep = set(int(j) for j in order[:54])
                    else:
                        raise ValueError(mode)

                    # Valuation of tranche at current t Open
                    t_nav = tranche_cash[tr]
                    for j, pos in tranche_pos[tr].items():
                        px_cur = float(df_open_tr[t, j]) if np.isfinite(df_open_tr[t, j]) else pos["entry_cost_px"]
                        t_nav += pos["shares"] * px_cur

                    # Step A: Exit holdings outside hysteresis keep set OR (for S1) no longer eligible
                    for j in list(tranche_pos[tr].keys()):
                        if j not in hold_keep:
                            if not traded[t, j]:
                                continue
                            if lc_arr[t, j] == 1:
                                pending_lc_exit[tr][j] = pending_lc_exit[tr].get(j, 0) + 1
                                lc_defers += 1
                            else:
                                px_o = float(df_open_tr[t, j])
                                pos = tranche_pos[tr].pop(j)
                                notional = pos["shares"] * px_o
                                cr = _cost_rate(notional, j, t_sig)
                                proceeds = notional * (1.0 - cr)
                                tranche_cash[tr] += proceeds
                                total_to += notional
                                if record_trades:
                                    trade_log.append({
                                        "entity_id": entities[j],
                                        "archetype_id": str(ent_arch_arr[j]),
                                        "sub_industry": str(ent_sub_arr[j]),
                                        "entry_t": pos["entry_t"],
                                        "exit_t": t,
                                        "net_ret": (proceeds / (pos["shares"] * pos["entry_cost_px"])) - 1.0,
                                        "within_z": pos["entry_within_z"],
                                        "overlay_flag": pos["entry_overlay"],
                                        "delisted": False,
                                    })

                    # Step B: Drift cap (>25% weight trimmed to 20%)
                    for j, pos in list(tranche_pos[tr].items()):
                        px_o = float(df_open_tr[t, j]) if np.isfinite(df_open_tr[t, j]) else pos["entry_cost_px"]
                        w_cur = (pos["shares"] * px_o) / max(t_nav, 1.0)
                        if w_cur > 0.25 and traded[t, j] and lc_arr[t, j] == 0:
                            excess_val = pos["shares"] * px_o - 0.20 * t_nav
                            sh_sell = excess_val / px_o
                            pos["shares"] -= sh_sell
                            cr = _cost_rate(excess_val, j, t_sig)
                            tranche_cash[tr] += excess_val * (1.0 - cr)
                            total_to += excess_val

                    # Step C: Fill vacant slots (up to 12) from target_top
                    # Note: if S1 has <12 candidates, stay underweight (8.33% max per slot, uninvested in T-Bills)
                    slot_budget = (t_nav / 12.0)
                    for j_int in target_top:
                        j = int(j_int)
                        if len(tranche_pos[tr]) >= 12:
                            break
                        if j in tranche_pos[tr]:
                            continue
                        if not traded[t, j]:
                            continue
                        if uc_arr[t, j] == 1:
                            uc_skips += 1
                            continue
                        px_o = float(df_open_tr[t, j])
                        if not np.isfinite(px_o) or px_o <= 0:
                            continue
                        adv_rs = float(med_turn20[t_sig, j]) * 1e7 if np.isfinite(med_turn20[t_sig, j]) else 2e7
                        adv_cap = 0.05 * adv_rs / n_tranches
                        want = min(slot_budget, tranche_cash[tr] / 1.01, adv_cap)
                        if want < 5000.0:
                            continue
                        cr = _cost_rate(want, j, t_sig)
                        gross_spend = want / (1.0 + cr)
                        tranche_cash[tr] -= want
                        total_to += gross_spend
                        sh = gross_spend / px_o
                        # Track causal within-archetype z & overlay flag at entry for B1 trade-log analysis
                        wz = float(within_mom_daily[t_sig, j]) if np.isfinite(within_mom_daily[t_sig, j]) else np.nan
                        c_idx_pos = np.where(cand_idx == j)[0]
                        ov_val = float(overlay_vals[c_idx_pos[0]]) if len(c_idx_pos) > 0 else 0.0
                        tranche_pos[tr][j] = {
                            "shares": sh,
                            "entry_cost_px": px_o * (1.0 + cr),
                            "entry_t": t,
                            "entry_within_z": wz,
                            "entry_overlay": ov_val,
                        }

        # End-of-day MTM Valuation across all 4 tranches
        day_nav = 0.0
        for tr in range(n_tranches):
            day_nav += tranche_cash[tr]
            for j, pos in tranche_pos[tr].items():
                px_c = float(df_tr[t, j]) if np.isfinite(df_tr[t, j]) else pos["entry_cost_px"]
                day_nav += pos["shares"] * px_c
        nav_curve[day_k] = day_nav

    # Close out record_trades MTM for open positions on final lockbox date (if record_trades)
    if record_trades:
        t_end = T - 1
        for tr in range(n_tranches):
            for j, pos in tranche_pos[tr].items():
                px_c = float(df_tr[t_end, j]) if np.isfinite(df_tr[t_end, j]) else pos["entry_cost_px"]
                trade_log.append({
                    "entity_id": entities[j],
                    "archetype_id": str(ent_arch_arr[j]),
                    "sub_industry": str(ent_sub_arr[j]),
                    "entry_t": pos["entry_t"],
                    "exit_t": t_end,
                    "net_ret": (px_c / pos["entry_cost_px"]) - 1.0,
                    "within_z": pos["entry_within_z"],
                    "overlay_flag": pos["entry_overlay"],
                    "delisted": False,
                })

    return nav_curve, total_to, trade_log, uc_skips, lc_defers


def simulate_optcomp_v22(
    sim_start_t: int,
    T: int,
    N: int,
    df_tr: np.ndarray,
    df_open_tr: np.ndarray,
    raw_close: np.ndarray,
    med_turn20: np.ndarray,
    traded: np.ndarray,
    uc_arr: np.ndarray,
    lc_arr: np.ndarray,
    elig_base_daily: np.ndarray,
    comprs_daily: np.ndarray,
    rs6m_daily: np.ndarray,
    dma50_daily: np.ndarray,
    breadth_daily: np.ndarray,
    macro_df: pd.DataFrame,
    ent_last_t: np.ndarray,
) -> Tuple[np.ndarray, float, int, int]:
    """Faithful OptComp V2.2 simulator matching dna3_current_portfolio.py (MA50/trailing stops, breadth>=30, RS_6M fill)."""
    n_sim = T - sim_start_t
    cash = INIT_CAPITAL
    pos: Dict[int, Dict[str, Any]] = {}
    pending_lc: Dict[int, int] = {}
    cooldown_until: Dict[int, int] = {}
    nav_curve = np.zeros(n_sim, dtype=np.float64)
    nav_curve[0] = INIT_CAPITAL
    total_to = 0.0
    uc_skips = 0
    lc_defers = 0
    days_since_rebal = 999

    regime_cfg = {
        "BULL": (0.17, 1.0, 0.15, 13, True),
        "CAUTION": (0.17, 1.2, 0.12, 13, True),
        "BEAR": (0.22, 1.5, 0.08, 21, True),
        "CRISIS": (0.22, 2.0, 0.06, 999, False),
    }

    for day_k in range(n_sim):
        t = sim_start_t + day_k
        if day_k > 0:
            t_sig = t - 1
            cash *= (1.0 + TBILL_DAILY)
            m_sig = macro_df.iloc[t_sig]
            reg = optcomp_regime_on_day(m_sig)
            min_crs, min_liq, trail_pct, reb_freq, allow_new = regime_cfg[reg]
            n50_dd = (m_sig["n50_close"] / m_sig["n50_high252"] - 1.0) if (np.isfinite(m_sig["n50_high252"]) and m_sig["n50_high252"] > 0) else 0.0
            cb_active = n50_dd <= -0.25
            days_since_rebal += 1

            # Permanent delistings
            for j in list(pos.keys()):
                if ent_last_t[j] < t and t < T - 1:
                    px_del = float(df_tr[ent_last_t[j], j]) if np.isfinite(df_tr[ent_last_t[j], j]) else pos[j]["entry_cost_px"]
                    cash += pos.pop(j)["shares"] * px_del * 0.70
                    pending_lc.pop(j, None)

            # Daily Exits: Trend Break (< MA50) OR Regime Trailing Stop
            for j, p in pos.items():
                px_sig = float(df_tr[t_sig, j]) if np.isfinite(df_tr[t_sig, j]) else p["peak_px"]
                ma50_sig = float(dma50_daily[t_sig, j]) if np.isfinite(dma50_daily[t_sig, j]) else 0.0
                p["peak_px"] = max(p["peak_px"], px_sig)
                if px_sig < ma50_sig:
                    pending_lc.setdefault(j, 0)
                elif px_sig < p["peak_px"] * (1.0 - trail_pct):
                    pending_lc.setdefault(j, 0)
                    cooldown_until[j] = t_sig + reb_freq

            # Scheduled rebalance check (no rank-drop exits, breadth >= 30%, sorted by RS_6M desc)
            do_rebal = (reb_freq < 999) and (days_since_rebal >= reb_freq)
            top15 = np.array([], dtype=int)
            if do_rebal:
                days_since_rebal = 0
                if (not cb_active) and allow_new and (breadth_daily[t_sig] >= 30.0):
                    c_mask = (
                        elig_base_daily[t_sig]
                        & traded[t_sig]
                        & (med_turn20[t_sig] >= min_liq)
                        & (df_tr[t_sig] > dma50_daily[t_sig])
                        & (comprs_daily[t_sig] >= min_crs)
                        & np.isfinite(rs6m_daily[t_sig])
                    )
                    pool = np.where(c_mask)[0]
                    pool = np.array([j for j in pool if cooldown_until.get(int(j), -1) <= t_sig], dtype=int)
                    if len(pool) > 0:
                        top15 = pool[np.argsort(rs6m_daily[t_sig, pool])[::-1]]

            # Execute exits at Open
            for j in list(pending_lc.keys()):
                if j not in pos:
                    pending_lc.pop(j, None)
                    continue
                if not traded[t, j]:
                    continue
                age = pending_lc[j]
                if lc_arr[t, j] == 1 and age < 2:
                    pending_lc[j] = age + 1
                    lc_defers += 1
                else:
                    px_o = float(df_open_tr[t, j])
                    p = pos.pop(j)
                    pending_lc.pop(j, None)
                    notional = p["shares"] * px_o
                    extra = min(age * 75.0, 150.0)
                    adv_rs = max(float(med_turn20[t_sig, j]) * 1e7, 1e7) if np.isfinite(med_turn20[t_sig, j]) else 1e7
                    slip = min(0.5 * (notional / (0.05 * adv_rs)) * 0.0040, 0.0050)
                    cr = 0.0050 + slip + extra / 10000.0
                    cash += notional * (1.0 - cr)
                    total_to += notional

            # Execute entries if do_rebal
            if len(top15) > 0:
                cur_nav = cash + sum(p["shares"] * (float(df_open_tr[t, j]) if np.isfinite(df_open_tr[t, j]) else p["entry_cost_px"]) for j, p in pos.items())
                slot_val = cur_nav / 15.0
                for j_int in top15:
                    j = int(j_int)
                    if len(pos) >= 15:
                        break
                    if j in pos or not traded[t, j]:
                        continue
                    if uc_arr[t, j] == 1:
                        uc_skips += 1
                        continue
                    px_o = float(df_open_tr[t, j])
                    if not np.isfinite(px_o) or px_o <= 0:
                        continue
                    adv_rs = float(med_turn20[t_sig, j]) * 1e7 if np.isfinite(med_turn20[t_sig, j]) else 1e7
                    want = min(slot_val, cash / 1.01, 0.05 * adv_rs)
                    if want < 5000.0:
                        continue
                    slip = min(0.5 * (want / (0.05 * max(adv_rs, 1e7))) * 0.0040, 0.0050)
                    cr = 0.0050 + slip
                    gross = want / (1.0 + cr)
                    cash -= want
                    total_to += gross
                    pos[j] = {"shares": gross / px_o, "entry_cost_px": px_o * (1.0 + cr), "peak_px": px_o}

        nav_curve[day_k] = cash + sum(p["shares"] * (float(df_tr[t, j]) if np.isfinite(df_tr[t, j]) else p["entry_cost_px"]) for j, p in pos.items())

    return nav_curve, total_to, uc_skips, lc_defers


# ---------------------------------------------------------------------------
# Main Phase 4 Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    print("[1/7] Loading full PIT store (2016-2026) & frozen Phase 3 artifacts...")
    with open(os.path.join(PIT_DIR, "frozen_phase3_survivors.json"), "r", encoding="utf-8") as fh:
        ph3 = json.load(fh)
    print(f"    Loaded PHASE3_HASH = {ph3['phase3_hash']} (strict Tier-1 survivors = {ph3['tier1_strict_survivor_count']})")

    px = pd.read_parquet(os.path.join(PIT_DIR, "pit_prices_2016_2026.parquet"))
    px["date"] = pd.to_datetime(px["date"])
    ix = pd.read_parquet(os.path.join(PIT_DIR, "pit_indices_2016_2026.parquet"))
    ix["date"] = pd.to_datetime(ix["date"])
    macro = pd.read_parquet(os.path.join(PIT_DIR, "pit_macro_daily_2016_2026.parquet"))
    macro["date"] = pd.to_datetime(macro["date"])
    tax = pd.read_parquet(os.path.join(PIT_DIR, "pit_taxonomy.parquet"))
    arch_df = pd.read_parquet(os.path.join(PIT_DIR, "frozen_archetypes_2016_2023.parquet"))
    tax["sub_industry"] = tax["sub_industry"].replace(SUB_ALIAS)
    ent_arch = tax[["entity_id", "sub_industry"]].merge(arch_df[["sub_industry", "archetype_id"]], on="sub_industry", how="left")
    ent_arch["archetype_id"] = ent_arch["archetype_id"].fillna("A0_Unclassified")
    ent_arch["sub_industry"] = ent_arch["sub_industry"].fillna("Unclassified (Historical)")

    px_op = px[px["is_operating_equity"]].sort_values(["date", "entity_id"]).copy()
    dates = pd.DatetimeIndex(sorted(px_op["date"].unique()))
    entities = sorted(px_op["entity_id"].unique())
    ent_to_idx = {e: i for i, e in enumerate(entities)}
    T, N = len(dates), len(entities)
    sub_map = dict(zip(ent_arch["entity_id"], ent_arch["sub_industry"]))
    arch_map = dict(zip(ent_arch["entity_id"], ent_arch["archetype_id"]))
    ent_sub_arr = np.array([sub_map.get(e, "Unclassified (Historical)") for e in entities], dtype=object)
    ent_arch_arr = np.array([arch_map.get(e, "A0_Unclassified") for e in entities], dtype=object)

    date_to_t = {d: i for i, d in enumerate(dates)}
    last_date_per_ent = px_op.groupby("entity_id")["date"].max()
    ent_last_t = np.array([date_to_t.get(last_date_per_ent.get(e, dates[0]), 0) for e in entities], dtype=np.int32)
    print(f"    Full daily panel: T={T} ({dates[0].date()}..{dates[-1].date()}), N={N}")

    d_idx = px_op["date"].map(date_to_t).to_numpy(dtype=np.int32)
    e_idx = px_op["entity_id"].map(ent_to_idx).to_numpy(dtype=np.int32)

    adj_tr = np.full((T, N), np.nan)
    adj_pr = np.full((T, N), np.nan)
    adj_tr_open = np.full((T, N), np.nan)
    raw_close = np.full((T, N), np.nan)
    med_turn20 = np.full((T, N), np.nan)
    vol_arr = np.zeros((T, N))
    ret_tr = np.full((T, N), np.nan)
    clv_arr = np.full((T, N), np.nan)
    traded = np.zeros((T, N), dtype=bool)
    is_eq_arr = np.zeros((T, N), dtype=bool)
    is_t2t_arr = np.zeros((T, N), dtype=bool)
    uc_arr = np.zeros((T, N), dtype=np.int8)
    lc_arr = np.zeros((T, N), dtype=np.int8)

    c_v = px_op["close"].to_numpy(dtype=np.float64)
    o_v = px_op["open"].to_numpy(dtype=np.float64)
    h_v = px_op["high"].to_numpy(dtype=np.float64)
    l_v = px_op["low"].to_numpy(dtype=np.float64)
    tr_v = px_op["adj_tr_close"].to_numpy(dtype=np.float64)
    pr_v = px_op["adj_pr_close"].to_numpy(dtype=np.float64)
    rat = np.divide(tr_v, c_v, out=np.full_like(c_v, np.nan), where=np.isfinite(c_v) & (c_v > 0))
    open_tr_v = np.where(np.isfinite(o_v) & (o_v > 0), o_v * rat, tr_v)
    hl = h_v - l_v
    clv_v = np.clip(np.divide(2.0 * c_v - h_v - l_v, hl, out=np.zeros_like(c_v), where=np.isfinite(hl) & (hl > 1e-8)), -1.0, 1.0)

    adj_tr[d_idx, e_idx] = tr_v
    adj_pr[d_idx, e_idx] = pr_v
    adj_tr_open[d_idx, e_idx] = open_tr_v
    raw_close[d_idx, e_idx] = c_v
    med_turn20[d_idx, e_idx] = px_op["med_turn_20d_cr"].to_numpy(dtype=np.float64)
    vol_arr[d_idx, e_idx] = px_op["volume"].fillna(0).to_numpy(dtype=np.float64)
    ret_tr[d_idx, e_idx] = px_op["ret_tr"].to_numpy(dtype=np.float64)
    clv_arr[d_idx, e_idx] = clv_v
    traded[d_idx, e_idx] = True
    is_eq_arr[d_idx, e_idx] = px_op["is_eq"].to_numpy(dtype=bool)
    is_t2t_arr[d_idx, e_idx] = px_op["is_t2t"].to_numpy(dtype=bool)
    uc_arr[d_idx, e_idx] = px_op["inferred_uc"].to_numpy(dtype=np.int8)
    lc_arr[d_idx, e_idx] = px_op["inferred_lc"].to_numpy(dtype=np.int8)

    df_tr = pd.DataFrame(adj_tr).ffill().to_numpy(dtype=np.float64, copy=True)
    df_pr = pd.DataFrame(adj_pr).ffill().to_numpy(dtype=np.float64, copy=True)
    df_open_tr = pd.DataFrame(adj_tr_open).ffill().to_numpy(dtype=np.float64, copy=True)
    for j in range(N):
        lt = ent_last_t[j]
        if lt + 1 < T:
            df_tr[lt + 1 :, j] = np.nan
            df_pr[lt + 1 :, j] = np.nan
            df_open_tr[lt + 1 :, j] = np.nan

    n500_df = ix[ix["index"] == "Nifty 500"].sort_values("date").set_index("date").reindex(dates)
    n500_tr_idx = np.cumprod(1.0 + n500_df["est_tri_ret"].fillna(0.0).to_numpy(dtype=np.float64))
    n500_tr_open = n500_tr_idx * (n500_df["open"] / n500_df["close"]).fillna(1.0).to_numpy(dtype=np.float64)
    macro_df = build_causal_macro_states(dates, ix, macro)

    # Find lockbox boundary index
    lb_start_t = int(np.searchsorted(dates, LOCKBOX_START))
    print(f"    Lockbox window: {dates[lb_start_t].date()}..{dates[-1].date()} ({T - lb_start_t} sessions)")

    # -----------------------------------------------------------------------
    # [2/7] Daily Signal Precompute for Lockbox Portfolio Simulations (from lb_start_t - 5 to T - 1)
    # -----------------------------------------------------------------------
    print("[2/7] Computing causal daily signals across Lockbox window (for B1, B2, S1, S2, S3)...")
    v3_score_daily = np.full((T, N), np.nan)
    within_mom_daily = np.full((T, N), np.nan)
    comprs_daily = np.full((T, N), np.nan)
    rs6m_daily = np.full((T, N), np.nan)
    dma50_daily = np.full((T, N), np.nan)
    breadth_daily = np.full(T, 50.0)
    elig_v3_daily = np.zeros((T, N), dtype=bool)
    elig_b2_daily = np.zeros((T, N), dtype=bool)

    lock_any = ((uc_arr == 1) | (lc_arr == 1)).astype(np.float32)
    archetypes5 = ["A1_BFSI_Credit", "A2_Commodities_Deep_Cyclicals", "A3_Capex_Infra_Discretionary", "A4_Export_Tech_Healthcare", "A5_Domestic_Staples_Telecom"]
    arch_idx_lists = {a: np.where(ent_arch_arr == a)[0] for a in archetypes5}

    for t in range(max(260, lb_start_t - 5), T):
        r63 = ret_tr[t - 62 : t + 1, :]
        n_ok = np.sum(np.isfinite(r63), axis=0)
        vol63 = np.nanstd(r63, axis=0) * math.sqrt(252.0)
        lock63 = np.nanmean(lock_any[t - 62 : t + 1, :], axis=0)

        r_a, r_b = r63[:-1, :], r63[1:, :]
        both = np.isfinite(r_a) & np.isfinite(r_b)
        cnt_ab = np.sum(both, axis=0)
        ra0 = np.where(both, r_a, 0.0)
        rb0 = np.where(both, r_b, 0.0)
        ma = np.sum(ra0, axis=0) / np.maximum(cnt_ab, 1)
        mb = np.sum(rb0, axis=0) / np.maximum(cnt_ab, 1)
        da = np.where(both, ra0 - ma[None, :], 0.0)
        db = np.where(both, rb0 - mb[None, :], 0.0)
        den = np.sqrt(np.sum(da * da, axis=0) * np.sum(db * db, axis=0))
        rho1 = np.where((cnt_ab >= 20) & (den > 1e-12), np.sum(da * db, axis=0) / np.maximum(den, 1e-12), 0.0)

        tr_ok = (df_tr[t, :] > 0) & (df_tr[t - 252, :] > 0)
        base_ok = traded[t, :] & is_eq_arr[t, :] & (~is_t2t_arr[t, :]) & (raw_close[t, :] >= 20.0) & (n_ok >= 40) & (vol63 >= 0.12) & (lock63 <= 0.10) & (rho1 <= 0.35) & tr_ok
        elig_b2_daily[t, :] = base_ok

        # V3-Lean also enforces >= 2 Cr/d and Close > DMA100
        dma100 = np.nanmean(df_tr[t - 99 : t + 1, :], axis=0)
        dma50 = np.nanmean(df_tr[t - 49 : t + 1, :], axis=0)
        dma50_daily[t, :] = dma50
        br_m = traded[t, :] & (df_tr[t, :] > 0) & np.isfinite(dma50)
        if br_m.sum() > 0:
            breadth_daily[t] = float(np.mean(df_tr[t, br_m] > dma50[br_m]) * 100.0)

        el_v3 = base_ok & (med_turn20[t, :] >= 2.0) & (df_tr[t, :] > dma100)
        elig_v3_daily[t, :] = el_v3

        # Raw momentum + FIP
        r12_10 = df_tr[t - 10, :] / df_tr[t - 252, :] - 1.0
        fip_w = ret_tr[t - 130 : t - 4, :]
        f_cnt = np.sum(np.isfinite(fip_w), axis=0)
        pos_d = np.sum(fip_w > 0, axis=0) / np.maximum(f_cnt, 1)
        pos_only = np.where(fip_w > 0, fip_w, 0.0)
        s_pos = np.sum(pos_only, axis=0)
        t3 = np.sum(np.sort(pos_only, axis=0)[-3:, :], axis=0)
        t3_sh = np.where(s_pos > 1e-8, t3 / np.maximum(s_pos, 1e-8), 1.0)

        valid_sc = el_v3 & (f_cnt >= 60) & np.isfinite(r12_10)
        if valid_sc.sum() >= 8:
            z12 = gaussian_rank_z(np.where(valid_sc, r12_10, np.nan))
            zp = gaussian_rank_z(np.where(valid_sc, pos_d, np.nan))
            zt = gaussian_rank_z(np.where(valid_sc, t3_sh, np.nan))
            zf = gaussian_rank_z(np.where(valid_sc, zp - zt, np.nan))
            v3_score_daily[t, :] = np.where(valid_sc, 0.5 * z12 + 0.5 * zf, np.nan)

        # Within-Archetype momentum_leader (over all base_ok & med_turn >= 2)
        el_gen = base_ok & (med_turn20[t, :] >= 2.0) & (f_cnt >= 60) & np.isfinite(r12_10)
        for a, a_idx in arch_idx_lists.items():
            bm = el_gen[a_idx]
            if bm.sum() >= 8:
                z12a = gaussian_rank_z(np.where(bm, r12_10[a_idx], np.nan))
                zpa = gaussian_rank_z(np.where(bm, pos_d[a_idx], np.nan))
                zta = gaussian_rank_z(np.where(bm, t3_sh[a_idx], np.nan))
                zfa = gaussian_rank_z(np.where(bm, zpa - zta, np.nan))
                within_mom_daily[t, a_idx] = np.where(bm, 0.5 * z12a + 0.5 * zfa, np.nan)

        # OptComp CompRS & 6M RS
        r5 = df_tr[t, :] / df_tr[t - 5, :] - 1.0
        r21 = df_tr[t, :] / df_tr[t - 21, :] - 1.0
        r63_p = df_tr[t, :] / df_tr[t - 63, :] - 1.0
        r126_p = df_tr[t, :] / df_tr[t - 126, :] - 1.0
        nr5 = n500_tr_idx[t] / n500_tr_idx[t - 5] - 1.0
        nr21 = n500_tr_idx[t] / n500_tr_idx[t - 21] - 1.0
        nr63 = n500_tr_idx[t] / n500_tr_idx[t - 63] - 1.0
        nr126 = n500_tr_idx[t] / n500_tr_idx[t - 126] - 1.0
        comprs_daily[t, :] = 0.10 * (r5 - nr5) + 0.50 * (r21 - nr21) + 0.40 * (r63_p - nr63)
        rs6m_daily[t, :] = r126_p - nr126

    # -----------------------------------------------------------------------
    # [3/7] Head-to-Head Lockbox Portfolio Simulations (2024-01-01..2026-12-02)
    # -----------------------------------------------------------------------
    print("[3/7] Running Single-Shot Lockbox NSE Simulations: B1, B2, S1, S2, S3...")
    lb_dates = dates[lb_start_t:]
    n500_lb_nav = INIT_CAPITAL * (n500_tr_idx[lb_start_t:] / n500_tr_idx[lb_start_t])

    sim_results: Dict[str, Any] = {}
    nav_curves: Dict[str, np.ndarray] = {}
    b1_trades: List[Dict[str, Any]] = []

    for mode, label in [
        ("B1", "Frozen V3-Lean Baseline (4-tranche x 12)"),
        ("S1", "Phase 3 Tier-2 Playbook Standalone"),
        ("S2", "Industry-Neutral V3-Lean (Max 3/Archetype)"),
        ("S3", "V3-Lean + Phase 3 Archetype/Cycle Overlay"),
    ]:
        nav, to_val, tlog, uc_s, lc_d = simulate_tranche_system(
            mode, lb_start_t, T, N, df_tr, df_open_tr, raw_close, med_turn20, traded, uc_arr, lc_arr,
            elig_v3_daily, v3_score_daily, within_mom_daily, ent_arch_arr, ent_sub_arr, macro_df, ent_last_t, entities,
            record_trades=(mode == "B1"),
        )
        if mode == "B1":
            b1_trades = tlog
        st = compute_portfolio_stats(nav, lb_dates, n500_lb_nav, to_val)
        st["label"] = label
        st["uc_entry_skips"] = uc_s
        st["lc_exit_defers"] = lc_d
        sim_results[mode] = st
        nav_curves[mode] = nav

    b2_nav, b2_to, b2_uc, b2_lc = simulate_optcomp_v22(
        lb_start_t, T, N, df_tr, df_open_tr, raw_close, med_turn20, traded, uc_arr, lc_arr,
        elig_b2_daily, comprs_daily, rs6m_daily, dma50_daily, breadth_daily, macro_df, ent_last_t,
    )
    b2_st = compute_portfolio_stats(b2_nav, lb_dates, n500_lb_nav, b2_to)
    b2_st["label"] = "OptComp V2.2 Causal (15 slots, trailing stops)"
    b2_st["uc_entry_skips"] = b2_uc
    b2_st["lc_exit_defers"] = b2_lc
    sim_results["B2"] = b2_st
    nav_curves["B2"] = b2_nav
    sim_results["Nifty500_TRI"] = compute_portfolio_stats(n500_lb_nav, lb_dates, n500_lb_nav, 0.0)

    # Evaluate Direct B1 Trade-Log Overlay
    tlog_df = pd.DataFrame(b1_trades)
    tlog_valid = tlog_df.dropna(subset=["within_z", "net_ret"]).copy()
    if len(tlog_valid) >= 20:
        tl_rho, tl_p = spearmanr(tlog_valid["within_z"], tlog_valid["net_ret"])
        med_wz = float(tlog_valid["within_z"].median())
        top_half = tlog_valid[tlog_valid["within_z"] >= med_wz]["net_ret"]
        bot_half = tlog_valid[tlog_valid["within_z"] < med_wz]["net_ret"]
        fav_tr = tlog_df[tlog_df["overlay_flag"] > 0]["net_ret"]
        neu_tr = tlog_df[tlog_df["overlay_flag"] == 0]["net_ret"]
        dis_tr = tlog_df[tlog_df["overlay_flag"] < 0]["net_ret"]
        trade_overlay_stats = {
            "n_b1_trades": int(len(tlog_df)),
            "within_z_rank_ic": round(float(tl_rho), 4),
            "within_z_p": round(float(tl_p), 5),
            "top_half_mean_ret_pct": round(float(top_half.mean() * 100.0), 2),
            "bot_half_mean_ret_pct": round(float(bot_half.mean() * 100.0), 2),
            "top_minus_bot_bps": round(float((top_half.mean() - bot_half.mean()) * 10000.0), 1),
            "favored_overlay_n": int(len(fav_tr)),
            "favored_overlay_mean_pct": round(float(fav_tr.mean() * 100.0), 2) if len(fav_tr) else None,
            "neutral_overlay_n": int(len(neu_tr)),
            "neutral_overlay_mean_pct": round(float(neu_tr.mean() * 100.0), 2) if len(neu_tr) else None,
            "disfavored_overlay_n": int(len(dis_tr)),
            "disfavored_overlay_mean_pct": round(float(dis_tr.mean() * 100.0), 2) if len(dis_tr) else None,
        }
    else:
        trade_overlay_stats = {"n_b1_trades": int(len(tlog_df))}

    # -----------------------------------------------------------------------
    # [4/7] Monthly Panel (2017-01..2026-11) for Prior Scorecard & 1,000x Placebo
    # -----------------------------------------------------------------------
    print("[4/7] Building unified monthly cross-sections (IS 2017-2023 + Lockbox 2024-2026) for Prior Scorecard...")
    ym_series = pd.Series(dates).dt.to_period("M")
    month_last_t = ym_series.groupby(ym_series).apply(lambda s: int(s.index.max())).to_dict()
    all_rebal_yms = [p for p in pd.period_range("2017-01", "2026-11", freq="M") if p in month_last_t and (p + 1) in month_last_t]
    M_all = len(all_rebal_yms)
    is_month_mask = np.array([p <= pd.Period("2023-11", freq="M") for p in all_rebal_yms], dtype=bool)
    lb_month_mask = np.array([p >= pd.Period("2023-12", freq="M") for p in all_rebal_yms], dtype=bool)
    # Lockbox monthly forward returns strictly from 2024-01 onwards (2023-12-29 close -> 2024-01-01 Open -> 2024-02-01 Open; or start at 2024-01)
    lb_strict_mask = np.array([p >= pd.Period("2024-01", freq="M") for p in all_rebal_yms], dtype=bool)

    elig_m = np.zeros((M_all, N), dtype=bool)
    fwd_m = np.full((M_all, N), np.nan)
    n500_m = np.zeros(M_all)
    raw_r12 = np.full((M_all, N), np.nan)
    raw_pos = np.full((M_all, N), np.nan)
    raw_t3 = np.full((M_all, N), np.nan)
    raw_r63_5 = np.full((M_all, N), np.nan)
    gate_lag = np.zeros((M_all, N), dtype=bool)
    raw_vclv = np.full((M_all, N), np.nan)
    raw_rsacc = np.full((M_all, N), np.nan)
    gate_ias = np.zeros((M_all, N), dtype=bool)
    m_rows = []

    for mi, ym in enumerate(all_rebal_yms):
        t = month_last_t[ym]
        t_next = month_last_t[ym + 1]
        t_en = min(t + 1, T - 1)
        t_ex = min(t_next + 1, T - 1)
        m_rows.append({
            "ym": str(ym),
            "rate_cycle": str(macro_df["rate_cycle"].iloc[t]),
            "commodity_cycle": str(macro_df["commodity_cycle"].iloc[t]),
            "fx_cycle": str(macro_df["fx_cycle"].iloc[t]),
            "macro_risk_cycle": str(macro_df["macro_risk_cycle"].iloc[t]),
        })
        n500_m[mi] = float(n500_tr_open[t_ex] / n500_tr_open[t_en] - 1.0)
        # Compute monthly causal eligibility directly at t across ALL IS (2017-2023) & Lockbox (2024-2026) months
        r63_m = ret_tr[max(0, t - 62) : t + 1, :]
        n_ok_m = np.sum(np.isfinite(r63_m), axis=0)
        vol63_m = np.nanstd(r63_m, axis=0) * math.sqrt(252.0)
        lock63_m = np.nanmean(lock_any[max(0, t - 62) : t + 1, :], axis=0)
        ra_m, rb_m = r63_m[:-1, :], r63_m[1:, :]
        b_m = np.isfinite(ra_m) & np.isfinite(rb_m)
        cab_m = np.sum(b_m, axis=0)
        ra0_m, rb0_m = np.where(b_m, ra_m, 0.0), np.where(b_m, rb_m, 0.0)
        ma_m, mb_m = np.sum(ra0_m, axis=0) / np.maximum(cab_m, 1), np.sum(rb0_m, axis=0) / np.maximum(cab_m, 1)
        da_m, db_m = np.where(b_m, ra0_m - ma_m[None, :], 0.0), np.where(b_m, rb0_m - mb_m[None, :], 0.0)
        den_m = np.sqrt(np.sum(da_m * da_m, axis=0) * np.sum(db_m * db_m, axis=0))
        rho1_m = np.where((cab_m >= 20) & (den_m > 1e-12), np.sum(da_m * db_m, axis=0) / np.maximum(den_m, 1e-12), 0.0)
        tr_ok_m = (df_tr[t, :] > 0) & (df_tr[max(0, t - 252), :] > 0)
        el = (
            traded[t, :]
            & traded[t_en, :]
            & is_eq_arr[t, :]
            & (~is_t2t_arr[t, :])
            & (raw_close[t, :] >= 20.0)
            & (med_turn20[t, :] >= 2.0)
            & (n_ok_m >= 40)
            & (vol63_m >= 0.12)
            & (lock63_m <= 0.10)
            & (rho1_m <= 0.35)
            & tr_ok_m
        )
        elig_m[mi] = el

        open_en = adj_tr_open[t_en]
        open_ex = df_open_tr[t_ex]
        f_r = np.full(N, np.nan)
        ok_en = el & np.isfinite(open_en) & (open_en > 0)
        ok_ex = ok_en & np.isfinite(open_ex) & (open_ex > 0)
        f_r[ok_ex] = open_ex[ok_ex] / open_en[ok_ex] - 1.0
        for j in np.where(ok_en & (~ok_ex))[0]:
            lt = ent_last_t[j]
            if lt > t_en and np.isfinite(df_tr[lt, j]):
                rl = df_tr[lt, j] / open_en[j] - 1.0
                if lt < t_ex and lt < T - 15:
                    rl = (1.0 + rl) * 0.70 - 1.0
                f_r[j] = rl
            else:
                f_r[j] = -0.30
        fwd_m[mi] = np.clip(f_r, -0.90, 2.50)

        r12 = df_tr[t - 10] / df_tr[t - 252] - 1.0
        fw = ret_tr[t - 130 : t - 4, :]
        fc = np.sum(np.isfinite(fw), axis=0)
        pd_f = np.sum(fw > 0, axis=0) / np.maximum(fc, 1)
        po = np.where(fw > 0, fw, 0.0)
        sp_f = np.sum(po, axis=0)
        t3p = np.sum(np.sort(po, axis=0)[-3:, :], axis=0)
        raw_r12[mi] = np.where(fc >= 60, r12, np.nan)
        raw_pos[mi] = np.where(fc >= 60, pd_f, np.nan)
        raw_t3[mi] = np.where(fc >= 60, np.where(sp_f > 1e-8, t3p / np.maximum(sp_f, 1e-8), 1.0), np.nan)

        dma200 = np.nanmean(df_tr[t - 199 : t + 1, :], axis=0)
        raw_r63_5[mi] = df_tr[t - 5] / df_tr[t - 68] - 1.0
        gate_lag[mi] = el & (r12 > 0) & (df_tr[t] > dma200)

        h252 = np.nanmax(df_pr[t - 251 : t + 1, :], axis=0)
        off52 = np.where(h252 > 0, df_pr[t] / h252 - 1.0, 0.0)
        r21 = df_tr[t] / df_tr[t - 21] - 1.0
        r63_s = df_tr[t] / df_tr[t - 63] - 1.0
        nr21 = n500_tr_idx[t] / n500_tr_idx[t - 21] - 1.0
        nr63 = n500_tr_idx[t] / n500_tr_idx[t - 63] - 1.0
        rs21, rs63 = r21 - nr21, r63_s - nr63
        v20 = np.nanmean(vol_arr[t - 19 : t + 1, :], axis=0)
        v63 = np.nanmean(vol_arr[t - 62 : t + 1, :], axis=0)
        clv20 = np.nanmean(clv_arr[t - 19 : t + 1, :], axis=0)
        raw_vclv[mi] = np.log1p(np.where(v63 > 0, np.clip(v20 / v63, 0.1, 10.0), 1.0)) * np.nan_to_num(clv20, nan=0.0)
        raw_rsacc[mi] = rs21 - rs63
        gate_ias[mi] = el & (off52 <= -0.15) & (rs21 > -0.40)

    df_mall = pd.DataFrame(m_rows)

    # Helper to compute archetype stats over any month subset (IS or Lockbox)
    def eval_prior_window(arch_vec: np.ndarray, aid: str, st: str, cond: str, win_mask: np.ndarray) -> Dict[str, Any]:
        cm = eval_condition_mask(df_mall, cond) & win_mask
        am = (arch_vec == aid)
        if st == "timing_beta_leg":
            exs = []
            for mi in np.where(cm)[0]:
                mk = elig_m[mi] & am & np.isfinite(fwd_m[mi])
                if mk.sum() >= 5:
                    exs.append(float(np.mean(fwd_m[mi, mk]) - n500_m[mi]))
            arr = np.array(exs)
            mu, ts, pv = newey_west_mean_test(arr)
            return {"n_m": len(arr), "ic": np.nan, "net_ex_bps": mu * 10000.0 if np.isfinite(mu) else np.nan, "nw_t": ts, "p": pv, "inc_ic": np.nan}

        ics, exs, inc_ics = [], [], []
        prev_q5: set[int] = set()
        for mi in np.where(cm)[0]:
            if st == "momentum_leader":
                bm = elig_m[mi] & am & np.isfinite(fwd_m[mi]) & np.isfinite(raw_r12[mi])
                gm = elig_m[mi] & np.isfinite(fwd_m[mi]) & np.isfinite(raw_r12[mi])
                if bm.sum() < 8:
                    prev_q5 = set()
                    continue
                sc_b = 0.5 * gaussian_rank_z(np.where(bm, raw_r12[mi], np.nan)) + 0.5 * gaussian_rank_z(
                    gaussian_rank_z(np.where(bm, raw_pos[mi], np.nan)) - gaussian_rank_z(np.where(bm, raw_t3[mi], np.nan))
                )
                sc_g = 0.5 * gaussian_rank_z(np.where(gm, raw_r12[mi], np.nan)) + 0.5 * gaussian_rank_z(
                    gaussian_rank_z(np.where(gm, raw_pos[mi], np.nan)) - gaussian_rank_z(np.where(gm, raw_t3[mi], np.nan))
                )
            elif st == "laggard_catchup":
                bm = gate_lag[mi] & am & np.isfinite(fwd_m[mi])
                gm = gate_lag[mi] & np.isfinite(fwd_m[mi])
                if bm.sum() < 8:
                    prev_q5 = set()
                    continue
                sc_b = gaussian_rank_z(np.where(bm, -raw_r63_5[mi], np.nan))
                sc_g = gaussian_rank_z(np.where(gm, -raw_r63_5[mi], np.nan))
            else:
                bm = gate_ias[mi] & am & np.isfinite(fwd_m[mi])
                gm = gate_ias[mi] & np.isfinite(fwd_m[mi])
                if bm.sum() < 8:
                    prev_q5 = set()
                    continue
                sc_b = 0.5 * gaussian_rank_z(np.where(bm, raw_vclv[mi], np.nan)) + 0.5 * gaussian_rank_z(np.where(bm, raw_rsacc[mi], np.nan))
                sc_g = 0.5 * gaussian_rank_z(np.where(gm, raw_vclv[mi], np.nan)) + 0.5 * gaussian_rank_z(np.where(gm, raw_rsacc[mi], np.nan))

            idx = np.where(bm & np.isfinite(sc_b))[0]
            if len(idx) < 8:
                prev_q5 = set()
                continue
            rho_b, _ = spearmanr(sc_b[idx], fwd_m[mi, idx])
            rho_g, _ = spearmanr(sc_g[idx], fwd_m[mi, idx])
            if np.isfinite(rho_b):
                ics.append(float(rho_b))
                if np.isfinite(rho_g):
                    inc_ics.append(float(rho_b - rho_g))
            order = np.argsort(sc_b[idx])
            qn = max(2, len(idx) // 5)
            top_idx = idx[order[-qn:]]
            cur_q5 = set(int(j) for j in top_idx)
            to = 1.0 if not prev_q5 else 1.0 - len(cur_q5 & prev_q5) / max(len(cur_q5), 1)
            exs.append(float(np.mean(fwd_m[mi, top_idx]) - to * 0.0100 - np.mean(fwd_m[mi, idx])))
            prev_q5 = cur_q5

        ic_arr = np.array(ics)
        ex_arr = np.array(exs)
        mu_ic, t_ic, p_ic = newey_west_mean_test(ic_arr)
        mu_ex, _, _ = newey_west_mean_test(ex_arr)
        return {
            "n_m": len(ic_arr),
            "ic": mu_ic if np.isfinite(mu_ic) else np.nan,
            "net_ex_bps": mu_ex * 10000.0 if np.isfinite(mu_ex) else np.nan,
            "nw_t": t_ic,
            "p": p_ic,
            "inc_ic": float(np.mean(inc_ics)) if inc_ics else np.nan,
        }

    # -----------------------------------------------------------------------
    # [5/7] Score All 15 Pre-Registered Priors in Lockbox (2024-2026)
    # -----------------------------------------------------------------------
    print("[5/7] Scoring all 15 Pre-Registered Priors on untouched 2024-2026 Lockbox...")
    with open(os.path.join(PIT_DIR, "preregistered_priors_frozen.json"), "r", encoding="utf-8") as fh:
        priors = json.load(fh)["priors"]

    prior_cond_map = {
        "P_A1_01": "rate_cycle == EASING_STEEPENING AND macro_risk_cycle == RISK_ON_CALM",
        "P_A1_02": "rate_cycle == TIGHTENING_FLAT OR macro_risk_cycle == RISK_OFF_STRESS",
        "P_A1_03": "rate_cycle == EASING_STEEPENING AND macro_risk_cycle == RISK_ON_CALM",
        "P_A2_01": "commodity_cycle == COMMODITY_UPCYCLE",
        "P_A2_02": "commodity_cycle != COMMODITY_DOWNCYCLE",
        "P_A2_03": "commodity_cycle == COMMODITY_DOWNCYCLE",
        "P_A3_01": "commodity_cycle == COMMODITY_DOWNCYCLE AND macro_risk_cycle != RISK_OFF_STRESS",
        "P_A3_02": "macro_risk_cycle == NORMAL_EXPANSION OR RISK_ON_CALM",
        "P_A3_03": "macro_risk_cycle == RISK_OFF_STRESS",
        "P_A4_01": "fx_cycle == INR_DEPRECIATION OR macro_risk_cycle == RISK_OFF_STRESS",
        "P_A4_02": "ALL_REGIMES",
        "P_A4_03": "fx_cycle == INR_DEPRECIATION",
        "P_A5_01": "macro_risk_cycle == RISK_OFF_STRESS OR rate_cycle == TIGHTENING_FLAT",
        "P_A5_02": "macro_risk_cycle == RISK_ON_CALM AND commodity_cycle == COMMODITY_UPCYCLE",
        "P_A5_03": "ALL_REGIMES",
    }

    is_lookup = {r["prior_id"]: r for r in ph3["prior_is_results"]}
    scorecard_rows = []
    for p in priors:
        pid = p["prior_id"]
        ck = prior_cond_map[pid]
        exp_s = 1 if p["expected_sign"] == "+" else -1
        is_r = is_lookup[pid]
        lb_r = eval_prior_window(ent_arch_arr, p["archetype_id"], p["style"], ck, lb_strict_mask)
        lb_metric = lb_r["net_ex_bps"] if p["style"] == "timing_beta_leg" else lb_r["ic"]
        lb_match = bool(np.isfinite(lb_metric) and (lb_metric * exp_s > 0))
        if is_r["is_tier1_survivor"] and lb_match and lb_r["nw_t"] * exp_s >= 1.5:
            verdict = "CONFIRMED_BOTH"
        elif is_r["sign_match"] and (is_r["q_bh_fdr"] < 0.10) and lb_match and (lb_r["net_ex_bps"] > 0 if exp_s > 0 else True):
            verdict = "BORDERLINE_HELD_OOS"
        elif is_r["q_bh_fdr"] < 0.10 and not lb_match:
            verdict = "FAILED_OOS_LOCKBOX"
        else:
            verdict = "NOT_PROVEN"

        scorecard_rows.append({
            "prior_id": pid,
            "archetype_id": p["archetype_id"],
            "leg": p["leg"],
            "style": p["style"],
            "expected_sign": p["expected_sign"],
            "is_n_m": is_r["n_months"],
            "is_ic": is_r["mean_ic"],
            "is_net_ex_bps": is_r["mean_net_excess_bps"],
            "is_q_bh": is_r["q_bh_fdr"],
            "is_wf": is_r["wf_pos_splits"],
            "lb_n_m": lb_r["n_m"],
            "lb_ic": None if pd.isna(lb_r["ic"]) else round(lb_r["ic"], 4),
            "lb_net_ex_bps": None if pd.isna(lb_r["net_ex_bps"]) else round(lb_r["net_ex_bps"], 2),
            "lb_nw_t": round(lb_r["nw_t"], 3),
            "lb_inc_vs_global_ic": None if pd.isna(lb_r["inc_ic"]) else round(lb_r["inc_ic"], 4),
            "lb_sign_match": lb_match,
            "verdict": verdict,
        })
    sc_df = pd.DataFrame(scorecard_rows)
    sc_df.to_csv(os.path.join(PIT_DIR, "prior_scorecard_final.csv"), index=False)

    # Lockbox Global Baseline comparison + 1 justified Sub-Industry divergence (Consumer Durables momentum_leader)
    lb_global_mom = eval_prior_window(np.full(N, "GLOBAL_ALL", dtype=object), "GLOBAL_ALL", "momentum_leader", "ALL_REGIMES", lb_strict_mask)
    cd_mask_vec = np.where(ent_sub_arr == "Consumer Durables", "Consumer Durables", "OTHER")
    lb_cd = eval_prior_window(cd_mask_vec, "Consumer Durables", "momentum_leader", "ALL_REGIMES", lb_strict_mask)

    # -----------------------------------------------------------------------
    # [6/7] 1,000-Iteration Shuffled-Industry-Label Placebo Test
    # -----------------------------------------------------------------------
    print("[6/7] Running 1,000-iteration Shuffled-Industry-Label Placebo Test (IS & Lockbox)...")
    rng = np.random.default_rng(42)

    # Precompute global z-scores & within-real-archetype z-scores for fast vectorized permutation
    g_z_mat = np.full((M_all, N), np.nan)
    for mi in range(M_all):
        em = elig_m[mi] & np.isfinite(fwd_m[mi]) & np.isfinite(raw_r12[mi])
        if em.sum() >= 8:
            g_z_mat[mi] = 0.5 * gaussian_rank_z(np.where(em, raw_r12[mi], np.nan)) + 0.5 * gaussian_rank_z(
                gaussian_rank_z(np.where(em, raw_pos[mi], np.nan)) - gaussian_rank_z(np.where(em, raw_t3[mi], np.nan))
            )

    def _fast_rank_cont(vals: np.ndarray) -> np.ndarray:
        """Fast pure-NumPy 1-based rank for continuous float arrays (double argsort)."""
        nv = len(vals)
        order = np.argsort(vals, kind="quicksort")
        ranks = np.empty(nv, dtype=np.float64)
        ranks[order] = np.arange(1.0, nv + 1.0)
        return ranks

    def _fast_corr_cont(a: np.ndarray, b: np.ndarray) -> float:
        ra = _fast_rank_cont(a) - 0.5 * (len(a) + 1.0)
        rb = _fast_rank_cont(b) - 0.5 * (len(b) + 1.0)
        den = math.sqrt(float(np.dot(ra, ra) * np.dot(rb, rb)))
        return float(np.dot(ra, rb) / den) if den > 1e-12 else np.nan

    def _fast_gaussian_z_cont(vals: np.ndarray) -> np.ndarray:
        return ndtri(_fast_rank_cont(vals) / (len(vals) + 1.0))

    def _fast_gaussian_z_ties(vals: np.ndarray) -> np.ndarray:
        return ndtri(rankdata(vals, method="average") / (len(vals) + 1.0))

    # Pre-cache monthly eligible sets & single-pass IS+LB split in one loop!
    is_m_idx = set(int(i) for i in np.where(is_month_mask)[0])
    lb_m_idx = set(int(i) for i in np.where(lb_strict_mask)[0])
    all_eval_m = sorted(is_m_idx | lb_m_idx)
    el_per_m = {mi: (elig_m[mi] & np.isfinite(fwd_m[mi])) for mi in all_eval_m}
    el_sc_per_m = {mi: (el_per_m[mi] & np.isfinite(raw_r12[mi])) for mi in all_eval_m}

    cond_masks_single = [
        (df_mall["rate_cycle"] == "EASING_STEEPENING").to_numpy(),
        (df_mall["rate_cycle"] == "TIGHTENING_FLAT").to_numpy(),
        (df_mall["commodity_cycle"] == "COMMODITY_UPCYCLE").to_numpy(),
        (df_mall["commodity_cycle"] == "COMMODITY_DOWNCYCLE").to_numpy(),
        (df_mall["fx_cycle"] == "INR_DEPRECIATION").to_numpy(),
        (df_mall["macro_risk_cycle"] == "RISK_ON_CALM").to_numpy(),
        (df_mall["macro_risk_cycle"] == "RISK_OFF_STRESS").to_numpy(),
    ]
    is_m_arr = np.where(is_month_mask)[0]
    lb_m_arr = np.where(lb_strict_mask)[0]

    def _fast_dual_summary(arch_labels: np.ndarray) -> Tuple[float, float, float, float, float, float]:
        """Compute IS & Lockbox metrics simultaneously in one pass (2x faster + fast NumPy rank + ndtri)."""
        is_ics, is_incs, lb_ics, lb_incs = [], [], [], []
        arch_ew = np.full((len(archetypes5), M_all), np.nan)
        a_indices = [np.where(arch_labels == a)[0] for a in archetypes5]

        for mi in all_eval_m:
            fr = fwd_m[mi]
            el = el_per_m[mi]
            el_sc_m = el_sc_per_m[mi]
            gz = g_z_mat[mi]
            is_flag = mi in is_m_idx
            for ai, idx_a in enumerate(a_indices):
                el_a = idx_a[el[idx_a]]
                if len(el_a) >= 5:
                    arch_ew[ai, mi] = float(np.mean(fr[el_a]) - n500_m[mi])
                el_sc = idx_a[el_sc_m[idx_a]]
                if len(el_sc) >= 8:
                    z12 = _fast_gaussian_z_cont(raw_r12[mi, el_sc])
                    zf = _fast_gaussian_z_cont(_fast_gaussian_z_ties(raw_pos[mi, el_sc]) - _fast_gaussian_z_cont(raw_t3[mi, el_sc]))
                    sc_w = 0.5 * z12 + 0.5 * zf
                    fr_sub = fr[el_sc]
                    rho_w = _fast_corr_cont(sc_w, fr_sub)
                    rho_g = _fast_corr_cont(gz[el_sc], fr_sub)
                    if np.isfinite(rho_w):
                        if is_flag:
                            is_ics.append(rho_w)
                            if np.isfinite(rho_g):
                                is_incs.append(rho_w - rho_g)
                        else:
                            lb_ics.append(rho_w)
                            if np.isfinite(rho_g):
                                lb_incs.append(rho_w - rho_g)

        def _max_sr(m_arr: np.ndarray, full_mask: np.ndarray) -> float:
            msr = -9.9
            n_w = len(m_arr)
            for ai in range(len(archetypes5)):
                ew_w = arch_ew[ai, m_arr]
                for cm in cond_masks_single:
                    cw = cm[m_arr]
                    if cw.sum() >= 5:
                        act = np.where(cw & np.isfinite(ew_w), ew_w, 0.0)
                        sd = float(np.std(act, ddof=1)) if n_w > 2 else 1e-9
                        sr = float(np.mean(act) / max(sd, 1e-9) * math.sqrt(12.0))
                        if sr > msr:
                            msr = sr
            return msr

        return (
            float(np.mean(is_ics)),
            float(np.mean(is_incs)),
            _max_sr(is_m_arr, is_month_mask),
            float(np.mean(lb_ics)),
            float(np.mean(lb_incs)),
            _max_sr(lb_m_arr, lb_strict_mask),
        )

    real_is_ic, real_is_inc, real_is_maxsr, real_lb_ic, real_lb_inc, real_lb_maxsr = _fast_dual_summary(ent_arch_arr)

    N_PERM = 1000
    perm_is_ic = np.zeros(N_PERM)
    perm_is_inc = np.zeros(N_PERM)
    perm_is_maxsr = np.zeros(N_PERM)
    perm_lb_ic = np.zeros(N_PERM)
    perm_lb_inc = np.zeros(N_PERM)
    perm_lb_maxsr = np.zeros(N_PERM)

    # Permute only non-A0 entities preserving exact archetype sizes
    non_a0_idx = np.where(ent_arch_arr != "A0_Unclassified")[0]
    base_labels_non_a0 = ent_arch_arr[non_a0_idx].copy()
    for it in range(N_PERM):
        shuf = ent_arch_arr.copy()
        shuf[non_a0_idx] = rng.permutation(base_labels_non_a0)
        perm_is_ic[it], perm_is_inc[it], perm_is_maxsr[it], perm_lb_ic[it], perm_lb_inc[it], perm_lb_maxsr[it] = _fast_dual_summary(shuf)
        if (it + 1) % 200 == 0:
            print(f"    ...placebo permutation {it + 1}/{N_PERM}", flush=True)

    placebo_summary = {
        "n_permutations": N_PERM,
        "is_2017_2023": {
            "real_mean_within_mom_ic": round(real_is_ic, 4),
            "perm_mean_within_mom_ic": round(float(np.mean(perm_is_ic)), 4),
            "p_val_within_ic": round(float(np.mean(perm_is_ic >= real_is_ic)), 4),
            "real_inc_vs_global_ic": round(real_is_inc, 4),
            "perm_mean_inc_ic": round(float(np.mean(perm_is_inc)), 4),
            "p_val_inc_ic": round(float(np.mean(perm_is_inc >= real_is_inc)), 4),
            "real_max_timing_sharpe": round(real_is_maxsr, 3),
            "perm_p95_timing_sharpe": round(float(np.percentile(perm_is_maxsr, 95)), 3),
            "p_val_timing_max_sr": round(float(np.mean(perm_is_maxsr >= real_is_maxsr)), 4),
        },
        "lockbox_2024_2026": {
            "real_mean_within_mom_ic": round(real_lb_ic, 4),
            "perm_mean_within_mom_ic": round(float(np.mean(perm_lb_ic)), 4),
            "p_val_within_ic": round(float(np.mean(perm_lb_ic >= real_lb_ic)), 4),
            "real_inc_vs_global_ic": round(real_lb_inc, 4),
            "perm_mean_inc_ic": round(float(np.mean(perm_lb_inc)), 4),
            "p_val_inc_ic": round(float(np.mean(perm_lb_inc >= real_lb_inc)), 4),
            "real_max_timing_sharpe": round(real_lb_maxsr, 3),
            "perm_p95_timing_sharpe": round(float(np.percentile(perm_lb_maxsr, 95)), 3),
            "p_val_timing_max_sr": round(float(np.mean(perm_lb_maxsr >= real_lb_maxsr)), 4),
        },
    }

    # -----------------------------------------------------------------------
    # [7/7] Live Forward Paper-Tracking Protocol Starting 2026-12-03
    # -----------------------------------------------------------------------
    print("[7/7] Generating Live Forward Paper-Tracking Protocol starting 2026-12-03...")
    t_now = T - 1
    live_row = macro_df.iloc[t_now]
    sym_map = px_op.groupby("entity_id")["raw_symbol"].last().to_dict()

    el_now = np.where(elig_v3_daily[t_now] & np.isfinite(v3_score_daily[t_now]))[0]
    b1_order = el_now[np.argsort(v3_score_daily[t_now, el_now])[::-1]]

    # Archetype count breakdown in live eligible pool
    arch_counts_live = pd.Series(ent_arch_arr[el_now]).value_counts().to_dict()

    # S3 adjusted live score
    rc_now = str(live_row["rate_cycle"])
    cc_now = str(live_row["commodity_cycle"])
    mr_now = str(live_row["macro_risk_cycle"])
    fav_now = (
        ((ent_arch_arr[el_now] == "A4_Export_Tech_Healthcare") & (cc_now != "COMMODITY_DOWNCYCLE"))
        | ((ent_arch_arr[el_now] == "A3_Capex_Infra_Discretionary") & (cc_now != "COMMODITY_DOWNCYCLE"))
        | ((ent_arch_arr[el_now] == "A1_BFSI_Credit") & (mr_now == "RISK_OFF_STRESS"))
        | (ent_sub_arr[el_now] == "Consumer Durables")
    )
    dis_now = (ent_arch_arr[el_now] == "A2_Commodities_Deep_Cyclicals") & (cc_now == "COMMODITY_DOWNCYCLE")
    ov_now = np.where(fav_now, 1.0, np.where(dis_now, -1.0, 0.0))
    s3_order = el_now[np.argsort(v3_score_daily[t_now, el_now] + 0.50 * ov_now)[::-1]]

    paper_rows = []
    for rk, j in enumerate(b1_order[:15], 1):
        eid = entities[int(j)]
        paper_rows.append({
            "paper_start_date": "2026-12-03",
            "signal_close_date": str(dates[t_now].date()),
            "sleeve": "B1_V3_Lean_Live",
            "rank": rk,
            "symbol": sym_map.get(eid, eid),
            "entity_id": eid,
            "archetype_id": str(ent_arch_arr[int(j)]),
            "sub_industry": str(ent_sub_arr[int(j)]),
            "close_rs": round(float(raw_close[t_now, int(j)]), 2),
            "med_turn_20d_cr": round(float(med_turn20[t_now, int(j)]), 2),
            "v3_score_z": round(float(v3_score_daily[t_now, int(j)]), 3),
            "within_arch_z": round(float(within_mom_daily[t_now, int(j)]), 3) if np.isfinite(within_mom_daily[t_now, int(j)]) else None,
        })
    for rk, j in enumerate(s3_order[:12], 1):
        eid = entities[int(j)]
        paper_rows.append({
            "paper_start_date": "2026-12-03",
            "signal_close_date": str(dates[t_now].date()),
            "sleeve": "S3_Overlay_Shadow",
            "rank": rk,
            "symbol": sym_map.get(eid, eid),
            "entity_id": eid,
            "archetype_id": str(ent_arch_arr[int(j)]),
            "sub_industry": str(ent_sub_arr[int(j)]),
            "close_rs": round(float(raw_close[t_now, int(j)]), 2),
            "med_turn_20d_cr": round(float(med_turn20[t_now, int(j)]), 2),
            "v3_score_z": round(float(v3_score_daily[t_now, int(j)]), 3),
            "within_arch_z": round(float(within_mom_daily[t_now, int(j)]), 3) if np.isfinite(within_mom_daily[t_now, int(j)]) else None,
        })
    pd.DataFrame(paper_rows).to_csv(os.path.join(PIT_DIR, "forward_paper_tracking_log.csv"), index=False)

    forward_protocol = {
        "paper_start_date": "2026-12-03",
        "last_pit_close": str(dates[t_now].date()),
        "live_macro_state": {
            "rate_cycle": rc_now,
            "commodity_cycle": cc_now,
            "fx_cycle": str(live_row["fx_cycle"]),
            "macro_risk_cycle": mr_now,
            "india_vix": round(float(live_row["vix"]), 2),
            "nifty500_vs_dma200": "ABOVE" if live_row["n500_close"] > live_row["n500_dma200"] else "BELOW",
        },
        "eligible_v3_universe_count": int(len(el_now)),
        "eligible_by_archetype": {str(k): int(v) for k, v in arch_counts_live.items()},
        "b1_top12_symbols": [r["symbol"] for r in paper_rows if r["sleeve"] == "B1_V3_Lean_Live"][:12],
        "s3_top12_symbols": [r["symbol"] for r in paper_rows if r["sleeve"] == "S3_Overlay_Shadow"][:12],
        "rebalance_schedule": "4 staggered tranches every 5 NSE sessions (Tranche 0 enters 2026-12-03 Open), benchmarked live against Nifty 500 Est. TRI & B1 net NAV.",
    }
    with open(os.path.join(PIT_DIR, "forward_paper_protocol.json"), "w", encoding="utf-8") as fh:
        json.dump(forward_protocol, fh, indent=2)

    final_out = {
        "phase3_hash": ph3["phase3_hash"],
        "lockbox_window": f"{lb_dates[0].date()} to {lb_dates[-1].date()} ({len(lb_dates)} sessions)",
        "portfolio_simulations_lockbox": sim_results,
        "b1_trade_log_overlay_test": trade_overlay_stats,
        "lockbox_global_momentum_leader": lb_global_mom,
        "lockbox_consumer_durables_divergence": lb_cd,
        "placebo_1000x": placebo_summary,
        "prior_scorecard_counts": sc_df["verdict"].value_counts().to_dict(),
        "forward_protocol_summary": forward_protocol,
    }
    with open(os.path.join(PIT_DIR, "phase4_lockbox_results.json"), "w", encoding="utf-8") as fh:
        json.dump(final_out, fh, indent=2, default=str)

    print("\n=== PHASE 4 SINGLE-SHOT LOCKBOX COMPLETE (2024-01-01..2026-12-02) ===")
    print("\n1) Head-to-Head Portfolio Simulations (Daily NSE Realism, Net of Costs/Slippage/UC/LC/BE):")
    for k in ["B1", "B2", "S1", "S2", "S3", "Nifty500_TRI"]:
        v = sim_results[k]
        print(
            f"  {k:12s} | CAGR={v['cagr_pct']:+6.2f}% | ExN500={v['excess_vs_n500_pct']:+6.2f}% | "
            f"SR={v['sharpe_rf6']:+5.3f} | Sortino={v['sortino_rf6']:+5.3f} | MaxDD={v['max_dd_pct']:6.2f}% | "
            f"TO={v['one_way_ann_turnover_x']:4.2f}x | End={v['final_nav_cr']:.3f}Cr"
        )
    print("\n2) Direct B1 Trade-Log Overlay Test:", trade_overlay_stats)
    print("\n3) 1,000-Iteration Shuffled-Industry-Label Placebo:")
    print("   IS  2017-2023:", placebo_summary["is_2017_2023"])
    print("   LB  2024-2026:", placebo_summary["lockbox_2024_2026"])
    print("\n4) Prior Scorecard Counts:", sc_df["verdict"].value_counts().to_dict())
    print("\n5) Live Consumer Durables Divergence in Lockbox:", lb_cd)


if __name__ == "__main__":
    main()
