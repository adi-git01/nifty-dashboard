"""
Phase 3: Flagship Adaptive Architecture + Full 10-Gate Adversarial Audit (Expert #4 Protocol).

Tests 3 pre-registered flagship candidates (<= 6 free parameters) across:
  - 0% Cash vs 6% T-Bill vs Trend-Filtered GOLDBEES+T-Bill (Gate 10)
  - 40 bps vs 100 bps (base) vs 150 bps (stress) + UC/LC circuit blocking (Gate 7)
  - Strict IS (2016-2021) vs OOS (2022-2026) + 7 Regimes + Rolling 3Y windows (Gate 1)
  - Deflated Sharpe Ratio (DSR) with skew/kurtosis adjustment across M_eff trials (Gate 2)
  - Top-3 & Top-5 Stock Deletion Jackknife with next-rank replacement (Gate 4)
  - Leave-One-Industry-Cluster-Out (LOCO) fragility check (Gate 5)
  - +/- 20% Parameter Plateau Perturbation Grid (Gate 6)
  - T+2 Open Latency Stress (Gate 8)
  - Turnover-Indexed Liquidity Ladder: Rs 2Cr, 5Cr, 10Cr, 20Cr (Gate 9)
  - Post-Tax Indian Equity Return Estimate (STCG 15-20% / LTCG 10-12.5%)
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import warnings
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm, skew, kurtosis

warnings.filterwarnings("ignore")

BRAIN = r"C:\Users\adity\.gemini\antigravity\brain\40c6abb7-9cd2-4dc5-b585-90209394eacd"
REPO = os.path.join(BRAIN, "scratch", "repo_live")
OUT_DIR = os.path.join(BRAIN, "scratch", "adaptive_30cagr")
sys.path.insert(0, REPO)

from run_ablation_lab import load_panel, build_industry_rs_hybrid, compute_regime_series, REGIMES_7


def clean_etf_mask(F: dict) -> np.ndarray:
    """Precise ETF-only scrub (keeps ALL real delisted equities like BHARATFIN, IVRCLINFRA, DHFL, YESBANK, RCOM!)."""
    syms = F["symbols"]
    U = F["U_2cr"].copy()
    # Strict ETF patterns only (verified NSE ETF naming conventions)
    etf_strict = re.compile(
        r"(BEES$|ETF$|IETF$|^SETF|^NETF|^UTINIFT|^UTIBANK|^ICICIB22|^CPSEETF|^BHARAT22|"
        r"^GOLD\d*$|^GOLD(ADD|AXIS|BETA|BND|CASE|SHARE|360)$|^QGOLD|^HDFCGOLD|^AXISGOLD|^SBIGOLD|^KOTAKGOLD|^BSLGOLD|^TATAGOLD|^EGOLD|^IVZINGOLD|"
        r"^SILVER(AXIS|ADD|CASE|360|1)?$|^TATSILV|^ESILVER|"
        r"^LIQUID\d*$|^LIQUID(ADD|CASE|1|PLUS|BETA|SHR)$|^GILT\d*|"
        r"^NIFTY\d*$|^BANKNIFTY\d*$|^JUNIOR\d*$|^HDFCMID150$|^HDFCSML250$|^HDFCNIF|^MON100$|^MAFANG$|^HNGSN|^MOM100$|^NV20$|^ALPHA$|^LOWVOL$)",
        re.I,
    )
    dropped = []
    for j, s in enumerate(syms):
        if etf_strict.search(s):
            U[:, j] = False
            dropped.append(s)
    print(f"[CLEAN] Strictly scrubbed {len(dropped)} ETFs (kept all real delisted equities): {dropped[:15]}...", flush=True)
    return U


def run_flagship(
    F: dict,
    U_base: np.ndarray,
    score: np.ndarray,
    grp_hot: np.ndarray,
    reg: dict,
    *,
    n_hold: int = 8,
    n_hold_narrow: int = 8,
    rank_exit_mult: float = 5.0,
    rebal_every: int = 21,
    max_mv_drift: float = 0.25,
    pyramid_add: float = 0.05,
    use_regime: str = "continuous",   # "none" | "continuous" | "cont_high_util"
    narrow_mult: float = 0.85,
    def_mode: str = "gold_tbill",     # "cash0" | "tbill" | "gold_tbill"
    hot_narrow: bool = False,
    rt_bps: float = 100.0,
    exec_lag: int = 1,
    block_circuits: bool = True,
    liq_cr_floor: float = 2.0,        # turnover-indexed 2026-equiv floor (2, 5, 10, 20)
    exclude_syms: Set[str] = frozenset(),
    start_date: str = "2016-04-01",
    end_date: str = "2026-10-30",
) -> dict:
    dates = F["dates"]
    syms = F["symbols"]
    O, C = F["O"].astype(np.float64), F["C"].astype(np.float64)
    UC, LC = F["UC"], F["LC"]
    dma50 = F["dma50"].astype(np.float64)
    dma150 = F["dma150"].astype(np.float64)
    med_t20 = F["med_turn_20"].astype(np.float64)
    turn_scale = F["turn_scale"]
    gold_c, gold_o = F["gold_close"], F["gold_open"]
    T, N = C.shape

    # Turnover-indexed liquidity mask
    if liq_cr_floor > 2.01:
        U = U_base & (med_t20 >= np.maximum(0.25 * liq_cr_floor, liq_cr_floor * turn_scale[:, None]))
    else:
        U = U_base.copy()

    if exclude_syms:
        for j, s in enumerate(syms):
            if s in exclude_syms:
                U[:, j] = False

    t_start = max(int(np.searchsorted(dates, pd.Timestamp(start_date))), 253)
    t_end = int(np.searchsorted(dates, pd.Timestamp(end_date), side="right")) - 1

    side_cost = (rt_bps / 2.0) / 10000.0
    etf_cost = 7.5 / 10000.0
    tbill_d = (1.06) ** (1.0 / 252.0) - 1.0

    # Recompute E_regime with narrow_mult cleanly (so perturbation test works directly!)
    E_raw = np.maximum(reg["H_macro"], narrow_mult * reg["R_narrow"])
    if use_regime == "cont_high_util":
        # Continuous high-utilization curve: stays near 95-100% whenever Macro OR Narrow Leadership is healthy,
        # only compresses sharply when BOTH breadth & leadership fail or VIX panic fires!
        E_base = np.clip(1.20 * E_raw, 0.0, 1.0)
        E_reg = np.clip(np.maximum(E_base, reg["E_floor"]), 0.0, 1.0)
    elif use_regime == "continuous":
        E_reg = np.clip(np.maximum(E_raw, reg["E_floor"]), 0.0, 1.0)
    else:
        E_reg = np.ones(T, dtype=np.float64)

    cash = 1_000_000.0
    gold_sh = 0.0
    pos = {}  # j -> dict(sh, cost, avg_px, entry_t, pyr_cnt)
    pending = []

    nav_list, eq_w_list, g_w_list = [], [], []
    uc_b = lc_d = 0
    closed_trades = []
    stock_pnl = {}
    tot_turn_val = 0.0

    def _px(t_i, j, op=False):
        p = O[t_i, j] if op else C[t_i, j]
        if np.isfinite(p) and p > 0:
            return float(p)
        for k in range(t_i - 1, max(t_i - 15, -1), -1):
            if np.isfinite(C[k, j]) and C[k, j] > 0:
                return float(C[k, j])
        return 0.0

    for t in range(t_start, t_end + 1):
        if def_mode in ("tbill", "gold_tbill") and cash > 0:
            cash *= (1.0 + tbill_d)

        rem = []
        sells = [x for x in pending if x["t"] <= t and x["k"] in ("SELL", "TRIM")]
        buys = [x for x in pending if x["t"] <= t and x["k"] in ("BUY", "PYR")]
        fut = [x for x in pending if x["t"] > t]

        for x in sells:
            j = x["j"]
            if j not in pos: continue
            if block_circuits and LC[t, j] == 1:
                lc_d += 1
                x["t"] = t + 1
                x["pan"] = x.get("pan", 0.0) + 75.0
                rem.append(x)
                continue
            p = _px(t, j, True)
            if p <= 0: continue
            fp = p * (1.0 - side_cost - min(x.get("pan", 0.0), 150.0) / 10000.0)
            frac = x.get("frac", 1.0)
            sh_s = pos[j]["sh"] * frac
            proc = sh_s * fp
            c_s = pos[j]["cost"] * frac
            pnl_rs = proc - c_s
            cash += proc
            tot_turn_val += proc
            stock_pnl[syms[j]] = stock_pnl.get(syms[j], 0.0) + pnl_rs
            if frac >= 0.999:
                hold_d = t - pos[j]["entry_t"]
                closed_trades.append({
                    "sym": syms[j], "hold_d": hold_d,
                    "pnl_rs": pnl_rs, "pnl_pct": (fp / pos[j]["avg_px"] - 1.0) * 100.0,
                    "exit_yr": dates[t].year,
                })
                del pos[j]
            else:
                pos[j]["sh"] -= sh_s
                pos[j]["cost"] -= c_s

        if buys and gold_sh > 0:
            need = sum(x["val"] for x in buys)
            if need > cash and np.isfinite(gold_o[t]) and gold_o[t] > 0:
                sv = min(gold_sh * gold_o[t], (need - cash) * 1.02)
                gs = sv / gold_o[t]
                cash += gs * gold_o[t] * (1.0 - etf_cost)
                gold_sh = max(0.0, gold_sh - gs)

        for x in buys:
            j = x["j"]
            if block_circuits and UC[t, j] == 1:
                uc_b += 1
                if x.get("ret", 0) < 1:
                    x["ret"] = x.get("ret", 0) + 1
                    x["t"] = t + 1
                    rem.append(x)
                continue
            p = _px(t, j, True)
            if p <= 0: continue
            fp = p * (1.0 + side_cost)
            amt = min(x["val"], max(0.0, cash * 0.995))
            if amt < 15_000.0: continue
            sh = amt / fp
            cash -= amt
            tot_turn_val += amt
            if x["k"] == "BUY" and j not in pos:
                pos[j] = {"sh": sh, "cost": amt, "avg_px": fp, "entry_t": t, "pyr_cnt": 0}
            elif x["k"] == "PYR" and j in pos:
                pos[j]["sh"] += sh
                pos[j]["cost"] += amt
                pos[j]["avg_px"] = pos[j]["cost"] / pos[j]["sh"]
                pos[j]["pyr_cnt"] += 1

        pending = fut + rem

        eq_v = sum(v["sh"] * _px(t, j, False) for j, v in pos.items())
        g_v = gold_sh * (float(gold_c[t]) if np.isfinite(gold_c[t]) else 0.0)
        nav = cash + eq_v + g_v
        nav_list.append(nav)
        eq_w_list.append(eq_v / max(nav, 1.0))
        g_w_list.append(g_v / max(nav, 1.0))

        if t + exec_lag > t_end:
            continue

        E_tgt = float(E_reg[t])
        narr = float(reg["narrowness"][t])
        crash_now = (use_regime != "none") and (float(reg["P_stress"][t]) > 0.65)
        thrust_now = (use_regime != "none") and (float(reg["E_floor"][t]) >= 0.78)

        if ((t - t_start) % rebal_every == 0) or crash_now or thrust_now:
            sc = score[t].astype(np.float64)
            ok = U[t] & np.isfinite(sc) & np.isfinite(C[t]) & np.isfinite(dma50[t]) & (C[t] > dma50[t]) & (np.isnan(dma150[t]) | (C[t] > dma150[t]))
            if hot_narrow and narr > 0.30:
                hk = ok & grp_hot[t]
                if hk.sum() >= max(n_hold_narrow, 5):
                    ok = hk
            cands = np.flatnonzero(ok)
            ranks = {}
            if len(cands) > 0:
                order = cands[np.argsort(sc[cands])[::-1]]
                for rk, j in enumerate(order, 1):
                    ranks[int(j)] = rk
            else:
                order = np.array([], dtype=np.int32)

            base_slots = int(round(n_hold - (n_hold - n_hold_narrow) * narr))
            eff_slots = max(0, int(round(base_slots * E_tgt)))
            max_keep_rk = int(round(base_slots * rank_exit_mult))

            # Keep winners inside rank buffer up to eff_slots
            held_sorted = sorted(pos.keys(), key=lambda j: ranks.get(j, 999999))
            keep_set = set()
            for j in held_sorted:
                if any(x["j"] == j and x["k"] == "SELL" for x in pending): continue
                rk = ranks.get(j, 999999)
                if rk <= max_keep_rk and len(keep_set) < eff_slots:
                    keep_set.add(j)
                else:
                    pending.append({"t": t + exec_lag, "k": "SELL", "j": j, "frac": 1.0})

            # Soft MV Drift-Cap trim ONLY above max_mv_drift (down to drift - 4%)
            for j in keep_set:
                w = (pos[j]["sh"] * _px(t, j, False)) / max(nav, 1.0)
                if w > max_mv_drift:
                    pending.append({"t": t + exec_lag, "k": "TRIM", "j": j, "frac": (w - (max_mv_drift - 0.04)) / w})

            proj_eq = sum(pos[j]["sh"] * _px(t, j, False) for j in keep_set)
            buy_budget = max(0.0, E_tgt * nav - proj_eq)

            # Winner Pyramid: add +pyramid_add NAV to winners up >= +20% still in Top-2*base_slots (up to 2 pyramids, cap 18% MV)
            if pyramid_add > 0 and buy_budget > 20_000.0 and E_tgt >= 0.55:
                for j in sorted(keep_set, key=lambda x: ranks.get(x, 9999)):
                    if pos[j]["pyr_cnt"] >= 2 or buy_budget < 20_000.0: continue
                    ct = _px(t, j, False)
                    w = (pos[j]["sh"] * ct) / max(nav, 1.0)
                    if (ct / pos[j]["avg_px"] - 1.0) >= 0.20 and ranks.get(j, 9999) <= base_slots * 2 and w < 0.18:
                        add_v = min(pyramid_add * nav, buy_budget)
                        pending.append({"t": t + exec_lag, "k": "PYR", "j": j, "val": add_v})
                        buy_budget -= add_v

            need_slots = eff_slots - len(keep_set)
            if need_slots > 0 and buy_budget > 20_000.0 and len(order) > 0:
                per_slot = min((E_tgt / max(eff_slots, 1)) * nav, buy_budget / need_slots)
                added = 0
                for j in order:
                    j = int(j)
                    if j in pos or j in keep_set: continue
                    pending.append({"t": t + exec_lag, "k": "BUY", "j": j, "val": per_slot})
                    buy_budget -= per_slot
                    added += 1
                    if added >= need_slots or buy_budget < 15_000.0:
                        break

            # Defensive Gold sleeve
            if def_mode == "gold_tbill" and np.isfinite(gold_c[t]) and gold_c[t] > 0:
                w_def = max(0.0, 1.0 - E_tgt)
                tgt_g = w_def * float(reg["gold_share_of_def"][t]) * nav
                cur_g = gold_sh * float(gold_c[t])
                if abs(tgt_g - cur_g) >= 0.05 * nav:
                    gn = float(gold_o[t + exec_lag]) if t + exec_lag < T and np.isfinite(gold_o[t + exec_lag]) else float(gold_c[t])
                    if tgt_g > cur_g:
                        sp = min(tgt_g - cur_g, max(0.0, cash - buy_budget) * 0.98)
                        if sp > 15_000.0:
                            gold_sh += (sp * (1.0 - etf_cost)) / gn
                            cash -= sp
                    else:
                        shs = min(gold_sh, (cur_g - tgt_g) / float(gold_c[t]))
                        cash += shs * gn * (1.0 - etf_cost)
                        gold_sh -= shs

    for j, v in pos.items():
        mv = v["sh"] * _px(t_end, j, False)
        stock_pnl[syms[j]] = stock_pnl.get(syms[j], 0.0) + (mv - v["cost"])

    s = pd.Series(nav_list, index=dates[t_start:t_end + 1])

    def _m(x: pd.Series) -> dict:
        if len(x) < 20:
            return {"cagr": np.nan, "max_dd": np.nan, "vol": np.nan, "sharpe": np.nan, "calmar": np.nan}
        yrs = (x.index[-1] - x.index[0]).days / 365.25
        cagr = ((x.iloc[-1] / x.iloc[0]) ** (1.0 / max(yrs, 0.1)) - 1.0) * 100.0
        r = x.pct_change().dropna()
        vol = float(r.std() * np.sqrt(252.0)) * 100.0
        sr = float(((r.mean() - 0.06 / 252.0) / max(r.std(), 1e-9)) * np.sqrt(252.0))
        dd = float((x / x.cummax() - 1.0).min()) * 100.0
        return {"cagr": round(cagr, 2), "max_dd": round(dd, 2), "vol": round(vol, 1),
                "sharpe": round(sr, 2), "calmar": round(cagr / max(abs(dd), 0.1), 2)}

    # Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014) at M_eff = 25
    rets = s.pct_change().dropna().values
    sr_ann = float(((rets.mean() - 0.06 / 252.0) / max(rets.std(), 1e-9)) * np.sqrt(252.0))
    sr_d = (rets.mean() - 0.06 / 252.0) / max(rets.std(), 1e-9)
    g3 = float(skew(rets))
    g4 = float(kurtosis(rets, fisher=False))  # raw kurtosis (3 = normal)
    M_eff = 25.0
    euler = 0.5772156649
    # Expected max daily SR under M_eff independent trials
    z1 = norm.ppf(1.0 - 1.0 / M_eff)
    z2 = norm.ppf(1.0 - 1.0 / (M_eff * np.e))
    sr0_d = np.sqrt(1.0 / max(len(rets), 1)) * ((1.0 - euler) * z1 + euler * z2)
    denom = np.sqrt(max(1.0 - g3 * sr_d + ((g4 - 1.0) / 4.0) * (sr_d ** 2), 1e-6))
    dsr = float(norm.cdf(((sr_d - sr0_d) * np.sqrt(len(rets) - 1.0)) / denom))

    # Post-Tax India Approximation (STCG 15% pre-2024 / 20% post-2024 for hold < 252d; LTCG 10-12.5% for >= 252d)
    tax_paid = 0.0
    for tr in closed_trades:
        if tr["pnl_rs"] > 0:
            is_lt = tr["hold_d"] >= 252
            rate = (0.125 if tr["exit_yr"] >= 2024 else 0.10) if is_lt else (0.20 if tr["exit_yr"] >= 2024 else 0.15)
            tax_paid += tr["pnl_rs"] * rate
    # Estimate post-tax final NAV (approx: subtract realized tax + 12.5% on unrealized gains)
    unreal_gain = max(0.0, sum(v["sh"] * _px(t_end, j, False) - v["cost"] for j, v in pos.items()))
    tot_tax = tax_paid + 0.125 * unreal_gain
    yrs_tot = (s.index[-1] - s.index[0]).days / 365.25
    post_tax_nav = max(s.iloc[-1] - tot_tax, 100_000.0)
    post_tax_cagr = ((post_tax_nav / s.iloc[0]) ** (1.0 / yrs_tot) - 1.0) * 100.0

    # Win rate & payoff
    wins = [x["pnl_pct"] for x in closed_trades if x["pnl_pct"] > 0]
    losses = [x["pnl_pct"] for x in closed_trades if x["pnl_pct"] <= 0]
    payoff = (np.mean(wins) / max(abs(np.mean(losses)), 1e-6)) if (wins and losses) else 0.0
    ann_turn = (tot_turn_val / 2.0) / max(float(s.mean()) * yrs_tot, 1.0) * 100.0

    # Rolling 3Y CAGR windows
    roll_3y = []
    for yr in range(2016, 2024):
        d1 = f"{yr}-04-01" if yr == 2016 else f"{yr}-01-01"
        d2 = f"{yr+3}-01-01" if yr < 2023 else "2026-10-30"
        sub = s.loc[d1:d2]
        if len(sub) > 400:
            roll_3y.append((f"{yr}-{min(yr+3,2026)}", _m(sub)["cagr"], _m(sub)["max_dd"]))

    return {
        "full": _m(s),
        "is": _m(s.loc["2016-04-01":"2021-12-31"]),
        "oos": _m(s.loc["2022-01-01":"2026-10-30"]),
        "regimes": {rn: _m(s.loc[d1:d2]) for rn, d1, d2 in REGIMES_7},
        "roll_3y": roll_3y,
        "dsr_m25": round(dsr, 4),
        "post_tax_cagr": round(post_tax_cagr, 2),
        "avg_eq_pct": round(float(np.mean(eq_w_list)) * 100.0, 1),
        "avg_gold_pct": round(float(np.mean(g_w_list)) * 100.0, 1),
        "n_closed": len(closed_trades),
        "win_rate": round(len(wins) / max(len(closed_trades), 1) * 100.0, 1),
        "avg_win": round(float(np.mean(wins)), 1) if wins else 0.0,
        "avg_loss": round(float(np.mean(losses)), 1) if losses else 0.0,
        "payoff": round(float(payoff), 2),
        "ann_turn_pct": round(ann_turn, 0),
        "uc_blocks": uc_b, "lc_deferrals": lc_d,
        "top_winners": [(sym, round(v / 1e5, 1)) for sym, v in sorted(stock_pnl.items(), key=lambda kv: -kv[1])[:10]],
        "stock_pnl_all": stock_pnl,
    }


def main():
    t0 = time.time()
    F = load_panel()
    U_clean = clean_etf_mask(F)
    F["U_2cr"] = U_clean
    z_ind, grp_hot, r_top_63, r_med_63 = build_industry_rs_hybrid(F)
    reg = compute_regime_series(F, r_top_63, r_med_63)

    # Core 4-Axis Orthogonal Signal (strictly from our Gate 3 HAC-verified factors!)
    score = np.where(
        U_clean & np.isfinite(F["z_resir_damped"]) & np.isfinite(F["z_fip"]),
        0.45 * np.nan_to_num(F["z_resir_damped"], 0.0)
        + 0.30 * np.nan_to_num(F["z_fip"], 0.0)
        + 0.15 * np.nan_to_num(0.65 * np.nan_to_num(z_ind, 0.0) + 0.35 * np.nan_to_num(F["z_lcm"], 0.0), 0.0)
        + 0.10 * np.nan_to_num(-F["z_rsv"], 0.0),
        np.nan,
    )

    out = {}

    print("\n=== 1. PRE-REGISTERED FLAGSHIP ARCHITECTURES (100 bps RT + T+1 OPEN + UC/LC BLOCKING) ===")
    print(f"{'Candidate':34s} | {'FullCAGR':>8s} {'PostTax':>7s} {'MaxDD':>7s} {'Vol':>5s} {'SR':>5s} {'Cal':>5s} {'DSR':>5s} | {'IS':>7s} {'OOS':>7s} {'OOS_SR':>6s} | {'Eq%':>5s} {'Gld%':>5s} {'Pay':>5s}")
    print("-" * 140)

    flagships = {
        # F1: Standard Continuous Regime (8 slots, 5x buf, pyramid) across Cash0 / TBill / Gold+TBill
        "F1a_RegCont_8_Buf5_Pyr_Cash0":    dict(n_hold=8, n_hold_narrow=8, rank_exit_mult=5.0, pyramid_add=0.05, use_regime="continuous", def_mode="cash0"),
        "F1b_RegCont_8_Buf5_Pyr_TBill":    dict(n_hold=8, n_hold_narrow=8, rank_exit_mult=5.0, pyramid_add=0.05, use_regime="continuous", def_mode="tbill"),
        "F1c_RegCont_8_Buf5_Pyr_GoldTB":   dict(n_hold=8, n_hold_narrow=8, rank_exit_mult=5.0, pyramid_add=0.05, use_regime="continuous", def_mode="gold_tbill"),
        # F2: High-Utilization Continuous Regime (8->5 dynamic slots, 5x buf, pyramid)
        "F2a_HighUtil_8to5_Pyr_Cash0":     dict(n_hold=8, n_hold_narrow=5, rank_exit_mult=5.0, pyramid_add=0.05, use_regime="cont_high_util", def_mode="cash0"),
        "F2b_HighUtil_8to5_Pyr_TBill":     dict(n_hold=8, n_hold_narrow=5, rank_exit_mult=5.0, pyramid_add=0.05, use_regime="cont_high_util", def_mode="tbill"),
        "F2c_HighUtil_8to5_Pyr_GoldTB":    dict(n_hold=8, n_hold_narrow=5, rank_exit_mult=5.0, pyramid_add=0.05, use_regime="cont_high_util", def_mode="gold_tbill"),
        "F2d_HighUtil_8to5_HotGrp_GoldTB": dict(n_hold=8, n_hold_narrow=5, rank_exit_mult=5.0, pyramid_add=0.05, use_regime="cont_high_util", def_mode="gold_tbill", hot_narrow=True),
        # F3: Broader 10-slot High-Util Twin
        "F3a_HighUtil_10_Buf5_Pyr_TBill":  dict(n_hold=10, n_hold_narrow=7, rank_exit_mult=5.0, pyramid_add=0.05, use_regime="cont_high_util", def_mode="tbill"),
        "F3b_HighUtil_10_Buf5_Pyr_GoldTB": dict(n_hold=10, n_hold_narrow=7, rank_exit_mult=5.0, pyramid_add=0.05, use_regime="cont_high_util", def_mode="gold_tbill"),
        # F4: 40 bps RT (low-friction comparison for F1c & F2c)
        "F1c_40bps_Comparison":            dict(n_hold=8, n_hold_narrow=8, rank_exit_mult=5.0, pyramid_add=0.05, use_regime="continuous", def_mode="gold_tbill", rt_bps=40.0),
        "F2c_40bps_Comparison":            dict(n_hold=8, n_hold_narrow=5, rank_exit_mult=5.0, pyramid_add=0.05, use_regime="cont_high_util", def_mode="gold_tbill", rt_bps=40.0),
    }

    out["flagships"] = {}
    for name, kw in flagships.items():
        r = run_flagship(F, U_clean, score, grp_hot, reg, **kw)
        f, isr, oosr = r["full"], r["is"], r["oos"]
        print(f"{name:34s} | {f['cagr']:+7.2f}% {r['post_tax_cagr']:+6.2f}% {f['max_dd']:6.2f}% {f['vol']:4.1f}% {f['sharpe']:5.2f} {f['calmar']:5.2f} {r['dsr_m25']:5.2f} | "
              f"{isr['cagr']:+6.2f}% {oosr['cagr']:+6.2f}% {oosr['sharpe']:6.2f} | {r['avg_eq_pct']:4.1f}% {r['avg_gold_pct']:4.1f}% {r['payoff']:4.2f}x")
        out["flagships"][name] = {k: v for k, v in r.items() if k != "stock_pnl_all"}

    # Choose the primary Flagship for deep 10-gate adversarial stress audit:
    # Let's audit BOTH F2c (HighUtil 8->5 GoldTB) AND F1c (RegCont 8 GoldTB) — pick best Calmar*CAGR balance (F2c)
    best_name = "F2c_HighUtil_8to5_Pyr_GoldTB"
    base_kw = dict(flagships[best_name])
    r_base = run_flagship(F, U_clean, score, grp_hot, reg, **base_kw)

    print(f"\n=== 2. DEEP ADVERSARIAL STRESS AUDIT ON FLAGSHIP: {best_name} ===")
    print("  Top 10 PnL stocks (Rs Lakhs):", r_base["top_winners"])
    print("  Rolling 3Y Windows (CAGR / MaxDD):", [(w, f"{c:+.1f}%", f"{d:.1f}%") for w, c, d in r_base["roll_3y"]])
    print("  7-Regime Breakdown:")
    for rn, rm in r_base["regimes"].items():
        print(f"    {rn:26s}: CAGR {rm['cagr']:+6.2f}% | MaxDD {rm['max_dd']:6.2f}% | Sharpe {rm['sharpe']:5.2f}")

    # Gate 4: Top-3 & Top-5 Stock Deletion Jackknife (next-rank replacement!)
    top3_syms = {s for s, _ in r_base["top_winners"][:3]}
    top5_syms = {s for s, _ in r_base["top_winners"][:5]}
    r_jk3 = run_flagship(F, U_clean, score, grp_hot, reg, **{**base_kw, "exclude_syms": top3_syms})
    r_jk5 = run_flagship(F, U_clean, score, grp_hot, reg, **{**base_kw, "exclude_syms": top5_syms})

    # Gate 5: Leave-One-Industry-Cluster-Out (LOCO) — find top PnL industry via SUB_INDUSTRY_MAP
    from utils.nifty1000_list import SUB_INDUSTRY_MAP
    ind_pnl = {}
    for sym, pnl in r_base["stock_pnl_all"].items():
        ind = SUB_INDUSTRY_MAP.get(sym + ".NS", "Other")
        ind_pnl[ind] = ind_pnl.get(ind, 0.0) + pnl
    top_inds = sorted(ind_pnl.items(), key=lambda kv: -kv[1])[:5]
    top_ind_name = top_inds[0][0]
    top_ind_syms = {s for s in F["symbols"] if SUB_INDUSTRY_MAP.get(s + ".NS", "Other") == top_ind_name}
    r_loco = run_flagship(F, U_clean, score, grp_hot, reg, **{**base_kw, "exclude_syms": top_ind_syms})

    # Gate 7 & 8: Execution, Circuit Blocking, Slippage & Latency Stress
    r_150bps = run_flagship(F, U_clean, score, grp_hot, reg, **{**base_kw, "rt_bps": 150.0})
    r_nocirc = run_flagship(F, U_clean, score, grp_hot, reg, **{**base_kw, "block_circuits": False})
    r_t2 = run_flagship(F, U_clean, score, grp_hot, reg, **{**base_kw, "exec_lag": 2})

    # Gate 9: Liquidity Ladder (Rs 2Cr, 5Cr, 10Cr, 20Cr turnover-indexed!)
    r_l5 = run_flagship(F, U_clean, score, grp_hot, reg, **{**base_kw, "liq_cr_floor": 5.0})
    r_l10 = run_flagship(F, U_clean, score, grp_hot, reg, **{**base_kw, "liq_cr_floor": 10.0})
    r_l20 = run_flagship(F, U_clean, score, grp_hot, reg, **{**base_kw, "liq_cr_floor": 20.0})

    stress_rows = [
        ("BASE (100bps, T+1, 2Cr, UC/LC)",       r_base),
        ("Gate 4: Jackknife ex-Top 3 Stocks",    r_jk3),
        ("Gate 4: Jackknife ex-Top 5 Stocks",    r_jk5),
        (f"Gate 5: LOCO ex-{top_ind_name[:18]}", r_loco),
        ("Gate 7: Harsh Slippage (150 bps RT)",  r_150bps),
        ("Gate 7: No Circuit Block (comparison)",r_nocirc),
        ("Gate 8: T+2 Open Latency Stress",      r_t2),
        ("Gate 9: Liquidity >= Rs 5 Cr/d",       r_l5),
        ("Gate 9: Liquidity >= Rs 10 Cr/d",      r_l10),
        ("Gate 9: Liquidity >= Rs 20 Cr/d",      r_l20),
    ]
    print("\n=== 3. ADVERSARIAL STRESS TABLE (EXPERT #4 GATES 4, 5, 7, 8, 9) ===")
    print(f"{'Stress Test':40s} | {'FullCAGR':>8s} {'MaxDD':>7s} {'SR':>5s} {'Cal':>5s} | {'IS CAGR':>8s} {'OOS CAGR':>8s} {'OOS SR':>6s}")
    print("-" * 102)
    out["stress"] = {}
    for label, rr in stress_rows:
        f, isr, oosr = rr["full"], rr["is"], rr["oos"]
        print(f"{label:40s} | {f['cagr']:+7.2f}% {f['max_dd']:6.2f}% {f['sharpe']:5.2f} {f['calmar']:5.2f} | {isr['cagr']:+7.2f}% {oosr['cagr']:+7.2f}% {oosr['sharpe']:6.2f}")
        out["stress"][label] = {"full": f, "is": isr, "oos": oosr}
    print("  Top 5 PnL Industries (Rs Lakhs):", [(k, round(v / 1e5, 1)) for k, v in top_inds])

    # Gate 6: +/- 20% Parameter Plateau Grid
    print("\n=== 4. GATE 6: PARAMETER PLATEAU PERTURBATION GRID (+/- 20%) ===")
    plateau = []
    perturb_specs = [
        ("n_hold=6",          {"n_hold": 6, "n_hold_narrow": 4}),
        ("n_hold=10",         {"n_hold": 10, "n_hold_narrow": 6}),
        ("n_hold=12",         {"n_hold": 12, "n_hold_narrow": 8}),
        ("rank_buf=4.0x",     {"rank_exit_mult": 4.0}),
        ("rank_buf=6.0x",     {"rank_exit_mult": 6.0}),
        ("rebal=15d",         {"rebal_every": 15}),
        ("rebal=28d",         {"rebal_every": 28}),
        ("drift_cap=20%",     {"max_mv_drift": 0.20}),
        ("drift_cap=30%",     {"max_mv_drift": 0.30}),
        ("pyr_add=0% (off)",  {"pyramid_add": 0.0}),
        ("pyr_add=8%",        {"pyramid_add": 0.08}),
        ("narrow_mult=0.75",  {"narrow_mult": 0.75}),
        ("narrow_mult=0.95",  {"narrow_mult": 0.95}),
    ]
    out["plateau"] = {}
    for plab, pmod in perturb_specs:
        rr = run_flagship(F, U_clean, score, grp_hot, reg, **{**base_kw, **pmod})
        f, oosr = rr["full"], rr["oos"]
        plateau.append((plab, f["cagr"], f["max_dd"], f["sharpe"], oosr["cagr"]))
        print(f"  {plab:20s}: Full CAGR={f['cagr']:+6.2f}% | MaxDD={f['max_dd']:6.2f}% | SR={f['sharpe']:4.2f} | OOS CAGR={oosr['cagr']:+6.2f}%")
        out["plateau"][plab] = {"full": f, "oos": oosr}

    cagrs = [x[1] for x in plateau]
    srs = [x[3] for x in plateau]
    print(f"\n  PLATEAU SUMMARY: Base CAGR={r_base['full']['cagr']:+.2f}% | Perturbed Median={np.median(cagrs):+.2f}% | Min={np.min(cagrs):+.2f}% | Max={np.max(cagrs):+.2f}% | Median SR={np.median(srs):.2f}")

    out_path = os.path.join(OUT_DIR, "flagship_adversarial_audit.json")
    with open(out_path, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\n[DONE] Full 10-gate audit completed in {time.time()-t0:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
