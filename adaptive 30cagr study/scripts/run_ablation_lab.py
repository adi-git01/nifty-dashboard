"""
Phase 2: 10.6-Year Survivorship-Free IS/OOS Ablation Lab (2016-04-01 -> 2026-10-30).

Implements the exact Council synthesis with Expert #4's mandatory execution realism:
  - Strictly T+1 Open fills (and T+2 Open stress option)
  - Mandatory NSE Upper-Circuit (UC) entry block & Lower-Circuit (LC) exit deferral (+75 bps panic spread)
  - Turnover-indexed EQ-only liquidity floor (U_2cr / U_5cr)
  - Honest 40 bps AND 100 bps round-trip friction
  - Transparent attribution across: 0% Cash vs 6% T-Bill/LIQUIDBEES vs Trend-Filtered GOLDBEES+LIQUIDBEES
  - Strict IS (2016-04..2021-12) vs Untouched OOS (2022-01..2026-10) + 7-Regime Breakdown!
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm

warnings.filterwarnings("ignore")

BRAIN = r"C:\Users\adity\.gemini\antigravity\brain\40c6abb7-9cd2-4dc5-b585-90209394eacd"
REPO = os.path.join(BRAIN, "scratch", "repo_live")
OUT_DIR = os.path.join(BRAIN, "scratch", "adaptive_30cagr")
sys.path.insert(0, REPO)

# 7 Distinct Indian Market Regimes across 2016-2026
REGIMES_7 = [
    ("R1: 2016-17 Bull",       "2016-04-01", "2018-01-31"),
    ("R2: 2018-19 NBFC Bear",  "2018-02-01", "2020-01-31"),
    ("R3: 2020 COVID Shock",   "2020-02-01", "2020-09-30"),
    ("R4: Post-COVID Bull",    "2020-10-01", "2021-12-31"),
    ("R5: 2022-23 Rate Chop",  "2022-01-01", "2023-03-31"),
    ("R6: 2023-24 Broad Bull", "2023-04-01", "2024-09-30"),
    ("R7: 2024-26 Narrow Chop","2024-10-01", "2026-10-30"),
]


def load_panel():
    pkl_path = os.path.join(OUT_DIR, "raw_11y_panel.pkl")
    with open(pkl_path, "rb") as fh:
        F = pickle.load(fh)
    return F


def build_industry_rs_hybrid(F: dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build Hybrid Industry-Group 3M RS (strictly causal <= t):
      - Uses curated Playbook-58 SUB_INDUSTRY_MAP where available + dynamic SVD cluster_id
        for unmapped/delisted historical names (zero survivorship bias!).
      - Computes equal-weighted 63D group return & excess return over Nifty 500.
      - Returns:
          z_ind_rs63: [T x N] cross-sectional Gaussian rank of stock's group 63D RS
          grp_hot:    [T x N] bool mask for Hot Group (grp ret63 >= +8% & excess >= +5% & top 30%)
          r_top_63:   [T] 85th pctile of group 63D raw returns (for Expert #3 D_t)
          r_med_63:   [T] 50th pctile of group 63D raw returns (for Expert #3 D_t)
    """
    from utils.nifty1000_list import SUB_INDUSTRY_MAP
    syms = F["symbols"]
    T, N = F["C"].shape
    U = F["U_2cr"]
    ret63 = F["ret_63"].astype(np.float64)
    n500 = F["nifty500"]
    n500_r63 = np.full(T, np.nan)
    n500_r63[63:] = n500[63:] / n500[:-63] - 1.0
    cid = F["cluster_id"]

    # Map known symbols to integer industry IDs (0..M-1), unknown = -1 (uses dynamic SVD cluster)
    ind_names = {}
    sym_ind = np.full(N, -1, dtype=np.int32)
    for j, s in enumerate(syms):
        g = SUB_INDUSTRY_MAP.get(s + ".NS", "")
        if g and g not in ("Unknown", "Diversified", "nan", "None"):
            if g not in ind_names:
                ind_names[g] = len(ind_names)
            sym_ind[j] = ind_names[g]

    n_static = len(ind_names)
    ind_rs63 = np.full((T, N), np.nan, dtype=np.float32)
    grp_hot = np.zeros((T, N), dtype=bool)
    r_top_63 = np.full(T, np.nan, dtype=np.float64)
    r_med_63 = np.full(T, np.nan, dtype=np.float64)

    for t in range(252, T):
        ok = U[t] & np.isfinite(ret63[t])
        if ok.sum() < 40:
            continue
        # Assign group key per active stock: static industry if mapped, else 1000 + dynamic SVD cluster_id
        gkeys = np.where(sym_ind >= 0, sym_ind, np.where(cid[t] >= 0, 1000 + cid[t], -1))
        grp_vals = {}
        for g in np.unique(gkeys[ok]):
            if g < 0:
                continue
            m = ok & (gkeys == g)
            if m.sum() >= 4:
                grp_vals[g] = float(np.nanmedian(ret63[t, m]))
        if len(grp_vals) < 5:
            continue
        vals_arr = np.array(list(grp_vals.values()), dtype=np.float64)
        r_top_63[t] = float(np.percentile(vals_arr, 85))
        r_med_63[t] = float(np.percentile(vals_arr, 50))
        q70 = float(np.percentile(vals_arr, 70))
        m_r63 = n500_r63[t] if np.isfinite(n500_r63[t]) else 0.0

        # Assign to stocks
        for g, v in grp_vals.items():
            m = (gkeys == g) & U[t]
            ind_rs63[t, m] = v - m_r63
            if (v >= 0.08) and ((v - m_r63) >= 0.05) and (v >= q70):
                grp_hot[t, m] = True

    # Cross-sectional Gaussian rank
    z_ind = np.full((T, N), np.nan, dtype=np.float32)
    for t in range(252, T):
        v = ind_rs63[t]
        ok = U[t] & np.isfinite(v)
        n = int(ok.sum())
        if n < 20:
            continue
        order = np.argsort(v[ok], kind="mergesort")
        ranks = np.empty(n, dtype=np.float64)
        ranks[order] = np.arange(1, n + 1, dtype=np.float64)
        z_ind[t, ok] = norm.ppf(ranks / (n + 1.0))

    # Print quick non-overlapping 63D HAC check on Hybrid IndRS_63!
    dates = F["dates"]
    O = F["O"].astype(np.float64)
    is_m = (dates >= pd.Timestamp("2016-04-01")) & (dates <= pd.Timestamp("2021-12-31"))
    oos_m = (dates >= pd.Timestamp("2022-01-01")) & (dates <= pd.Timestamp("2026-10-30"))
    ics_is, ics_oos = [], []
    for t in range(252, T - 65, 63):
        if not (is_m[t] or oos_m[t]): continue
        fwd = np.clip(O[t + 64] / O[t + 1] - 1.0, -1.0, 3.0)
        ok = U[t] & np.isfinite(z_ind[t]) & np.isfinite(fwd) & (O[t + 1] > 0)
        if ok.sum() < 50: continue
        ic = float(np.corrcoef(pd.Series(z_ind[t, ok]).rank(), pd.Series(fwd[ok]).rank())[0, 1])
        (ics_is if is_m[t] else ics_oos).append(ic)
    def _nwt(arr):
        a = np.array(arr)
        mu = a.mean(); xc = a - mu; n = len(a)
        var = np.dot(xc, xc) / n
        for l in range(1, min(3, n)):
            var += 2 * (1 - l / 3.0) * np.dot(xc[l:], xc[:-l]) / n
        return float(mu / np.sqrt(max(var, 1e-12) / n))
    print(f"[INDRS_63] Static+SVD Hybrid Industry 3M RS (63D non-overlap): "
          f"IS IC={np.mean(ics_is):+.4f} (t={_nwt(ics_is):+.2f}) | "
          f"OOS IC={np.mean(ics_oos):+.4f} (t={_nwt(ics_oos):+.2f}) | "
          f"FULL t={_nwt(ics_is+ics_oos):+.2f}", flush=True)
    return z_ind, grp_hot, r_top_63, r_med_63


def compute_regime_series(F: dict, r_top_63: np.ndarray, r_med_63: np.ndarray) -> dict:
    """
    Expert #3's Continuous 2-Axis Regime + Fast Re-Entry Thrust + Defensive Gold Trend.
    Strictly causal at close t (used to make decisions executed at t+1 Open!).
    """
    dates = F["dates"]
    n500 = pd.Series(F["nifty500"], index=dates)
    vix = pd.Series(F["vix"], index=dates)
    b50 = pd.Series(F["b50"], index=dates).ffill().fillna(0.5)
    b20 = pd.Series(F["b20"], index=dates).ffill().fillna(0.5)
    b200 = pd.Series(F["b200"], index=dates).ffill().fillna(0.5)
    adv = pd.Series(F["adv_ratio"], index=dates).fillna(0.5)
    gold = pd.Series(F["gold_close"], index=dates).ffill()

    # 1. Core state variables
    ema100 = n500.ewm(span=100, adjust=False).mean()
    T_tr = np.clip(0.5 + 0.5 * (np.log(n500 / ema100) / 0.08), 0.0, 1.0)
    B_sm = b50.ewm(span=5, adjust=False).mean()
    B_norm = np.clip((B_sm - 0.20) / 0.50, 0.0, 1.0)

    vix_ema20 = vix.ewm(span=20, adjust=False).mean()
    vix_ema10 = vix.ewm(span=10, adjust=False).mean()
    V_lvl = np.clip((vix - 15.0) / 20.0, 0.0, 1.0)
    V_exp = np.clip((vix / vix_ema20 - 1.0) / 0.35, 0.0, 1.0)
    P_stress = V_lvl * (0.40 + 0.60 * V_exp)

    rt = pd.Series(r_top_63, index=dates).ffill().fillna(0.0)
    rm = pd.Series(r_med_63, index=dates).ffill().fillna(0.0)
    spread = rt - rm
    D_disp = np.clip(rt / 0.15, 0.0, 1.0) * np.clip(spread / 0.10, 0.0, 1.0)

    # 2. Macro Health vs Narrow Opportunity
    H_macro = (1.0 - P_stress) * (0.45 * T_tr + 0.55 * B_norm)
    R_narrow = (1.0 - P_stress) * D_disp
    E_raw = np.maximum(H_macro, 0.85 * R_narrow)
    narrowness = np.clip(D_disp - B_norm, 0.0, 1.0)

    # 3. Breadth-Thrust / VIX-Crush Fast Re-Entry Trigger (with kill-switch)
    z_adv = adv.ewm(span=10, adjust=False).mean()
    ema20_n = n500.ewm(span=20, adjust=False).mean()
    armed = (B_sm.rolling(20).min() < 0.25) | (P_stress.rolling(20).max() > 0.55)
    trig_z = (z_adv > 0.60) & (z_adv.rolling(10).min() < 0.40)
    b20_min10 = b20.rolling(10).min()
    trig_b20 = (b20_min10 < 0.20) & ((b20 - b20_min10) >= 0.35)
    trig_vix = (vix <= 0.72 * vix.rolling(20).max()) & (n500 > ema20_n)
    raw_trig = (armed & (trig_z | trig_b20 | trig_vix)).values

    n_low20 = n500.rolling(20).min().values
    n500_v = n500.values
    vix_v = vix.values
    vix_e10 = vix_ema10.values
    E_floor = np.zeros(len(dates))
    active_days, swing_low, cooldown = -1, np.nan, 0
    for i in range(len(dates)):
        if cooldown > 0:
            cooldown -= 1
        if active_days >= 0:
            if (n500_v[i] < swing_low) or (vix_v[i] / max(vix_e10[i], 1e-6) > 1.25):
                active_days, swing_low, cooldown = -1, np.nan, 5
            else:
                active_days += 1
                if active_days >= 30:
                    active_days = -1
                else:
                    E_floor[i] = 0.80 * (1.0 - active_days / 30.0)
        if active_days < 0 and cooldown == 0 and raw_trig[i]:
            active_days = 0
            swing_low = n_low20[i]
            E_floor[i] = 0.80

    E_regime = np.clip(np.maximum(E_raw.values, E_floor), 0.0, 1.0)

    # 4. Trend-Filtered GOLDBEES weight inside Defensive Sleeve
    gold_ema100 = gold.ewm(span=100, adjust=False).mean()
    g_trend = np.clip(0.5 + 0.5 * (np.log(gold / gold_ema100) / 0.05), 0.0, 1.0)
    gold_vol20 = gold.pct_change().rolling(20, min_periods=10).std() * np.sqrt(252.0)
    gold_cap = np.minimum(0.75, 0.10 / np.maximum(gold_vol20.fillna(0.15), 0.05))
    gold_share_of_def = (gold_cap * g_trend).values

    # Also simple binary broad-market crash flag for A0 baseline comparison
    n50 = pd.Series(F["nifty50"], index=dates)
    n50_dma200 = n50.rolling(200).mean()
    broad_ok = ((n50 > n50_dma200) & (b200 >= 0.35)).values

    return {
        "T_tr": T_tr.values, "B_norm": B_norm.values, "P_stress": P_stress.values,
        "D_disp": D_disp.values, "H_macro": H_macro.values, "R_narrow": R_narrow.values,
        "E_raw": E_raw.values, "E_floor": E_floor, "E_regime": E_regime,
        "narrowness": narrowness.values, "gold_share_of_def": gold_share_of_def,
        "b50": b50.values, "b200": b200.values, "broad_ok": broad_ok,
    }


@dataclass
class Pos:
    j: int
    sym: str
    shares: float
    entry_px: float       # Tranche 1 entry price
    avg_cost: float       # Blended cost basis
    cost_amt: float       # Total rupees invested
    entry_day: int        # t index of T1 fill
    last_add_day: int     # t index of last pyramid fill
    tranches: int         # 1, 2, or 3
    peak_high: float
    peak_close: float
    stop_px: float
    init_stop: float
    phase: int = 1        # 1 = Probe (<+20%), 2 = Trend (+20..60%), 3 = Multibagger (>=+60%)
    trimmed_3a: bool = False
    last_climax_day: int = -999
    pending_exit: bool = False
    exit_reason: str = ""


@dataclass
class SimConfig:
    name: str
    alpha_mode: str = "resir_fip_ind"   # "comprs" | "resir_fip_ind" | "resir_fip_ind_antilot"
    universe_mask: str = "U_2cr"        # "U_2cr" | "U_5cr"
    exit_mode: str = "asym3"            # "fixed50" | "asym3"
    regime_mode: str = "continuous"     # "none" | "broad_only" | "continuous"
    defensive_mode: str = "tbill"       # "cash0" | "tbill" | "gold_tbill"
    rebal_every: int = 5                # evaluate entries/pyramids every 5 trading days (weekly)
    n_slots_bull: int = 10
    n_slots_narrow: int = 6
    starter_w_bull: float = 0.09        # 9% starter
    starter_w_narrow: float = 0.12      # 12% concentrated starter in narrow chop
    enable_pyramid: bool = True
    max_cost_w: float = 0.18            # max 18% cost basis via pyramiding
    max_mv_drift: float = 0.25          # let winners drift organically to 25% MV!
    equal_weight_rebal: bool = False    # True ONLY for A0/A1 equal-weight baselines
    hot_group_narrow: bool = True       # In narrow chop, strongly prefer Hot Groups / top LCM
    rt_cost_bps: float = 100.0          # 100 bps round-trip (50 bps/side) realistic NSE base!
    exec_lag: int = 1                   # 1 = T+1 Open, 2 = T+2 Open
    dd_throttle: bool = True            # Expert #2 progressive DD throttle
    block_circuits: bool = True         # Expert #4 mandatory UC/LC fill blocking
    p1_max_stop: float = 0.09           # Phase 1 max initial stop (9%)
    p2_peak_trail: float = 0.22         # Phase 2 peak drawdown trail (22%)
    p3_peak_trail: float = 0.30         # Phase 3 multibagger peak trail (30%)
    exclude_syms: Tuple[str, ...] = ()  # For Top-k Jackknife!
    exclude_clusters: Tuple[int, ...] = ()  # For Leave-One-Cluster-Out!


def build_alpha_matrix(F: dict, z_ind: np.ndarray, mode: str) -> np.ndarray:
    """Compute cross-sectional alpha score matrix strictly from causal precomputed z-scores."""
    U = F["U_2cr"]
    if mode == "comprs":
        return np.where(U, F["z_comprs"], np.nan)
    elif mode == "resir_fip_ind":
        # Pure 5.5-6.0 sigma core: ResIR_damped (45%) + FIP (30%) + Hybrid Ind/Cluster RS (25%)
        s = (
            0.45 * np.nan_to_num(F["z_resir_damped"], nan=0.0)
            + 0.30 * np.nan_to_num(F["z_fip"], nan=0.0)
            + 0.25 * np.nan_to_num(0.65 * np.nan_to_num(z_ind, nan=0.0) + 0.35 * np.nan_to_num(F["z_lcm"], nan=0.0), nan=0.0)
        )
        ok = U & np.isfinite(F["z_resir_damped"]) & np.isfinite(F["z_fip"])
        return np.where(ok, s, np.nan).astype(np.float32)
    elif mode == "resir_fip_ind_antilot":
        # Adds empirically verified Anti-Lottery (-RSV_Skew, t=+3.64) + Amihud Compression (+AIC, t=+2.26)
        s = (
            0.38 * np.nan_to_num(F["z_resir_damped"], nan=0.0)
            + 0.26 * np.nan_to_num(F["z_fip"], nan=0.0)
            + 0.20 * np.nan_to_num(0.65 * np.nan_to_num(z_ind, nan=0.0) + 0.35 * np.nan_to_num(F["z_lcm"], nan=0.0), nan=0.0)
            + 0.10 * np.nan_to_num(-F["z_rsv"], nan=0.0)
            + 0.06 * np.nan_to_num(F["z_aic"], nan=0.0)
        )
        ok = U & np.isfinite(F["z_resir_damped"]) & np.isfinite(F["z_fip"])
        return np.where(ok, s, np.nan).astype(np.float32)
    raise ValueError(mode)


def run_simulation(F: dict, alpha: np.ndarray, grp_hot: np.ndarray, reg: dict, cfg: SimConfig,
                   start_date: str = "2016-04-01", end_date: str = "2026-10-30") -> dict:
    """
    Full daily causal portfolio simulator with T+1/T+2 Open execution, UC/LC circuit fill-blocking,
    realistic per-side slippage, pyramiding, 3-phase asymmetric exits, and defensive sleeve.
    """
    dates = F["dates"]
    syms = F["symbols"]
    O, H, L, C = F["O"].astype(np.float64), F["H"].astype(np.float64), F["L"].astype(np.float64), F["C"].astype(np.float64)
    UC, LC = F["UC"], F["LC"]
    ema10, ema20, dma50, dma100, dma150, dma200 = (
        F["ema10"].astype(np.float64), F["ema20"].astype(np.float64),
        F["dma50"].astype(np.float64), F["dma100"].astype(np.float64),
        F["dma150"].astype(np.float64), F["dma200"].astype(np.float64),
    )
    atr14, atr20 = F["atr14"].astype(np.float64), F["atr20"].astype(np.float64)
    hi52 = F["hi52"].astype(np.float64)
    U = F[cfg.universe_mask].copy()
    if cfg.exclude_syms:
        ex_set = set(cfg.exclude_syms)
        for j, s in enumerate(syms):
            if s in ex_set:
                U[:, j] = False

    gold_c = F["gold_close"]
    gold_o = F["gold_open"]

    T, N = C.shape
    t_start = int(np.searchsorted(dates, pd.Timestamp(start_date)))
    t_end = int(np.searchsorted(dates, pd.Timestamp(end_date), side="right")) - 1
    t_start = max(t_start, 253)

    side_cost = (cfg.rt_cost_bps / 2.0) / 10000.0
    etf_side_cost = 7.5 / 10000.0  # 15 bps RT for GOLDBEES switch
    tbill_daily = (1.06) ** (1.0 / 252.0) - 1.0  # conservative 6.0% p.a. LiquidBeES/T-Bill

    cash = 1_000_000.0
    gold_shares = 0.0
    positions: Dict[int, Pos] = {}

    nav_hist = []
    date_hist = []
    eq_w_hist = []
    gold_w_hist = []
    cash_w_hist = []
    n_pos_hist = []
    peak_nav = 1_000_000.0
    dd_frozen = False

    # Trade & execution telemetry
    closed_trades = []
    uc_blocks = 0
    lc_deferrals = 0
    total_turnover_val = 0.0
    stock_pnl: Dict[str, float] = {}

    # Pending order queue: scheduled from signal close t_sig -> executed at t_sig + exec_lag Open
    # Each order dict: {"exec_t": int, "kind": "BUY"|"PYR"|"SELL"|"TRIM", "j": int, "target_val": float, "frac": float, "reason": str, ...}
    pending_orders: List[dict] = []

    def _cur_px(t_idx: int, j: int, use_open: bool = False) -> float:
        px = O[t_idx, j] if use_open else C[t_idx, j]
        if np.isfinite(px) and px > 0:
            return float(px)
        # Fallback to last valid close
        for k in range(t_idx - 1, max(t_idx - 15, -1), -1):
            if np.isfinite(C[k, j]) and C[k, j] > 0:
                return float(C[k, j])
        return 0.0

    def _port_nav(t_idx: int, use_open: bool = False) -> float:
        eq_v = sum(p.shares * _cur_px(t_idx, j, use_open) for j, p in positions.items())
        g_px = gold_o[t_idx] if use_open else gold_c[t_idx]
        g_v = gold_shares * (float(g_px) if np.isfinite(g_px) and g_px > 0 else 0.0)
        return cash + eq_v + g_v

    for t in range(t_start, t_end + 1):
        # 0. Accrue T-Bill daily carry on idle cash (if enabled)
        if cfg.defensive_mode in ("tbill", "gold_tbill") and cash > 0:
            cash *= (1.0 + tbill_daily)

        # 1. Execute pending orders scheduled for today's OPEN (<= t)
        still_pending = []
        # Process SELL / TRIM first to free cash
        sells_now = [od for od in pending_orders if od["exec_t"] <= t and od["kind"] in ("SELL", "TRIM")]
        buys_now = [od for od in pending_orders if od["exec_t"] <= t and od["kind"] in ("BUY", "PYR")]
        future_ord = [od for od in pending_orders if od["exec_t"] > t]

        for od in sells_now:
            j = od["j"]
            if j not in positions:
                continue
            pos = positions[j]
            # Mandatory Lower-Circuit Exit Block!
            if cfg.block_circuits and LC[t, j] == 1:
                lc_deferrals += 1
                od["exec_t"] = t + 1
                od["panic_bps"] = od.get("panic_bps", 0.0) + 75.0
                still_pending.append(od)
                continue
            px = _cur_px(t, j, use_open=True)
            if px <= 0:
                continue
            extra_slip = min(od.get("panic_bps", 0.0), 150.0) / 10000.0
            fill_px = px * (1.0 - side_cost - extra_slip)
            frac = float(od.get("frac", 1.0))
            sh_sell = pos.shares * frac
            proceeds = sh_sell * fill_px
            cost_sold = pos.cost_amt * frac
            pnl_rs = proceeds - cost_sold
            pnl_pct = (fill_px / pos.avg_cost - 1.0) * 100.0 if pos.avg_cost > 0 else 0.0
            cash += proceeds
            total_turnover_val += proceeds
            stock_pnl[pos.sym] = stock_pnl.get(pos.sym, 0.0) + pnl_rs
            if frac >= 0.999:
                closed_trades.append({
                    "sym": pos.sym, "entry_date": str(dates[pos.entry_day])[:10],
                    "exit_date": str(dates[t])[:10], "hold_days": t - pos.entry_day,
                    "pnl_pct": round(pnl_pct, 2), "pnl_rs": round(pnl_rs, 0),
                    "phase": pos.phase, "tranches": pos.tranches, "reason": od["reason"],
                })
                del positions[j]
            else:
                pos.shares -= sh_sell
                pos.cost_amt -= cost_sold
                pos.pending_exit = False

        # Liquidate GOLDBEES if needed to fund equity buys
        if buys_now and gold_shares > 0:
            need_cash = sum(od.get("target_val", 0.0) for od in buys_now)
            if need_cash > cash:
                g_px = float(gold_o[t])
                if np.isfinite(g_px) and g_px > 0:
                    sell_val = min(gold_shares * g_px, (need_cash - cash) * 1.02)
                    sh_g = sell_val / g_px
                    cash += sh_g * g_px * (1.0 - etf_side_cost)
                    gold_shares = max(0.0, gold_shares - sh_g)

        for od in buys_now:
            j = od["j"]
            # Mandatory Upper-Circuit Entry Block!
            if cfg.block_circuits and UC[t, j] == 1:
                uc_blocks += 1
                if od.get("retries", 0) < 1:
                    od["retries"] = od.get("retries", 0) + 1
                    od["exec_t"] = t + 1
                    still_pending.append(od)
                continue
            px = _cur_px(t, j, use_open=True)
            if px <= 0:
                continue
            fill_px = px * (1.0 + side_cost)
            avail = max(0.0, cash * 0.995)
            amt = min(float(od["target_val"]), avail)
            if amt < 15_000.0:
                continue
            sh = amt / fill_px
            cash -= amt
            total_turnover_val += amt
            if od["kind"] == "BUY" and j not in positions:
                # Initial stop computed relative to fill_px
                a14 = atr14[t - 1, j] if np.isfinite(atr14[t - 1, j]) else 0.03 * fill_px
                s_atr = fill_px - 2.2 * a14
                s_floor = fill_px * (1.0 - cfg.p1_max_stop)
                init_s = max(s_floor, min(s_atr, fill_px * 0.955))
                positions[j] = Pos(
                    j=j, sym=syms[j], shares=sh, entry_px=fill_px, avg_cost=fill_px,
                    cost_amt=amt, entry_day=t, last_add_day=t, tranches=1,
                    peak_high=fill_px, peak_close=fill_px, stop_px=init_s, init_stop=init_s,
                )
            elif od["kind"] == "PYR" and j in positions:
                pos = positions[j]
                new_sh = pos.shares + sh
                new_cost = pos.cost_amt + amt
                pos.shares = new_sh
                pos.cost_amt = new_cost
                pos.avg_cost = new_cost / new_sh
                pos.tranches += 1
                pos.last_add_day = t
                # Mandatory Risk-Neutral / Profit-Lock Stop Ratchet on Pyramid!
                if pos.tranches == 2:
                    pos.stop_px = max(pos.stop_px, pos.avg_cost * 0.98)
                else:
                    pos.stop_px = max(pos.stop_px, pos.avg_cost * 1.03)

        pending_orders = future_ord + still_pending

        # 2. Mark-to-Market at today's CLOSE & update position states
        nav_t = _port_nav(t, use_open=False)
        if nav_t > peak_nav:
            peak_nav = nav_t
        dd_t = 1.0 - nav_t / max(peak_nav, 1.0)

        # Progressive DD throttle (Expert #2)
        if cfg.dd_throttle:
            if dd_t >= 0.22:
                dd_frozen = True
            elif dd_frozen and dd_t < 0.16:
                dd_frozen = False
            k_dd = 0.0 if dd_frozen else (0.45 if dd_t >= 0.16 else (0.75 if dd_t >= 0.11 else 1.0))
        else:
            k_dd = 1.0

        # Record daily equity curve
        eq_val = sum(p.shares * _cur_px(t, j, False) for j, p in positions.items())
        g_val = gold_shares * (float(gold_c[t]) if np.isfinite(gold_c[t]) else 0.0)
        nav_hist.append(nav_t)
        date_hist.append(dates[t])
        eq_w_hist.append(eq_val / max(nav_t, 1.0))
        gold_w_hist.append(g_val / max(nav_t, 1.0))
        cash_w_hist.append(cash / max(nav_t, 1.0))
        n_pos_hist.append(len(positions))

        if t + cfg.exec_lag > t_end:
            continue

        # 3. DAILY EXIT & PHASE-TRANSITION EVALUATION (Strictly at Close t -> executes at t + exec_lag Open)
        for j, pos in list(positions.items()):
            if pos.pending_exit:
                continue
            c_t = C[t, j]
            h_t = H[t, j] if np.isfinite(H[t, j]) else c_t
            if not (np.isfinite(c_t) and c_t > 0):
                continue
            # Update peaks
            if h_t > pos.peak_high: pos.peak_high = h_t
            if c_t > pos.peak_close: pos.peak_close = c_t

            g_peak = pos.peak_high / pos.entry_px - 1.0
            g_cur = c_t / pos.avg_cost - 1.0
            held = t - pos.entry_day

            # One-way upward phase transitions
            if g_peak >= 0.60 and pos.phase < 3:
                pos.phase = 3
            elif g_peak >= 0.20 and pos.phase < 2:
                pos.phase = 2

            # Check delisting / prolonged halt (if stock has no valid bar for next 5+ sessions? No—STRICTLY CAUSAL!
            # We only see past bars; if stock wasn't updated today we just keep carrying until next valid bar)
            if cfg.exit_mode == "fixed50":
                # Old Baseline: fixed 50DMA break or -15% trailing stop from peak
                m50 = dma50[t, j]
                if (np.isfinite(m50) and c_t < m50) or (c_t < pos.peak_close * 0.85):
                    pos.pending_exit = True
                    pending_orders.append({"exec_t": t + cfg.exec_lag, "kind": "SELL", "j": j, "frac": 1.0, "reason": "FIXED_50DMA_OR_15TRAIL"})
                continue

            # --- EXPERT #2: 3-PHASE ASYMMETRIC EXIT ENGINE ---
            m50 = dma50[t, j]
            m50_prev = dma50[t - 1, j] if t > 0 else np.nan
            c_prev = C[t - 1, j] if t > 0 else np.nan
            m100 = dma100[t, j]
            m150 = dma150[t, j]
            e20 = ema20[t, j]

            if pos.phase == 1:
                # Breakeven ratchet at +1.5R (held >= 3d)
                init_r = max(pos.entry_px - pos.init_stop, 0.04 * pos.entry_px)
                if held >= 3 and c_t >= pos.entry_px + 1.5 * init_r:
                    pos.stop_px = max(pos.stop_px, pos.entry_px)
                # Hard stop
                if c_t < pos.stop_px:
                    pos.pending_exit = True
                    pending_orders.append({"exec_t": t + cfg.exec_lag, "kind": "SELL", "j": j, "frac": 1.0, "reason": "P1_STOP"})
                # Two-stage deadwood time-stop
                elif held >= 15 and g_cur < 0.03 and np.isfinite(e20) and c_t < e20:
                    pos.pending_exit = True
                    pending_orders.append({"exec_t": t + cfg.exec_lag, "kind": "SELL", "j": j, "frac": 1.0, "reason": "P1_TIME15"})
                elif held >= 35 and g_cur < 0.08:
                    pos.pending_exit = True
                    pending_orders.append({"exec_t": t + cfg.exec_lag, "kind": "SELL", "j": j, "frac": 1.0, "reason": "P1_TIME35"})

            elif pos.phase == 2:
                # Phase 2 (+20..60%): 2 consecutive closes below 50DMA, OR guaranteed +5% profit floor, OR -22% peak trail
                two_below_50 = (np.isfinite(m50) and np.isfinite(m50_prev) and np.isfinite(c_prev)
                                and c_t < m50 and c_prev < m50_prev)
                trail_p2 = cfg.p2_peak_trail * (0.85 if dd_t >= 0.15 else 1.0)
                if two_below_50:
                    pos.pending_exit = True
                    pending_orders.append({"exec_t": t + cfg.exec_lag, "kind": "SELL", "j": j, "frac": 1.0, "reason": "P2_2D_50DMA"})
                elif c_t < pos.avg_cost * 1.05:
                    pos.pending_exit = True
                    pending_orders.append({"exec_t": t + cfg.exec_lag, "kind": "SELL", "j": j, "frac": 1.0, "reason": "P2_PROFIT_FLOOR"})
                elif c_t < pos.peak_close * (1.0 - trail_p2):
                    pos.pending_exit = True
                    pending_orders.append({"exec_t": t + cfg.exec_lag, "kind": "SELL", "j": j, "frac": 1.0, "reason": "P2_PEAK_TRAIL"})

            else:
                # Phase 3 (>= +60% Multibagger Compounder!): let monsters run!
                # Secular exit: 2 consecutive closes below 100DMA OR wide vol-scaled 28-35% peak trail
                two_below_100 = (np.isfinite(m100) and np.isfinite(dma100[t - 1, j]) and np.isfinite(c_prev)
                                 and c_t < m100 and c_prev < dma100[t - 1, j])
                a20 = atr20[t, j] if np.isfinite(atr20[t, j]) else 0.03 * c_t
                trail_p3 = float(np.clip(5.0 * (a20 / c_t), cfg.p3_peak_trail - 0.02, cfg.p3_peak_trail + 0.05))
                if two_below_100 or (np.isfinite(m150) and c_t < m150):
                    pos.pending_exit = True
                    pending_orders.append({"exec_t": t + cfg.exec_lag, "kind": "SELL", "j": j, "frac": 1.0, "reason": "P3_100DMA_SECULAR"})
                elif c_t < pos.peak_close * (1.0 - trail_p3):
                    pos.pending_exit = True
                    pending_orders.append({"exec_t": t + cfg.exec_lag, "kind": "SELL", "j": j, "frac": 1.0, "reason": "P3_WIDE_TRAIL"})
                # Soft MV Drift-Cap Trim (ONLY trim excess above max_mv_drift down to drift - 4%, NEVER to EW!)
                elif (pos.shares * c_t / max(nav_t, 1.0)) > cfg.max_mv_drift:
                    cur_w = pos.shares * c_t / nav_t
                    trim_frac = (cur_w - (cfg.max_mv_drift - 0.04)) / cur_w
                    if trim_frac > 0.05:
                        pending_orders.append({"exec_t": t + cfg.exec_lag, "kind": "TRIM", "j": j, "frac": trim_frac, "reason": "DRIFT_CAP_TRIM"})

        # 4. REGIME TARGET EQUITY & REBALANCE / PYRAMID / ENTRY DECISIONS
        if cfg.regime_mode == "none":
            E_tgt = 1.0
            narr = 0.0
            is_crash = False
        elif cfg.regime_mode == "broad_only":
            E_tgt = 1.0 if reg["broad_ok"][t] else 0.25
            narr = 0.0
            is_crash = not reg["broad_ok"][t]
        else:
            E_tgt = float(reg["E_regime"][t])
            narr = float(reg["narrowness"][t])
            is_crash = float(reg["P_stress"][t]) > 0.65

        # Daily crash override: if P_stress > 0.65, trim Phase 1 probes immediately
        if is_crash and cfg.regime_mode == "continuous":
            for j, pos in list(positions.items()):
                if not pos.pending_exit and pos.phase == 1:
                    pos.pending_exit = True
                    pending_orders.append({"exec_t": t + cfg.exec_lag, "kind": "SELL", "j": j, "frac": 1.0, "reason": "CRASH_P1_CUT"})

        # Weekly rebalance / pyramid / entry gate (or immediate on Fast Re-Entry Thrust!)
        thrust_today = (cfg.regime_mode == "continuous") and (reg["E_floor"][t] >= 0.78)
        if ((t - t_start) % cfg.rebal_every == 0) or thrust_today:
            # Dynamic slot count & starter sizing from narrowness
            n_slots = int(round(cfg.n_slots_bull - (cfg.n_slots_bull - cfg.n_slots_narrow) * narr))
            w_start = cfg.starter_w_bull + (cfg.starter_w_narrow - cfg.starter_w_bull) * narr
            if cfg.equal_weight_rebal:
                w_start = 1.0 / max(n_slots, 1)

            # Equal-weight baseline trimming (ONLY for A0/A1 comparison to measure exact convexity loss!)
            if cfg.equal_weight_rebal and len(positions) > 0:
                target_each = (E_tgt / max(n_slots, 1)) * nav_t
                for j, pos in positions.items():
                    if pos.pending_exit: continue
                    mv = pos.shares * _cur_px(t, j, False)
                    if mv > target_each * 1.25:
                        frac = (mv - target_each) / mv
                        pending_orders.append({"exec_t": t + cfg.exec_lag, "kind": "TRIM", "j": j, "frac": frac, "reason": "EW_REBAL_TRIM"})

            # Current projected equity weight (excluding pending sells)
            active_eq = sum(p.shares * _cur_px(t, j, False) for j, p in positions.items() if not p.pending_exit)
            target_eq_val = E_tgt * nav_t
            buy_budget = max(0.0, target_eq_val - active_eq)

            # Priority 1: Profit-Funded Pyramiding into Proven Winners (Tranche 2 & Tranche 3)
            if cfg.enable_pyramid and k_dd > 0.4 and E_tgt >= 0.55 and buy_budget > 20_000.0:
                for j, pos in sorted(positions.items(), key=lambda kv: -kv[1].peak_close / max(kv[1].entry_px, 1e-6)):
                    if pos.pending_exit or pos.tranches >= 3 or buy_budget < 20_000.0:
                        continue
                    c_t = C[t, j]
                    if not (np.isfinite(c_t) and c_t > 0): continue
                    mv_w = (pos.shares * c_t) / max(nav_t, 1.0)
                    cost_w = pos.cost_amt / max(nav_t, 1.0)
                    if cost_w >= cfg.max_cost_w - 0.01 or mv_w >= 0.20:
                        continue
                    # Tranche 2: up >= +12% from T1, held >= 5d, above EMA10 & DMA50, strong alpha
                    ok_t2 = (pos.tranches == 1 and (t - pos.entry_day) >= 5
                             and (c_t / pos.entry_px - 1.0) >= 0.12
                             and np.isfinite(ema10[t, j]) and c_t > ema10[t, j]
                             and np.isfinite(alpha[t, j]) and alpha[t, j] > 0.8)
                    # Tranche 3: up >= +28% from avg_cost, >= 15d since T2, DD < 10%, elite alpha
                    ok_t3 = (pos.tranches == 2 and dd_t < 0.10 and (t - pos.last_add_day) >= 15
                             and (c_t / pos.avg_cost - 1.0) >= 0.28
                             and np.isfinite(dma50[t, j]) and c_t > dma50[t, j]
                             and np.isfinite(alpha[t, j]) and alpha[t, j] > 1.2)
                    if ok_t2 or ok_t3:
                        add_w = min(0.50 * w_start, cfg.max_cost_w - cost_w)
                        add_val = min(add_w * nav_t, buy_budget)
                        if add_val >= 20_000.0:
                            pending_orders.append({"exec_t": t + cfg.exec_lag, "kind": "PYR", "j": j, "target_val": add_val, "reason": f"PYR_T{pos.tranches+1}"})
                            buy_budget -= add_val

            # Priority 2: New Cold Entries (up to n_slots & buy_budget)
            open_slots = n_slots - sum(1 for p in positions.values() if not p.pending_exit)
            if open_slots > 0 and buy_budget > 20_000.0 and k_dd > 0.0 and E_tgt >= 0.35:
                # Candidate eligibility: in U, above DMA50 & DMA150, within 20% of 52W high, finite alpha, ATR/C <= 0.075
                sc = alpha[t].astype(np.float64)
                ok_cand = (
                    U[t] & np.isfinite(sc) & np.isfinite(C[t]) & np.isfinite(dma50[t])
                    & (C[t] > dma50[t])
                    & (np.isnan(dma150[t]) | (C[t] > dma150[t]))
                    & (np.isnan(hi52[t]) | (C[t] >= 0.78 * hi52[t]))
                    & (np.isnan(atr14[t]) | (atr14[t] / np.maximum(C[t], 1.0) <= 0.075))
                )
                # In narrow chop (narr > 0.25), give Hot Groups strong priority (filter to Hot Groups if >= 4 exist!)
                if cfg.hot_group_narrow and narr > 0.25:
                    hot_cand = ok_cand & grp_hot[t]
                    if hot_cand.sum() >= max(open_slots, 4):
                        ok_cand = hot_cand

                cand_idx = np.flatnonzero(ok_cand)
                # Exclude already held
                cand_idx = np.array([j for j in cand_idx if j not in positions], dtype=np.int32)
                if len(cand_idx) > 0:
                    order = cand_idx[np.argsort(sc[cand_idx])[::-1]]
                    for j in order[:open_slots]:
                        if buy_budget < 20_000.0:
                            break
                        # Size starter scaled by k_dd and capped by remaining buy_budget
                        t_val = min(w_start * k_dd * nav_t, buy_budget)
                        if t_val >= 20_000.0:
                            pending_orders.append({"exec_t": t + cfg.exec_lag, "kind": "BUY", "j": int(j), "target_val": t_val, "reason": "ENTRY"})
                            buy_budget -= t_val

            # 5. DEFENSIVE SLEEVE REBALANCE (GOLDBEES + LIQUIDBEES on idle cash)
            if cfg.defensive_mode == "gold_tbill":
                g_px = float(gold_c[t])
                if np.isfinite(g_px) and g_px > 0:
                    # Allocate gold share of (nav - target_eq_val)
                    w_def = max(0.0, 1.0 - max(E_tgt, active_eq / max(nav_t, 1.0)))
                    tgt_gold_val = w_def * float(reg["gold_share_of_def"][t]) * nav_t
                    cur_gold_val = gold_shares * g_px
                    # Deadband 5% NAV to avoid churn
                    if abs(tgt_gold_val - cur_gold_val) >= 0.05 * nav_t:
                        g_open_next = float(gold_o[t + 1]) if t + 1 < T and np.isfinite(gold_o[t + 1]) else g_px
                        if tgt_gold_val > cur_gold_val:
                            spend = min(tgt_gold_val - cur_gold_val, max(0.0, cash - buy_budget) * 0.98)
                            if spend > 15_000.0:
                                gold_shares += (spend * (1.0 - etf_side_cost)) / g_open_next
                                cash -= spend
                        else:
                            sell_v = cur_gold_val - tgt_gold_val
                            sh_s = min(gold_shares, sell_v / g_px)
                            cash += sh_s * g_open_next * (1.0 - etf_side_cost)
                            gold_shares -= sh_s

    # Add open mark-to-market PnL to stock_pnl attribution
    for j, pos in positions.items():
        mv = pos.shares * _cur_px(t_end, j, False)
        stock_pnl[pos.sym] = stock_pnl.get(pos.sym, 0.0) + (mv - pos.cost_amt)

    nav_s = pd.Series(nav_hist, index=pd.DatetimeIndex(date_hist))
    eq_w_s = pd.Series(eq_w_hist, index=nav_s.index)
    g_w_s = pd.Series(gold_w_hist, index=nav_s.index)
    c_w_s = pd.Series(cash_w_hist, index=nav_s.index)

    def _metrics(s: pd.Series) -> dict:
        if len(s) < 20:
            return {"cagr": np.nan, "ret": np.nan, "max_dd": np.nan, "vol": np.nan, "sharpe": np.nan, "calmar": np.nan}
        yrs = (s.index[-1] - s.index[0]).days / 365.25
        tot = float(s.iloc[-1] / s.iloc[0] - 1.0)
        cagr = ((s.iloc[-1] / s.iloc[0]) ** (1.0 / max(yrs, 0.1)) - 1.0) * 100.0
        rets = s.pct_change().dropna()
        vol = float(rets.std() * np.sqrt(252.0)) * 100.0
        # Excess Sharpe over 6% Indian Rf
        rf_d = 0.06 / 252.0
        sr = float(((rets.mean() - rf_d) / max(rets.std(), 1e-9)) * np.sqrt(252.0))
        dd = float((s / s.cummax() - 1.0).min()) * 100.0
        calmar = cagr / max(abs(dd), 0.1)
        return {
            "ret": round(tot * 100.0, 1), "cagr": round(cagr, 2), "max_dd": round(dd, 2),
            "vol": round(vol, 1), "sharpe": round(sr, 2), "calmar": round(calmar, 2),
        }

    is_s = nav_s.loc["2016-04-01":"2021-12-31"]
    oos_s = nav_s.loc["2022-01-01":"2026-10-30"]
    reg_out = {}
    for rname, d1, d2 in REGIMES_7:
        sub = nav_s.loc[d1:d2]
        reg_out[rname] = _metrics(sub)

    yrs_tot = (nav_s.index[-1] - nav_s.index[0]).days / 365.25
    avg_nav = float(nav_s.mean())
    ann_turn = (total_turnover_val / 2.0) / max(avg_nav * yrs_tot, 1.0) * 100.0

    # Win rate & payoff ratio
    wins = [x["pnl_pct"] for x in closed_trades if x["pnl_pct"] > 0]
    losses = [x["pnl_pct"] for x in closed_trades if x["pnl_pct"] <= 0]
    win_rate = len(wins) / max(len(closed_trades), 1) * 100.0
    payoff = (np.mean(wins) / max(abs(np.mean(losses)), 1e-6)) if (wins and losses) else 0.0

    top5_winners = sorted(stock_pnl.items(), key=lambda kv: -kv[1])[:8]
    return {
        "name": cfg.name,
        "full": _metrics(nav_s),
        "is": _metrics(is_s),
        "oos": _metrics(oos_s),
        "regimes": reg_out,
        "avg_eq_pct": round(float(eq_w_s.mean()) * 100.0, 1),
        "avg_gold_pct": round(float(g_w_s.mean()) * 100.0, 1),
        "avg_cash_pct": round(float(c_w_s.mean()) * 100.0, 1),
        "avg_pos": round(float(np.mean(n_pos_hist)), 1),
        "n_closed": len(closed_trades),
        "win_rate": round(win_rate, 1),
        "avg_win": round(float(np.mean(wins)), 1) if wins else 0.0,
        "avg_loss": round(float(np.mean(losses)), 1) if losses else 0.0,
        "payoff": round(float(payoff), 2),
        "ann_turn_pct": round(ann_turn, 0),
        "uc_blocks": uc_blocks,
        "lc_deferrals": lc_deferrals,
        "top_winners": [(s, round(v / 1e5, 2)) for s, v in top5_winners],
        "nav_series": nav_s,
    }


def main():
    t0 = time.time()
    F = load_panel()
    z_ind, grp_hot, r_top_63, r_med_63 = build_industry_rs_hybrid(F)
    reg = compute_regime_series(F, r_top_63, r_med_63)

    # Precompute alpha matrices
    A_comprs = build_alpha_matrix(F, z_ind, "comprs")
    A_core = build_alpha_matrix(F, z_ind, "resir_fip_ind")
    A_anti = build_alpha_matrix(F, z_ind, "resir_fip_ind_antilot")

    # Benchmarks (Nifty 50 & Survivorship-Free EW U_2cr)
    dates = F["dates"]
    m_span = (dates >= pd.Timestamp("2016-04-01")) & (dates <= pd.Timestamp("2026-10-30"))
    n50_s = pd.Series(F["nifty50"][m_span], index=dates[m_span])
    # Compute EW U_2cr daily chain
    C = F["C"].astype(np.float64)
    U = F["U_2cr"]
    ew_nav = [1_000_000.0]
    idx_span = np.flatnonzero(m_span)
    for k in range(1, len(idx_span)):
        t_p, t_c = idx_span[k - 1], idx_span[k]
        ok = U[t_p] & np.isfinite(C[t_p]) & np.isfinite(C[t_c]) & (C[t_p] > 0)
        r = np.clip(C[t_c, ok] / C[t_p, ok] - 1.0, -0.5, 0.5).mean() if ok.sum() > 20 else 0.0
        ew_nav.append(ew_nav[-1] * (1.0 + r))
    ew_s = pd.Series(ew_nav, index=dates[m_span])

    def _bm(s):
        def _m(x):
            yrs = (x.index[-1] - x.index[0]).days / 365.25
            cagr = ((x.iloc[-1] / x.iloc[0]) ** (1.0 / max(yrs, 0.1)) - 1.0) * 100.0
            r = x.pct_change().dropna()
            sr = float(((r.mean() - 0.06 / 252.0) / max(r.std(), 1e-9)) * np.sqrt(252.0))
            dd = float((x / x.cummax() - 1.0).min()) * 100.0
            return {"cagr": round(cagr, 2), "max_dd": round(dd, 2), "sharpe": round(sr, 2), "calmar": round(cagr / max(abs(dd), 0.1), 2)}
        return {"full": _m(s), "is": _m(s.loc["2016-04-01":"2021-12-31"]), "oos": _m(s.loc["2022-01-01":"2026-10-30"]),
                "regimes": {rn: _m(s.loc[d1:d2]) for rn, d1, d2 in REGIMES_7}}

    bm_n50 = _bm(n50_s)
    bm_ew = _bm(ew_s)
    print(f"\n[BENCH] NIFTY_50     : Full CAGR={bm_n50['full']['cagr']:+6.2f}% (DD {bm_n50['full']['max_dd']:6.2f}%) | IS={bm_n50['is']['cagr']:+6.2f}% | OOS={bm_n50['oos']['cagr']:+6.2f}%")
    print(f"[BENCH] EW_LIQUID_2CR: Full CAGR={bm_ew['full']['cagr']:+6.2f}% (DD {bm_ew['full']['max_dd']:6.2f}%) | IS={bm_ew['is']['cagr']:+6.2f}% | OOS={bm_ew['oos']['cagr']:+6.2f}%")

    # Progressive Ablation Ladder (ALL at realistic 100 bps RT + UC/LC circuit blocking!)
    configs = [
        (SimConfig("A0_CompRS_EW_Base", alpha_mode="comprs", exit_mode="fixed50", regime_mode="broad_only",
                   defensive_mode="cash0", n_slots_bull=12, n_slots_narrow=12, enable_pyramid=False,
                   equal_weight_rebal=True, hot_group_narrow=False, dd_throttle=False, rt_cost_bps=100.0), A_comprs),

        (SimConfig("A1_ResIR_FIP_Ind_EW", alpha_mode="resir_fip_ind", exit_mode="fixed50", regime_mode="broad_only",
                   defensive_mode="cash0", n_slots_bull=12, n_slots_narrow=12, enable_pyramid=False,
                   equal_weight_rebal=True, hot_group_narrow=False, dd_throttle=False, rt_cost_bps=100.0), A_core),

        (SimConfig("A2_AsymExit_LetRun_Cash0", alpha_mode="resir_fip_ind", exit_mode="asym3", regime_mode="broad_only",
                   defensive_mode="cash0", n_slots_bull=10, n_slots_narrow=10, starter_w_bull=0.10, starter_w_narrow=0.10,
                   enable_pyramid=False, equal_weight_rebal=False, hot_group_narrow=False, dd_throttle=True, rt_cost_bps=100.0), A_core),

        (SimConfig("A3_Pyramid_Narrow_Cash0", alpha_mode="resir_fip_ind", exit_mode="asym3", regime_mode="continuous",
                   defensive_mode="cash0", n_slots_bull=10, n_slots_narrow=6, starter_w_bull=0.09, starter_w_narrow=0.12,
                   enable_pyramid=True, max_cost_w=0.18, max_mv_drift=0.25, hot_group_narrow=True, dd_throttle=True, rt_cost_bps=100.0), A_core),

        (SimConfig("A4_FullRegime_TBill6", alpha_mode="resir_fip_ind", exit_mode="asym3", regime_mode="continuous",
                   defensive_mode="tbill", n_slots_bull=10, n_slots_narrow=6, starter_w_bull=0.09, starter_w_narrow=0.12,
                   enable_pyramid=True, max_cost_w=0.18, max_mv_drift=0.25, hot_group_narrow=True, dd_throttle=True, rt_cost_bps=100.0), A_core),

        (SimConfig("A5_FullRegime_GoldTBill", alpha_mode="resir_fip_ind", exit_mode="asym3", regime_mode="continuous",
                   defensive_mode="gold_tbill", n_slots_bull=10, n_slots_narrow=6, starter_w_bull=0.09, starter_w_narrow=0.12,
                   enable_pyramid=True, max_cost_w=0.18, max_mv_drift=0.25, hot_group_narrow=True, dd_throttle=True, rt_cost_bps=100.0), A_core),

        (SimConfig("A6_AntiLot_Conc8_TBill", alpha_mode="resir_fip_ind_antilot", exit_mode="asym3", regime_mode="continuous",
                   defensive_mode="tbill", n_slots_bull=8, n_slots_narrow=5, starter_w_bull=0.11, starter_w_narrow=0.14,
                   enable_pyramid=True, max_cost_w=0.20, max_mv_drift=0.26, hot_group_narrow=True, dd_throttle=True, rt_cost_bps=100.0), A_anti),

        (SimConfig("A7_AntiLot_Conc8_Gold", alpha_mode="resir_fip_ind_antilot", exit_mode="asym3", regime_mode="continuous",
                   defensive_mode="gold_tbill", n_slots_bull=8, n_slots_narrow=5, starter_w_bull=0.11, starter_w_narrow=0.14,
                   enable_pyramid=True, max_cost_w=0.20, max_mv_drift=0.26, hot_group_narrow=True, dd_throttle=True, rt_cost_bps=100.0), A_anti),

        (SimConfig("A8_AntiLot_Conc8_NoRegime", alpha_mode="resir_fip_ind_antilot", exit_mode="asym3", regime_mode="none",
                   defensive_mode="tbill", n_slots_bull=8, n_slots_narrow=8, starter_w_bull=0.11, starter_w_narrow=0.11,
                   enable_pyramid=True, max_cost_w=0.20, max_mv_drift=0.26, hot_group_narrow=False, dd_throttle=False, rt_cost_bps=100.0), A_anti),

        (SimConfig("A9_AntiLot_Conc8_Gold_40bps", alpha_mode="resir_fip_ind_antilot", exit_mode="asym3", regime_mode="continuous",
                   defensive_mode="gold_tbill", n_slots_bull=8, n_slots_narrow=5, starter_w_bull=0.11, starter_w_narrow=0.14,
                   enable_pyramid=True, max_cost_w=0.20, max_mv_drift=0.26, hot_group_narrow=True, dd_throttle=True, rt_cost_bps=40.0), A_anti),
    ]

    results = {"benchmarks": {"NIFTY_50": bm_n50, "EW_LIQUID_2CR": bm_ew}, "ablations": {}}
    print("\n=== 10.6Y ABLATION LADDER (100 bps RT + T+1 OPEN + UC/LC CIRCUIT BLOCKS, unless noted) ===")
    print(f"{'Architecture':28s} | {'Full CAGR':>9s} {'MaxDD':>7s} {'SR':>5s} {'Cal':>5s} | {'IS CAGR':>8s} {'OOS CAGR':>8s} {'OOS SR':>6s} | {'Eq%':>5s} {'Gld%':>5s} {'Payoff':>6s} {'UC/LC':>7s}")
    print("-" * 126)

    for cfg, amat in configs:
        res = run_simulation(F, amat, grp_hot, reg, cfg)
        f, isr, oosr = res["full"], res["is"], res["oos"]
        print(f"{cfg.name:28s} | {f['cagr']:+8.2f}% {f['max_dd']:6.2f}% {f['sharpe']:5.2f} {f['calmar']:5.2f} | "
              f"{isr['cagr']:+7.2f}% {oosr['cagr']:+7.2f}% {oosr['sharpe']:6.2f} | "
              f"{res['avg_eq_pct']:4.1f}% {res['avg_gold_pct']:4.1f}% {res['payoff']:5.2f}x {res['uc_blocks']:3d}/{res['lc_deferrals']:<3d}")
        res_clean = {k: v for k, v in res.items() if k != "nav_series"}
        results["ablations"][cfg.name] = res_clean

    # Print 7-Regime Breakdown for top variants
    print("\n=== 7-REGIME BREAKDOWN (CAGR / MaxDD) ===")
    show_keys = ["A0_CompRS_EW_Base", "A4_FullRegime_TBill6", "A5_FullRegime_GoldTBill", "A6_AntiLot_Conc8_TBill", "A7_AntiLot_Conc8_Gold"]
    hdr = f"{'Regime':26s} | {'NIFTY50':>13s} | " + " | ".join(f"{k[:15]:>15s}" for k in show_keys)
    print(hdr)
    print("-" * len(hdr))
    for rn, _, _ in REGIMES_7:
        nb = bm_n50["regimes"][rn]
        row = f"{rn:26s} | {nb['cagr']:+6.1f}/{nb['max_dd']:5.1f}% | "
        bits = []
        for k in show_keys:
            rm = results["ablations"][k]["regimes"][rn]
            bits.append(f"{rm['cagr']:+6.1f}/{rm['max_dd']:6.1f}%")
        print(row + " | ".join(bits))

    print("\n=== TOP WINNERS ATTRIBUTION (A7_AntiLot_Conc8_Gold) ===")
    print("  Top 8 PnL contributors (Rs Lakhs):", results["ablations"]["A7_AntiLot_Conc8_Gold"]["top_winners"])
    print("  Win rate:", results["ablations"]["A7_AntiLot_Conc8_Gold"]["win_rate"], "% | Avg Win:",
          results["ablations"]["A7_AntiLot_Conc8_Gold"]["avg_win"], "% | Avg Loss:",
          results["ablations"]["A7_AntiLot_Conc8_Gold"]["avg_loss"], "% | Payoff:",
          results["ablations"]["A7_AntiLot_Conc8_Gold"]["payoff"], "x | Ann Turn:",
          results["ablations"]["A7_AntiLot_Conc8_Gold"]["ann_turn_pct"], "%")

    out_path = os.path.join(OUT_DIR, "ablation_results.json")
    with open(out_path, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\n[DONE] Saved ablation lab results in {time.time()-t0:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
