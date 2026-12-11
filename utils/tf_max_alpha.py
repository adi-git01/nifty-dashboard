"""
Frozen Forward Techno-Funda Max-Alpha Engine (`TF-MaxAlpha` + `G4c V3-Cycle Shielded`)
======================================================================================
Locked, strictly Point-in-Time (PIT) Techno-Funda Compounder & Dual-Book Engine
validated across 10.3 years (2016-07 -> 2026-10) on 2,358 NSE stocks (>=Rs 5 Cr/d,
dynamic liquidity impact, +92d SEBI lag, T+1 Open, UC/LC, 6% T-Bill):

  Book 1 — TF-MaxAlpha (Full Throttle, 15 EW slots):
    - 10Y Net CAGR: 28.2% | Sharpe: 1.00 | MaxDD: -37.9% | Calmar: 0.75
    - Dual-MaxAlpha (Breadth 55/30 w/ V3-Lean): 28.8% CAGR | 1.09 Sharpe | -28.8% MaxDD | 1.00 Calmar (8/8 starts)

  Book 2 — G4c (V3-Cycle Shielded, 15 EW slots):
    - Adds two V3-Cycle shields: (a) Ban HARD_EXIT sectors (only CLEAN_STAGE2 / START_v3),
      and (b) V3-Cycle Continuous Market Throttle (20%..100% + Chronic Bear Clamp <=25%)
    - 10Y Net CAGR: 26.5% | Sharpe: 1.16 | MaxDD: -21.9% | Calmar: 1.21 (67% avg invested)
    - 2023-26 Regime: +34.7% CAGR | 1.51 Sharpe | -13.1% MaxDD | 8/8 staggered starts med 1.12 Sharpe / -22.2% DD

Zero lookahead, zero mutation of V3-Lean / V3-Cycle / OptComp-V22.
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm

from utils import cycle_pulse as cp, v3_lean as v3
from utils.atomic_io import atomic_json_dump, atomic_to_csv
from utils.nifty1000_list import SUB_INDUSTRY_MAP

# ===================================================================== FROZEN CONFIG
INCEPTION_SIGNAL_DATE = "2026-12-08"   # Day-0 signals -> Tranche 1 fills next NSE Open
INITIAL_CAPITAL = 1_000_000.0          # Rs 10,00,000 per book (Rs 2,50,000 x 4 staggered tranches)
N_TRANCHES = 4
TRANCHE_STAGGER_SESSIONS = 5           # Weekly stagger across 4 tranches
REBAL_EVERY_SESSIONS = 21              # ~Monthly per tranche
N_SLOTS = 15                           # High-conviction 15 equal-weight slots
EXIT_RANK_MAX = 40                     # Hysteresis rank buffer inside eligible pool
MAX_PER_SECTOR = 3                     # Max 3 stocks per Clean56 sub-industry
MIN_TURN_CR = 5.0                      # Institutional Rs 5 Cr/d 20d median turnover floor
MIN_PRICE = 20.0
MIN_DIST_52WH_RATIO = 0.82             # Within 18% of 52-week high
SALES_YOY_MIN = 10.0                   # Double-digit revenue growth
PAT_YOY_MIN = 16.0                     # Mid-teens+ profit growth + operating leverage (PAT >= Sales)
ROCE_MIN = 12.0                        # Clears cost of capital (non-financials)
OPM_CHG_MIN = -0.5                     # Expanding/stable margins (non-financials)
ANNUAL_PIT_LAG_DAYS = 92               # Strict SEBI annual filing lag (Mar 31 -> Jul 1)
RT_COST_BPS = 100.0                    # 50 bps per side
TBILL_ANNUAL_RATE = 0.06               # 6% LIQUIDBEES cash yield
BREADTH_HI = 55.0                      # Dual-MaxAlpha Broad Risk-On threshold (% > 200-DMA)
BREADTH_LO = 30.0                      # Dual-MaxAlpha Freeze threshold (% > 200-DMA)

FINANCIAL_INDS = {
    "Banks", "Banks_Core", "Finance", "Insurance",
    "Capital Markets", "Financial Technology (Fintech)", "MFI_Microfinance",
}

STATE_FILE = "data/tf_max_alpha_state.json"
SNAPSHOT_FILE = "data/tf_max_alpha_snapshot.json"
EQUITY_FILE = "data/tf_max_alpha_equity_curve.csv"
TRADE_LOG_FILE = "data/tf_max_alpha_trade_log.csv"

FROZEN_SPEC = {
    "version": "TF-MaxAlpha-Frozen-2026-12-08",
    "inception_signal_date": INCEPTION_SIGNAL_DATE,
    "universe": f"NSE EQ/BE/BZ, Close>={MIN_PRICE}, MedTurn20>={MIN_TURN_CR}Cr, HardSurvBlocked",
    "price_gate": f"Close>DMA200, DMA50>DMA200, Close>={MIN_DIST_52WH_RATIO}*High52W",
    "funda_gate": f"PIT(+{ANNUAL_PIT_LAG_DAYS}d): SalesYoY>={SALES_YOY_MIN}%, PATYoY>={PAT_YOY_MIN}%, PAT>=Sales, ROCE>={ROCE_MIN}%, dOPM>={OPM_CHG_MIN}pp, NoInvTrap, No3YNegCFO",
    "score": "50% V3B_Tech(50% Ret12M10d + 50% RawFIP126) + 50% FundZ(25% Sales + 30% PAT + 15% dOPM + 15% ROCE + 15% dROCE) + 0.25*Top5_V3Cycle",
    "portfolio": f"{N_TRANCHES}x{TRANCHE_STAGGER_SESSIONS}d stagger/{REBAL_EVERY_SESSIONS}d, {N_SLOTS} EW slots, max {MAX_PER_SECTOR}/sector, exit C<=DMA100 or rank>{EXIT_RANK_MAX}",
    "dual_allocator": f"b200>{BREADTH_HI}%: 60% V3-Lean / 40% TF | {BREADTH_LO}-{BREADTH_HI}%: 25% V3-Lean / 75% TF | <{BREADTH_LO}%: 40% TF / 60% Cash",
    "execution": f"T+1 Open, {RT_COST_BPS}bps RT, UC block, LC defer, {int(TBILL_ANNUAL_RATE*100)}% T-Bill",
}
RULE_HASH = hashlib.sha256(json.dumps(FROZEN_SPEC, sort_keys=True).encode()).hexdigest()[:12]

G4C_FROZEN_SPEC = {
    **FROZEN_SPEC,
    "version": "G4c-V3Cycle-Shielded-Frozen-2026-12-08",
    "sector_shield": "Allow ONLY V3-Cycle CLEAN_STAGE2 / START_v3 sub-industries (ban HARD_EXIT; exit immediately on HARD_EXIT flip)",
    "market_throttle": "V3-Cycle Continuous Market Throttle (20%..100%, Chronic Bear Clamp <=25% on rot_6m>=4; idle cash earns 6% T-Bill)",
}
G4C_RULE_HASH = hashlib.sha256(json.dumps(G4C_FROZEN_SPEC, sort_keys=True).encode()).hexdigest()[:12]


def _rank_normal_z(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = np.full(len(arr), np.nan, dtype=np.float64)
    valid = mask & np.isfinite(arr)
    n = int(valid.sum())
    if n < 5:
        return out
    vals = arr[valid]
    order = np.argsort(vals, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(1, n + 1, dtype=np.float64)
    u = ranks / (n + 1.0)
    out[valid] = np.clip(norm.ppf(u), -3.0, 3.0)
    return out


def compute_dual_allocation(b200_pct: float) -> Dict[str, object]:
    """3-state orthogonal Breadth-Adaptive Dual-MaxAlpha allocator (Expert 4, validated 8/8 starts)."""
    b = float(b200_pct) if np.isfinite(b200_pct) else 50.0
    if b > BREADTH_HI:
        return {
            "regime": "BROAD_RISK_ON",
            "label": "🟢 Broad Risk-On",
            "b200_pct": round(b, 1),
            "v3_lean_pct": 60,
            "tf_max_alpha_pct": 40,
            "cash_pct": 0,
            "rationale": f"Broad market participation ({b:.1f}% > 200-DMA): lean into V3-Lean pure momentum while keeping 40% Techno-Funda core.",
        }
    if b >= BREADTH_LO:
        return {
            "regime": "NARROW_QUALITY",
            "label": "🟡 Narrow / Earnings-Discriminating",
            "b200_pct": round(b, 1),
            "v3_lean_pct": 25,
            "tf_max_alpha_pct": 75,
            "cash_pct": 0,
            "rationale": f"Narrow breadth ({b:.1f}% > 200-DMA): tilt 75% into TF-MaxAlpha earnings compounders to avoid choppy momentum whipsaws.",
        }
    return {
        "regime": "BREADTH_FREEZE",
        "label": "🔴 Breadth Freeze (Defensive)",
        "b200_pct": round(b, 1),
        "v3_lean_pct": 0,
        "tf_max_alpha_pct": 40,
        "cash_pct": 60,
        "rationale": f"Severe breadth washout ({b:.1f}% < 30% > 200-DMA): pause pure momentum, park 60% in LIQUIDBEES (6% T-Bill), hold 40% highest-conviction compounders.",
    }


def load_pit_annual_fundamentals(root: str = ".", as_of: Optional[pd.Timestamp] = None) -> pd.DataFrame:
    """Load strictly PIT-lagged (+92d SEBI lag) annual fundamentals per symbol as of `as_of`."""
    dfs = []
    for fn in ("data/fundamentals_annual.csv", "data/fundamentals_annual_extra.csv"):
        p = os.path.join(root, fn)
        if os.path.exists(p):
            try:
                dfs.append(pd.read_csv(p, usecols=["ticker", "period", "field", "value"]))
            except Exception:
                continue
    if not dfs:
        return pd.DataFrame()

    fa = pd.concat(dfs, ignore_index=True)
    fa["sym"] = fa["ticker"].astype(str).str.replace(".NS", "", regex=False).str.strip().str.upper()
    fa["period"] = pd.to_datetime(fa["period"], errors="coerce")
    fa["value"] = pd.to_numeric(fa["value"], errors="coerce")
    fa = fa.dropna(subset=["period", "value"])
    fa = fa[fa["period"].dt.month.isin([3, 6, 9, 12])]
    need = {"sales", "np", "opm", "roce", "roe", "cfo", "fixed_assets", "cwip"}
    fa = fa[fa["field"].isin(need)].drop_duplicates(["sym", "period", "field"], keep="first")

    if as_of is not None:
        cutoff = pd.Timestamp(as_of).normalize() - pd.Timedelta(days=ANNUAL_PIT_LAG_DAYS)
        fa = fa[fa["period"] <= cutoff]
    if fa.empty:
        return pd.DataFrame()

    piv = fa.pivot_table(index=["sym", "period"], columns="field", values="value", aggfunc="last").sort_index()
    for f in need:
        if f not in piv.columns:
            piv[f] = np.nan

    g = piv.groupby(level=0)
    prev_sales = g["sales"].shift(1)
    prev_np = g["np"].shift(1)
    prev_opm = g["opm"].shift(1)
    prev_roce = g["roce"].shift(1)
    prev_fa = g["fixed_assets"].shift(1)

    piv["sales_yoy"] = np.where((prev_sales > 1.0) & piv["sales"].notna(), (piv["sales"] / prev_sales - 1.0) * 100.0, np.nan)
    piv["pat_yoy"] = np.where(
        (prev_np > 1.0) & piv["np"].notna(),
        (piv["np"] / prev_np - 1.0) * 100.0,
        np.where((prev_np <= 0.0) & (piv["np"] > 5.0), 150.0, np.nan),
    )
    piv["sales_yoy"] = piv["sales_yoy"].clip(-80.0, 300.0)
    piv["pat_yoy"] = piv["pat_yoy"].clip(-100.0, 300.0)
    piv["d_opm"] = (piv["opm"] - prev_opm).clip(-30.0, 30.0)
    piv["d_roce"] = (piv["roce"] - prev_roce).clip(-30.0, 30.0)
    piv["roce_eff"] = piv["roce"].fillna(piv["roe"])

    cfo3 = g["cfo"].rolling(3, min_periods=2).sum().reset_index(level=0, drop=True)
    np3 = g["np"].rolling(3, min_periods=2).sum().reset_index(level=0, drop=True)
    piv["bad_cash_3y"] = np.where((np3 > 10.0) & cfo3.notna() & (cfo3 < 0.0), 1.0, 0.0)
    cap_add = np.where(prev_fa > 1.0, (piv["fixed_assets"].fillna(0) + piv["cwip"].fillna(0) - prev_fa) / prev_fa * 100.0, np.nan)
    piv["inv_trap"] = np.where((cap_add >= 25.0) & (piv["d_roce"] <= -2.0), 1.0, 0.0)

    latest = piv.reset_index().sort_values(["sym", "period"]).groupby("sym", as_index=False).last()
    if as_of is not None:
        latest = latest[(pd.Timestamp(as_of).normalize() - (latest["period"] + pd.Timedelta(days=ANNUAL_PIT_LAG_DAYS))).dt.days <= 460]
    return latest.set_index("sym")


def _load_v3cycle_pulse_info(root: str = ".", panel: Optional[dict] = None, t: Optional[int] = None) -> Dict[str, object]:
    """Return strictly causal V3-Cycle sector states, Top-5 sectors, and Continuous Throttle (20..100%)."""
    # Prefer strictly causal PIT computation from panel if full NSE panel is available
    if panel is not None and t is not None and t >= 200 and "nifty50" in panel:
        try:
            from utils import v3_cycle_book as vcb
            deliv = vcb._load_delivery_panel(root=root)
            grp, pmeta = vcb._pit_cycle_pulse_at(panel, t, deliv)
            if grp is not None and not grp.empty:
                st_map = dict(zip(grp["industry"].astype(str), grp["v3_state"].astype(str)))
                rk = pd.to_numeric(grp["v3_rank"], errors="coerce")
                top5 = set(grp.loc[rk.notna() & (rk <= 5), "industry"].astype(str))
                clean = {k for k, v in st_map.items() if v in ("CLEAN_STAGE2", "START_v3")}
                return {
                    "sector_states": st_map,
                    "top5_sectors": top5,
                    "clean_sectors": clean,
                    "throttle_pct": float(pmeta.get("throttle_pct", 50.0)),
                    "regime": str(pmeta.get("regime", "NORMAL")),
                    "rot_6m": int(pmeta.get("rot_6m", 0)),
                }
        except Exception:
            pass

    # Fallback: precomputed data/sub_industry_cycle_pulse.csv
    p = os.path.join(root, "data", "sub_industry_cycle_pulse.csv")
    if os.path.exists(p):
        try:
            df = pd.read_csv(p)
            if not df.empty and "industry" in df.columns:
                st_map = dict(zip(df["industry"].astype(str), df.get("v3_state", "").astype(str)))
                rk = pd.to_numeric(df.get("v3_rank"), errors="coerce")
                top5 = set(df.loc[rk.notna() & (rk <= 5), "industry"].astype(str))
                clean = {k for k, v in st_map.items() if v in ("CLEAN_STAGE2", "START_v3")}
                thr = float(pd.to_numeric(df.get("throttle_pct"), errors="coerce").dropna().iloc[0]) if "throttle_pct" in df.columns and df["throttle_pct"].notna().any() else 50.0
                reg = str(df["mkt_regime"].dropna().iloc[0]) if "mkt_regime" in df.columns and df["mkt_regime"].notna().any() else "NORMAL"
                return {
                    "sector_states": st_map,
                    "top5_sectors": top5,
                    "clean_sectors": clean,
                    "throttle_pct": thr,
                    "regime": reg,
                    "rot_6m": 0,
                }
        except Exception:
            pass

    return {
        "sector_states": {},
        "top5_sectors": set(),
        "clean_sectors": set(),
        "throttle_pct": 100.0,
        "regime": "NORMAL",
        "rot_6m": 0,
    }


def compute_tf_signals_at_day(
    panel: dict,
    t: int,
    *,
    root: str = ".",
    funda_df: Optional[pd.DataFrame] = None,
    top5_sectors: Optional[set[str]] = None,
    cycle_info: Optional[Dict[str, object]] = None,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Compute strictly causal TF-MaxAlpha AND G4c (V3-Cycle Shielded) signals at session t."""
    C = panel["C"]
    H = panel["H"]
    TURN = panel["TURN"]
    IS_EQ = panel["IS_EQ"]
    syms = panel["symbols"]
    dates = panel["dates"]
    dt = pd.Timestamp(dates[t])
    dt_str = str(dates[t])[:10]
    N = len(syms)

    # Hard surveillance block (GSM / ESM / ASM-IV / T2T)
    surv_map = panel.get("surveillance") or (v3._load_surveillance_map(root=root) if hasattr(v3, "_load_surveillance_map") else {})
    hard_blocked = np.zeros(N, dtype=bool)
    for j, s in enumerate(syms):
        info = surv_map.get(s, "")
        if isinstance(info, dict):
            hard_blocked[j] = bool(info.get("hard_block", False))
        elif isinstance(info, str) and info:
            hard_blocked[j] = any(k in info.upper() for k in ("GSM", "ESM", "STAGE IV", "STAGE 4", "T2T"))

    c_t = C[t].astype(np.float64)
    dma50 = np.nanmean(C[max(0, t - 49):t + 1], axis=0) if t >= 40 else np.full(N, np.nan)
    dma100 = np.nanmean(C[max(0, t - 99):t + 1], axis=0) if t >= 80 else np.full(N, np.nan)
    dma200 = np.nanmean(C[max(0, t - 199):t + 1], axis=0) if t >= 160 else np.full(N, np.nan)
    hi52 = np.nanmax(H[max(0, t - 251):t + 1], axis=0) if t >= 60 else np.full(N, np.nan)
    # TURN from v3.build_recent_panel() is already in Rs Crores!
    med_turn_cr = np.nanmedian(TURN[max(0, t - 19):t + 1], axis=0)

    # Market breadth (% of liquid EQ stocks > 200-DMA) for Dual-MaxAlpha allocator
    liq_mask = IS_EQ[t].astype(bool) & np.isfinite(c_t) & (c_t >= MIN_PRICE) & np.isfinite(med_turn_cr) & (med_turn_cr >= 2.0) & np.isfinite(dma200) & (dma200 > 0)
    b200_pct = float(np.mean(c_t[liq_mask] > dma200[liq_mask]) * 100.0) if liq_mask.sum() >= 30 else 50.0
    dual_alloc = compute_dual_allocation(b200_pct)

    # Ret_12M_10d and RawFIP_126
    ret_12m_10d = np.full(N, np.nan, dtype=np.float64)
    if t >= 252:
        base = C[t - 252].astype(np.float64)
        top = C[t - 10].astype(np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            ret_12m_10d = np.where((base > 0) & np.isfinite(top), (top / base - 1.0) * 100.0, np.nan)

    fip_126 = np.full(N, np.nan, dtype=np.float64)
    if t >= 126:
        win = C[t - 126:t + 1].astype(np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            dret = win[1:] / win[:-1] - 1.0
        valid_d = np.isfinite(dret)
        cnt_d = valid_d.sum(axis=0)
        pos_d = np.where(valid_d, dret > 0.0, False).sum(axis=0)
        fip_126 = np.where(cnt_d >= 90, pos_d / np.maximum(cnt_d, 1) * 100.0, np.nan)

    # Strict PIT annual fundamentals as of dt
    f_df = load_pit_annual_fundamentals(root=root, as_of=dt) if funda_df is None else funda_df
    sales_yoy = np.full(N, np.nan, dtype=np.float64)
    pat_yoy = np.full(N, np.nan, dtype=np.float64)
    d_opm = np.full(N, np.nan, dtype=np.float64)
    roce = np.full(N, np.nan, dtype=np.float64)
    d_roce = np.full(N, np.nan, dtype=np.float64)
    bad_cash = np.zeros(N, dtype=bool)
    inv_trap = np.zeros(N, dtype=bool)

    if f_df is not None and not f_df.empty:
        for j, s in enumerate(syms):
            if s in f_df.index:
                r = f_df.loc[s]
                sales_yoy[j] = float(r["sales_yoy"]) if pd.notna(r["sales_yoy"]) else np.nan
                pat_yoy[j] = float(r["pat_yoy"]) if pd.notna(r["pat_yoy"]) else np.nan
                d_opm[j] = float(r["d_opm"]) if pd.notna(r["d_opm"]) else np.nan
                roce[j] = float(r["roce_eff"]) if pd.notna(r["roce_eff"]) else np.nan
                d_roce[j] = float(r["d_roce"]) if pd.notna(r["d_roce"]) else np.nan
                bad_cash[j] = bool(r["bad_cash_3y"] == 1.0)
                inv_trap[j] = bool(r["inv_trap"] == 1.0)

    cinfo = _load_v3cycle_pulse_info(root=root, panel=panel, t=t) if cycle_info is None else cycle_info
    sec_states = cinfo.get("sector_states") or {}
    t5 = set(cinfo.get("top5_sectors") or set()) if top5_sectors is None else set(top5_sectors)
    clean_secs = set(cinfo.get("clean_sectors") or set())

    ind_names = [SUB_INDUSTRY_MAP.get(s + ".NS", "Unknown") for s in syms]
    is_fin = np.array([ind in FINANCIAL_INDS for ind in ind_names], dtype=bool)
    in_top5 = np.array([ind in t5 for ind in ind_names], dtype=bool)
    in_clean_sec = np.array([ind in clean_secs for ind in ind_names], dtype=bool)
    v3_st_arr = [sec_states.get(ind, "UNMAPPED") for ind in ind_names]

    # Exact locked eligibility gates (TF-MaxAlpha Full)
    elig = (
        IS_EQ[t].astype(bool)
        & (~hard_blocked)
        & np.isfinite(c_t) & (c_t >= MIN_PRICE)
        & np.isfinite(med_turn_cr) & (med_turn_cr >= MIN_TURN_CR)
        & np.isfinite(ret_12m_10d)
        & np.isfinite(dma200) & (c_t > dma200)
        & np.isfinite(dma50) & (dma50 > dma200)
        & np.isfinite(hi52) & (c_t >= MIN_DIST_52WH_RATIO * hi52)
        & np.isfinite(sales_yoy) & (sales_yoy >= SALES_YOY_MIN)
        & np.isfinite(pat_yoy) & (pat_yoy >= PAT_YOY_MIN)
        & (pat_yoy >= sales_yoy)
        & (is_fin | (np.isfinite(roce) & (roce >= ROCE_MIN)))
        & (is_fin | (np.isfinite(d_opm) & (d_opm >= OPM_CHG_MIN)))
        & (~bad_cash)
        & (~inv_trap)
    )

    def _score_mask(mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        zr12 = np.nan_to_num(_rank_normal_z(ret_12m_10d, mask), nan=-3.0)
        zfip = np.nan_to_num(_rank_normal_z(fip_126, mask), nan=0.0)
        zt = 0.50 * zr12 + 0.50 * zfip
        zsy = np.nan_to_num(_rank_normal_z(sales_yoy, mask), nan=0.0)
        zpy = np.nan_to_num(_rank_normal_z(pat_yoy, mask), nan=0.0)
        zom = np.nan_to_num(_rank_normal_z(d_opm, mask), nan=0.0)
        zrc = np.nan_to_num(_rank_normal_z(roce, mask), nan=0.0)
        zdr = np.nan_to_num(_rank_normal_z(d_roce, mask), nan=0.0)
        zf = 0.25 * zsy + 0.30 * zpy + 0.15 * zom + 0.15 * zrc + 0.15 * zdr
        sc = np.where(mask, 0.50 * zt + 0.50 * zf + 0.25 * in_top5.astype(float), np.nan)
        return zt, zf, sc

    z_tech, z_fund, score = _score_mask(elig)

    # G4c Shielded mask: strict V3-Cycle CLEAN_STAGE2 / START_v3 sub-industries only (ban HARD_EXIT)
    g4c_elig = elig & in_clean_sec
    _, _, g4c_score = _score_mask(g4c_elig)

    rows = []
    for j in np.flatnonzero(elig):
        rows.append({
            "j": int(j),
            "symbol": syms[j],
            "ticker": syms[j] + ".NS",
            "industry": ind_names[j],
            "v3_state": v3_st_arr[j],
            "top5_sector": bool(in_top5[j]),
            "g4c_eligible": bool(g4c_elig[j]),
            "g4c_score": round(float(g4c_score[j]), 3) if np.isfinite(g4c_score[j]) else np.nan,
            "close": round(float(c_t[j]), 2),
            "dma100": round(float(dma100[j]), 2) if np.isfinite(dma100[j]) else np.nan,
            "dist_dma100_pct": round((float(c_t[j]) / float(dma100[j]) - 1.0) * 100.0, 1) if (np.isfinite(dma100[j]) and dma100[j] > 0) else np.nan,
            "med_turn_cr": round(float(med_turn_cr[j]), 1),
            "sales_yoy": round(float(sales_yoy[j]), 1),
            "pat_yoy": round(float(pat_yoy[j]), 1),
            "d_opm": round(float(d_opm[j]), 1) if np.isfinite(d_opm[j]) else np.nan,
            "roce": round(float(roce[j]), 1) if np.isfinite(roce[j]) else np.nan,
            "d_roce": round(float(d_roce[j]), 1) if np.isfinite(d_roce[j]) else np.nan,
            "ret_12m_10d_pct": round(float(ret_12m_10d[j]), 1),
            "fip_ppos_pct": round(float(fip_126[j]), 1) if np.isfinite(fip_126[j]) else np.nan,
            "z_tech": round(float(z_tech[j]), 2),
            "z_fund": round(float(z_fund[j]), 2),
            "tf_score": round(float(score[j]), 3),
        })
    ranked = pd.DataFrame(rows)
    if not ranked.empty:
        ranked = ranked.sort_values("tf_score", ascending=False).reset_index(drop=True)
        ranked["rank"] = np.arange(1, len(ranked) + 1, dtype=int)
        # Assign 1-based G4c rank strictly within g4c_eligible rows
        ranked["g4c_rank"] = pd.Series(pd.NA, index=ranked.index, dtype="Int64")
        g4c_sub = ranked[ranked["g4c_eligible"]].sort_values("g4c_score", ascending=False)
        if not g4c_sub.empty:
            ranked.loc[g4c_sub.index, "g4c_rank"] = np.arange(1, len(g4c_sub) + 1, dtype=int)

    meta = {
        "as_of": dt_str,
        "rule_hash": RULE_HASH,
        "g4c_rule_hash": G4C_RULE_HASH,
        "eligible_count": int(len(ranked)),
        "g4c_eligible_count": int(ranked["g4c_eligible"].sum()) if not ranked.empty else 0,
        "g4c_throttle_pct": round(float(cinfo.get("throttle_pct", 100.0)), 1),
        "g4c_regime": str(cinfo.get("regime", "NORMAL")),
        "g4c_rot_6m": int(cinfo.get("rot_6m", 0)),
        "top5_sectors": sorted(t5),
        "clean_sectors": sorted(clean_secs),
        "sector_states": sec_states,
        "dual_allocation": dual_alloc,
    }
    return ranked, meta


def _empty_tranches() -> list[dict]:
    return [
        {"id": i, "cash": INITIAL_CAPITAL / N_TRANCHES, "positions": {}, "pending_sells": [], "pending_buys": []}
        for i in range(N_TRANCHES)
    ]


def _empty_state(start_date: str) -> dict:
    return {
        "rule_hash": RULE_HASH,
        "g4c_rule_hash": G4C_RULE_HASH,
        "inception_date": start_date,
        "last_date": None,
        "sessions_live": 0,
        "tranches": _empty_tranches(),
        "g4c_tranches": _empty_tranches(),
    }


def _execute_open_fills(tranches: list[dict], book_label: str, dt_str: str, day_i: int,
                        t: int, sym_to_j: dict, O: np.ndarray, UC: np.ndarray, LC: np.ndarray,
                        one_way: float, tbill_daily: float, new_trades: list[dict]) -> None:
    for tr in tranches:
        if day_i > 0:
            tr["cash"] = float(tr["cash"]) * (1.0 + tbill_daily)

        still_sell = []
        for sym in list(tr.get("pending_sells", [])):
            if sym not in tr["positions"]:
                continue
            j = sym_to_j.get(sym)
            if j is None or LC[t, j] or not np.isfinite(O[t, j]) or O[t, j] <= 0:
                still_sell.append(sym)
                continue
            px = float(O[t, j])
            pos = tr["positions"].pop(sym)
            gross = float(pos["shares"]) * px
            net = gross * (1.0 - one_way)
            tr["cash"] = float(tr["cash"]) + net
            new_trades.append({
                "date": dt_str, "book": book_label, "tranche": tr["id"] + 1, "action": "SELL", "symbol": sym,
                "industry": pos.get("industry", ""), "price": round(px, 2),
                "shares": round(float(pos["shares"]), 4), "value": round(net, 2),
                "pnl_pct": round((px / float(pos["entry_px"]) - 1.0) * 100.0, 2),
                "reason": pos.get("exit_reason", "Rebalance"),
            })
        tr["pending_sells"] = still_sell

        for order in list(tr.get("pending_buys", [])):
            sym = order["symbol"]
            tgt = float(order["target_val"])
            j = sym_to_j.get(sym)
            if j is None or UC[t, j] or not np.isfinite(O[t, j]) or O[t, j] <= 0:
                continue
            spend = min(tgt, float(tr["cash"]))
            if spend < 1000.0:
                continue
            px = float(O[t, j])
            shares = (spend * (1.0 - one_way)) / px
            tr["cash"] = float(tr["cash"]) - spend
            if sym in tr["positions"]:
                old = tr["positions"][sym]
                tot_sh = float(old["shares"]) + shares
                old["entry_px"] = (float(old["shares"]) * float(old["entry_px"]) + shares * px) / tot_sh
                old["shares"] = tot_sh
            else:
                tr["positions"][sym] = {
                    "shares": shares, "entry_px": px, "entry_date": dt_str,
                    "industry": order.get("industry", ""),
                }
            new_trades.append({
                "date": dt_str, "book": book_label, "tranche": tr["id"] + 1, "action": "BUY", "symbol": sym,
                "industry": order.get("industry", ""), "price": round(px, 2),
                "shares": round(shares, 4), "value": round(spend, 2),
                "pnl_pct": 0.0, "reason": f"Rank #{order.get('rank', '?')}",
            })
        tr["pending_buys"] = []


def _mark_book(tranches: list[dict], C: np.ndarray, t: int, sym_to_j: dict) -> Tuple[float, float]:
    tot_nav = 0.0
    tot_cash = 0.0
    for tr in tranches:
        tot_cash += float(tr["cash"])
        nav_tr = float(tr["cash"])
        for sym, pos in tr["positions"].items():
            j = sym_to_j.get(sym)
            px = float(C[t, j]) if (j is not None and np.isfinite(C[t, j]) and C[t, j] > 0) else float(pos["entry_px"])
            nav_tr += float(pos["shares"]) * px
        tot_nav += nav_tr
    return tot_nav, tot_cash


def _rebalance_single_tranche(tr: dict, ranked_book: pd.DataFrame, rank_col: str,
                              C: np.ndarray, dma100_vec: np.ndarray, t: int, sym_to_j: dict,
                              gross_cap: float = 1.0, ban_hard_exit_states: Optional[dict] = None) -> None:
    rank_map = dict(zip(ranked_book["symbol"], ranked_book[rank_col])) if not ranked_book.empty else {}
    for sym, pos in tr["positions"].items():
        if sym in tr["pending_sells"]:
            continue
        j = sym_to_j.get(sym)
        px = float(C[t, j]) if (j is not None and np.isfinite(C[t, j])) else float(pos["entry_px"])
        d100 = float(dma100_vec[j]) if (j is not None and np.isfinite(dma100_vec[j])) else np.nan
        rk = rank_map.get(sym, 9999)
        ind = str(pos.get("industry", "Unknown"))
        if ban_hard_exit_states is not None and ban_hard_exit_states.get(ind, "HARD_EXIT") not in ("CLEAN_STAGE2", "START_v3"):
            pos["exit_reason"] = f"Sector {ban_hard_exit_states.get(ind, 'HARD_EXIT')}"
            tr["pending_sells"].append(sym)
        elif np.isfinite(d100) and px <= d100:
            pos["exit_reason"] = f"Close<=DMA100 ({px:.1f}<={d100:.1f})"
            tr["pending_sells"].append(sym)
        elif rk > EXIT_RANK_MAX:
            pos["exit_reason"] = f"Rank>{EXIT_RANK_MAX} (#{rk})"
            tr["pending_sells"].append(sym)

    est_nav = float(tr["cash"])
    kept = set()
    sec_cnt: Dict[str, int] = {}
    for sym, pos in tr["positions"].items():
        j = sym_to_j.get(sym)
        px = float(C[t, j]) if (j is not None and np.isfinite(C[t, j])) else float(pos["entry_px"])
        est_nav += float(pos["shares"]) * px
        if sym not in tr["pending_sells"]:
            kept.add(sym)
            ind = pos.get("industry", "Unknown")
            sec_cnt[ind] = sec_cnt.get(ind, 0) + 1

    kept_mv = sum(
        float(tr["positions"][s]["shares"]) * (float(C[t, sym_to_j[s]]) if s in sym_to_j and np.isfinite(C[t, sym_to_j[s]]) else float(tr["positions"][s]["entry_px"]))
        for s in kept
    )
    target_eq = est_nav * float(np.clip(gross_cap, 0.20, 1.00))
    free_cash = max(0.0, target_eq - kept_mv)
    slots_free = max(0, N_SLOTS - len(kept))
    if slots_free > 0 and free_cash >= 2000.0 and not ranked_book.empty:
        picks = []
        for r in ranked_book.itertuples():
            if r.symbol in kept or r.symbol in tr["pending_sells"]:
                continue
            ind = str(r.industry or "Unknown")
            if ind != "Unknown" and sec_cnt.get(ind, 0) >= MAX_PER_SECTOR:
                continue
            picks.append(r)
            sec_cnt[ind] = sec_cnt.get(ind, 0) + 1
            if len(picks) >= slots_free:
                break
        if picks:
            per = free_cash / len(picks)
            tr["pending_buys"] = [
                {"symbol": p.symbol, "industry": p.industry, "rank": int(getattr(p, rank_col)), "target_val": round(per, 2)}
                for p in picks
            ]


def _summarize_book_state(tranches: list[dict], C: np.ndarray, t_last: int, sym_to_j: dict, day_now: int) -> dict:
    tot_nav = 0.0
    tot_cash = 0.0
    agg_hold: Dict[str, dict] = {}
    action_queue: List[dict] = []
    tranche_sched: List[dict] = []
    for tr in tranches:
        tot_cash += float(tr["cash"])
        tr_mv = 0.0
        for sym, pos in tr["positions"].items():
            j = sym_to_j.get(sym)
            px = float(C[t_last, j]) if (j is not None and np.isfinite(C[t_last, j])) else float(pos["entry_px"])
            mv = float(pos["shares"]) * px
            tr_mv += mv
            if sym not in agg_hold:
                agg_hold[sym] = {"symbol": sym, "industry": pos.get("industry", ""), "shares": 0.0, "cost": 0.0, "mv": 0.0, "price": px, "tranches": 0}
            agg_hold[sym]["shares"] += float(pos["shares"])
            agg_hold[sym]["cost"] += float(pos["shares"]) * float(pos["entry_px"])
            agg_hold[sym]["mv"] += mv
            agg_hold[sym]["tranches"] += 1
        tot_nav += float(tr["cash"]) + tr_mv

        for sym in tr.get("pending_sells", []):
            action_queue.append({"tranche": tr["id"] + 1, "action": "SELL", "symbol": sym, "reason": tr["positions"].get(sym, {}).get("exit_reason", "Exit")})
        for ob in tr.get("pending_buys", []):
            action_queue.append({"tranche": tr["id"] + 1, "action": "BUY", "symbol": ob["symbol"], "industry": ob.get("industry", ""), "rank": ob.get("rank"), "target_val": ob.get("target_val")})

        offset = tr["id"] * TRANCHE_STAGGER_SESSIONS
        if day_now <= offset:
            rem = offset - day_now
        else:
            rem = REBAL_EVERY_SESSIONS - ((day_now - offset) % REBAL_EVERY_SESSIONS)
            if rem == REBAL_EVERY_SESSIONS:
                rem = 0
        tranche_sched.append({
            "tranche": tr["id"] + 1, "nav": round(float(tr["cash"]) + tr_mv, 2),
            "cash": round(float(tr["cash"]), 2), "positions": len(tr["positions"]),
            "next_rebal_in_sessions": int(rem),
        })

    holdings_list = []
    for sym, h in sorted(agg_hold.items(), key=lambda kv: kv[1]["mv"], reverse=True):
        avg_c = h["cost"] / max(h["shares"], 1e-9)
        holdings_list.append({
            "symbol": sym, "industry": h["industry"], "tranches": h["tranches"],
            "avg_cost": round(avg_c, 2), "price": round(h["price"], 2),
            "value": round(h["mv"], 2), "weight_pct": round(h["mv"] / max(tot_nav, 1.0) * 100.0, 2),
            "pnl_pct": round((h["price"] / avg_c - 1.0) * 100.0, 2) if avg_c > 0 else 0.0,
        })

    return {
        "nav": round(tot_nav, 2),
        "return_pct": round((tot_nav / INITIAL_CAPITAL - 1.0) * 100.0, 2),
        "equity_pct": round((1.0 - tot_cash / max(tot_nav, 1.0)) * 100.0, 1),
        "cash_pct": round((tot_cash / max(tot_nav, 1.0)) * 100.0, 1),
        "holdings_count": len(holdings_list),
        "holdings": holdings_list,
        "action_queue": action_queue,
        "tranche_schedule": tranche_sched,
    }


def update_forward_tf_book(root: str = ".", *, panel: Optional[dict] = None,
                           funda_df: Optional[pd.DataFrame] = None,
                           cycle_info: Optional[Dict[str, object]] = None) -> dict:
    """Idempotent daily EOD forward paper-trading updater for BOTH TF-MaxAlpha & G4c Shielded books."""
    if panel is None:
        panel = v3.build_recent_panel(root=root)

    cal = pd.DatetimeIndex(panel["dates"])
    syms = panel["symbols"]
    sym_to_j = {s: j for j, s in enumerate(syms)}
    O = panel["O"].astype(np.float64)
    C = panel["C"].astype(np.float64)
    UC = panel["UC"].astype(bool)
    LC = panel["LC"].astype(bool)
    T = len(cal)

    st_path = os.path.join(root, STATE_FILE)
    snap_path = os.path.join(root, SNAPSHOT_FILE)
    eq_path = os.path.join(root, EQUITY_FILE)
    tr_path = os.path.join(root, TRADE_LOG_FILE)

    t_incept = int(np.searchsorted(cal, pd.Timestamp(INCEPTION_SIGNAL_DATE), side="left"))
    if t_incept >= T:
        t_incept = T - 1

    if os.path.exists(st_path):
        with open(st_path, "r", encoding="utf-8") as fh:
            state = json.load(fh)
        if "g4c_tranches" not in state:
            state["g4c_tranches"] = _empty_tranches()
            state["g4c_rule_hash"] = G4C_RULE_HASH
        last_dt = pd.Timestamp(state["last_date"]) if state.get("last_date") else None
        start_t = int(np.searchsorted(cal, last_dt, side="right")) if last_dt is not None else t_incept
    else:
        state = _empty_state(str(cal[t_incept])[:10])
        start_t = t_incept

    one_way = (RT_COST_BPS / 2.0) / 10000.0
    tbill_daily = (1.0 + TBILL_ANNUAL_RATE) ** (1.0 / 252.0) - 1.0

    new_eq_rows: List[dict] = []
    new_trades: List[dict] = []
    last_ranked = pd.DataFrame()
    last_meta: Dict[str, object] = {}

    if start_t >= T:
        if os.path.exists(snap_path):
            with open(snap_path, "r", encoding="utf-8") as fh:
                existing = json.load(fh)
            if "g4c_nav" in existing:
                return existing
        last_ranked, last_meta = compute_tf_signals_at_day(panel, T - 1, root=root, funda_df=funda_df, cycle_info=cycle_info)

    for t in range(start_t, T):
        dt_str = str(cal[t])[:10]
        day_i = int(state["sessions_live"])

        # 1. Execute T+1 Open fills for BOTH books
        _execute_open_fills(state["tranches"], "TF-MaxAlpha", dt_str, day_i, t, sym_to_j, O, UC, LC, one_way, tbill_daily, new_trades)
        _execute_open_fills(state["g4c_tranches"], "G4c-Shielded", dt_str, day_i, t, sym_to_j, O, UC, LC, one_way, tbill_daily, new_trades)

        # 2. Compute strictly causal Close signals & mark-to-market NAVs
        ranked, meta = compute_tf_signals_at_day(panel, t, root=root, funda_df=funda_df, cycle_info=cycle_info)
        last_ranked, last_meta = ranked, meta
        dma100_vec = np.nanmean(C[max(0, t - 99):t + 1], axis=0) if t >= 80 else np.full(len(syms), np.nan)

        tf_nav, tf_cash = _mark_book(state["tranches"], C, t, sym_to_j)
        g4c_nav, g4c_cash = _mark_book(state["g4c_tranches"], C, t, sym_to_j)

        # 3. Rebalance whichever staggered tranche is due on session t
        due_tr = None
        for k_tr in range(N_TRANCHES):
            if day_i >= k_tr * TRANCHE_STAGGER_SESSIONS and (day_i - k_tr * TRANCHE_STAGGER_SESSIONS) % REBAL_EVERY_SESSIONS == 0:
                due_tr = k_tr
                break

        if due_tr is not None:
            # Book 1: TF-MaxAlpha Full Throttle (100% gross cap, no sector ban)
            _rebalance_single_tranche(
                state["tranches"][due_tr], ranked, "rank", C, dma100_vec, t, sym_to_j,
                gross_cap=1.0, ban_hard_exit_states=None,
            )
            # Book 2: G4c V3-Cycle Shielded (All-Clean sectors only + Continuous Throttle 20..100%)
            ranked_g4c = ranked[ranked["g4c_eligible"]].sort_values("g4c_rank") if (not ranked.empty and "g4c_eligible" in ranked.columns) else pd.DataFrame()
            g4c_cap = float(meta.get("g4c_throttle_pct", 50.0)) / 100.0
            _rebalance_single_tranche(
                state["g4c_tranches"][due_tr], ranked_g4c, "g4c_rank", C, dma100_vec, t, sym_to_j,
                gross_cap=g4c_cap, ban_hard_exit_states=meta.get("sector_states") or {},
            )

        new_eq_rows.append({
            "date": dt_str,
            "tf_nav": round(tf_nav, 2),
            "tf_return_pct": round((tf_nav / INITIAL_CAPITAL - 1.0) * 100.0, 2),
            "cash_pct": round((tf_cash / max(tf_nav, 1.0)) * 100.0, 1),
            "g4c_nav": round(g4c_nav, 2),
            "g4c_return_pct": round((g4c_nav / INITIAL_CAPITAL - 1.0) * 100.0, 2),
            "g4c_cash_pct": round((g4c_cash / max(g4c_nav, 1.0)) * 100.0, 1),
            "g4c_throttle_pct": meta.get("g4c_throttle_pct", 50.0),
            "eligible_count": int(meta.get("eligible_count", 0)),
            "g4c_eligible_count": int(meta.get("g4c_eligible_count", 0)),
            "b200_pct": meta["dual_allocation"]["b200_pct"],
            "dual_regime": meta["dual_allocation"]["regime"],
            "nifty50": round(float(panel["nifty50"][t]), 2),
            "nifty500": round(float(panel["nifty500"][t]), 2),
        })
        state["last_date"] = dt_str
        state["sessions_live"] = day_i + 1

    os.makedirs(os.path.join(root, "data"), exist_ok=True)
    atomic_json_dump(state, st_path)

    if new_eq_rows:
        eq_new = pd.DataFrame(new_eq_rows)
        if os.path.exists(eq_path):
            eq_old = pd.read_csv(eq_path)
            eq_all = pd.concat([eq_old, eq_new], ignore_index=True).drop_duplicates("date", keep="last").sort_values("date")
        else:
            eq_all = eq_new
        atomic_to_csv(eq_all, eq_path, index=False)

    if new_trades:
        tr_new = pd.DataFrame(new_trades)
        if os.path.exists(tr_path):
            tr_old = pd.read_csv(tr_path)
            tr_all = pd.concat([tr_old, tr_new], ignore_index=True)
        else:
            tr_all = tr_new
        atomic_to_csv(tr_all, tr_path, index=False)

    t_last = T - 1
    day_now = int(state["sessions_live"])
    s_tf = _summarize_book_state(state["tranches"], C, t_last, sym_to_j, day_now)
    s_g4 = _summarize_book_state(state["g4c_tranches"], C, t_last, sym_to_j, day_now)

    def _clean_records(df: pd.DataFrame) -> list[dict]:
        if df.empty:
            return []
        out = []
        for rec in df.drop(columns=["j"], errors="ignore").to_dict("records"):
            out.append({k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in rec.items()})
        return out

    top_picks = _clean_records(last_ranked.head(25)) if not last_ranked.empty else []
    g4c_df = last_ranked[last_ranked["g4c_eligible"]].sort_values("g4c_rank") if (not last_ranked.empty and "g4c_eligible" in last_ranked.columns) else pd.DataFrame()
    g4c_top = _clean_records(g4c_df.head(25)) if not g4c_df.empty else []

    snapshot = {
        "as_of": str(cal[t_last])[:10],
        "rule_hash": RULE_HASH,
        "g4c_rule_hash": G4C_RULE_HASH,
        "frozen_spec": FROZEN_SPEC,
        "g4c_frozen_spec": G4C_FROZEN_SPEC,
        "inception_date": state["inception_date"],
        "sessions_live": day_now,
        "initial_capital": INITIAL_CAPITAL,
        # Book 1: TF-MaxAlpha Full Throttle
        "tf_nav": s_tf["nav"],
        "tf_return_pct": s_tf["return_pct"],
        "equity_pct": s_tf["equity_pct"],
        "cash_pct": s_tf["cash_pct"],
        "holdings_count": s_tf["holdings_count"],
        "eligible_count": int(last_meta.get("eligible_count", 0)),
        "tranche_schedule": s_tf["tranche_schedule"],
        "action_queue": s_tf["action_queue"],
        "holdings": s_tf["holdings"],
        "top_ranked": top_picks,
        # Book 2: G4c V3-Cycle Shielded
        "g4c_nav": s_g4["nav"],
        "g4c_return_pct": s_g4["return_pct"],
        "g4c_equity_pct": s_g4["equity_pct"],
        "g4c_cash_pct": s_g4["cash_pct"],
        "g4c_holdings_count": s_g4["holdings_count"],
        "g4c_eligible_count": int(last_meta.get("g4c_eligible_count", 0)),
        "g4c_throttle_pct": float(last_meta.get("g4c_throttle_pct", 50.0)),
        "g4c_regime": str(last_meta.get("g4c_regime", "NORMAL")),
        "g4c_rot_6m": int(last_meta.get("g4c_rot_6m", 0)),
        "g4c_tranche_schedule": s_g4["tranche_schedule"],
        "g4c_action_queue": s_g4["action_queue"],
        "g4c_holdings": s_g4["holdings"],
        "g4c_top_ranked": g4c_top,
        # Shared Macro & Provenance
        "dual_allocation": last_meta.get("dual_allocation", compute_dual_allocation(50.0)),
        "top5_sectors": last_meta.get("top5_sectors", []),
        "clean_sectors_count": len(last_meta.get("clean_sectors") or []),
        "backtest_10y_provenance": {
            "window": "2016-07-01 to 2026-10-30 (10.3 yrs, PIT +92d SEBI lag, >=Rs 5 Cr/d, dynamic impact)",
            "standalone_cagr_pct": 28.2,
            "standalone_sharpe": 1.00,
            "standalone_maxdd_pct": -37.9,
            "standalone_calmar": 0.75,
            "dual_cagr_pct": 28.8,
            "dual_sharpe": 1.09,
            "dual_maxdd_pct": -28.8,
            "dual_calmar": 1.00,
            "g4c_cagr_pct": 26.5,
            "g4c_sharpe": 1.16,
            "g4c_maxdd_pct": -21.9,
            "g4c_calmar": 1.21,
            "g4c_23_26_cagr_pct": 34.7,
            "g4c_23_26_sharpe": 1.51,
            "g4c_23_26_maxdd_pct": -13.1,
            "starts_beating_v3lean": "8/8 (100%)",
        },
    }
    atomic_json_dump(snapshot, snap_path)
    return snapshot


if __name__ == "__main__":
    snap = update_forward_tf_book(root=".")
    print(
        f"TF-MaxAlpha updated as_of={snap['as_of']} hash={snap['rule_hash']}/{snap['g4c_rule_hash']} "
        f"TF(elig={snap['eligible_count']}, nav=Rs {snap['tf_nav']:,.0f}, q={len(snap['action_queue'])}) | "
        f"G4c(elig={snap['g4c_eligible_count']}, thr={snap['g4c_throttle_pct']:.0f}%, nav=Rs {snap['g4c_nav']:,.0f}, q={len(snap['g4c_action_queue'])})"
    )
