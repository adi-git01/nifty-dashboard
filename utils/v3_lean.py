"""
Frozen v3-Lean Forward Paper-Trading Engine (Rule Hash locked 2026-12-01).
=========================================================================

Radically simplified 2-factor equal-weight momentum engine designed from our 11-year
forensic audit and 6-point peer review — stripped of unnecessary complexity (zero EWLS,
zero 2-Stage Funnel, zero InvVol clip, zero Dual50_50, zero Gold, zero 16-param regime)
and frozen strictly forward from 2026-12-01 with ZERO backfilled equity curve.

Frozen Rules:
  - Universe (Entry Only):
      * Official NSE EQ-series equities in EQUITY_L.csv (zero ETFs / debt / liquid funds)
      * 20-session median daily turnover >= Rs 2.0 Cr/day
      * Last close >= Rs 20
      * 63-session annualized realized volatility >= 12% (structural anti-liquid-fund floor)
      * Trailing 63-session circuit-locked day fraction <= 10%
      * Trailing 63-session lag-1 return autocorrelation <= 0.35 (anti-staircase guard)
      * Close > 100-DMA (entry trend filter ONLY; never used to force-exit winners)
      * Excludes Hard NSE Surveillance (GSM, Stage III, Stage IV) on new entries
  - Signals (Zero Tuned Weights):
      * Primary (V3B): 0.50 * Z(Ret_12M_10d) + 0.50 * Z(RawFIP_126)
          where RawFIP_126 = Z(% positive raw days_{t-130..t-5}) - Z(Top-3 positive day share_{t-130..t-5})
      * Control (V3A): 1.00 * Z(Ret_12M_10d) — tracked alongside as a 1-factor benchmark
      * Exit ranks computed over ALL valid equities (unmasked exit: never force-evicts winners on brief liquidity/DMA dips)
  - Portfolio & Execution:
      * 4 equal weekly staggered tranches (Rs 2.5L each = Rs 10.0L total)
      * Inception: 2026-11-30 close signals -> Tranche 1 deploys at 2026-12-01 Open;
        Tranches 2, 3, 4 initiate +5, +10, +15 trading sessions later; each tranche checks every 21 sessions.
      * N = 12 slots per tranche (8.33% initial target weight)
      * Exit: Full-universe rank > 54 (4.5 * N), OR pro-rata cut if India VIX > 30.25
      * Winner Drift Cap: Uncapped up to 25% MV; trim back to 20% only if > 25%
      * Simple VIX Shield: Pause new buys if India VIX > 25.0; idle cash accrues 6% T-Bill/LIQUIDBEES rate
      * Live Friction: T+1 Open fills, 100 bps RT (50 bps/side), UC entry block (with automatic Reserve fill),
        LC exit deferral (+75 bps/day capped 150 bps), and realistic 80% EPI T+1 cash settlement!

Run standalone: python -m utils.v3_lean
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm

from utils.atomic_io import atomic_json_dump, atomic_to_csv
from utils import nse_prices as npx
from utils.nifty1000_list import SUB_INDUSTRY_MAP

# ===================================================================== FROZEN CONFIG
INCEPTION_SIGNAL_DATE = "2026-11-30"   # Day-0 signals -> first fills on 2026-12-01 Open
INITIAL_CAPITAL = 1_000_000.0          # Rs 10,00,000 total (Rs 2,50,000 x 4 tranches)
N_TRANCHES = 4
TRANCHE_STAGGER_SESSIONS = 5           # Weekly stagger (0, 5, 10, 15 trading sessions)
REBAL_EVERY_SESSIONS = 21              # ~Monthly per tranche
N_SLOTS = 12                           # 12 stocks per tranche (8.33% initial weight)
EXIT_RANK_MAX = 54                     # 4.5 * N_SLOTS full-universe rank buffer
DRIFT_CAP_WEIGHT = 0.25                # Trim only if single holding > 25% MV
DRIFT_TRIM_TO = 0.20                   # Trim back to 20% MV
VIX_PAUSE_LEVEL = 25.0                 # Pause new entries above VIX 25
VIX_CRISIS_LEVEL = 30.25               # Pro-rata cut only in systemic panic (P_stress > 0.55)
RT_COST_BPS = 100.0                    # 50 bps per side (brokerage + STT + impact)
TBILL_ANNUAL_RATE = 0.06               # 6% LIQUIDBEES / T-Bill cash yield
EPI_IMMEDIATE_FRAC = 0.80              # India T+1 settlement: 80% sell proceeds usable same open, 20% next session
MIN_TURN_20D_CR = 2.0
MIN_PRICE_RS = 20.0
MIN_VOL_63D = 0.12
MAX_LOCK_FRAC_63D = 0.10
MAX_RHO1_63D = 0.35

STATE_FILE = "data/v3_lean_state.json"
SNAPSHOT_FILE = "data/v3_lean_snapshot.json"
RANKS_FILE = "data/v3_lean_ranks.json"
EQUITY_FILE = "data/v3_lean_equity_curve.csv"
TRADE_LOG_FILE = "data/v3_lean_trade_log.csv"

FROZEN_SPEC = {
    "version": "v3-Lean-Frozen-2026-12-01",
    "inception_signal_date": INCEPTION_SIGNAL_DATE,
    "V3B_signal": "0.50*Z(Ret_12M_10d) + 0.50*Z(RawFIP_126)",
    "V3A_control": "1.00*Z(Ret_12M_10d)",
    "entry_filters": "EQ, EQUITY_L, med_turn_20>=2Cr, RC>=20, vol_63>=12%, lock_63<=10%, rho1<=0.35, C>DMA100, no_hard_ASM_GSM",
    "portfolio": f"N={N_SLOTS}, exit_rank>{EXIT_RANK_MAX}, drift>{DRIFT_CAP_WEIGHT}->{DRIFT_TRIM_TO}, {N_TRANCHES}x{TRANCHE_STAGGER_SESSIONS}d stagger/{REBAL_EVERY_SESSIONS}d",
    "regime": f"VIX>{VIX_PAUSE_LEVEL} pause new buys; VIX>{VIX_CRISIS_LEVEL} cut; TBill={TBILL_ANNUAL_RATE}; Gold=0",
    "execution": f"T+1 Open, {RT_COST_BPS}bps RT, UC block+reserve, LC defer, {int(EPI_IMMEDIATE_FRAC*100)}% EPI T+1",
}
RULE_HASH = hashlib.sha256(json.dumps(FROZEN_SPEC, sort_keys=True).encode()).hexdigest()[:12]

_ETF_FALLBACK_RE = re.compile(
    r"(BEES$|ETF$|IETF$|^SETF|^NETF|LIQUID|LIQID|GILT|GOLD|SILVER|NIFTY|SENSEX|SDL|BOND|DEBT|OVERNIGHT|MID150|SML250|ALPHA|LOWVOL|MOM100|MON100|MAFANG|HNGSN|BHARAT22|CPSE)",
    re.I,
)
_HARD_SURV_RE = re.compile(r"\b(GSM|STAGE\s*[34]|STAGE\s*III|STAGE\s*IV|III|IV)\b", re.I)


def _load_equity_set(root: str = ".") -> set:
    path = os.path.join(root, "EQUITY_L.csv")
    if not os.path.exists(path):
        return set()
    try:
        d = pd.read_csv(path)
        d.columns = [c.strip().upper() for c in d.columns]
        if "SERIES" in d.columns:
            d = d[d["SERIES"].astype(str).str.strip().str.upper() == "EQ"]
        return set(d["SYMBOL"].astype(str).str.strip().str.upper())
    except Exception:
        return set()


def _load_surveillance_map(root: str = ".") -> Dict[str, str]:
    path = os.path.join(root, "data/nse/surveillance.csv")
    if not os.path.exists(path):
        return {}
    try:
        d = pd.read_csv(path)
        if d.empty or "symbol" not in d.columns:
            return {}
        out: Dict[str, str] = {}
        for r in d.itertuples():
            sym = str(getattr(r, "symbol", "")).strip().upper()
            if not sym:
                continue
            lst = str(getattr(r, "list", "") or "").strip()
            stg = str(getattr(r, "stage", "") or "").strip()
            tag = f"{lst} {stg}".strip()
            if sym in out and tag not in out[sym]:
                out[sym] = f"{out[sym]} | {tag}"
            else:
                out[sym] = tag
        return out
    except Exception:
        return {}


def is_hard_surveillance(flag: str) -> bool:
    return bool(flag and _HARD_SURV_RE.search(flag))


def _cs_gauss_1d(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = np.full(len(arr), np.nan, dtype=np.float64)
    ok = mask & np.isfinite(arr)
    n = int(ok.sum())
    if n < 20:
        return out
    oi = np.argsort(arr[ok], kind="mergesort")
    rk = np.empty(n, dtype=np.float64)
    rk[oi] = np.arange(1, n + 1, dtype=np.float64)
    out[ok] = norm.ppf(rk / (n + 1.0))
    return out


# ===================================================================== DATA LOADER & PANEL
def build_recent_panel(root: str = ".", lookback_years: int = 2) -> dict:
    """
    Build strictly causal adjusted OHLC/turnover/VIX/index panel from data/nse/ covering
    the last ~2+ years (enough warm-up for 252d Ret_12M_10d + 126d RawFIP_126 + 100-DMA).
    """
    nse_dir = os.path.join(root, "data", "nse")
    all_pm = sorted(glob.glob(os.path.join(nse_dir, "prices", "*.parquet")))
    all_pd = sorted(glob.glob(os.path.join(nse_dir, "prices", "d", "*.parquet")))
    all_im = sorted(glob.glob(os.path.join(nse_dir, "indices", "*.parquet")))
    all_id = sorted(glob.glob(os.path.join(nse_dir, "indices", "d", "*.parquet")))

    # Keep newest ~(lookback_years * 12 + 4) monthly files + all daily files
    keep_m = max(lookback_years * 12 + 4, 24)
    p_files = all_pm[-keep_m:] + all_pd
    i_files = all_im[-keep_m:] + all_id
    if not p_files or not i_files:
        raise FileNotFoundError(f"NSE price/index parquets missing under {nse_dir}")

    cols_p = ["date", "symbol", "series", "open", "high", "low", "close", "prev_close", "volume"]
    raw_eq = pd.concat([pd.read_parquet(f, columns=cols_p) for f in p_files], ignore_index=True)
    raw_eq["date"] = pd.to_datetime(raw_eq["date"]).dt.normalize()
    raw_eq["symbol"] = raw_eq["symbol"].astype(str).str.strip().str.upper()
    raw_eq["series"] = raw_eq["series"].astype(str).str.strip().str.upper()
    raw_eq = raw_eq[raw_eq["series"].isin(["EQ", "BE", "BZ"])].copy()
    raw_eq["_sr"] = raw_eq["series"].map({"EQ": 0, "BE": 1, "BZ": 2}).fillna(9)
    raw_eq = raw_eq.sort_values(["date", "symbol", "_sr"]).drop_duplicates(["date", "symbol"], keep="first").drop(columns="_sr")

    # Indices
    want_ix = {"nifty 50", "nifty 500", "india vix"}
    ix_parts = []
    for f in i_files:
        d = pd.read_parquet(f, columns=["date", "index", "close"])
        d["_il"] = d["index"].astype(str).str.strip().str.lower()
        d = d[d["_il"].isin(want_ix)]
        if not d.empty:
            ix_parts.append(d)
    raw_ix = pd.concat(ix_parts, ignore_index=True)
    raw_ix["date"] = pd.to_datetime(raw_ix["date"]).dt.normalize()

    def _ex_ix(name: str) -> pd.Series:
        s = raw_ix[raw_ix["_il"] == name].sort_values("date").drop_duplicates("date", keep="last").set_index("date")["close"]
        return pd.to_numeric(s, errors="coerce").dropna()

    nifty50 = _ex_ix("nifty 50")
    nifty500 = _ex_ix("nifty 500")
    vix_s = _ex_ix("india vix")

    # Corporate actions & safe symbol renames (no reused-symbol corruption)
    acts_by_sym: Dict[str, list] = {}
    ca_path = os.path.join(nse_dir, "corp_actions.csv")
    if os.path.exists(ca_path):
        ca = pd.read_csv(ca_path, parse_dates=["ex_date"])
        ca = ca[ca["kind"].isin(["split", "bonus", "consolidation", "demerger", "rights"])]
        for r in ca.itertuples():
            fac = float(r.factor) if pd.notna(r.factor) else np.nan
            acts_by_sym.setdefault(str(r.symbol).strip().upper(), []).append((r.ex_date, fac, str(r.kind), None))

    sc_path = os.path.join(nse_dir, "symbol_changes.csv")
    if os.path.exists(sc_path):
        sc = pd.read_csv(sc_path)
        sc["old"] = sc["old"].astype(str).str.strip().str.upper()
        sc["new"] = sc["new"].astype(str).str.strip().str.upper()
        sc["date"] = pd.to_datetime(sc["date"], errors="coerce").dt.normalize()
        max_by_sym = raw_eq.groupby("symbol")["date"].max().to_dict()
        for r in sc.dropna(subset=["date"]).itertuples():
            if r.old == r.new or r.old not in max_by_sym:
                continue
            if max_by_sym[r.old] <= r.date + pd.Timedelta(days=7):
                m = (raw_eq["symbol"] == r.old) & (raw_eq["date"] < r.date)
                if m.any():
                    raw_eq.loc[m, "symbol"] = r.new
                    if r.old in acts_by_sym:
                        acts_by_sym.setdefault(r.new, []).extend([a for a in acts_by_sym[r.old] if a[0] < r.date])
        raw_eq = raw_eq.sort_values(["date", "symbol"]).drop_duplicates(["date", "symbol"], keep="last")

    cal = pd.DatetimeIndex(sorted(nifty50.index.unique()))
    T = len(cal)
    eq_l_set = _load_equity_set(root)
    surv_map = _load_surveillance_map(root)

    raw_eq["turn_cr"] = raw_eq["close"] * raw_eq["volume"] / 1e7
    stats = raw_eq[raw_eq["series"] == "EQ"].groupby("symbol").agg(
        n_bars=("date", "count"),
        q90=("turn_cr", lambda s: float(np.nanpercentile(s, 90)) if len(s) >= 20 else 0.0),
    )

    def _is_valid_equity_sym(s: str) -> bool:
        if eq_l_set:
            return s in eq_l_set
        return not bool(_ETF_FALLBACK_RE.search(s))

    syms = sorted(s for s, r in stats.iterrows() if r["n_bars"] >= 60 and r["q90"] >= 0.75 and _is_valid_equity_sym(s))
    N = len(syms)
    sym_to_j = {s: j for j, s in enumerate(syms)}
    date_to_i = {d: i for i, d in enumerate(cal)}

    O = np.full((T, N), np.nan, dtype=np.float64)
    H = np.full((T, N), np.nan, dtype=np.float64)
    L = np.full((T, N), np.nan, dtype=np.float64)
    C = np.full((T, N), np.nan, dtype=np.float64)
    RC = np.full((T, N), np.nan, dtype=np.float64)
    TURN = np.full((T, N), np.nan, dtype=np.float64)
    IS_EQ = np.zeros((T, N), dtype=np.int8)
    UC = np.zeros((T, N), dtype=np.int8)
    LC = np.zeros((T, N), dtype=np.int8)
    SPLIT_FAC = np.ones((T, N), dtype=np.float64)

    for sym, grp in raw_eq[raw_eq["symbol"].isin(syms)].groupby("symbol"):
        j = sym_to_j[sym]
        g = grp.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
        o, h, l, c, pc = [g[k].values.astype(float) for k in ("open", "high", "low", "close", "prev_close")]
        ret_raw = np.where(pc > 0, c / pc - 1.0, 0.0)
        flat = (h <= l * 1.0005) | ((h - l) / np.maximum(c, 1e-6) < 0.002)
        uc = (flat & (ret_raw >= 0.045)).astype(np.int8)
        lc = (flat & (ret_raw <= -0.045)).astype(np.int8)
        f_px, _ = npx._factors_split_aware(g, acts_by_sym.get(sym, []))
        cum = np.cumprod(f_px[::-1])[::-1]
        sc = np.r_[cum[1:], 1.0]
        sc = np.where((sc > 1e-5) & (sc < 1e4), sc, 1.0)
        ii = np.array([date_to_i.get(pd.Timestamp(d), -1) for d in g["date"].values], dtype=np.int32)
        v = ii >= 0
        O[ii[v], j], H[ii[v], j], L[ii[v], j], C[ii[v], j] = (o * sc)[v], (h * sc)[v], (l * sc)[v], (c * sc)[v]
        RC[ii[v], j] = c[v]
        TURN[ii[v], j] = ((c * g["volume"].values.astype(float)) / 1e7)[v]
        IS_EQ[ii[v], j] = (g["series"].values == "EQ").astype(np.int8)[v]
        UC[ii[v], j] = uc[v]
        LC[ii[v], j] = lc[v]
        SPLIT_FAC[ii[v], j] = f_px[v]

    for arr in (O, H, L, C):
        arr[arr <= 0] = np.nan

    return {
        "dates": cal,
        "symbols": syms,
        "O": O, "H": H, "L": L, "C": C, "RC": RC,
        "TURN": TURN, "IS_EQ": IS_EQ, "UC": UC, "LC": LC,
        "SPLIT_FAC": SPLIT_FAC,
        "nifty50": nifty50.reindex(cal).ffill().values.astype(np.float64),
        "nifty500": nifty500.reindex(cal).ffill().values.astype(np.float64),
        "vix": vix_s.reindex(cal).ffill().bfill().values.astype(np.float64),
        "surveillance": surv_map,
    }


def compute_signals_at_day(panel: dict, t: int, *, block_hard_surv: bool = True) -> dict:
    """
    Strictly causal signal computation at close of index t (uses ONLY bars <= t).
    Returns:
      - v3b_ranks: {sym: 1-based full-universe rank}
      - v3a_ranks: {sym: 1-based full-universe rank}
      - v3b_order: list of eligible entry symbols sorted best -> worst
      - v3a_order: list of eligible entry symbols sorted best -> worst
      - leaderboard: list of top-25 V3B candidate dicts (with metrics & surveillance flags)
      - eligible_count: int
    """
    C, RC, TURN, IS_EQ, UC, LC = panel["C"], panel["RC"], panel["TURN"], panel["IS_EQ"], panel["UC"], panel["LC"]
    syms = panel["symbols"]
    surv_map = panel.get("surveillance", {})
    N = C.shape[1]
    if t < 252:
        raise ValueError(f"Need >= 252 warm-up bars before computing V3-Lean signals (got t={t})")

    # Strictly causal slices [0..t] ONLY!
    c_now = C[t]
    rc_now = RC[t]
    ret_12_1 = np.where((C[t - 252] > 0) & np.isfinite(C[t - 10]) & np.isfinite(C[t - 252]),
                        C[t - 10] / C[t - 252] - 1.0, np.nan)

    # RawFIP_126 over [t-130 .. t-5] (126 sessions, skip last 5)
    c_win = C[t - 131:t - 4]  # len 127 -> 126 daily returns
    r_win = np.where((c_win[:-1] > 0) & np.isfinite(c_win[1:]) & np.isfinite(c_win[:-1]),
                     c_win[1:] / c_win[:-1] - 1.0, np.nan)
    n_ok_fip = np.isfinite(r_win).sum(axis=0)
    valid_fip = np.isfinite(c_now) & (n_ok_fip >= 90)

    r_zero = np.nan_to_num(r_win, nan=0.0)
    ppos = np.where(valid_fip, (r_zero > 0).mean(axis=0), np.nan)
    pos_r = np.maximum(r_zero, 0.0)
    top3 = np.partition(pos_r, -3, axis=0)[-3:, :].sum(axis=0)
    jtop3 = np.where(valid_fip, top3 / (pos_r.sum(axis=0) + 1e-6), np.nan)

    # Full-universe Gaussian ranks (unmasked exit — never evicts winners on brief liquidity dips!)
    valid_any = np.isfinite(c_now) & np.isfinite(ret_12_1) & valid_fip
    z_r12 = _cs_gauss_1d(ret_12_1, valid_any)
    z_fip = _cs_gauss_1d(ppos, valid_any) - _cs_gauss_1d(jtop3, valid_any)
    sc_v3b = np.where(np.isfinite(z_r12) & np.isfinite(z_fip), 0.50 * z_r12 + 0.50 * z_fip, np.nan)
    sc_v3a = np.where(np.isfinite(z_r12), z_r12, np.nan)

    # Unmasked exit ranks across ALL valid stocks
    def _rank_map(sc_vec: np.ndarray) -> Dict[str, int]:
        idx = np.flatnonzero(np.isfinite(sc_vec))
        ord_i = idx[np.argsort(sc_vec[idx])[::-1]]
        return {syms[int(j)]: rk for rk, j in enumerate(ord_i, 1)}

    v3b_ranks = _rank_map(sc_v3b)
    v3a_ranks = _rank_map(sc_v3a)

    # Strict entry hygiene filters (strictly <= t)
    turn_20 = np.nanmedian(TURN[max(0, t - 19):t + 1], axis=0)
    dma100 = np.nanmean(C[max(0, t - 99):t + 1], axis=0)
    n_dma100 = np.isfinite(C[max(0, t - 99):t + 1]).sum(axis=0)
    dma100 = np.where(n_dma100 >= 70, dma100, np.nan)

    c_64 = C[max(0, t - 63):t + 1]
    lr_63 = np.diff(np.log(np.where(c_64 > 0, c_64, np.nan)), axis=0)
    vol_63 = np.where(np.isfinite(lr_63).sum(axis=0) >= 40, np.nanstd(lr_63, axis=0, ddof=1) * np.sqrt(252.0), np.nan)

    locked_63 = ((UC[max(0, t - 62):t + 1] == 1) | (LC[max(0, t - 62):t + 1] == 1)).mean(axis=0)

    # Lag-1 autocorrelation over trailing 63 sessions (clipped returns for regression robustness)
    r_64 = np.clip(np.where((c_64[:-1] > 0) & np.isfinite(c_64[1:]) & np.isfinite(c_64[:-1]),
                            c_64[1:] / c_64[:-1] - 1.0, np.nan), -0.35, 0.50)
    rho1 = np.full(N, np.nan)
    x0, x1 = r_64[:-1], r_64[1:]
    both = np.isfinite(x0) & np.isfinite(x1)
    cnt_b = both.sum(axis=0)
    for j in np.flatnonzero(cnt_b >= 30):
        m = both[:, j]
        a, b = x0[m, j], x1[m, j]
        sa, sb = a.std(), b.std()
        if sa > 1e-8 and sb > 1e-8:
            rho1[j] = float(np.corrcoef(a, b)[0, 1])

    hard_surv = np.array([is_hard_surveillance(surv_map.get(s, "")) for s in syms], dtype=bool)
    base_elig = (
        (IS_EQ[t] == 1)
        & np.isfinite(c_now)
        & (rc_now >= MIN_PRICE_RS)
        & np.isfinite(turn_20) & (turn_20 >= MIN_TURN_20D_CR)
        & np.isfinite(vol_63) & (vol_63 >= MIN_VOL_63D)
        & (locked_63 <= MAX_LOCK_FRAC_63D)
        & (~(rho1 > MAX_RHO1_63D))
        & np.isfinite(dma100) & (c_now > dma100)
    )
    elig = base_elig & (~hard_surv) if block_hard_surv else base_elig

    def _order(sc_vec: np.ndarray, mask: np.ndarray) -> List[str]:
        idx = np.flatnonzero(mask & np.isfinite(sc_vec))
        ord_i = idx[np.argsort(sc_vec[idx])[::-1]]
        return [syms[int(j)] for j in ord_i]

    v3b_order = _order(sc_v3b, elig)
    v3a_order = _order(sc_v3a, elig)

    # Leaderboard: top 25 from base_elig (transparently showing hard-ASM blocked names too!)
    lb_idx = np.flatnonzero(base_elig & np.isfinite(sc_v3b))
    lb_ord = lb_idx[np.argsort(sc_v3b[lb_idx])[::-1]][:25]
    leaderboard = []
    elig_rank = 0
    for j in lb_ord:
        j = int(j)
        s = syms[j]
        s_flag = surv_map.get(s, "")
        blocked = bool(block_hard_surv and is_hard_surveillance(s_flag))
        if not blocked:
            elig_rank += 1
        leaderboard.append({
            "elig_rank": None if blocked else elig_rank,
            "full_rank": v3b_ranks.get(s, 9999),
            "symbol": s,
            "close": round(float(c_now[j]), 2),
            "ret_12m_10d_pct": round(float(ret_12_1[j]) * 100.0, 1),
            "fip_ppos_pct": round(float(ppos[j]) * 100.0, 1),
            "med_turn_20d_cr": round(float(turn_20[j]), 1),
            "vol_63d_pct": round(float(vol_63[j]) * 100.0, 1),
            "score": round(float(sc_v3b[j]), 3),
            "industry": SUB_INDUSTRY_MAP.get(s + ".NS", "Other"),
            "surveillance": s_flag,
            "blocked_hard_surv": blocked,
        })

    def _failed_filters_for(j: int) -> List[str]:
        fails: List[str] = []
        if IS_EQ[t, j] != 1:
            fails.append("non-EQ")
        if not np.isfinite(rc_now[j]) or rc_now[j] < MIN_PRICE_RS:
            fails.append(f"px<₹{int(MIN_PRICE_RS)}")
        if not np.isfinite(turn_20[j]) or turn_20[j] < MIN_TURN_20D_CR:
            fails.append(f"turn<{MIN_TURN_20D_CR:.0f}Cr")
        if not np.isfinite(vol_63[j]) or vol_63[j] < MIN_VOL_63D:
            fails.append(f"vol<{int(MIN_VOL_63D*100)}%")
        if locked_63[j] > MAX_LOCK_FRAC_63D:
            fails.append(f"lock>{int(MAX_LOCK_FRAC_63D*100)}%")
        if np.isfinite(rho1[j]) and rho1[j] > MAX_RHO1_63D:
            fails.append(f"rho1>{MAX_RHO1_63D:.2f}")
        if not np.isfinite(dma100[j]) or c_now[j] <= dma100[j]:
            fails.append("C<=DMA100")
        if block_hard_surv and hard_surv[j]:
            fails.append("Hard-ASM/GSM")
        return fails

    return {
        "date": str(panel["dates"][t])[:10],
        "v3b_ranks": v3b_ranks,
        "v3a_ranks": v3a_ranks,
        "v3b_order": v3b_order,
        "v3a_order": v3a_order,
        "leaderboard": leaderboard,
        "eligible_count": int(elig.sum()),
        "universe_ranked_count": len(v3b_ranks),
        "metrics_by_sym": {
            syms[j]: {
                "close": round(float(c_now[j]), 2) if np.isfinite(c_now[j]) else None,
                "v3b_rank": v3b_ranks.get(syms[j]),
                "v3a_rank": v3a_ranks.get(syms[j]),
                "ret_12m_10d_pct": round(float(ret_12_1[j]) * 100.0, 1) if np.isfinite(ret_12_1[j]) else None,
                "fip_ppos_pct": round(float(ppos[j]) * 100.0, 1) if np.isfinite(ppos[j]) else None,
                "fip_z": round(float(z_fip[j]), 2) if np.isfinite(z_fip[j]) else None,
                "v3b_score": round(float(sc_v3b[j]), 3) if np.isfinite(sc_v3b[j]) else None,
                "med_turn_20d_cr": round(float(turn_20[j]), 1) if np.isfinite(turn_20[j]) else None,
                "vol_63d_pct": round(float(vol_63[j]) * 100.0, 1) if np.isfinite(vol_63[j]) else None,
                "above_dma100": bool(np.isfinite(dma100[j]) and c_now[j] > dma100[j]),
                "eligible": bool(elig[j]),
                "failed_filters": _failed_filters_for(int(j)),
                "surveillance": surv_map.get(syms[j], ""),
                "blocked_hard_surv": bool(block_hard_surv and hard_surv[j]),
            }
            for j in np.flatnonzero(np.isfinite(c_now))
        },
    }


# ===================================================================== FORWARD LEDGER ENGINE
def _empty_strategy_state() -> dict:
    tr_cap = INITIAL_CAPITAL / N_TRANCHES
    return {
        "tranches": [
            {
                "id": k + 1,
                "offset": k * TRANCHE_STAGGER_SESSIONS,
                "cash": tr_cap,
                "unsettled_cash": 0.0,     # 20% EPI portion settling next session
                "positions": {},           # sym -> {sh, cost, avg_px, entry_date}
                "pending": [],             # [{kind, sym, val/frac, signal_date, pan, reserves}]
                "last_crisis_session": -999,
            }
            for k in range(N_TRANCHES)
        ]
    }


def _px_at(panel: dict, sym_to_j: Dict[str, int], t: int, sym: str, use_open: bool = False) -> Tuple[float, int]:
    j = sym_to_j.get(sym)
    if j is None:
        return 0.0, 999
    arr = panel["O"] if use_open else panel["C"]
    p = arr[t, j]
    if np.isfinite(p) and p > 0:
        return float(p), 0
    C = panel["C"]
    for age, k in enumerate(range(t - 1, max(t - 15, -1), -1), 1):
        if np.isfinite(C[k, j]) and C[k, j] > 0:
            return float(C[k, j]), age
    return 0.0, 999


def _step_strategy_one_day(
    strat_name: str,
    st_obj: dict,
    panel: dict,
    sym_to_j: Dict[str, int],
    t: int,
    session_idx: int,
    sig: dict,
    new_trades: List[dict],
) -> Tuple[float, float, float]:
    """
    Advance one strategy (all 4 tranches) through trading session t:
      1. Settle prior session's 20% EPI cash + accrue 6% T-Bill interest on cash.
      2. Execute pending orders strictly at Open[t] (100 bps RT, UC block + reserve, LC defer, 80% EPI).
      3. Mark to market at Close[t].
      4. If scheduled tranche rebalance day (or VIX crisis edge), queue orders for next session Open!
    Returns (total_nav, total_equity_val, total_cash_val).
    """
    dt_str = str(panel["dates"][t])[:10]
    vix_now = float(panel["vix"][t])
    surv_map = panel.get("surveillance", {})
    UC, LC = panel["UC"], panel["LC"]
    split_fac = panel.get("SPLIT_FAC")
    side_cost = (RT_COST_BPS / 2.0) / 10000.0
    tbill_d = (1.0 + TBILL_ANNUAL_RATE) ** (1.0 / 252.0) - 1.0

    ranks = sig["v3b_ranks"] if strat_name == "V3B" else sig["v3a_ranks"]
    order = sig["v3b_order"] if strat_name == "V3B" else sig["v3a_order"]

    tot_nav = tot_eq = tot_cash = 0.0

    for tr in st_obj["tranches"]:
        # 1. Settle T+1 EPI cash, accrue daily T-Bill interest, & adjust held shares on ex-date splits/bonuses
        if session_idx > 0:
            if tr["unsettled_cash"] > 0:
                tr["cash"] += tr["unsettled_cash"]
                tr["unsettled_cash"] = 0.0
            if tr["cash"] > 0:
                tr["cash"] *= (1.0 + tbill_d)
            if split_fac is not None:
                for sym, pos_d in tr["positions"].items():
                    if pos_d.get("entry_date", dt_str) >= dt_str:
                        continue
                    j = sym_to_j.get(sym)
                    if j is None:
                        continue
                    fac = float(split_fac[t, j])
                    if np.isfinite(fac) and 1e-3 < fac < 1e2 and abs(fac - 1.0) > 1e-4:
                        pos_d["sh"] /= fac
                        pos_d["avg_px"] *= fac

        # 2. Execute pending orders at Open[t]
        pending = tr.get("pending", [])
        rem = []
        sells = [x for x in pending if x["kind"] in ("SELL", "TRIM")]
        buys = [x for x in pending if x["kind"] == "BUY"]

        for x in sells:
            sym = x["sym"]
            if sym not in tr["positions"]:
                continue
            j = sym_to_j.get(sym)
            if j is not None and LC[t, j] == 1:
                x["pan"] = x.get("pan", 0.0) + 75.0
                rem.append(x)
                continue
            p, age = _px_at(panel, sym_to_j, t, sym, use_open=True)
            if p <= 0:
                del tr["positions"][sym]
                continue
            extra_pen = 200.0 if age >= 5 else 0.0
            pen_bps = min(x.get("pan", 0.0), 150.0) + extra_pen
            fp = p * (1.0 - side_cost - pen_bps / 10000.0)
            frac = float(x.get("frac", 1.0))
            pos_d = tr["positions"][sym]
            sh_s = pos_d["sh"] * frac
            proc = sh_s * fp
            # Realistic India T+1 settlement: 80% usable immediately, 20% settles next session
            tr["cash"] += proc * EPI_IMMEDIATE_FRAC
            tr["unsettled_cash"] += proc * (1.0 - EPI_IMMEDIATE_FRAC)
            realized_pct = (fp / pos_d["avg_px"] - 1.0) * 100.0
            new_trades.append({
                "Exec_Date": dt_str, "Signal_Date": x.get("signal_date", dt_str),
                "Strategy": strat_name, "Tranche": f"T{tr['id']}", "Action": x["kind"],
                "Symbol": sym, "Price": round(fp, 2), "Shares": round(sh_s, 4),
                "Amount": round(proc, 2), "Cost_Bps": round(RT_COST_BPS / 2.0 + pen_bps, 1),
                "Realized_Pct": round(realized_pct, 2), "Reason": x.get("reason", ""),
                "Surveillance": surv_map.get(sym, ""),
            })
            if frac >= 0.999:
                del tr["positions"][sym]
            else:
                pos_d["sh"] -= sh_s
                pos_d["cost"] *= (1.0 - frac)

        for x in buys:
            cands_try = [x["sym"]] + list(x.get("reserves", []))
            filled = False
            for cand in cands_try:
                if cand in tr["positions"]:
                    continue
                if is_hard_surveillance(surv_map.get(cand, "")):
                    continue
                j = sym_to_j.get(cand)
                if j is None or UC[t, j] == 1:
                    continue
                p, age = _px_at(panel, sym_to_j, t, cand, use_open=True)
                if p <= 0 or age > 0:
                    continue
                fp = p * (1.0 + side_cost)
                amt = min(float(x["val"]), max(0.0, tr["cash"] * 0.995))
                if amt < 5_000.0:
                    break
                tr["cash"] -= amt
                sh = amt / fp
                tr["positions"][cand] = {"sh": sh, "cost": amt, "avg_px": fp, "entry_date": dt_str}
                sub_note = "" if cand == x["sym"] else f" (Reserve for {x['sym']})"
                new_trades.append({
                    "Exec_Date": dt_str, "Signal_Date": x.get("signal_date", dt_str),
                    "Strategy": strat_name, "Tranche": f"T{tr['id']}", "Action": "BUY",
                    "Symbol": cand, "Price": round(fp, 2), "Shares": round(sh, 4),
                    "Amount": round(amt, 2), "Cost_Bps": round(RT_COST_BPS / 2.0, 1),
                    "Realized_Pct": "", "Reason": f"{x.get('reason', 'Top-12 Entry')}{sub_note}",
                    "Surveillance": surv_map.get(cand, ""),
                })
                filled = True
                break
            _ = filled

        tr["pending"] = rem

        # 3. Mark to market at Close[t]
        eq_v = sum(v["sh"] * _px_at(panel, sym_to_j, t, s, use_open=False)[0] for s, v in tr["positions"].items())
        nav = tr["cash"] + tr["unsettled_cash"] + eq_v
        tot_nav += nav
        tot_eq += eq_v
        tot_cash += tr["cash"] + tr["unsettled_cash"]

        # 4. Schedule next-session orders if this tranche is due (or VIX crisis fires!)
        if session_idx < tr["offset"]:
            continue
        p_stress = float(np.clip((vix_now - 22.0) / 15.0, 0.0, 1.0))
        is_crisis = (p_stress > 0.60) and (session_idx - tr["last_crisis_session"] >= 15)
        if is_crisis:
            tr["last_crisis_session"] = session_idx

        is_rebal = ((session_idx - tr["offset"]) % REBAL_EVERY_SESSIONS == 0)
        if is_rebal or is_crisis:
            E_entry = 1.0 if vix_now <= VIX_PAUSE_LEVEL else 0.0
            E_forced = max(0.0, 1.0 - 1.8 * (p_stress - 0.45)) if p_stress > 0.55 else 1.0
            max_keep = max(0, int(round(N_SLOTS * E_forced)))
            max_new = max(0, int(round(N_SLOTS * E_entry)))

            pend_s = {o["sym"] for o in tr["pending"] if o["kind"] == "SELL"}
            keep = set()
            for s in sorted(tr["positions"].keys(), key=lambda sym: ranks.get(sym, 999999)):
                if s in pend_s:
                    continue
                rk = ranks.get(s, 999999)
                if rk <= EXIT_RANK_MAX and len(keep) < max_keep:
                    keep.add(s)
                else:
                    why = f"VIX Crisis Cut (VIX={vix_now:.1f})" if rk <= EXIT_RANK_MAX else f"Rank Decay (#{rk} > #{EXIT_RANK_MAX})"
                    tr["pending"].append({"kind": "SELL", "sym": s, "frac": 1.0, "signal_date": dt_str, "reason": why})

            for s in keep:
                mv = tr["positions"][s]["sh"] * _px_at(panel, sym_to_j, t, s, use_open=False)[0]
                w = mv / max(nav, 1.0)
                if w > DRIFT_CAP_WEIGHT:
                    tr["pending"].append({
                        "kind": "TRIM", "sym": s, "frac": (w - DRIFT_TRIM_TO) / w,
                        "signal_date": dt_str, "reason": f"Drift Cap ({w*100:.1f}% > 25% -> 20%)",
                    })

            proj_eq = sum(tr["positions"][s]["sh"] * _px_at(panel, sym_to_j, t, s, use_open=False)[0] for s in keep)
            buy_b = max(0.0, E_entry * nav - proj_eq)
            need = max(0, max_new - len(keep))
            if need > 0 and buy_b >= 5_000.0 and order:
                avail = [s for s in order if s not in tr["positions"] and s not in keep]
                picks = avail[:need]
                reserves = avail[need:need + 5]
                if picks:
                    per_slot = min(buy_b / len(picks), (1.0 / N_SLOTS) * nav * 1.10)
                    for s in picks:
                        if per_slot >= 5_000.0:
                            tr["pending"].append({
                                "kind": "BUY", "sym": s, "val": per_slot, "signal_date": dt_str,
                                "reserves": reserves, "reason": f"V3-Lean Entry (Rank #{ranks.get(s, 0)})",
                            })

    return tot_nav, tot_eq, tot_cash


def _build_snapshot(state: dict, panel: dict, sym_to_j: Dict[str, int], t: int, sig: dict) -> dict:
    dt_str = str(panel["dates"][t])[:10]
    vix_now = float(panel["vix"][t])
    n50_now = float(panel["nifty50"][t])
    n500_now = float(panel["nifty500"][t])
    surv_map = panel.get("surveillance", {})
    ranks_b = sig["v3b_ranks"]

    # Consolidate V3B 4-tranche holdings & pending action queue
    tranches = state["V3B"]["tranches"]
    tot_nav = 0.0
    tot_cash = 0.0
    tr_navs = []
    for tr in tranches:
        eq_v = sum(v["sh"] * _px_at(panel, sym_to_j, t, s, use_open=False)[0] for s, v in tr["positions"].items())
        nav = tr["cash"] + tr["unsettled_cash"] + eq_v
        tr_navs.append(nav)
        tot_nav += nav
        tot_cash += tr["cash"] + tr["unsettled_cash"]

    # Compute V3A total NAV for 1-factor control comparison
    v3a_nav = sum(
        tr["cash"] + tr["unsettled_cash"] + sum(v["sh"] * _px_at(panel, sym_to_j, t, s, use_open=False)[0] for s, v in tr["positions"].items())
        for tr in state["V3A"]["tranches"]
    )

    agg: Dict[str, dict] = {}
    action_queue = []
    session_idx = int(state["session_idx"])
    next_rebal_info = []
    for tr, nav_i in zip(tranches, tr_navs):
        # Sessions until next rebalance for this tranche
        if session_idx < tr["offset"]:
            rem_s = tr["offset"] - session_idx
        else:
            mod = (session_idx - tr["offset"]) % REBAL_EVERY_SESSIONS
            rem_s = REBAL_EVERY_SESSIONS - mod if mod != 0 else 0
        next_rebal_info.append({"tranche": f"T{tr['id']}", "sessions_until_rebal": int(rem_s), "pending_count": len(tr["pending"])})

        for o in tr["pending"]:
            action_queue.append({
                "tranche": f"T{tr['id']}",
                "action": o["kind"],
                "symbol": o["sym"],
                "signal_date": o.get("signal_date", dt_str),
                "est_amount": round(float(o.get("val", 0.0)), 0) if o["kind"] == "BUY" else None,
                "trim_frac_pct": round(float(o.get("frac", 1.0)) * 100.0, 1) if o["kind"] != "BUY" else None,
                "reason": o.get("reason", ""),
                "reserves": o.get("reserves", [])[:3],
                "surveillance": surv_map.get(o["sym"], ""),
            })

        for s, v in tr["positions"].items():
            cp = _px_at(panel, sym_to_j, t, s, use_open=False)[0]
            mv = v["sh"] * cp
            if s not in agg:
                agg[s] = {"mv": 0.0, "cost": 0.0, "sh": 0.0, "tranches": [], "first_entry": v["entry_date"], "close": cp}
            agg[s]["mv"] += mv
            agg[s]["cost"] += v["cost"]
            agg[s]["sh"] += v["sh"]
            agg[s]["tranches"].append(f"T{tr['id']}")
            agg[s]["first_entry"] = min(agg[s]["first_entry"], v["entry_date"])

    holdings = []
    for s, d in sorted(agg.items(), key=lambda kv: -kv[1]["mv"]):
        wt = d["mv"] / max(tot_nav, 1.0) * 100.0
        ret_pct = (d["mv"] / max(d["cost"], 1.0) - 1.0) * 100.0
        rk = ranks_b.get(s, 9999)
        holdings.append({
            "symbol": s,
            "weight_pct": round(wt, 2),
            "tranches": f"{len(d['tranches'])}/{N_TRANCHES}",
            "close": round(d["close"], 2),
            "avg_cost": round(d["cost"] / max(d["sh"], 1e-9), 2),
            "unrealized_pct": round(ret_pct, 2),
            "market_val": round(d["mv"], 2),
            "v3b_rank": rk,
            "exit_buffer_left": int(EXIT_RANK_MAX - rk),
            "drift_flag": wt > DRIFT_CAP_WEIGHT * 100.0,
            "first_entry": d["first_entry"],
            "industry": SUB_INDUSTRY_MAP.get(s + ".NS", "Other"),
            "surveillance": surv_map.get(s, ""),
        })

    return {
        "rule_hash": RULE_HASH,
        "spec": FROZEN_SPEC,
        "as_of": dt_str,
        "inception_date": INCEPTION_SIGNAL_DATE,
        "sessions_live": int(state["session_idx"]),
        "initial_capital": INITIAL_CAPITAL,
        "v3b_nav": round(tot_nav, 2),
        "v3b_return_pct": round((tot_nav / INITIAL_CAPITAL - 1.0) * 100.0, 2),
        "v3a_nav": round(v3a_nav, 2),
        "v3a_return_pct": round((v3a_nav / INITIAL_CAPITAL - 1.0) * 100.0, 2),
        "equity_pct": round((1.0 - tot_cash / max(tot_nav, 1.0)) * 100.0, 1),
        "cash_pct": round((tot_cash / max(tot_nav, 1.0)) * 100.0, 1),
        "holdings_count": len(holdings),
        "market_state": {
            "nifty50": round(n50_now, 2),
            "nifty500": round(n500_now, 2),
            "india_vix": round(vix_now, 2),
            "regime": "RISK-ON (100%)" if vix_now <= VIX_PAUSE_LEVEL else ("VIX CRISIS CUT" if vix_now > VIX_CRISIS_LEVEL else "VIX PAUSE (NO NEW BUYS)"),
            "eligible_universe_count": sig["eligible_count"],
        },
        "tranche_schedule": next_rebal_info,
        "action_queue": action_queue,
        "holdings": holdings,
        "leaderboard_top25": sig["leaderboard"],
    }


def update_forward_ledger(root: str = ".", *, panel: Optional[dict] = None) -> dict:
    """
    Idempotent daily EOD forward updater.
    Loads persisted state (or initializes cleanly at INCEPTION_SIGNAL_DATE), steps forward
    through every new NSE session up to the latest available close, appends new trades &
    equity-curve rows atomically, and writes data/v3_lean_snapshot.json.
    """
    if panel is None:
        panel = build_recent_panel(root=root)

    cal = panel["dates"]
    syms = panel["symbols"]
    sym_to_j = {s: j for j, s in enumerate(syms)}
    T = len(cal)

    st_path = os.path.join(root, STATE_FILE)
    snap_path = os.path.join(root, SNAPSHOT_FILE)
    eq_path = os.path.join(root, EQUITY_FILE)
    tr_path = os.path.join(root, TRADE_LOG_FILE)

    t_incept = int(np.searchsorted(cal, pd.Timestamp(INCEPTION_SIGNAL_DATE), side="left"))
    if t_incept >= T:
        raise ValueError(f"Inception date {INCEPTION_SIGNAL_DATE} is beyond available NSE calendar ({cal[-1]})")

    if os.path.exists(st_path):
        with open(st_path, "r", encoding="utf-8") as fh:
            state = json.load(fh)
        last_dt = pd.Timestamp(state["last_date"])
        start_t = int(np.searchsorted(cal, last_dt, side="right"))
    else:
        state = {
            "rule_hash": RULE_HASH,
            "inception_date": str(cal[t_incept])[:10],
            "last_date": None,
            "session_idx": -1,
            "ew_liquid_nav": INITIAL_CAPITAL,
            "V3B": _empty_strategy_state(),
            "V3A": _empty_strategy_state(),
        }
        start_t = t_incept

    new_trades: List[dict] = []
    new_eq_rows: List[dict] = []

    if start_t < T:
        for t in range(start_t, T):
            state["session_idx"] += 1
            s_idx = int(state["session_idx"])
            sig = compute_signals_at_day(panel, t, block_hard_surv=True)

            # Update EW Liquid >= 2Cr benchmark forward cleanly
            if s_idx > 0:
                c_prev, c_cur = panel["C"][t - 1], panel["C"][t]
                t_prev = np.nanmedian(panel["TURN"][max(0, t - 20):t], axis=0)
                ok_ew = (panel["IS_EQ"][t - 1] == 1) & np.isfinite(c_prev) & (c_prev > 0) & np.isfinite(c_cur) & (t_prev >= MIN_TURN_20D_CR)
                if ok_ew.sum() >= 20:
                    ew_r = float(np.nanmean(np.clip(c_cur[ok_ew] / c_prev[ok_ew] - 1.0, -0.5, 0.5)))
                    state["ew_liquid_nav"] *= (1.0 + ew_r)

            v3b_nav, v3b_eq, v3b_cash = _step_strategy_one_day("V3B", state["V3B"], panel, sym_to_j, t, s_idx, sig, new_trades)
            v3a_nav, _, _ = _step_strategy_one_day("V3A", state["V3A"], panel, sym_to_j, t, s_idx, sig, new_trades)

            dt_str = str(cal[t])[:10]
            state["last_date"] = dt_str
            new_eq_rows.append({
                "Date": dt_str,
                "V3B_NAV": round(v3b_nav, 2),
                "V3A_NAV": round(v3a_nav, 2),
                "Equity_Pct": round(v3b_eq / max(v3b_nav, 1.0) * 100.0, 2),
                "Cash_Pct": round(v3b_cash / max(v3b_nav, 1.0) * 100.0, 2),
                "VIX": round(float(panel["vix"][t]), 2),
                "Nifty50": round(float(panel["nifty50"][t]), 2),
                "Nifty500": round(float(panel["nifty500"][t]), 2),
                "EW_Liquid_NAV": round(float(state["ew_liquid_nav"]), 2),
            })

        # Persist state, equity curve, and append-only trade log atomically
        atomic_json_dump(state, st_path, indent=2)

        eq_new_df = pd.DataFrame(new_eq_rows)
        if os.path.exists(eq_path):
            old_eq = pd.read_csv(eq_path)
            eq_df = pd.concat([old_eq, eq_new_df], ignore_index=True).drop_duplicates("Date", keep="last").sort_values("Date")
        else:
            eq_df = eq_new_df
        atomic_to_csv(eq_df, eq_path, index=False)

        tr_cols = ["Exec_Date", "Signal_Date", "Strategy", "Tranche", "Action", "Symbol",
                   "Price", "Shares", "Amount", "Cost_Bps", "Realized_Pct", "Reason", "Surveillance"]
        if new_trades:
            tr_new_df = pd.DataFrame(new_trades, columns=tr_cols)
            if os.path.exists(tr_path):
                old_tr = pd.read_csv(tr_path)
                tr_df = pd.concat([old_tr, tr_new_df], ignore_index=True)
            else:
                tr_df = tr_new_df
            atomic_to_csv(tr_df, tr_path, index=False)
        elif not os.path.exists(tr_path):
            atomic_to_csv(pd.DataFrame(columns=tr_cols), tr_path, index=False)

    # Always write latest snapshot & compact all-symbol ranks lookup (safe even on idempotent rerun!)
    t_last = int(np.searchsorted(cal, pd.Timestamp(state["last_date"]), side="left"))
    sig_last = compute_signals_at_day(panel, t_last, block_hard_surv=True)
    snap = _build_snapshot(state, panel, sym_to_j, t_last, sig_last)
    atomic_json_dump(snap, snap_path, indent=2)

    ranks_path = os.path.join(root, RANKS_FILE)
    ranks_payload = {
        "as_of": snap["as_of"],
        "rule_hash": RULE_HASH,
        "eligible_count": sig_last["eligible_count"],
        "universe_ranked_count": sig_last["universe_ranked_count"],
        "exit_rank_max": EXIT_RANK_MAX,
        "vix": snap["market_state"]["india_vix"],
        "regime": snap["market_state"]["regime"],
        "symbols": {
            s: m
            for s, m in sig_last["metrics_by_sym"].items()
            if m.get("v3b_rank") is not None or m.get("surveillance")
        },
    }
    atomic_json_dump(ranks_payload, ranks_path, indent=None)
    return snap


def lookup_symbol(sym_or_ticker: str, root: str = ".") -> Dict[str, object]:
    """Fast O(1) V3-Lean status lookup for any NSE symbol (reads cached snapshot + ranks JSON)."""
    sym = str(sym_or_ticker or "").upper().replace(".NS", "").replace(".BO", "").strip()
    out: Dict[str, object] = {
        "symbol": sym,
        "available": False,
        "as_of": None,
        "v3b_rank": None,
        "v3a_rank": None,
        "universe_ranked_count": None,
        "exit_rank_max": EXIT_RANK_MAX,
        "ret_12m_10d_pct": None,
        "fip_ppos_pct": None,
        "fip_z": None,
        "v3b_score": None,
        "eligible": None,
        "failed_filters": [],
        "surveillance": "",
        "blocked_hard_surv": False,
        "in_holdings": False,
        "holding_info": None,
        "in_top25": False,
        "top25_elig_rank": None,
        "pending_action": None,
        "vix": None,
        "regime": None,
    }
    if not sym:
        return out

    snap_path = os.path.join(root, SNAPSHOT_FILE)
    if os.path.exists(snap_path):
        try:
            with open(snap_path, "r", encoding="utf-8") as fh:
                snap = json.load(fh)
            out["as_of"] = snap.get("as_of")
            ms = snap.get("market_state") or {}
            out["vix"] = ms.get("india_vix")
            out["regime"] = ms.get("regime")
            for h in snap.get("holdings") or []:
                if str(h.get("symbol", "")).upper() == sym:
                    out["in_holdings"] = True
                    out["holding_info"] = h
                    out["v3b_rank"] = h.get("v3b_rank")
                    out["surveillance"] = h.get("surveillance") or ""
                    out["available"] = True
                    break
            for lb in snap.get("leaderboard_top25") or []:
                if str(lb.get("symbol", "")).upper() == sym:
                    out["in_top25"] = True
                    out["top25_elig_rank"] = lb.get("elig_rank")
                    out["v3b_rank"] = lb.get("full_rank")
                    out["ret_12m_10d_pct"] = lb.get("ret_12m_10d_pct")
                    out["fip_ppos_pct"] = lb.get("fip_ppos_pct")
                    out["v3b_score"] = lb.get("score")
                    out["surveillance"] = lb.get("surveillance") or out["surveillance"]
                    out["blocked_hard_surv"] = bool(lb.get("blocked_hard_surv"))
                    out["eligible"] = not out["blocked_hard_surv"]
                    out["available"] = True
                    break
            for aq in snap.get("action_queue") or []:
                if str(aq.get("symbol", "")).upper() == sym:
                    out["pending_action"] = aq
                    break
        except Exception:
            pass

    ranks_path = os.path.join(root, RANKS_FILE)
    if os.path.exists(ranks_path):
        try:
            with open(ranks_path, "r", encoding="utf-8") as fh:
                rk = json.load(fh)
            out["as_of"] = rk.get("as_of") or out["as_of"]
            out["universe_ranked_count"] = rk.get("universe_ranked_count")
            m = (rk.get("symbols") or {}).get(sym)
            if m:
                out["available"] = True
                for k in (
                    "v3b_rank", "v3a_rank", "ret_12m_10d_pct", "fip_ppos_pct", "fip_z",
                    "v3b_score", "med_turn_20d_cr", "vol_63d_pct", "above_dma100",
                    "eligible", "failed_filters", "surveillance", "blocked_hard_surv",
                ):
                    if k in m and m[k] is not None:
                        out[k] = m[k]
        except Exception:
            pass

    if not out["surveillance"]:
        surv = _load_surveillance_map(root)
        if sym in surv:
            out["surveillance"] = surv[sym]
            out["blocked_hard_surv"] = is_hard_surveillance(surv[sym])
    return out


if __name__ == "__main__":
    s = update_forward_ledger(root=".")
    print(f"[V3-LEAN] Updated as_of={s['as_of']} | Hash={s['rule_hash']} | V3B=Rs {s['v3b_nav']:,.0f} ({s['v3b_return_pct']:+.2f}%) | "
          f"Holdings={s['holdings_count']} | Pending={len(s['action_queue'])} | VIX={s['market_state']['india_vix']}")
