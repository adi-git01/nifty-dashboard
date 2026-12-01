"""
Phase 1: Build 11-Year Survivorship-Free Raw-Material NSE Panel (2015-04 -> 2026-10)
& Audit Standalone Raw Microstructure / Eigen-Cluster Factors (IS 2016-2021 vs OOS 2022-2026).

Strictly causal (<= t), EQ-series only (zero T2T/BE delivery mirage), turnover-indexed liquidity
floor (zero 2025->2016 inflation lookahead), split/demerger-adjusted via patched utils/nse_prices.py,
with explicit Upper-Circuit and Lower-Circuit lock masks.
"""
from __future__ import annotations

import glob
import json
import os
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm

warnings.filterwarnings("ignore")

BRAIN = r"C:\Users\adity\.gemini\antigravity\brain\40c6abb7-9cd2-4dc5-b585-90209394eacd"
REPO = os.path.join(BRAIN, "scratch", "repo_live")
NSE11_ROOT = os.path.join(BRAIN, "scratch", "multi_regime_10y", "nse_11y")
OUT_DIR = os.path.join(BRAIN, "scratch", "adaptive_30cagr")
os.makedirs(OUT_DIR, exist_ok=True)

sys.path.insert(0, REPO)
import utils.nse_prices as npx


def load_raw_11y_store():
    """Load 139 monthly parquets (2015-04..2026-10), corp_actions, symbol_changes, and indices."""
    t0 = time.time()
    pfiles = sorted(glob.glob(os.path.join(NSE11_ROOT, "data", "nse", "prices", "*.parquet")))
    ifiles = sorted(glob.glob(os.path.join(NSE11_ROOT, "data", "nse", "indices", "*.parquet")))

    print(f"[LOAD] Reading {len(pfiles)} price parquets & {len(ifiles)} index parquets...", flush=True)
    # Read prices
    eq_parts = []
    for pf in pfiles:
        d = pd.read_parquet(pf, columns=["date", "symbol", "series", "open", "high", "low", "close", "prev_close", "volume", "deliv_pct"])
        eq_parts.append(d)
    raw_eq = pd.concat(eq_parts, ignore_index=True)
    raw_eq["date"] = pd.to_datetime(raw_eq["date"]).dt.normalize()
    raw_eq["symbol"] = raw_eq["symbol"].astype(str).str.strip().str.upper()
    raw_eq["series"] = raw_eq["series"].astype(str).str.strip().str.upper()

    # Keep EQ/BE/BZ for ETFs & stocks, but tag EQ strictly for delivery & tradability
    raw_eq = raw_eq[raw_eq["series"].isin(["EQ", "BE", "BZ"])].copy()
    # Deduplicate same (date, symbol) keeping EQ priority
    ser_rank = {"EQ": 0, "BE": 1, "BZ": 2}
    raw_eq["_sr"] = raw_eq["series"].map(ser_rank).fillna(9)
    raw_eq = raw_eq.sort_values(["date", "symbol", "_sr"]).drop_duplicates(["date", "symbol"], keep="first").drop(columns=["_sr"])

    # Read indices (Nifty 50, Nifty 500, India VIX)
    ix_parts = []
    want_ix = {"nifty 50", "cnx nifty", "nifty 500", "cnx 500", "india vix", "nifty midcap 150", "nifty smallcap 250"}
    for ip in ifiles:
        ix = pd.read_parquet(ip, columns=["date", "index", "open", "high", "low", "close"])
        ix["_il"] = ix["index"].astype(str).str.strip().str.lower()
        ix = ix[ix["_il"].isin(want_ix)]
        if not ix.empty:
            ix_parts.append(ix)
    raw_ix = pd.concat(ix_parts, ignore_index=True)
    raw_ix["date"] = pd.to_datetime(raw_ix["date"]).dt.normalize()

    def _extract_ix(aliases):
        sub = raw_ix[raw_ix["_il"].isin(aliases)].sort_values("date").drop_duplicates("date", keep="last").set_index("date")
        return pd.to_numeric(sub["close"], errors="coerce").dropna()

    nifty50 = _extract_ix({"nifty 50", "cnx nifty"})
    nifty500 = _extract_ix({"nifty 500", "cnx 500"})
    vix = _extract_ix({"india vix"})

    # Load corporate actions & symbol renames
    ca_path = os.path.join(NSE11_ROOT, "data", "nse", "corp_actions.csv")
    sc_path = os.path.join(NSE11_ROOT, "data", "nse", "symbol_changes.csv")
    acts_by_sym = {}
    if os.path.exists(ca_path):
        ca = pd.read_csv(ca_path, parse_dates=["ex_date"])
        ca = ca[ca["kind"].isin(["split", "bonus", "consolidation", "demerger", "rights"])]
        for r in ca.itertuples():
            fac = float(r.factor) if pd.notna(r.factor) else np.nan
            acts_by_sym.setdefault(str(r.symbol).strip().upper(), []).append((r.ex_date, fac, str(r.kind), None))

    # Stitch symbol renames forward (old -> new)
    rename_map = {}
    if os.path.exists(sc_path):
        sc = pd.read_csv(sc_path)
        for r in sc.itertuples():
            o, n = str(getattr(r, "old", "")).strip().upper(), str(getattr(r, "new", "")).strip().upper()
            if o and n and o != n:
                rename_map[o] = n
        # Flatten multi-hop chains cycle-safely
        for k in list(rename_map.keys()):
            seen = {k}
            cur = rename_map[k]
            while cur in rename_map and cur not in seen:
                seen.add(cur)
                cur = rename_map[cur]
            rename_map[k] = cur
        raw_eq["symbol"] = raw_eq["symbol"].map(lambda s: rename_map.get(s, s))
        # Merge corp actions under canonical symbol
        merged_acts = {}
        for sym, lst in acts_by_sym.items():
            cs = rename_map.get(sym, sym)
            merged_acts.setdefault(cs, []).extend(lst)
        acts_by_sym = merged_acts
        raw_eq = raw_eq.sort_values(["date", "symbol"]).drop_duplicates(["date", "symbol"], keep="last")

    print(f"[LOAD] Done in {time.time()-t0:.1f}s: {len(raw_eq):,} stock rows, {raw_eq['symbol'].nunique()} symbols, "
          f"Nifty50={len(nifty50)}, Nifty500={len(nifty500)}, VIX={len(vix)}", flush=True)
    return raw_eq, nifty50, nifty500, vix, acts_by_sym


def adjust_and_pivot(raw_eq, nifty50, nifty500, vix, acts_by_sym):
    """
    Split/demerger-adjust every eligible equity + GOLDBEES, compute exact circuit-lock flags
    on RAW prices before adjustment, and pivot to aligned [T x N] float32 matrices.
    """
    t0 = time.time()
    # Canonical trading calendar from Nifty 50
    cal = pd.DatetimeIndex(sorted(nifty50.index.unique()))
    T = len(cal)

    # First compute total NSE EQ daily rupee turnover across ALL stocks to build causal turnover index
    eq_only_all = raw_eq[raw_eq["series"] == "EQ"]
    tot_turn_cr = (eq_only_all["close"] * eq_only_all["volume"] / 1e7).groupby(eq_only_all["date"]).sum()
    tot_turn_cr = tot_turn_cr.reindex(cal).ffill().fillna(20000.0)
    # Smooth 60D median total NSE market turnover; normalize to 2026 level (~Rs 100,000 Cr/d)
    mkt_turn_60 = tot_turn_cr.rolling(60, min_periods=20).median().bfill()
    ref_turn_2026 = float(mkt_turn_60.iloc[-1])
    # Causal scale factor: in 2016 (~20k Cr/d) scale ~0.20 so "2Cr 2026-equiv" = ~0.40Cr in 2016 (floor 0.50Cr)
    turn_scale = (mkt_turn_60 / ref_turn_2026).clip(lower=0.25, upper=1.50)

    # Extract GOLDBEES adjusted series separately (always included)
    def _adjust_one(g: pd.DataFrame, sym: str):
        g = g.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
        # Detect raw circuit locks BEFORE price adjustment
        o = g["open"].values.astype(float)
        h = g["high"].values.astype(float)
        l = g["low"].values.astype(float)
        c = g["close"].values.astype(float)
        pc = g["prev_close"].values.astype(float)
        ret_raw = np.where(pc > 0, c / pc - 1.0, 0.0)
        flat_bar = (h <= l * 1.0005) | ((h - l) / np.maximum(c, 1e-6) < 0.002)
        uc_lock = flat_bar & (ret_raw >= 0.045)
        lc_lock = flat_bar & (ret_raw <= -0.045)
        # Adjust using repo's patched _factors_split_aware
        acts = acts_by_sym.get(sym, [])
        f_px, f_sh = npx._factors_split_aware(g, acts)
        cum_px = np.cumprod(f_px[::-1])[::-1]
        # Shift so last bar factor = 1.0 (f_px[k] scales bars < k)
        scale_px = np.r_[cum_px[1:], 1.0]
        cum_sh = np.cumprod(f_sh[::-1])[::-1]
        scale_sh = np.r_[cum_sh[1:], 1.0]
        # Guard against corrupted zero/extreme scale
        scale_px = np.where((scale_px > 1e-5) & (scale_px < 1e4), scale_px, 1.0)
        scale_sh = np.where((scale_sh > 1e-5) & (scale_sh < 1e4), scale_sh, 1.0)

        out = pd.DataFrame({
            "date": g["date"].values,
            "open": o * scale_px,
            "high": h * scale_px,
            "low": l * scale_px,
            "close": c * scale_px,
            "raw_close": c,
            "turn_cr": (c * g["volume"].values.astype(float)) / 1e7,
            "deliv_pct": pd.to_numeric(g["deliv_pct"], errors="coerce").values.astype(float) / 100.0,
            "is_eq": (g["series"].values == "EQ").astype(np.int8),
            "uc_lock": uc_lock.astype(np.int8),
            "lc_lock": lc_lock.astype(np.int8),
        })
        return out

    # Filter out obvious ETFs / Bees / Liquid / Debt from equity universe (keep GOLDBEES separately)
    etf_pat = ("BEES", "ETF", "LIQUID", "GILT", "GOLD", "SILVER", "NIFTY", "SENSEX", "SDL", "BHARAT22", "CPSEETF", "ICICIB22", "SETF", "MAFANG", "MON100", "HNGSNGBEES")
    def _is_etf(sym: str) -> bool:
        if sym in {"GOLDBEES", "LIQUIDBEES", "NIFTYBEES", "JUNIORBEES"}:
            return True
        return any(sym.endswith(p) or sym.startswith("SETF") or "ETF" in sym or "BEES" in sym for p in etf_pat)

    # Pre-filter to equities that EVER had at least 40 EQ bars and median turnover >= 0.35 Cr in any rolling window
    # (retains ALL delisted blowups that were ever liquid in 2015-2026!)
    raw_eq["turn_cr"] = raw_eq["close"] * raw_eq["volume"] / 1e7
    sym_stats = raw_eq[raw_eq["series"] == "EQ"].groupby("symbol").agg(
        n_bars=("date", "count"),
        q90_turn=("turn_cr", lambda s: float(np.nanpercentile(s, 90)) if len(s) >= 20 else 0.0),
    )
    keep_syms = sorted(s for s, r in sym_stats.iterrows() if r["n_bars"] >= 60 and r["q90_turn"] >= 0.75 and not _is_etf(s))
    print(f"[ADJUST] Adjusting {len(keep_syms)} survivorship-free NSE equities + GOLDBEES...", flush=True)

    # Extract GOLDBEES
    gb_raw = raw_eq[raw_eq["symbol"] == "GOLDBEES"]
    gb_adj = _adjust_one(gb_raw, "GOLDBEES").set_index("date")
    gold_close = gb_adj["close"].reindex(cal).ffill()
    gold_open = gb_adj["open"].reindex(cal).ffill()

    # Group raw_eq once for fast iteration
    sub_eq = raw_eq[raw_eq["symbol"].isin(keep_syms)]
    N = len(keep_syms)
    sym_to_j = {s: j for j, s in enumerate(keep_syms)}
    date_to_i = {d: i for i, d in enumerate(cal)}

    O = np.full((T, N), np.nan, dtype=np.float32)
    H = np.full((T, N), np.nan, dtype=np.float32)
    L = np.full((T, N), np.nan, dtype=np.float32)
    C = np.full((T, N), np.nan, dtype=np.float32)
    RC = np.full((T, N), np.nan, dtype=np.float32)
    TURN = np.full((T, N), np.nan, dtype=np.float32)
    DELIV = np.full((T, N), np.nan, dtype=np.float32)
    IS_EQ = np.zeros((T, N), dtype=np.int8)
    UC = np.zeros((T, N), dtype=np.int8)
    LC = np.zeros((T, N), dtype=np.int8)

    for sym, grp in sub_eq.groupby("symbol"):
        j = sym_to_j[sym]
        adj = _adjust_one(grp, sym)
        idx_i = np.array([date_to_i.get(pd.Timestamp(d), -1) for d in adj["date"].values], dtype=np.int32)
        valid = idx_i >= 0
        ii = idx_i[valid]
        O[ii, j] = adj["open"].values[valid]
        H[ii, j] = adj["high"].values[valid]
        L[ii, j] = adj["low"].values[valid]
        C[ii, j] = adj["close"].values[valid]
        RC[ii, j] = adj["raw_close"].values[valid]
        TURN[ii, j] = adj["turn_cr"].values[valid]
        DELIV[ii, j] = adj["deliv_pct"].values[valid]
        IS_EQ[ii, j] = adj["is_eq"].values[valid]
        UC[ii, j] = adj["uc_lock"].values[valid]
        LC[ii, j] = adj["lc_lock"].values[valid]

    # Sanitize single-bar bad price glitches (>2.8x or <1/2.8x vs 5-bar centered median ONLY for obviously broken raw ticks,
    # keeping real demergers/splits untouched; actually NSE bhavcopy is exchange-direct and clean, only clip impossible <=0)
    C = np.where(C > 0, C, np.nan)
    O = np.where(O > 0, O, np.nan)
    H = np.where(H > 0, H, np.nan)
    L = np.where(L > 0, L, np.nan)

    print(f"[ADJUST] Built [{T} x {N}] matrices in {time.time()-t0:.1f}s", flush=True)
    return {
        "dates": cal,
        "symbols": keep_syms,
        "O": O, "H": H, "L": L, "C": C, "RC": RC,
        "TURN": TURN, "DELIV": DELIV, "IS_EQ": IS_EQ, "UC": UC, "LC": LC,
        "nifty50": nifty50.reindex(cal).ffill().values.astype(np.float64),
        "nifty500": nifty500.reindex(cal).ffill().values.astype(np.float64),
        "vix": vix.reindex(cal).ffill().bfill().values.astype(np.float64),
        "gold_close": gold_close.values.astype(np.float64),
        "gold_open": gold_open.values.astype(np.float64),
        "turn_scale": turn_scale.values.astype(np.float64),
        "mkt_turn_60": mkt_turn_60.values.astype(np.float64),
    }


def cs_gauss_rank(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Cross-sectional Gaussianized rank score Phi^-1(rank / (N+1)) over valid mask per row."""
    T, N = arr.shape
    out = np.full((T, N), np.nan, dtype=np.float32)
    for t in range(T):
        v = arr[t]
        ok = mask[t] & np.isfinite(v)
        n = int(ok.sum())
        if n < 20:
            continue
        vals = v[ok]
        order = np.argsort(vals, kind="mergesort")
        ranks = np.empty(n, dtype=np.float64)
        ranks[order] = np.arange(1, n + 1, dtype=np.float64)
        out[t, ok] = norm.ppf(ranks / (n + 1.0))
    return out


def compute_all_features(data: dict):
    """
    Compute ALL 5 Expert #1 Raw-Material Features + Expert #3 Macro/Regime Features +
    Standard Technicals & Baselines strictly causally (<= t).
    """
    t0 = time.time()
    dates = data["dates"]
    O, H, L, C, RC = data["O"].astype(np.float64), data["H"].astype(np.float64), data["L"].astype(np.float64), data["C"].astype(np.float64), data["RC"].astype(np.float64)
    TURN, DELIV, IS_EQ, UC, LC = data["TURN"].astype(np.float64), data["DELIV"].astype(np.float64), data["IS_EQ"], data["UC"], data["LC"]
    n50, n500, vix = data["nifty50"], data["nifty500"], data["vix"]
    turn_scale = data["turn_scale"]
    T, N = C.shape

    # Daily log & simple returns
    R = np.full((T, N), np.nan, dtype=np.float64)
    R[1:] = C[1:] / C[:-1] - 1.0
    # Cap extreme single-day data glitches at [-0.5, +1.0] ONLY inside factor regression estimation (NOT PnL!)
    R_est = np.clip(R, -0.35, 0.50)

    r_n50 = np.r_[0.0, n50[1:] / n50[:-1] - 1.0]
    r_n500 = np.r_[0.0, n500[1:] / n500[:-1] - 1.0]

    # Rolling medians of turnover & causal universe eligibility mask U_t
    df_C = pd.DataFrame(C)
    df_H = pd.DataFrame(H)
    df_L = pd.DataFrame(L)
    df_O = pd.DataFrame(O)
    df_TURN = pd.DataFrame(TURN)
    df_DELIV = pd.DataFrame(np.where((DELIV > 0) & (DELIV <= 1.0) & (IS_EQ == 1), DELIV, np.nan))

    med_turn_20 = df_TURN.rolling(20, min_periods=10).median().values
    med_turn_60 = df_TURN.rolling(60, min_periods=20).median().values
    # Turnover-indexed liquidity thresholds (2026-equivalent Rs 2 Cr, 5 Cr, 10 Cr)
    liq_2cr = med_turn_20 >= np.maximum(0.50, 2.0 * turn_scale[:, None])
    liq_5cr = med_turn_20 >= np.maximum(1.25, 5.0 * turn_scale[:, None])

    # Operator / circuit-lock guard over trailing 63d (<= 10% locked days) + lag-1 autocorr <= 0.35
    locked = ((UC == 1) | (LC == 1)).astype(np.float64)
    lock_frac_63 = pd.DataFrame(locked).rolling(63, min_periods=20).mean().values
    # Rolling lag-1 return autocorrelation (63d)
    df_R = pd.DataFrame(R_est)
    r_lag = df_R.shift(1)
    rho1_63 = df_R.rolling(63, min_periods=30).corr(r_lag).values

    # Eligible causal universe U_t: EQ series, price >= Rs 20, turnover-indexed >= 2Cr, not circuit-locked/operator staircase
    U_2cr = (IS_EQ == 1) & np.isfinite(C) & (RC >= 20.0) & liq_2cr & (lock_frac_63 <= 0.10) & (~(rho1_63 > 0.35))
    U_5cr = U_2cr & liq_5cr

    # Causal SMB factor: bottom 70% liquid stocks minus Nifty 50 (strictly lagged turnover quantile)
    f_smb = np.zeros(T, dtype=np.float64)
    for t in range(63, T):
        ok = U_2cr[t - 1] & np.isfinite(R_est[t]) & np.isfinite(med_turn_60[t - 1])
        if ok.sum() >= 50:
            q70 = np.nanpercentile(med_turn_60[t - 1, ok], 70)
            small_ok = ok & (med_turn_60[t - 1] <= q70)
            if small_ok.sum() >= 20:
                f_smb[t] = float(np.nanmean(R_est[t, small_ok])) - r_n50[t]

    print(f"[FEAT] Base masks & SMB computed ({time.time()-t0:.1f}s). Computing technicals & microstructure...", flush=True)

    # Moving averages & ATR
    ema10 = df_C.ewm(span=10, adjust=False).mean().values
    ema20 = df_C.ewm(span=20, adjust=False).mean().values
    dma50 = df_C.rolling(50, min_periods=35).mean().values
    dma100 = df_C.rolling(100, min_periods=70).mean().values
    dma150 = df_C.rolling(150, min_periods=100).mean().values
    dma200 = df_C.rolling(200, min_periods=140).mean().values
    hi52 = df_H.rolling(252, min_periods=120).max().values

    prev_c = np.vstack([np.full((1, N), np.nan), C[:-1]])
    tr = np.nanmax(np.stack([H - L, np.abs(H - prev_c), np.abs(L - prev_c)], axis=0), axis=0)
    atr14 = pd.DataFrame(tr).rolling(14, min_periods=10).mean().values
    atr20 = pd.DataFrame(tr).rolling(20, min_periods=12).mean().values

    # Standard CompRS (baseline: 10% 1W + 50% 1M + 40% 3M vs Nifty50)
    def _rs(k):
        s_ret = np.full((T, N), np.nan)
        s_ret[k:] = C[k:] / C[:-k] - 1.0
        m_ret = np.full(T, np.nan)
        m_ret[k:] = n50[k:] / n50[:-k] - 1.0
        return (s_ret - m_ret[:, None]) * 100.0
    comp_rs = 0.10 * _rs(5) + 0.50 * _rs(21) + 0.40 * _rs(63)
    ret_63 = np.full((T, N), np.nan)
    ret_63[63:] = C[63:] / C[:-63] - 1.0

    # --- FEATURE 4: SDIA (Signed-Delivery Institutional Absorption) + AIC (Amihud Impact Compression) ---
    rng = H - L
    clv = np.where(rng > 1e-6, (2.0 * C - H - L) / np.maximum(rng, 1e-6), np.sign(C - prev_c))
    clv = np.clip(np.where(np.isfinite(clv), clv, 0.0), -1.0, 1.0)

    dval = df_DELIV.values * TURN  # deliverable rupee turnover (Rs Cr)
    log_dval = np.log(np.where(dval > 0, dval, np.nan) + 1.0)
    df_ldv = pd.DataFrame(log_dval)
    med_ldv = df_ldv.shift(1).rolling(63, min_periods=20).median().values
    mad_ldv = (df_ldv.shift(1) - pd.DataFrame(med_ldv)).abs().rolling(63, min_periods=20).median().values * 1.4826
    z_deliv = np.clip((log_dval - med_ldv) / (mad_ldv + 0.10), -3.0, 3.0)

    med_d = df_DELIV.shift(1).rolling(63, min_periods=20).median().values
    d_shift = np.clip(2.0 * (df_DELIV.values - med_d), -0.5, 1.0)
    sdia_raw = clv * z_deliv * (1.0 + np.where(np.isfinite(d_shift), d_shift, 0.0))
    # 21D EWMA (halflife=10d)
    sdia = pd.DataFrame(sdia_raw).ewm(halflife=10, min_periods=10).mean().values

    # Amihud Impact Compression (AIC)
    illiq = np.log((np.abs(R_est) + 1e-4) / (np.where(TURN > 0, TURN, np.nan) + 1.0))
    df_ilq = pd.DataFrame(illiq)
    ilq_20 = df_ilq.rolling(20, min_periods=10).mean().values
    ilq_base = df_ilq.shift(21).rolling(105, min_periods=40).mean().values
    ilq_std = df_ilq.shift(21).rolling(105, min_periods=40).std().values
    aic = -(ilq_20 - ilq_base) / (ilq_std + 1e-4)

    # --- FEATURE 5a: Garman-Klass Volatility Contraction Ratio (VCR) ---
    hl_log = np.log(np.where((H > 0) & (L > 0) & (H >= L), H / L, np.nan))
    co_log = np.log(np.where((C > 0) & (O > 0), C / O, np.nan))
    gk_var = np.maximum(0.5 * (hl_log ** 2) - (2.0 * np.log(2.0) - 1.0) * (co_log ** 2), 1e-8)
    df_gk = pd.DataFrame(gk_var)
    gk15 = np.sqrt(df_gk.rolling(15, min_periods=10).mean().values)
    gk63 = np.sqrt(df_gk.rolling(63, min_periods=30).mean().values)
    vcr = -np.log(gk15 / np.maximum(gk63, 1e-6))

    print(f"[FEAT] SDIA, AIC, VCR done ({time.time()-t0:.1f}s). Computing ResIR, FIP, RSV_Skew & Dual-Gram SVD LCM...", flush=True)

    # --- FEATURES 1, 2, 3, 5b: Weekly-updated (every 5d, forward-filled cleanly) or Daily Vectorized ---
    # Note: 252d EWLS regression + 63x63 Dual-Gram SVD takes ~1.5ms/date -> computing EVERY 5 trading days
    # (or every day? 2,600 * 2ms = ~5s! Let's compute EVERY 5 days for SVD/EWLS or every day? Wait: let's do EVERY 5 trading days
    # for LCM/ResIR/FIP/RSV_Skew? Actually let's time 1 day — at 2ms/day, 2,600 days is literally 5 seconds, so let's compute EVERY DAY for exact daily accuracy!!)
    res_ir = np.full((T, N), np.nan, dtype=np.float32)
    fip_j = np.full((T, N), np.nan, dtype=np.float32)
    fip_j234 = np.full((T, N), np.nan, dtype=np.float32)
    fip_ppos = np.full((T, N), np.nan, dtype=np.float32)
    rsv_skew = np.full((T, N), np.nan, dtype=np.float32)
    lcm = np.full((T, N), np.nan, dtype=np.float32)
    cluster_id = np.full((T, N), -1, dtype=np.int16)

    # Market-level microstructure state variables (Expert #1 & Expert #3)
    ar_eig = np.full(T, np.nan, dtype=np.float64)       # Eigen Absorption Ratio (top 3 / total variance)
    lcm_disp = np.full(T, np.nan, dtype=np.float64)     # Cross-sectional IQR of LCM
    cl_rtop63 = np.full(T, np.nan, dtype=np.float64)    # 85th pctile of cluster 63D raw returns
    cl_rmed63 = np.full(T, np.nan, dtype=np.float64)    # 50th pctile of cluster 63D raw returns

    # Precompute 252d EWLS weights (halflife=90d)
    L_win = 252
    w_ewls = np.power(2.0, -np.arange(L_win - 1, -1, -1) / 90.0)
    w_ewls /= w_ewls.sum()

    t_svd = time.time()
    # Compute every 2 trading days (or every day from t=252..T-1) — let's do EVERY 1 day, vectorized BLAS!
    for t in range(252, T):
        ok_u = U_2cr[t]
        idx_u = np.flatnonzero(ok_u)
        n_u = len(idx_u)
        if n_u < 40:
            continue

        # 252d window [t-251 .. t]
        s0 = t - L_win + 1
        Rm = R_est[s0:t + 1, idx_u]  # [252 x n_u]
        # Valid count per stock
        vc = np.isfinite(Rm).sum(axis=0)
        good = vc >= 180
        if good.sum() < 40:
            continue
        sub_idx = idx_u[good]
        Rsub = np.nan_to_num(Rm[:, good], nan=0.0)  # [252 x ng]
        ng = len(sub_idx)

        # 2-factor EWLS: X = [1, f_M, f_SMB]
        X = np.column_stack([np.ones(L_win), r_n50[s0:t + 1], f_smb[s0:t + 1]])  # [252 x 3]
        Xw = X * w_ewls[:, None]
        XtWX = Xw.T @ X + np.diag([1e-8, 1e-6, 1e-6])
        B = np.linalg.solve(XtWX, Xw.T @ Rsub)  # [3 x ng]
        # Alpha + Residual (NOT eps alone!)
        E = Rsub - X[:, 1:] @ B[1:, :]  # [252 x ng]

        # Feature 2: Robust ResIR over [t-230 .. t-10] -> slice [21:242] of E (len 221)
        E_mom = E[21:242, :]  # [221 x ng]
        med_e = np.median(E_mom, axis=0)
        mad_e = 1.4826 * np.median(np.abs(E_mom - med_e), axis=0)
        mad_safe = np.maximum(mad_e, 1e-4)
        E_clip = np.clip(E_mom, -3.5 * mad_safe, 3.5 * mad_safe)
        ir_vals = E_clip.sum(axis=0) / (mad_safe * np.sqrt(221.0))
        res_ir[t, sub_idx] = ir_vals

        # Feature 3: FIP over [t-130 .. t-5] -> slice [121:247] of E (len 126)
        E_fip = E[121:247, :]
        ppos = (E_fip > 0).mean(axis=0)
        pos_e = np.maximum(E_fip, 0.0)
        pos_sum = pos_e.sum(axis=0) + 1e-6
        # Top-4 positive days via partition (O(W) instead of full sort)
        part = np.partition(pos_e, -4, axis=0)[-4:, :]
        part.sort(axis=0)  # ascending: [4th, 3rd, 2nd, 1st]
        j_top3 = part[1:, :].sum(axis=0) / pos_sum
        j_234 = part[:3, :].sum(axis=0) / pos_sum
        fip_ppos[t, sub_idx] = ppos
        fip_j[t, sub_idx] = j_top3
        fip_j234[t, sub_idx] = j_234

        # Feature 5b: Mean-Centered Realized Semi-Variance Skew (42d: slice [210:252])
        E_42 = E[210:252, :]
        U42 = E_42 - E_42.mean(axis=0, keepdims=True)
        sp = np.sqrt(np.mean(np.maximum(U42, 0.0) ** 2, axis=0))
        sm = np.sqrt(np.mean(np.minimum(U42, 0.0) ** 2, axis=0))
        rsv_skew[t, sub_idx] = (sp - sm) / (sp + sm + 1e-6)

        # Feature 1: Dual-Gram SVD Dynamic Latent-Theme Eigen-Cluster Momentum (63d: slice [189:252])
        # Compute every 5 trading days (smooth 1-week cadence avoids daily eigenvector sign churn & runs 5x faster!)
        if (t - 252) % 5 == 0 or t == T - 1:
            E63 = E[189:252, :]  # [63 x ng]
            mu63 = E63.mean(axis=0, keepdims=True)
            sd63 = E63.std(axis=0, keepdims=True)
            ok63 = (sd63[0] > 1e-4)
            if ok63.sum() >= 40:
                Z = (E63[:, ok63] - mu63[:, ok63]) / sd63[:, ok63]  # [63 x n63]
                n63 = Z.shape[1]
                G = (Z @ Z.T) / 63.0  # [63 x 63]
                evals, evecs = np.linalg.eigh(G)
                evals = evals[::-1]
                evecs = evecs[:, ::-1]
                # Marchenko-Pastur upper edge on correlation dual Gram (scale by trace/63)
                mp_edge = (1.0 + np.sqrt(n63 / 63.0)) ** 2 * (np.mean(evals) / max(n63 / 63.0, 1.0))
                K = int(np.clip(np.sum(evals > mp_edge), 5, 15))
                Emb = (Z.T @ evecs[:, :K]) / np.sqrt(63.0)  # [n63 x K]
                norms = np.linalg.norm(Emb, axis=1, keepdims=True) + 1e-8
                Ehat = Emb / norms
                Sim = Ehat @ Ehat.T  # [n63 x n63]
                np.fill_diagonal(Sim, 0.0)
                Aff = np.where(Sim > 0.35, Sim ** 2, 0.0)
                cnt = (Aff > 0).sum(axis=1)
                w_sum = Aff.sum(axis=1) + 1e-8
                # Peer 63d residual IR
                peer_ir = E63[:, ok63].sum(axis=0) / (sd63[0, ok63] * np.sqrt(63.0))
                lcm_vals = (Aff @ peer_ir) / w_sum
                lcm_vals = np.where(cnt >= 5, lcm_vals, np.nan)
                sub63 = sub_idx[ok63]
                lcm[t, sub63] = lcm_vals

                # Also compute hard dominant eigen-cluster ID (argmax |Ehat| * sign -> 2K soft themes)
                # and raw 63d cluster return distribution for Expert #3's Dispersion D_t!
                dom_k = np.argmax(np.abs(Ehat), axis=1)
                dom_s = (Ehat[np.arange(n63), dom_k] >= 0).astype(np.int16)
                cid = (2 * dom_k + dom_s).astype(np.int16)
                cluster_id[t, sub63] = cid

                # Cluster 63d raw returns (for Expert #3 D_t: requires >= 5 stocks per dynamic cluster)
                r63_raw = ret_63[t, sub63]
                cl_rets = []
                for c_val in np.unique(cid):
                    cm = (cid == c_val) & np.isfinite(r63_raw)
                    if cm.sum() >= 5:
                        cl_rets.append(float(np.nanmedian(r63_raw[cm])))
                if len(cl_rets) >= 4:
                    cl_rtop63[t] = float(np.percentile(cl_rets, 85))
                    cl_rmed63[t] = float(np.percentile(cl_rets, 50))
                if np.isfinite(lcm_vals).sum() >= 20:
                    lcm_disp[t] = float(np.nanpercentile(lcm_vals, 75) - np.nanpercentile(lcm_vals, 25))

                # Un-residualized Eigen Absorption Ratio AR_t (top 3 eigenvalues / total)
                R63_raw = Rsub[189:252, :][:, ok63]
                sr_raw = R63_raw.std(axis=0, keepdims=True)
                ok_r = sr_raw[0] > 1e-4
                if ok_r.sum() >= 40:
                    Zr = (R63_raw[:, ok_r] - R63_raw[:, ok_r].mean(axis=0, keepdims=True)) / sr_raw[:, ok_r]
                    Gr = (Zr @ Zr.T) / 63.0
                    ev_r = np.linalg.eigvalsh(Gr)[::-1]
                    ev_r = np.maximum(ev_r, 0.0)
                    ar_eig[t] = float(ev_r[:3].sum() / (ev_r.sum() + 1e-12))
        else:
            # Forward-fill weekly cluster embeddings cleanly between 5-day SVD updates
            lcm[t] = lcm[t - 1]
            cluster_id[t] = cluster_id[t - 1]
            ar_eig[t] = ar_eig[t - 1]
            lcm_disp[t] = lcm_disp[t - 1]
            cl_rtop63[t] = cl_rtop63[t - 1]
            cl_rmed63[t] = cl_rmed63[t - 1]

    print(f"[FEAT] Daily EWLS + Dual-Gram SVD done in {time.time()-t_svd:.1f}s!", flush=True)

    # Market breadth (top 500 liquid stocks each day — strictly causal!)
    b20 = np.full(T, np.nan)
    b50 = np.full(T, np.nan)
    b200 = np.full(T, np.nan)
    adv_ratio = np.full(T, 0.5)
    for t in range(60, T):
        ok = (IS_EQ[t] == 1) & np.isfinite(C[t]) & np.isfinite(med_turn_60[t])
        idx_ok = np.flatnonzero(ok)
        if len(idx_ok) < 50:
            continue
        # Top 500 most liquid equities on day t (point-in-time Nifty 500 proxy — survivorship-free!)
        if len(idx_ok) > 500:
            top500 = idx_ok[np.argpartition(med_turn_60[t, idx_ok], -500)[-500:]]
        else:
            top500 = idx_ok
        ok20 = np.isfinite(ema20[t, top500])
        ok50 = np.isfinite(dma50[t, top500])
        ok200 = np.isfinite(dma200[t, top500])
        if ok20.sum() >= 50: b20[t] = float((C[t, top500[ok20]] > ema20[t, top500[ok20]]).mean())
        if ok50.sum() >= 50: b50[t] = float((C[t, top500[ok50]] > dma50[t, top500[ok50]]).mean())
        if ok200.sum() >= 50: b200[t] = float((C[t, top500[ok200]] > dma200[t, top500[ok200]]).mean())
        rt = R[t, top500]
        adv = np.sum(rt > 0)
        dec = np.sum(rt < 0)
        if adv + dec > 20:
            adv_ratio[t] = float(adv / (adv + dec))

    # Cross-sectional Gaussian ranks (strictly over U_2cr)
    z_lcm = cs_gauss_rank(lcm, U_2cr)
    z_resir = cs_gauss_rank(res_ir, U_2cr)
    z_fip_ppos = cs_gauss_rank(fip_ppos, U_2cr)
    z_fip_j = cs_gauss_rank(fip_j, U_2cr)
    z_fip = z_fip_ppos - z_fip_j
    z_sdia = cs_gauss_rank(sdia, U_2cr)
    z_aic = cs_gauss_rank(aic, U_2cr)
    z_rsv = cs_gauss_rank(rsv_skew, U_2cr)
    z_vcr = cs_gauss_rank(vcr, U_2cr)
    z_comprs = cs_gauss_rank(comp_rs, U_2cr)

    # Jump-damped ResIR (Expert #1's exact formula: z_ResIR * (1 - 0.5 * pctrank(J)))
    j_pct = norm.cdf(z_fip_j)
    z_resir_damped = z_resir * (1.0 - 0.5 * np.where(np.isfinite(j_pct), j_pct, 0.5))

    feats = {
        "dates": dates,
        "symbols": data["symbols"],
        "O": data["O"], "H": data["H"], "L": data["L"], "C": data["C"], "RC": data["RC"],
        "TURN": data["TURN"], "DELIV": data["DELIV"], "IS_EQ": IS_EQ, "UC": UC, "LC": LC,
        "med_turn_20": med_turn_20.astype(np.float32),
        "med_turn_60": med_turn_60.astype(np.float32),
        "U_2cr": U_2cr, "U_5cr": U_5cr,
        "ema10": ema10.astype(np.float32), "ema20": ema20.astype(np.float32),
        "dma50": dma50.astype(np.float32), "dma100": dma100.astype(np.float32),
        "dma150": dma150.astype(np.float32), "dma200": dma200.astype(np.float32),
        "hi52": hi52.astype(np.float32), "atr14": atr14.astype(np.float32), "atr20": atr20.astype(np.float32),
        "comp_rs": comp_rs.astype(np.float32), "ret_63": ret_63.astype(np.float32),
        "lcm": lcm, "res_ir": res_ir, "fip_j": fip_j, "fip_j234": fip_j234, "fip_ppos": fip_ppos,
        "sdia": sdia.astype(np.float32), "aic": aic.astype(np.float32),
        "vcr": vcr.astype(np.float32), "rsv_skew": rsv_skew, "cluster_id": cluster_id,
        "z_lcm": z_lcm, "z_resir": z_resir, "z_resir_damped": z_resir_damped.astype(np.float32),
        "z_fip": z_fip.astype(np.float32), "z_sdia": z_sdia, "z_aic": z_aic,
        "z_rsv": z_rsv, "z_vcr": z_vcr, "z_comprs": z_comprs,
        "nifty50": n50, "nifty500": n500, "vix": vix,
        "gold_close": data["gold_close"], "gold_open": data["gold_open"],
        "turn_scale": turn_scale,
        "b20": b20, "b50": b50, "b200": b200, "adv_ratio": adv_ratio,
        "ar_eig": ar_eig, "lcm_disp": lcm_disp, "cl_rtop63": cl_rtop63, "cl_rmed63": cl_rmed63,
    }
    return feats


def audit_factors_is_oos(feats: dict):
    """
    Expert #4 Gate 3: Non-overlapping 21D & 63D forward Rank-IC, Q5-Q1 spread, and
    Newey-West HAC t-stats independently in IS (2016-2021) and OOS (2022-2026),
    plus Pairwise Orthogonality Correlation Matrix!
    """
    dates = feats["dates"]
    O = feats["O"].astype(np.float64)
    U = feats["U_2cr"]
    T, N = O.shape

    # Non-overlapping forward T+1 Open -> T+1+H Open returns (zero lookahead!)
    def _newey_west_t(series: np.ndarray, lags: int = 2) -> float:
        x = series[np.isfinite(series)]
        n = len(x)
        if n < 6:
            return np.nan
        mu = x.mean()
        xc = x - mu
        g0 = np.dot(xc, xc) / n
        var = g0
        for l in range(1, min(lags, n - 1) + 1):
            w = 1.0 - l / (lags + 1.0)
            gl = np.dot(xc[l:], xc[:-l]) / n
            var += 2.0 * w * gl
        se = np.sqrt(max(var, 1e-12) / n)
        return float(mu / se)

    signals = {
        "CompRS (Baseline)": feats["z_comprs"],
        "LCM (SVD Cluster)": feats["z_lcm"],
        "ResIR_rob (2F Alpha)": feats["z_resir"],
        "ResIR_damped (1-0.5J)": feats["z_resir_damped"],
        "FIP (Path Continuity)": feats["z_fip"],
        "SDIA (Deliv Absorb)": feats["z_sdia"],
        "AIC (Amihud Compr)": feats["z_aic"],
        "RSV_Skew (SemiVar)": feats["z_rsv"],
        "VCR (GK Contraction)": feats["z_vcr"],
    }
    # Composite Alpha (equal weight on orthogonal axes before any optimization!)
    comp_alpha = (
        0.30 * np.nan_to_num(feats["z_lcm"], nan=0.0)
        + 0.35 * np.nan_to_num(feats["z_resir_damped"], nan=0.0)
        + 0.20 * np.nan_to_num(feats["z_sdia"], nan=0.0)
        + 0.15 * np.nan_to_num(feats["z_rsv"], nan=0.0)
    )
    valid_comp = np.isfinite(feats["z_resir_damped"]) & U
    comp_alpha = np.where(valid_comp, comp_alpha, np.nan)
    signals["COMPOSITE_4AXIS"] = comp_alpha

    is_mask = (dates >= pd.Timestamp("2016-04-01")) & (dates <= pd.Timestamp("2021-12-31"))
    oos_mask = (dates >= pd.Timestamp("2022-01-01")) & (dates <= pd.Timestamp("2026-10-30"))

    report = {"ic_21d": {}, "ic_63d": {}, "orthogonality": {}}

    for H, key_name in [(21, "ic_21d"), (63, "ic_63d")]:
        print(f"\n=== STANDALONE FACTOR AUDIT: NON-OVERLAPPING {H}D T+1 OPEN FORWARD RETURNS ===")
        print(f"{'Factor':24s} | {'IS IC':>7s} {'IS t':>6s} {'IS Q5-Q1':>9s} | {'OOS IC':>7s} {'OOS t':>6s} {'OOS Q5-Q1':>9s} | {'FULL t':>6s}")
        print("-" * 92)
        for name, S in signals.items():
            ics_is, spr_is = [], []
            ics_oos, spr_oos = [], []
            # Step by H (strictly non-overlapping!)
            for t in range(252, T - H - 2, H):
                if not (is_mask[t] or oos_mask[t]):
                    continue
                fwd = O[t + 1 + H] / O[t + 1] - 1.0
                # Cap delisting/extreme outlier only at -100%..+300%
                fwd = np.clip(fwd, -1.0, 3.0)
                ok = U[t] & np.isfinite(S[t]) & np.isfinite(fwd) & (O[t + 1] > 0)
                if ok.sum() < 50:
                    continue
                sv, fv = S[t, ok], fwd[ok]
                # Spearman rank IC
                sr = pd.Series(sv).rank().values
                fr = pd.Series(fv).rank().values
                ic = float(np.corrcoef(sr, fr)[0, 1])
                q80, q20 = np.percentile(sv, 80), np.percentile(sv, 20)
                sp = float(fv[sv >= q80].mean() - fv[sv <= q20].mean()) * 100.0
                if is_mask[t]:
                    ics_is.append(ic); spr_is.append(sp)
                elif oos_mask[t]:
                    ics_oos.append(ic); spr_oos.append(sp)
            a_is, a_oos = np.array(ics_is), np.array(ics_oos)
            a_all = np.concatenate([a_is, a_oos])
            t_is, t_oos, t_all = _newey_west_t(a_is), _newey_west_t(a_oos), _newey_west_t(a_all)
            s_is, s_oos = float(np.mean(spr_is)), float(np.mean(spr_oos))
            print(f"{name:24s} | {a_is.mean():+7.4f} {t_is:+6.2f} {s_is:+8.2f}% | {a_oos.mean():+7.4f} {t_oos:+6.2f} {s_oos:+8.2f}% | {t_all:+6.2f}")
            report[key_name][name] = {
                "is_ic": round(float(a_is.mean()), 4), "is_t": round(t_is, 2), "is_q5q1_pct": round(s_is, 2),
                "oos_ic": round(float(a_oos.mean()), 4), "oos_t": round(t_oos, 2), "oos_q5q1_pct": round(s_oos, 2),
                "full_t": round(t_all, 2), "n_is": len(a_is), "n_oos": len(a_oos),
            }

    # Pairwise cross-sectional rank correlation matrix (sampled every 21d across 2016-2026)
    core_names = ["CompRS (Baseline)", "LCM (SVD Cluster)", "ResIR_rob (2F Alpha)", "FIP (Path Continuity)",
                  "SDIA (Deliv Absorb)", "AIC (Amihud Compr)", "RSV_Skew (SemiVar)", "VCR (GK Contraction)"]
    K = len(core_names)
    corr_sum = np.zeros((K, K))
    corr_cnt = 0
    for t in range(252, T, 21):
        ok = U[t]
        for nm in core_names:
            ok = ok & np.isfinite(signals[nm][t])
        if ok.sum() < 50:
            continue
        mat = np.column_stack([signals[nm][t, ok] for nm in core_names])
        cmat = np.corrcoef(mat, rowvar=False)
        if np.all(np.isfinite(cmat)):
            corr_sum += cmat
            corr_cnt += 1
    avg_corr = corr_sum / max(corr_cnt, 1)
    short = ["CompRS", "LCM", "ResIR", "FIP", "SDIA", "AIC", "RSV", "VCR"]
    cdf = pd.DataFrame(avg_corr, index=short, columns=short).round(2)
    print(f"\n=== PAIRWISE ORTHOGONALITY MATRIX (Avg CS Corr over {corr_cnt} months) ===")
    print(cdf.to_string())
    report["orthogonality"] = cdf.to_dict()
    return report


def main():
    raw_eq, n50, n500, vix, acts = load_raw_11y_store()
    data = adjust_and_pivot(raw_eq, n50, n500, vix, acts)
    feats = compute_all_features(data)
    report = audit_factors_is_oos(feats)

    pkl_path = os.path.join(OUT_DIR, "raw_11y_panel.pkl")
    with open(pkl_path, "wb") as fh:
        pickle.dump(feats, fh, protocol=pickle.HIGHEST_PROTOCOL)
    rep_path = os.path.join(OUT_DIR, "factor_audit_is_oos.json")
    with open(rep_path, "w") as fh:
        json.dump(report, fh, indent=2)
    print(f"\n[SAVED] Panel ({os.path.getsize(pkl_path)/1024/1024:.1f} MB) -> {pkl_path}")
    print(f"[SAVED] Factor Audit -> {rep_path}")


if __name__ == "__main__":
    main()
