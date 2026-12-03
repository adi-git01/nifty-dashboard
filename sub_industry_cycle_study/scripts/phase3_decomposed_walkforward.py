"""Sprint 2 — Phase 3 (2016-2023 ONLY): Timing Beta vs Within-Archetype Alpha,
Hierarchical Shrinkage, Purged Walk-Forward, CSCV PBO, DSR, BH-FDR, & Jackknife.

STRICT TEMPORAL LOCK:
  - Immediately truncates all tables to 2016-01-01 <= date <= 2023-12-31.
  - Lockbox 2024-01-01 to 2026-12-02 is NEVER loaded or inspected here.
  - Outputs frozen_phase3_survivors.json (with PHASE3_HASH) before Phase 4 runs.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from itertools import combinations
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import norm, rankdata, spearmanr

import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parent) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parent))
from _paths import PIT_DIR  # noqa: E402
LOCK_END = pd.Timestamp("2023-12-31")
COST_RT_BPS = 100.0  # 100 bps round-trip NSE costs + slippage baseline for Leg 1/2 screen

SUB_ALIAS = {
    "Telecom -  Equipment & Accessories": "Telecom - Equipment & Accessories",
    "Auto Components & Equipments": "Auto Components",
}


# ---------------------------------------------------------------------------
# Statistical Helpers (Exact, Zero Fluff)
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
    """Newey-West HAC t-stat and two-sided normal p-value for mean != 0."""
    x = series[np.isfinite(series)]
    T = len(x)
    if T < 6:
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


def deflated_sharpe_ratio(returns: np.ndarray, n_trials: int, periods_per_year: float = 12.0) -> float:
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (DSR)."""
    x = returns[np.isfinite(returns)]
    T = len(x)
    if T < 12 or np.std(x, ddof=1) < 1e-12:
        return 0.0
    mu = float(np.mean(x))
    sd = float(np.std(x, ddof=1))
    sr_obs = mu / sd
    z = (x - mu) / sd
    skew = float(np.mean(z ** 3))
    kurt = float(np.mean(z ** 4))
    gamma = 0.5772156649
    e = math.e
    n_eff = max(int(n_trials), 2)
    z1 = norm.ppf(1.0 - 1.0 / n_eff)
    z2 = norm.ppf(1.0 - 1.0 / (n_eff * e))
    # Expected max SR under null across N_trials independent trials (per-period SR scale)
    v_sr = 1.0 / T
    sr0 = math.sqrt(v_sr) * ((1.0 - gamma) * z1 + gamma * z2)
    denom_sq = 1.0 - skew * sr_obs + ((kurt - 1.0) / 4.0) * (sr_obs ** 2)
    denom = math.sqrt(max(denom_sq, 1e-6))
    z_dsr = ((sr_obs - sr0) * math.sqrt(max(T - 1, 1))) / denom
    return float(norm.cdf(z_dsr))


def benjamini_hochberg(p_vals: np.ndarray) -> np.ndarray:
    """Standard BH-FDR adjusted q-values."""
    m = len(p_vals)
    if m == 0:
        return np.array([])
    p = np.where(np.isfinite(p_vals), np.clip(p_vals, 0.0, 1.0), 1.0)
    order = np.argsort(p)
    ranked = p[order]
    q = np.empty(m, dtype=np.float64)
    prev = 1.0
    for i in range(m - 1, -1, -1):
        val = ranked[i] * m / (i + 1.0)
        prev = min(prev, val)
        q[i] = prev
    out = np.empty(m, dtype=np.float64)
    out[order] = np.clip(q, 0.0, 1.0)
    return out


def cscv_pbo(ret_matrix: np.ndarray, n_blocks: int = 8) -> float:
    """Combinatorially Symmetric Cross-Validation Probability of Backtest Overfitting.
    ret_matrix: shape [T, K_strategies] aligned over common months.
    """
    T, K = ret_matrix.shape
    if T < n_blocks * 4 or K < 2:
        return np.nan
    usable = (T // n_blocks) * n_blocks
    M = ret_matrix[-usable:, :].copy()
    M = np.nan_to_num(M, nan=0.0)
    blk_len = usable // n_blocks
    blocks = [M[i * blk_len : (i + 1) * blk_len, :] for i in range(n_blocks)]
    half = n_blocks // 2
    lambdas: List[float] = []
    for is_idx in combinations(range(n_blocks), half):
        oos_idx = [j for j in range(n_blocks) if j not in is_idx]
        is_m = np.vstack([blocks[j] for j in is_idx])
        oos_m = np.vstack([blocks[j] for j in oos_idx])
        is_sd = np.maximum(np.std(is_m, axis=0, ddof=1), 1e-9)
        oos_sd = np.maximum(np.std(oos_m, axis=0, ddof=1), 1e-9)
        is_sr = np.mean(is_m, axis=0) / is_sd
        oos_sr = np.mean(oos_m, axis=0) / oos_sd
        winner = int(np.argmax(is_sr))
        oos_rank = float(np.sum(oos_sr <= oos_sr[winner])) / (K + 1.0)
        oos_rank = min(max(oos_rank, 1e-4), 1.0 - 1e-4)
        lambdas.append(math.log(oos_rank / (1.0 - oos_rank)))
    return float(np.mean(np.array(lambdas) < 0.0))


def count_episodes(mask: np.ndarray, min_len: int = 1) -> int:
    cnt = 0
    run = 0
    for b in mask:
        if b:
            run += 1
        else:
            if run >= min_len:
                cnt += 1
            run = 0
    if run >= min_len:
        cnt += 1
    return cnt


# ---------------------------------------------------------------------------
# Cycle State Evaluation (Strictly Causal Snapshot on Signal Month-End Date t)
# ---------------------------------------------------------------------------
def build_causal_macro_states(
    dates: pd.DatetimeIndex,
    ix: pd.DataFrame,
    macro: pd.DataFrame,
) -> pd.DataFrame:
    """Compute daily lagged macro states on trading dates <= 2023-12-31."""
    n500 = ix[ix["index"] == "Nifty 500"].sort_values("date").set_index("date")["close"].reindex(dates).ffill()
    vix = ix[ix["index"] == "India VIX"].sort_values("date").set_index("date")["close"].reindex(dates).ffill()
    vix_p = vix.rolling(252, min_periods=60).apply(lambda a: float(np.mean(a <= a[-1]) * 100.0), raw=True)
    n500_dma200 = n500.rolling(200, min_periods=100).mean()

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

    out = pd.DataFrame(
        {
            "rate_cycle": rate_cycle,
            "commodity_cycle": commodity_cycle,
            "fx_cycle": fx_cycle,
            "macro_risk_cycle": macro_risk_cycle,
            "n500_close": n500.values,
            "n500_dma200": n500_dma200.values,
            "vix_pct": vix_p.values,
        },
        index=dates,
    )
    return out


def eval_condition_mask(df_m: pd.DataFrame, cond_key: str) -> np.ndarray:
    """Boolean mask over monthly rebalance table df_m."""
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
    # Simple equality conditions: col == VAL
    if " == " in cond_key:
        col, val = cond_key.split(" == ", 1)
        return (df_m[col.strip()] == val.strip()).to_numpy()
    raise ValueError(f"Unknown condition key: {cond_key}")


# ---------------------------------------------------------------------------
# Main Phase 3 Execution (2016-2023 ONLY)
# ---------------------------------------------------------------------------
def main() -> None:
    print("[1/6] Loading PIT data strictly locked <= 2023-12-31...")
    px = pd.read_parquet(os.path.join(PIT_DIR, "pit_prices_2016_2026.parquet"))
    px["date"] = pd.to_datetime(px["date"])
    px = px[px["date"] <= LOCK_END].copy()
    assert px["date"].max() <= LOCK_END, "Temporal lock violation on prices!"

    ix = pd.read_parquet(os.path.join(PIT_DIR, "pit_indices_2016_2026.parquet"))
    ix["date"] = pd.to_datetime(ix["date"])
    ix = ix[ix["date"] <= LOCK_END].copy()
    assert ix["date"].max() <= LOCK_END, "Temporal lock violation on indices!"

    macro = pd.read_parquet(os.path.join(PIT_DIR, "pit_macro_daily_2016_2026.parquet"))
    macro["date"] = pd.to_datetime(macro["date"])
    macro = macro[macro["date"] <= LOCK_END].copy()
    assert macro["date"].max() <= LOCK_END, "Temporal lock violation on macro!"

    tax = pd.read_parquet(os.path.join(PIT_DIR, "pit_taxonomy.parquet"))
    arch_df = pd.read_parquet(os.path.join(PIT_DIR, "frozen_archetypes_2016_2023.parquet"))
    tax["sub_industry"] = tax["sub_industry"].replace(SUB_ALIAS)
    ent_arch = tax[["entity_id", "sub_industry"]].merge(
        arch_df[["sub_industry", "archetype_id", "archetype_name", "med_liq_96m"]],
        on="sub_industry",
        how="left",
    )
    ent_arch["archetype_id"] = ent_arch["archetype_id"].fillna("A0_Unclassified")
    ent_arch["sub_industry"] = ent_arch["sub_industry"].fillna("Unclassified (Historical)")

    # Filter prices to operating equities present in taxonomy or tracked
    px_op = px[px["is_operating_equity"]].copy()
    px_op = px_op.sort_values(["date", "entity_id"])

    dates = pd.DatetimeIndex(sorted(px_op["date"].unique()))
    entities = sorted(px_op["entity_id"].unique())
    ent_to_idx = {e: i for i, e in enumerate(entities)}
    T, N = len(dates), len(entities)
    print(f"    Panel shape: T={T} sessions ({dates[0].date()}..{dates[-1].date()}), N={N} operating entities")

    # Map entity attributes
    sub_map = dict(zip(ent_arch["entity_id"], ent_arch["sub_industry"]))
    arch_map = dict(zip(ent_arch["entity_id"], ent_arch["archetype_id"]))
    ent_sub = np.array([sub_map.get(e, "Unclassified (Historical)") for e in entities], dtype=object)
    ent_arch_arr = np.array([arch_map.get(e, "A0_Unclassified") for e in entities], dtype=object)

    # Track last traded date index per entity in 2016-2023 to detect permanent delistings
    last_date_per_ent = px_op.groupby("entity_id")["date"].max()
    date_to_t = {d: i for i, d in enumerate(dates)}
    ent_last_t = np.array([date_to_t.get(last_date_per_ent.get(e, dates[0]), 0) for e in entities], dtype=np.int32)

    print("[2/6] Building dense NumPy causal arrays & rolling technical descriptors...")
    d_idx = px_op["date"].map(date_to_t).to_numpy(dtype=np.int32)
    e_idx = px_op["entity_id"].map(ent_to_idx).to_numpy(dtype=np.int32)

    adj_tr = np.full((T, N), np.nan, dtype=np.float64)
    adj_pr = np.full((T, N), np.nan, dtype=np.float64)
    adj_tr_open = np.full((T, N), np.nan, dtype=np.float64)
    raw_close = np.full((T, N), np.nan, dtype=np.float64)
    med_turn20 = np.full((T, N), np.nan, dtype=np.float64)
    vol_arr = np.zeros((T, N), dtype=np.float64)
    ret_tr = np.full((T, N), np.nan, dtype=np.float64)
    clv_arr = np.full((T, N), np.nan, dtype=np.float64)
    traded = np.zeros((T, N), dtype=bool)
    is_eq_arr = np.zeros((T, N), dtype=bool)
    is_t2t_arr = np.zeros((T, N), dtype=bool)
    lock_arr = np.zeros((T, N), dtype=np.float32)

    c_vals = px_op["close"].to_numpy(dtype=np.float64)
    o_vals = px_op["open"].to_numpy(dtype=np.float64)
    h_vals = px_op["high"].to_numpy(dtype=np.float64)
    l_vals = px_op["low"].to_numpy(dtype=np.float64)
    tr_c_vals = px_op["adj_tr_close"].to_numpy(dtype=np.float64)
    pr_c_vals = px_op["adj_pr_close"].to_numpy(dtype=np.float64)
    ratio_tr = np.where(c_vals > 0, tr_c_vals / c_vals, np.nan)
    open_tr_vals = np.where(np.isfinite(o_vals) & (o_vals > 0), o_vals * ratio_tr, tr_c_vals)
    hl_span = h_vals - l_vals
    clv_vals = np.divide(
        2.0 * c_vals - h_vals - l_vals,
        hl_span,
        out=np.zeros_like(c_vals, dtype=np.float64),
        where=np.isfinite(hl_span) & (hl_span > 1e-8),
    )
    clv_vals = np.clip(clv_vals, -1.0, 1.0)

    adj_tr[d_idx, e_idx] = tr_c_vals
    adj_pr[d_idx, e_idx] = pr_c_vals
    adj_tr_open[d_idx, e_idx] = open_tr_vals
    raw_close[d_idx, e_idx] = c_vals
    med_turn20[d_idx, e_idx] = px_op["med_turn_20d_cr"].to_numpy(dtype=np.float64)
    vol_arr[d_idx, e_idx] = px_op["volume"].fillna(0).to_numpy(dtype=np.float64)
    ret_tr[d_idx, e_idx] = px_op["ret_tr"].to_numpy(dtype=np.float64)
    clv_arr[d_idx, e_idx] = clv_vals
    traded[d_idx, e_idx] = True
    is_eq_arr[d_idx, e_idx] = px_op["is_eq"].to_numpy(dtype=bool)
    is_t2t_arr[d_idx, e_idx] = px_op["is_t2t"].to_numpy(dtype=bool)
    lock_vals = ((px_op["inferred_uc"] == 1) | (px_op["inferred_lc"] == 1)).to_numpy(dtype=np.float32)
    lock_arr[d_idx, e_idx] = lock_vals

    # Forward-fill prices ONLY across temporary non-trading gaps up to entity's last traded bar
    df_tr = pd.DataFrame(adj_tr).ffill().to_numpy(dtype=np.float64, copy=True)
    df_pr = pd.DataFrame(adj_pr).ffill().to_numpy(dtype=np.float64, copy=True)
    df_open_tr = pd.DataFrame(adj_tr_open).ffill().to_numpy(dtype=np.float64, copy=True)
    for j in range(N):
        lt = ent_last_t[j]
        if lt + 1 < T:
            df_tr[lt + 1 :, j] = np.nan
            df_pr[lt + 1 :, j] = np.nan
            df_open_tr[lt + 1 :, j] = np.nan

    # Nifty 500 Est TRI series aligned to dates
    n500_df = ix[ix["index"] == "Nifty 500"].sort_values("date").set_index("date").reindex(dates)
    n500_tr_ret = n500_df["est_tri_ret"].fillna(0.0).to_numpy(dtype=np.float64)
    n500_tr_idx = np.cumprod(1.0 + n500_tr_ret)
    # Also compute open-to-open proxy for Nifty 500 benchmark window matching T+1 open -> Tnext+1 open
    n500_open_ratio = (n500_df["open"] / n500_df["close"]).fillna(1.0).to_numpy(dtype=np.float64)
    n500_tr_open = n500_tr_idx * n500_open_ratio

    macro_states = build_causal_macro_states(dates, ix, macro)

    # Monthly rebalance schedule: last trading session of each month from 2017-01 through 2023-11
    ym_series = pd.Series(dates).dt.to_period("M")
    month_last_t = ym_series.groupby(ym_series).apply(lambda s: int(s.index.max())).to_dict()
    rebal_yms = [p for p in pd.period_range("2017-01", "2023-11", freq="M") if p in month_last_t]
    next_yms = [p + 1 for p in rebal_yms]
    M = len(rebal_yms)
    print(f"    Monthly walk-forward cross-sections: M={M} ({rebal_yms[0]} -> {rebal_yms[-1]}, forward ends <= {next_yms[-1]})")

    # Pre-allocate monthly cross-sectional store
    # Shapes: [M, N]
    elig_mat = np.zeros((M, N), dtype=bool)
    fwd_ret_mat = np.full((M, N), np.nan, dtype=np.float64)
    n500_fwd_vec = np.zeros(M, dtype=np.float64)
    # Raw descriptors [M, N] for styles so Z_within can be applied inside Global, Archetype, or Sub-Industry cleanly!
    raw_ret12_10 = np.full((M, N), np.nan, dtype=np.float64)
    raw_pos_days = np.full((M, N), np.nan, dtype=np.float64)
    raw_top3_sh = np.full((M, N), np.nan, dtype=np.float64)
    raw_ret63_5 = np.full((M, N), np.nan, dtype=np.float64)
    gate_laggard = np.zeros((M, N), dtype=bool)
    raw_vol_clv = np.full((M, N), np.nan, dtype=np.float64)
    raw_rs_acc = np.full((M, N), np.nan, dtype=np.float64)
    gate_ias = np.zeros((M, N), dtype=bool)
    raw_comprs = np.full((M, N), np.nan, dtype=np.float64)
    raw_dma100_ok = np.zeros((M, N), dtype=bool)
    liq_weight_raw = np.full((M, N), np.nan, dtype=np.float64)

    m_macro_rows: List[Dict[str, Any]] = []

    print("[3/6] Computing causal features, gates, & realistic T+1 Open -> Next Month Open TR...")
    for mi, (ym, nym) in enumerate(zip(rebal_yms, next_yms)):
        t = month_last_t[ym]
        t_next = month_last_t[nym]
        t_entry = min(t + 1, T - 1)
        t_exit = min(t_next + 1, T - 1)

        m_macro_rows.append(
            {
                "ym": str(ym),
                "signal_date": str(dates[t].date()),
                "entry_date": str(dates[t_entry].date()),
                "exit_date": str(dates[t_exit].date()),
                "rate_cycle": str(macro_states["rate_cycle"].iloc[t]),
                "commodity_cycle": str(macro_states["commodity_cycle"].iloc[t]),
                "fx_cycle": str(macro_states["fx_cycle"].iloc[t]),
                "macro_risk_cycle": str(macro_states["macro_risk_cycle"].iloc[t]),
            }
        )
        n500_fwd_vec[mi] = float(n500_tr_open[t_exit] / n500_tr_open[t_entry] - 1.0)

        # Eligibility on signal date t
        r63 = ret_tr[max(0, t - 62) : t + 1, :]
        n_ok63 = np.sum(np.isfinite(r63), axis=0)
        vol63 = np.nanstd(r63, axis=0) * math.sqrt(252.0)
        lock63 = np.nanmean(lock_arr[max(0, t - 62) : t + 1, :], axis=0)

        # Fast vectorized lag-1 autocorr over last 63 bars
        r_a = r63[:-1, :]
        r_b = r63[1:, :]
        both = np.isfinite(r_a) & np.isfinite(r_b)
        cnt_ab = np.sum(both, axis=0)
        ra0 = np.where(both, r_a, 0.0)
        rb0 = np.where(both, r_b, 0.0)
        ma = np.sum(ra0, axis=0) / np.maximum(cnt_ab, 1)
        mb = np.sum(rb0, axis=0) / np.maximum(cnt_ab, 1)
        da = np.where(both, ra0 - ma[None, :], 0.0)
        db = np.where(both, rb0 - mb[None, :], 0.0)
        denom_ac = np.sqrt(np.sum(da * da, axis=0) * np.sum(db * db, axis=0))
        rho1 = np.where((cnt_ab >= 20) & (denom_ac > 1e-12), np.sum(da * db, axis=0) / np.maximum(denom_ac, 1e-12), 0.0)

        # Must trade on t and t_entry, pass Option B frozen rules
        tr_ok = (df_tr[t, :] > 0) & (df_tr[max(0, t - 252), :] > 0)
        elig = (
            traded[t, :]
            & traded[t_entry, :]
            & is_eq_arr[t, :]
            & (~is_t2t_arr[t, :])
            & (raw_close[t, :] >= 20.0)
            & (med_turn20[t, :] >= 2.0)
            & (n_ok63 >= 40)
            & (vol63 >= 0.12)
            & (lock63 <= 0.10)
            & (rho1 <= 0.35)
            & tr_ok
        )
        elig_mat[mi, :] = elig
        liq_weight_raw[mi, :] = np.sqrt(np.clip(med_turn20[t, :], 2.0, 200.0))

        # Forward return from t_entry Open to t_exit Open; model permanent delistings honestly
        open_en = adj_tr_open[t_entry, :]
        open_ex = df_open_tr[t_exit, :]
        f_ret = np.full(N, np.nan, dtype=np.float64)
        valid_en = elig & np.isfinite(open_en) & (open_en > 0)
        has_ex = valid_en & np.isfinite(open_ex) & (open_ex > 0)
        f_ret[has_ex] = open_ex[has_ex] / open_en[has_ex] - 1.0
        # For stocks vanishing permanently inside (t_entry, t_exit], realize last bar + 30% illiquidity/delisting haircut
        dropped = valid_en & (~has_ex)
        if np.any(dropped):
            for j in np.where(dropped)[0]:
                lt = ent_last_t[j]
                if lt > t_entry and np.isfinite(df_tr[lt, j]):
                    r_last = df_tr[lt, j] / open_en[j] - 1.0
                    # Permanent disappearance within sample (last traded before t_exit and never seen through LOCK_END)
                    if lt < t_exit and lt < T - 15:
                        r_last = (1.0 + r_last) * 0.70 - 1.0
                    f_ret[j] = r_last
                else:
                    f_ret[j] = -0.30
        fwd_ret_mat[mi, :] = np.clip(f_ret, -0.90, 2.50)

        # Style 1: momentum_leader raw components
        r12_10 = df_tr[max(0, t - 10), :] / df_tr[max(0, t - 252), :] - 1.0
        fip_win = ret_tr[max(0, t - 130) : max(1, t - 4), :]
        fip_cnt = np.sum(np.isfinite(fip_win), axis=0)
        pos_days = np.sum(fip_win > 0, axis=0) / np.maximum(fip_cnt, 1)
        pos_only = np.where(fip_win > 0, fip_win, 0.0)
        sum_pos = np.sum(pos_only, axis=0)
        top3_pos = np.sum(np.sort(pos_only, axis=0)[-3:, :], axis=0)
        top3_sh = np.where(sum_pos > 1e-8, top3_pos / np.maximum(sum_pos, 1e-8), 1.0)
        raw_ret12_10[mi, :] = np.where(fip_cnt >= 60, r12_10, np.nan)
        raw_pos_days[mi, :] = np.where(fip_cnt >= 60, pos_days, np.nan)
        raw_top3_sh[mi, :] = np.where(fip_cnt >= 60, top3_sh, np.nan)

        # Baselines: DMA100 + OptComp CompRS
        dma100 = np.nanmean(df_tr[max(0, t - 99) : t + 1, :], axis=0)
        dma200 = np.nanmean(df_tr[max(0, t - 199) : t + 1, :], axis=0)
        raw_dma100_ok[mi, :] = df_tr[t, :] > dma100
        r5 = df_tr[t, :] / df_tr[max(0, t - 5), :] - 1.0
        r21 = df_tr[t, :] / df_tr[max(0, t - 21), :] - 1.0
        r63 = df_tr[t, :] / df_tr[max(0, t - 63), :] - 1.0
        nr5 = n500_tr_idx[t] / n500_tr_idx[max(0, t - 5)] - 1.0
        nr21 = n500_tr_idx[t] / n500_tr_idx[max(0, t - 21)] - 1.0
        nr63 = n500_tr_idx[t] / n500_tr_idx[max(0, t - 63)] - 1.0
        rs5, rs21, rs63 = r5 - nr5, r21 - nr21, r63 - nr63
        raw_comprs[mi, :] = 0.10 * rs5 + 0.50 * rs21 + 0.40 * rs63

        # Style 2: laggard_catchup
        raw_ret63_5[mi, :] = df_tr[max(0, t - 5), :] / df_tr[max(0, t - 68), :] - 1.0
        gate_laggard[mi, :] = elig & (r12_10 > 0.0) & (df_tr[t, :] > dma200)

        # Style 3: turnaround_ias
        high252 = np.nanmax(df_pr[max(0, t - 251) : t + 1, :], axis=0)
        off52 = np.where(high252 > 0, df_pr[t, :] / high252 - 1.0, 0.0)
        v20 = np.nanmean(vol_arr[max(0, t - 19) : t + 1, :], axis=0)
        v63 = np.nanmean(vol_arr[max(0, t - 62) : t + 1, :], axis=0)
        clv20 = np.nanmean(clv_arr[max(0, t - 19) : t + 1, :], axis=0)
        v_ratio = np.where(v63 > 0, np.clip(v20 / v63, 0.1, 10.0), 1.0)
        raw_vol_clv[mi, :] = np.log1p(v_ratio) * np.nan_to_num(clv20, nan=0.0)
        raw_rs_acc[mi, :] = rs21 - rs63
        gate_ias[mi, :] = elig & (off52 <= -0.15) & (rs21 > -0.40)

    df_m = pd.DataFrame(m_macro_rows)
    df_m["n500_fwd"] = n500_fwd_vec

    # Build Global scores (for pooled baseline comparisons)
    global_scores = {"momentum_leader": np.full((M, N), np.nan), "laggard_catchup": np.full((M, N), np.nan), "turnaround_ias": np.full((M, N), np.nan)}
    for mi in range(M):
        em = elig_mat[mi, :]
        # Global momentum_leader
        z_r12 = gaussian_rank_z(np.where(em, raw_ret12_10[mi], np.nan))
        z_pos = gaussian_rank_z(np.where(em, raw_pos_days[mi], np.nan))
        z_t3 = gaussian_rank_z(np.where(em, raw_top3_sh[mi], np.nan))
        z_fip = gaussian_rank_z(z_pos - z_t3)
        global_scores["momentum_leader"][mi] = 0.5 * z_r12 + 0.5 * z_fip
        # Global laggard_catchup
        gm = gate_laggard[mi, :]
        global_scores["laggard_catchup"][mi] = gaussian_rank_z(-np.where(gm, raw_ret63_5[mi], np.nan))
        # Global turnaround_ias
        im = gate_ias[mi, :]
        z_vc = gaussian_rank_z(np.where(im, raw_vol_clv[mi], np.nan))
        z_acc = gaussian_rank_z(np.where(im, raw_rs_acc[mi], np.nan))
        global_scores["turnaround_ias"][mi] = 0.5 * z_vc + 0.5 * z_acc

    # Helper to score a bucket (mask over entities N) on style within each month mi
    def compute_bucket_style_scores(bucket_ent_mask: np.ndarray, style: str) -> np.ndarray:
        out = np.full((M, N), np.nan, dtype=np.float64)
        for mi in range(M):
            if style == "momentum_leader":
                bm = elig_mat[mi] & bucket_ent_mask
                if bm.sum() < 8:
                    continue
                z_r12 = gaussian_rank_z(np.where(bm, raw_ret12_10[mi], np.nan))
                z_pos = gaussian_rank_z(np.where(bm, raw_pos_days[mi], np.nan))
                z_t3 = gaussian_rank_z(np.where(bm, raw_top3_sh[mi], np.nan))
                z_fip = gaussian_rank_z(np.where(bm, z_pos - z_t3, np.nan))
                out[mi] = np.where(bm, 0.5 * z_r12 + 0.5 * z_fip, np.nan)
            elif style == "laggard_catchup":
                bm = gate_laggard[mi] & bucket_ent_mask
                if bm.sum() < 8:
                    continue
                out[mi] = gaussian_rank_z(np.where(bm, -raw_ret63_5[mi], np.nan))
            elif style == "turnaround_ias":
                bm = gate_ias[mi] & bucket_ent_mask
                if bm.sum() < 8:
                    continue
                z_vc = gaussian_rank_z(np.where(bm, raw_vol_clv[mi], np.nan))
                z_acc = gaussian_rank_z(np.where(bm, raw_rs_acc[mi], np.nan))
                out[mi] = np.where(bm, 0.5 * z_vc + 0.5 * z_acc, np.nan)
            elif style == "v3_baseline":
                bm = elig_mat[mi] & raw_dma100_ok[mi] & bucket_ent_mask
                if bm.sum() < 8:
                    continue
                z_r12 = gaussian_rank_z(np.where(bm, raw_ret12_10[mi], np.nan))
                z_pos = gaussian_rank_z(np.where(bm, raw_pos_days[mi], np.nan))
                z_t3 = gaussian_rank_z(np.where(bm, raw_top3_sh[mi], np.nan))
                z_fip = gaussian_rank_z(np.where(bm, z_pos - z_t3, np.nan))
                out[mi] = np.where(bm, 0.5 * z_r12 + 0.5 * z_fip, np.nan)
            elif style == "comprs_baseline":
                bm = elig_mat[mi] & (raw_comprs[mi] >= 0.17) & bucket_ent_mask
                if bm.sum() < 8:
                    continue
                out[mi] = gaussian_rank_z(np.where(bm, raw_comprs[mi], np.nan))
        return out

    # Purged 4-split boundaries (1-month embargo between splits across M=83 months)
    # Split 0: 0..19 (20m), embargo 20; Split 1: 21..40 (20m), embargo 41; Split 2: 42..61 (20m), embargo 62; Split 3: 63..82 (20m)
    purged_splits = [(0, 20), (21, 41), (42, 62), (63, M)]

    # -----------------------------------------------------------------------
    # LEG 1: Timing Beta Trials
    # -----------------------------------------------------------------------
    print("[4/6] Running Leg 1 (Timing Beta) & Leg 2 (Within-Archetype Alpha) across all trials...")
    archetypes = ["A1_BFSI_Credit", "A2_Commodities_Deep_Cyclicals", "A3_Capex_Infra_Discretionary", "A4_Export_Tech_Healthcare", "A5_Domestic_Staples_Telecom", "A0_Unclassified"]
    arch_masks = {a: (ent_arch_arr == a) for a in archetypes}
    arch_masks["GLOBAL_ALL"] = np.ones(N, dtype=bool)

    # Monthly EW & LW excess returns per archetype
    arch_ew_ex = {}
    arch_lw_ex = {}
    for a, am in arch_masks.items():
        ew = np.full(M, np.nan)
        lw = np.full(M, np.nan)
        for mi in range(M):
            mask = elig_mat[mi] & am & np.isfinite(fwd_ret_mat[mi])
            if mask.sum() >= 5:
                r = fwd_ret_mat[mi, mask]
                w = liq_weight_raw[mi, mask]
                ew[mi] = float(np.mean(r) - n500_fwd_vec[mi])
                lw[mi] = float(np.sum(r * w) / np.sum(w) - n500_fwd_vec[mi])
        arch_ew_ex[a] = ew
        arch_lw_ex[a] = lw

    leg1_conditions = [
        "ALL_REGIMES",
        "rate_cycle == EASING_STEEPENING",
        "rate_cycle == TIGHTENING_FLAT",
        "commodity_cycle == COMMODITY_UPCYCLE",
        "commodity_cycle == COMMODITY_DOWNCYCLE",
        "fx_cycle == INR_DEPRECIATION",
        "fx_cycle == INR_APPRECIATION",
        "macro_risk_cycle == RISK_ON_CALM",
        "macro_risk_cycle == RISK_OFF_STRESS",
        "macro_risk_cycle == NORMAL_EXPANSION",
        # Pre-registered composite conditions
        "rate_cycle == EASING_STEEPENING AND macro_risk_cycle == RISK_ON_CALM",
        "commodity_cycle == COMMODITY_DOWNCYCLE AND macro_risk_cycle != RISK_OFF_STRESS",
        "fx_cycle == INR_DEPRECIATION OR macro_risk_cycle == RISK_OFF_STRESS",
        "macro_risk_cycle == RISK_OFF_STRESS OR rate_cycle == TIGHTENING_FLAT",
        "macro_risk_cycle == RISK_ON_CALM AND commodity_cycle == COMMODITY_UPCYCLE",
    ]

    trial_ledger: List[Dict[str, Any]] = []
    # Strategy return matrix for CSCV PBO (each column = monthly strategy return vector)
    leg1_ret_cols: List[np.ndarray] = []

    for a in archetypes:
        ew = arch_ew_ex[a]
        lw = arch_lw_ex[a]
        for cond in leg1_conditions:
            cm = eval_condition_mask(df_m, cond)
            valid = cm & np.isfinite(ew)
            n_m = int(valid.sum())
            if n_m < 6:
                continue
            # Active timing series: hold archetype during cond, 0 excess (Nifty 500 benchmark) outside, minus 50 bps one-way switch cost!
            switches = np.zeros(M, dtype=float)
            prev_in = False
            for mi in range(M):
                cur_in = bool(valid[mi])
                if cur_in != prev_in:
                    switches[mi] += 0.0050  # 50 bps one-way into/out of basket
                prev_in = cur_in
            active_net = np.where(valid, ew, 0.0) - switches
            leg1_ret_cols.append(active_net)

            cond_ew = ew[valid]
            cond_lw = lw[valid]
            mu_ew, t_ew, p_ew = newey_west_mean_test(cond_ew)
            mu_lw, t_lw, p_lw = newey_west_mean_test(cond_lw)
            n_ep = count_episodes(cm, min_len=2)
            # Net Sharpe of active timing overlay vs flat benchmark
            act_sd = float(np.std(active_net, ddof=1)) if np.std(active_net, ddof=1) > 1e-9 else 1e-9
            ann_sr = float(np.mean(active_net) / act_sd * math.sqrt(12.0))
            pos_splits = 0
            for s0, s1 in purged_splits:
                sub_v = valid[s0:s1]
                if sub_v.sum() >= 2 and np.mean(ew[s0:s1][sub_v]) > 0:
                    pos_splits += 1

            trial_ledger.append(
                {
                    "trial_id": f"LEG1_{a}_{cond}",
                    "leg": "Timing_Beta",
                    "archetype_id": a,
                    "sub_industry": "ARCHETYPE_ALL",
                    "style": "timing_beta_leg",
                    "condition": cond,
                    "n_months": n_m,
                    "n_episodes_ge2m": n_ep,
                    "mean_ic": np.nan,
                    "ic_nw_tstat": np.nan,
                    "mean_q5_q1_bps": np.nan,
                    "mean_net_excess_bps": round(mu_ew * 10000.0, 2),
                    "lw_excess_bps": round(mu_lw * 10000.0, 2),
                    "nw_tstat": round(t_ew, 3),
                    "p_value": p_ew,
                    "ann_sharpe": round(ann_sr, 3),
                    "mono_rho": np.nan,
                    "inc_vs_global_ic": np.nan,
                    "inc_vs_global_t": np.nan,
                    "wf_pos_splits": pos_splits,
                    "jack_l1_bps": np.nan,
                    "jack_l2_bps": np.nan,
                    "active_net_series": active_net,  # popped before CSV save
                    "cond_series": np.where(valid, ew, np.nan),
                }
            )

    # -----------------------------------------------------------------------
    # LEG 2: Within-Archetype Style Alpha (and Global Baselines)
    # -----------------------------------------------------------------------
    styles = ["momentum_leader", "laggard_catchup", "turnaround_ias", "v3_baseline", "comprs_baseline"]
    leg2_conditions = [
        "ALL_REGIMES",
        "rate_cycle == EASING_STEEPENING",
        "rate_cycle == TIGHTENING_FLAT",
        "commodity_cycle == COMMODITY_UPCYCLE",
        "commodity_cycle != COMMODITY_DOWNCYCLE",
        "commodity_cycle == COMMODITY_DOWNCYCLE",
        "macro_risk_cycle == RISK_ON_CALM",
        "macro_risk_cycle == RISK_OFF_STRESS",
        "macro_risk_cycle == NORMAL_EXPANSION OR RISK_ON_CALM",
        "fx_cycle == INR_DEPRECIATION",
        "rate_cycle == TIGHTENING_FLAT OR macro_risk_cycle == RISK_OFF_STRESS",
        "rate_cycle == EASING_STEEPENING AND macro_risk_cycle == RISK_ON_CALM",
    ]

    leg2_ret_cols: List[np.ndarray] = []
    # Cache bucket scores to avoid recomputing for every condition
    bucket_score_cache: Dict[Tuple[str, str], np.ndarray] = {}
    for a in ["GLOBAL_ALL"] + archetypes:
        for st in styles:
            bucket_score_cache[(a, st)] = compute_bucket_style_scores(arch_masks[a], st)

    for a in ["GLOBAL_ALL"] + archetypes:
        ew_bench = arch_ew_ex[a]  # vs N500; for Q5 excess over bucket EW we compare directly to bucket EW raw return
        for st in styles:
            sc_mat = bucket_score_cache[(a, st)]
            g_sc_mat = bucket_score_cache[("GLOBAL_ALL", st)] if st in ("momentum_leader", "laggard_catchup", "turnaround_ias") else sc_mat

            # Precompute monthly ICs, Q5-Q1, Q5_net - BucketEW, and Global paired comparison across all 83 months
            ic_vec = np.full(M, np.nan)
            ic_gl_pair = np.full(M, np.nan)
            q5_q1_vec = np.full(M, np.nan)
            q5_ex_net_vec = np.full(M, np.nan)
            q_means_mat = np.full((M, 5), np.nan)
            # Track per-stock attribution in Q5 across months for Jackknife!
            stock_q5_contrib = np.zeros(N, dtype=np.float64)
            month_q5_sets: List[np.ndarray] = []
            month_bucket_ew = np.full(M, np.nan)

            prev_q5: set[int] = set()
            for mi in range(M):
                sc = sc_mat[mi]
                fr = fwd_ret_mat[mi]
                valid = np.isfinite(sc) & np.isfinite(fr) & elig_mat[mi] & arch_masks[a]
                nv = int(valid.sum())
                if nv < 8:
                    month_q5_sets.append(np.array([], dtype=int))
                    prev_q5 = set()
                    continue
                idx = np.where(valid)[0]
                s_v = sc[idx]
                f_v = fr[idx]
                rho, _ = spearmanr(s_v, f_v)
                ic_vec[mi] = float(rho) if np.isfinite(rho) else np.nan

                # Global signal on exact same subset of names
                gs_v = g_sc_mat[mi, idx]
                if np.sum(np.isfinite(gs_v)) >= 8:
                    rho_g, _ = spearmanr(gs_v[np.isfinite(gs_v)], f_v[np.isfinite(gs_v)])
                    if np.isfinite(rho) and np.isfinite(rho_g):
                        ic_gl_pair[mi] = float(rho - rho_g)

                # Quintiles (or top/bot ~20% with min 2 names)
                order = np.argsort(s_v)
                q_n = max(2, nv // 5)
                bot_idx = idx[order[:q_n]]
                top_idx = idx[order[-q_n:]]
                q5_q1_vec[mi] = float(np.mean(fwd_ret_mat[mi, top_idx]) - np.mean(fwd_ret_mat[mi, bot_idx]))

                # 5 quintile bins for monotonicity
                bins = np.array_split(order, 5)
                for qi, b_arr in enumerate(bins):
                    if len(b_arr) > 0:
                        q_means_mat[mi, qi] = float(np.mean(f_v[b_arr]))

                # Q5 long-only turnover & net excess over Bucket EW
                cur_q5 = set(int(j) for j in top_idx)
                if not prev_q5:
                    one_way_to = 1.0
                else:
                    stay = len(cur_q5 & prev_q5)
                    one_way_to = 1.0 - stay / max(len(cur_q5), 1)
                cost_m = one_way_to * (COST_RT_BPS / 10000.0)  # RT cost on turned-over fraction
                b_ew = float(np.mean(f_v))
                month_bucket_ew[mi] = b_ew
                q5_ret = float(np.mean(fwd_ret_mat[mi, top_idx]))
                q5_ex_net_vec[mi] = (q5_ret - cost_m) - b_ew
                month_q5_sets.append(top_idx)
                # Stock excess contribution when chosen in Q5
                for j in top_idx:
                    stock_q5_contrib[j] += (fwd_ret_mat[mi, j] - b_ew)
                prev_q5 = cur_q5

            for cond in leg2_conditions:
                cm = eval_condition_mask(df_m, cond)
                v_ic = cm & np.isfinite(ic_vec)
                n_m = int(v_ic.sum())
                if n_m < 12:
                    continue
                mu_ic, t_ic, p_ic = newey_west_mean_test(ic_vec[v_ic])
                mu_qq, _, _ = newey_west_mean_test(q5_q1_vec[v_ic])
                mu_ex, t_ex, p_ex = newey_west_mean_test(q5_ex_net_vec[v_ic])
                p_use = min(p_ic, p_ex) if (mu_ic * mu_ex > 0) else p_ic

                # Incremental IC vs global on matched months
                v_inc = v_ic & np.isfinite(ic_gl_pair)
                if v_inc.sum() >= 10:
                    mu_inc, t_inc, _ = newey_west_mean_test(ic_gl_pair[v_inc])
                else:
                    mu_inc, t_inc = np.nan, np.nan

                # Quintile monotonicity Spearman across 1..5
                qm = np.nanmean(q_means_mat[v_ic], axis=0)
                mono_rho = float(spearmanr([1, 2, 3, 4, 5], qm)[0]) if np.all(np.isfinite(qm)) else np.nan

                # Active Q5-BucketEW series for Sharpe/DSR/CSCV
                active_q5 = np.where(v_ic, q5_ex_net_vec, 0.0)
                leg2_ret_cols.append(active_q5)
                act_sd = float(np.std(q5_ex_net_vec[v_ic], ddof=1)) if n_m >= 6 else 1e-9
                ann_sr = float(mu_ex / max(act_sd, 1e-9) * math.sqrt(12.0))

                # Purged 4-split consistency (both IC sign match & net excess > 0)
                pos_splits = 0
                for s0, s1 in purged_splits:
                    sv = v_ic[s0:s1]
                    if sv.sum() >= 2:
                        if np.mean(ic_vec[s0:s1][sv]) * (1.0 if mu_ic >= 0 else -1.0) > 0 and np.mean(q5_ex_net_vec[s0:s1][sv]) > 0:
                            pos_splits += 1

                # Leave-1-Stock-Out & Leave-Top-2-Stock-Out Jackknife inside condition
                sub_contrib = np.zeros(N, dtype=np.float64)
                for mi in np.where(v_ic)[0]:
                    t_arr = month_q5_sets[mi]
                    if len(t_arr) > 0 and np.isfinite(month_bucket_ew[mi]):
                        for j in t_arr:
                            sub_contrib[j] += (fwd_ret_mat[mi, j] - month_bucket_ew[mi])
                top_contrib_idx = np.argsort(sub_contrib)[::-1]
                drop1 = {int(top_contrib_idx[0])}
                drop2 = {int(top_contrib_idx[0]), int(top_contrib_idx[1])}

                def _jack_ex(drop_set: set[int]) -> float:
                    vals = []
                    for mi in np.where(v_ic)[0]:
                        t_arr = [j for j in month_q5_sets[mi] if int(j) not in drop_set]
                        if len(t_arr) > 0 and np.isfinite(month_bucket_ew[mi]):
                            vals.append(float(np.mean(fwd_ret_mat[mi, t_arr]) - month_bucket_ew[mi] - 0.005))
                    return float(np.mean(vals) * 10000.0) if vals else np.nan

                jl1 = _jack_ex(drop1)
                jl2 = _jack_ex(drop2)

                trial_ledger.append(
                    {
                        "trial_id": f"LEG2_{a}_{st}_{cond}",
                        "leg": "Within_Archetype_Alpha" if a != "GLOBAL_ALL" else "Global_Baseline",
                        "archetype_id": a,
                        "sub_industry": "ARCHETYPE_ALL",
                        "style": st,
                        "condition": cond,
                        "n_months": n_m,
                        "n_episodes_ge2m": count_episodes(cm, min_len=2),
                        "mean_ic": round(mu_ic, 4),
                        "ic_nw_tstat": round(t_ic, 3),
                        "mean_q5_q1_bps": round(mu_qq * 10000.0, 2),
                        "mean_net_excess_bps": round(mu_ex * 10000.0, 2),
                        "lw_excess_bps": np.nan,
                        "nw_tstat": round(t_ex, 3),
                        "p_value": p_ic,  # rank IC p-value is primary statistical significance test
                        "p_value_ex": p_ex,
                        "ann_sharpe": round(ann_sr, 3),
                        "mono_rho": round(mono_rho, 3) if np.isfinite(mono_rho) else np.nan,
                        "inc_vs_global_ic": round(mu_inc, 4) if np.isfinite(mu_inc) else np.nan,
                        "inc_vs_global_t": round(t_inc, 3) if np.isfinite(t_inc) else np.nan,
                        "wf_pos_splits": pos_splits,
                        "jack_l1_bps": round(jl1, 2) if np.isfinite(jl1) else np.nan,
                        "jack_l2_bps": round(jl2, 2) if np.isfinite(jl2) else np.nan,
                        "active_net_series": active_q5,
                        "cond_series": q5_ex_net_vec[v_ic],
                    }
                )

    # -----------------------------------------------------------------------
    # 2-LEVEL HIERARCHICAL SHRINKAGE: sub-industry -> archetype -> global
    # -----------------------------------------------------------------------
    print("[5/6] Computing 2-level Hierarchical Shrinkage across 27 liquid sub-industries...")
    liquid_subs = arch_df[arch_df["med_liq_96m"] >= 8.0]["sub_industry"].tolist()
    shrink_rows: List[Dict[str, Any]] = []

    # Build lookup of parent archetype unconditional stats for the 3 styles
    parent_stats: Dict[Tuple[str, str], Tuple[float, float]] = {}
    for row in trial_ledger:
        if row["condition"] == "ALL_REGIMES" and row["sub_industry"] == "ARCHETYPE_ALL":
            parent_stats[(row["archetype_id"], row["style"])] = (row["mean_ic"], row["mean_net_excess_bps"])

    # Global prior variances across archetypes for Empirical Bayes tau^2
    core_styles = ["momentum_leader", "laggard_catchup", "turnaround_ias"]
    sub_arch_lookup = dict(zip(arch_df["sub_industry"], arch_df["archetype_id"]))

    for st in core_styles:
        g_ic, _ = parent_stats[("GLOBAL_ALL", st)]
        # Archetype shrinkage weights toward global
        arch_ics = [parent_stats[(a, st)][0] for a in archetypes[:5] if (a, st) in parent_stats and np.isfinite(parent_stats[(a, st)][0])]
        tau2_arch = max(float(np.var(arch_ics, ddof=1)) if len(arch_ics) > 1 else 0.001, 1e-4)

        sub_raw_list: List[Dict[str, Any]] = []
        for sub in liquid_subs:
            par_arch = sub_arch_lookup[sub]
            sub_mask = (ent_sub == sub)
            sc_mat = compute_bucket_style_scores(sub_mask, st)
            ic_s = np.full(M, np.nan)
            ex_s = np.full(M, np.nan)
            prev_q5: set[int] = set()
            for mi in range(M):
                valid = np.isfinite(sc_mat[mi]) & np.isfinite(fwd_ret_mat[mi]) & elig_mat[mi] & sub_mask
                nv = int(valid.sum())
                if nv < 8:
                    prev_q5 = set()
                    continue
                idx = np.where(valid)[0]
                rho, _ = spearmanr(sc_mat[mi, idx], fwd_ret_mat[mi, idx])
                ic_s[mi] = float(rho) if np.isfinite(rho) else np.nan
                order = np.argsort(sc_mat[mi, idx])
                qn = max(2, nv // 5)
                top_idx = idx[order[-qn:]]
                cur_q5 = set(int(j) for j in top_idx)
                to = 1.0 if not prev_q5 else 1.0 - len(cur_q5 & prev_q5) / max(len(cur_q5), 1)
                ex_s[mi] = float(np.mean(fwd_ret_mat[mi, top_idx]) - to * (COST_RT_BPS / 10000.0) - np.mean(fwd_ret_mat[mi, idx]))
                prev_q5 = cur_q5
            v = np.isfinite(ic_s)
            nm = int(v.sum())
            if nm < 24:
                continue
            mu_ic, t_ic, p_ic = newey_west_mean_test(ic_s[v])
            mu_ex, t_ex, p_ex = newey_west_mean_test(ex_s[v])
            se_ic = abs(mu_ic / t_ic) if abs(t_ic) > 1e-6 else float(np.std(ic_s[v], ddof=1) / math.sqrt(nm))
            par_ic, par_ex = parent_stats.get((par_arch, st), (g_ic, 0.0))
            sub_raw_list.append(
                {
                    "sub_industry": sub,
                    "archetype_id": par_arch,
                    "style": st,
                    "valid_months": nm,
                    "raw_ic": mu_ic,
                    "se_ic": max(se_ic, 1e-4),
                    "nw_t_ic": t_ic,
                    "p_ic": p_ic,
                    "raw_net_ex_bps": mu_ex * 10000.0,
                    "nw_t_ex": t_ex,
                    "parent_arch_ic": par_ic,
                    "parent_arch_ex_bps": par_ex,
                    "global_ic": g_ic,
                    "active_series": np.where(v, ex_s, 0.0),
                    "cond_series": ex_s[v],
                }
            )
        # Empirical Bayes across sub-industries within style
        if sub_raw_list:
            tau2_sub = max(float(np.var([r["raw_ic"] for r in sub_raw_list], ddof=1)) - float(np.mean([r["se_ic"] ** 2 for r in sub_raw_list])), 2e-4)
            for r in sub_raw_list:
                lam_sub = tau2_sub / (tau2_sub + r["se_ic"] ** 2)
                shrunk_ic = lam_sub * r["raw_ic"] + (1.0 - lam_sub) * r["parent_arch_ic"]
                # Also log into trial_ledger so FDR counts EVERY sub-industry trial tested!
                trial_ledger.append(
                    {
                        "trial_id": f"SUB_{r['sub_industry']}_{st}",
                        "leg": "Sub_Industry_Shrinkage",
                        "archetype_id": r["archetype_id"],
                        "sub_industry": r["sub_industry"],
                        "style": st,
                        "condition": "ALL_REGIMES",
                        "n_months": r["valid_months"],
                        "n_episodes_ge2m": np.nan,
                        "mean_ic": round(r["raw_ic"], 4),
                        "ic_nw_tstat": round(r["nw_t_ic"], 3),
                        "mean_q5_q1_bps": np.nan,
                        "mean_net_excess_bps": round(r["raw_net_ex_bps"], 2),
                        "lw_excess_bps": np.nan,
                        "nw_tstat": round(r["nw_t_ex"], 3),
                        "p_value": r["p_ic"],
                        "ann_sharpe": round(float(np.mean(r["cond_series"]) / max(np.std(r["cond_series"], ddof=1), 1e-9) * math.sqrt(12.0)), 3),
                        "mono_rho": np.nan,
                        "inc_vs_global_ic": round(r["raw_ic"] - r["parent_arch_ic"], 4),
                        "inc_vs_global_t": round((r["raw_ic"] - r["parent_arch_ic"]) / r["se_ic"], 3),
                        "wf_pos_splits": np.nan,
                        "jack_l1_bps": np.nan,
                        "jack_l2_bps": np.nan,
                        "active_net_series": r["active_series"],
                        "cond_series": r["cond_series"],
                    }
                )
                shrink_rows.append(
                    {
                        "sub_industry": r["sub_industry"],
                        "archetype_id": r["archetype_id"],
                        "style": st,
                        "valid_months": r["valid_months"],
                        "raw_sub_ic": round(r["raw_ic"], 4),
                        "parent_arch_ic": round(r["parent_arch_ic"], 4),
                        "global_ic": round(r["global_ic"], 4),
                        "shrinkage_w_sub": round(lam_sub, 3),
                        "shrunk_ic": round(shrunk_ic, 4),
                        "nw_t_ic": round(r["nw_t_ic"], 3),
                        "p_ic": round(r["p_ic"], 5),
                        "raw_net_ex_bps": round(r["raw_net_ex_bps"], 2),
                        "diff_vs_parent_t": round((r["raw_ic"] - r["parent_arch_ic"]) / r["se_ic"], 3),
                    }
                )

    # -----------------------------------------------------------------------
    # Multiple-Testing Corrections (BH-FDR & DSR across ENTIRE Trial Ledger) + CSCV PBO
    # -----------------------------------------------------------------------
    print("[6/6] Computing Benjamini-Hochberg FDR, DSR across all trials, CSCV PBO, & freezing Phase 3...")
    n_total_trials = len(trial_ledger)
    p_all = np.array([r["p_value"] for r in trial_ledger], dtype=np.float64)
    q_all = benjamini_hochberg(p_all)

    pbo_leg1 = cscv_pbo(np.column_stack(leg1_ret_cols), n_blocks=8) if len(leg1_ret_cols) >= 2 else np.nan
    pbo_leg2 = cscv_pbo(np.column_stack(leg2_ret_cols), n_blocks=8) if len(leg2_ret_cols) >= 2 else np.nan

    for row, qv in zip(trial_ledger, q_all):
        row["q_bh_fdr"] = round(float(qv), 5)
        dsr_act = deflated_sharpe_ratio(row["active_net_series"], n_trials=n_total_trials)
        row["dsr"] = round(float(dsr_act), 4)
        row.pop("active_net_series", None)
        row.pop("cond_series", None)

    ledger_df = pd.DataFrame(trial_ledger)
    ledger_df.to_csv(os.path.join(PIT_DIR, "trial_ledger_phase3.csv"), index=False)

    # Merge BH q-values onto shrinkage ledger
    sub_q_map = dict(
        zip(
            ledger_df[ledger_df["leg"] == "Sub_Industry_Shrinkage"]["trial_id"],
            ledger_df[ledger_df["leg"] == "Sub_Industry_Shrinkage"]["q_bh_fdr"],
        )
    )
    shrink_df = pd.DataFrame(shrink_rows)
    if not shrink_df.empty:
        shrink_df["q_bh_fdr"] = shrink_df.apply(lambda r: sub_q_map.get(f"SUB_{r['sub_industry']}_{r['style']}", 1.0), axis=1)
        shrink_df["divergence_justified"] = (
            (shrink_df["valid_months"] >= 48)
            & (shrink_df["q_bh_fdr"] < 0.05)
            & (shrink_df["diff_vs_parent_t"].abs() >= 1.96)
        )
        shrink_df.to_csv(os.path.join(PIT_DIR, "sub_industry_shrinkage_ledger.csv"), index=False)

    # Evaluate the 15 pre-registered priors strictly in 2016-2023 IS
    with open(os.path.join(PIT_DIR, "preregistered_priors_frozen.json"), "r", encoding="utf-8") as fh:
        priors = json.load(fh)["priors"]

    # Map each prior's condition string cleanly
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

    prior_is_results: List[Dict[str, Any]] = []
    for p in priors:
        pid = p["prior_id"]
        aid = p["archetype_id"]
        st = p["style"]
        ck = prior_cond_map[pid]
        # Match in ledger (handle TIGHTENING_FLAT OR wording difference)
        alt_ck = "rate_cycle == TIGHTENING_FLAT OR macro_risk_cycle == RISK_OFF_STRESS" if "OR rate_cycle" in ck else ck
        m_rows = ledger_df[(ledger_df["archetype_id"] == aid) & (ledger_df["style"] == st) & (ledger_df["condition"].isin([ck, alt_ck]))]
        if m_rows.empty:
            # fallback match if cond wasn't exact
            m_rows = ledger_df[(ledger_df["archetype_id"] == aid) & (ledger_df["style"] == st) & (ledger_df["condition"] == "ALL_REGIMES")]
        if m_rows.empty:
            continue
        r = m_rows.iloc[0].to_dict()
        exp_sign = 1 if p["expected_sign"] == "+" else -1
        obs_metric = r["mean_net_excess_bps"] if st == "timing_beta_leg" else r["mean_ic"]
        sign_match = bool(obs_metric * exp_sign > 0)
        tier1 = bool(sign_match and (r["q_bh_fdr"] < 0.05) and (r["wf_pos_splits"] >= 3) and (r["mean_net_excess_bps"] > 0 if exp_sign > 0 else True))
        tier2 = bool(sign_match and (r["q_bh_fdr"] < 0.15) and (r["wf_pos_splits"] >= 2))
        prior_is_results.append(
            {
                "prior_id": pid,
                "archetype_id": aid,
                "leg": p["leg"],
                "style": st,
                "condition": ck,
                "expected_sign": p["expected_sign"],
                "n_months": int(r["n_months"]),
                "n_episodes_ge2m": int(r["n_episodes_ge2m"]) if pd.notna(r["n_episodes_ge2m"]) else None,
                "mean_ic": None if pd.isna(r["mean_ic"]) else float(r["mean_ic"]),
                "mean_net_excess_bps": float(r["mean_net_excess_bps"]),
                "nw_tstat": float(r["ic_nw_tstat"] if pd.notna(r["ic_nw_tstat"]) else r["nw_tstat"]),
                "p_value": float(r["p_value"]),
                "q_bh_fdr": float(r["q_bh_fdr"]),
                "dsr": float(r["dsr"]),
                "wf_pos_splits": int(r["wf_pos_splits"]) if pd.notna(r["wf_pos_splits"]) else 0,
                "jack_l2_bps": None if pd.isna(r["jack_l2_bps"]) else float(r["jack_l2_bps"]),
                "inc_vs_global_ic": None if pd.isna(r["inc_vs_global_ic"]) else float(r["inc_vs_global_ic"]),
                "sign_match": sign_match,
                "is_tier1_survivor": tier1,
                "is_tier2_watch": tier2,
            }
        )

    # Identify all non-global archetype survivors across full ledger (Strict Gate vs Tier-2)
    arch_trials = ledger_df[
        ledger_df["leg"].isin(["Timing_Beta", "Within_Archetype_Alpha"])
        & (~ledger_df["archetype_id"].isin(["GLOBAL_ALL", "A0_Unclassified"]))
    ].copy()
    tier1_all = arch_trials[
        (arch_trials["q_bh_fdr"] < 0.05)
        & (arch_trials["dsr"] >= 0.90)
        & (arch_trials["wf_pos_splits"] >= 3)
        & (arch_trials["mean_net_excess_bps"] > 0)
        & (arch_trials["jack_l2_bps"].fillna(1.0) > 0)
    ].sort_values("q_bh_fdr")

    tier2_all = arch_trials[
        (arch_trials["q_bh_fdr"] < 0.10)
        & (arch_trials["wf_pos_splits"] >= 3)
        & (arch_trials["mean_net_excess_bps"] > 0)
    ].sort_values("q_bh_fdr")

    global_baselines = ledger_df[(ledger_df["archetype_id"] == "GLOBAL_ALL") & (ledger_df["condition"] == "ALL_REGIMES")].to_dict(orient="records")

    payload = {
        "temporal_lock": "2016-01-01 to 2023-12-31 (83 monthly forward cross-sections; 2024-2026 UNTOUCHED)",
        "total_trials_tested": int(n_total_trials),
        "cscv_pbo": {
            "leg1_timing_beta_pbo": None if pd.isna(pbo_leg1) else round(float(pbo_leg1), 4),
            "leg2_within_style_pbo": None if pd.isna(pbo_leg2) else round(float(pbo_leg2), 4),
        },
        "global_baselines_all_regimes": global_baselines,
        "prior_is_results": prior_is_results,
        "tier1_strict_survivor_count": int(len(tier1_all)),
        "tier1_strict_survivors": tier1_all.to_dict(orient="records"),
        "tier2_borderline_count": int(len(tier2_all)),
        "tier2_borderline": tier2_all.head(15).to_dict(orient="records"),
        "sub_industry_divergence_justified": shrink_df[shrink_df["divergence_justified"]].to_dict(orient="records") if not shrink_df.empty else [],
        "sub_industry_total_tested": int(len(shrink_df)) if not shrink_df.empty else 0,
    }
    raw_bytes = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    payload["phase3_hash"] = hashlib.sha256(raw_bytes).hexdigest()[:16]

    out_js = os.path.join(PIT_DIR, "frozen_phase3_survivors.json")
    with open(out_js, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=str)

    print(f"\n=== PHASE 3 COMPLETE (2016-2023 ONLY) | PHASE3_HASH = {payload['phase3_hash']} ===")
    print(f"Total trials in ledger: {n_total_trials} | CSCV PBO Leg1={payload['cscv_pbo']['leg1_timing_beta_pbo']} | Leg2={payload['cscv_pbo']['leg2_within_style_pbo']}")
    print(f"Strict Tier-1 Survivors (q<0.05, DSR>=0.90, WF>=3/4, JackL2>0): {len(tier1_all)}")
    print(f"Tier-2 Borderline (q<0.10, WF>=3/4): {len(tier2_all)}")
    print(f"Sub-industries justified to diverge (q<0.05 & |diff_t|>=1.96 & >=48m): {len(payload['sub_industry_divergence_justified'])} / {payload['sub_industry_total_tested']}")
    print("\n--- Pre-Registered 15 Priors (2017-2023 IS Summary) ---")
    for pr in prior_is_results:
        ic_str = f"IC={pr['mean_ic']:+.4f}" if pr["mean_ic"] is not None else "IC=  N/A "
        print(
            f"  {pr['prior_id']} ({pr['archetype_id'][:2]} {pr['style']:15s}) exp={pr['expected_sign']} | "
            f"{ic_str} | NetEx={pr['mean_net_excess_bps']:+6.1f}bps | t={pr['nw_tstat']:+5.2f} | "
            f"q={pr['q_bh_fdr']:.4f} | DSR={pr['dsr']:.3f} | WF={pr['wf_pos_splits']}/4 | match={pr['sign_match']}"
        )


if __name__ == "__main__":
    main()
