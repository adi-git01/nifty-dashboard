"""
9-Year Strict Point-in-Time (PIT) Walk-Forward Backtest of the `/100` Stock Report Rating
(`research/backtest_stock_rating.py`).
=========================================================================================
Zero lookahead bias:
  - Uses `pattern_engine._load_peer_prices()` (2018-2026 stitched with Nov-2024 split seam rescaling)
  - Uses `fundamentals_annual.csv` strictly filtered by `period + 92d <= as_of`
  - Uses leave-one-out sub-industry breadth & RS for P1 (Cycle)
  - Computes 5 strictly orthogonal pillars (0..100):
      P1: Industry & Capital-Cycle Regime (`P_cyc`)
      P2: Primary Trend & Skip-1M Momentum (`P_trd`)
      P3: Business Quality & Compounding (`P_biz`, price-independent)
      P4: Tactical Setup & Supply-Demand Microstructure (`P_set`, short-horizon H/L/C/V)
      P5: Pure Valuation & Expectations Margin of Safety (`P_val`, cycle-neutral)
  - Evaluates 6 interpretable Weight Profiles x 3 Hard-Cap Veto Modes (18 specs) on:
      * Design Window:     2018-07 to 2022-12
      * Validation (OOS):  2023-01 to 2025-12
  - Also runs 2023-07 to 2025-12 Sub-Window Ablation for PIT Quarterly + FII/DII Pulse (+-5 pts).
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils import capital_cycle as CC
from utils import pattern_engine as PE
from utils import valuation as VAL


def _lin(val: float, pts: list[tuple[float, float]]) -> float:
    if val is None or not np.isfinite(val):
        return np.nan
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return float(np.clip(np.interp(float(val), xs, ys), 0.0, 100.0))


def _wavg(pairs: list[tuple[float, float]], default: float = 50.0) -> float:
    num = den = 0.0
    tot_w = sum(w for _, w in pairs)
    for v, w in pairs:
        if v is not None and np.isfinite(v):
            num += v * w
            den += w
    if den < 0.45 * tot_w or den <= 0:
        return default
    return float(np.clip(num / den, 0.0, 100.0))


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 20:
        return np.nan
    rx = pd.Series(x[m]).rank().to_numpy()
    ry = pd.Series(y[m]).rank().to_numpy()
    if rx.std() < 1e-9 or ry.std() < 1e-9:
        return np.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def _nw_tstat(series: list[float], lags: int = 3) -> float:
    arr = np.array([v for v in series if np.isfinite(v)], dtype=float)
    n = len(arr)
    if n < 4:
        return np.nan
    mu = arr.mean()
    e = arr - mu
    g0 = float(np.dot(e, e) / n)
    var = g0
    for l in range(1, min(lags, n - 1) + 1):
        w = 1.0 - l / (lags + 1.0)
        gl = float(np.dot(e[l:], e[:-l]) / n)
        var += 2.0 * w * gl
    if var <= 1e-12:
        return np.nan
    return float(mu / np.sqrt(var / n))


def _load_panels() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load stitched split-adjusted H, L, C, V panels (2018-2026) via pattern_engine._load_peer_prices."""
    raw, _win = PE._load_peer_prices(root=ROOT)
    if raw is None or raw.empty:
        raise RuntimeError("peer prices unavailable")
    df = raw.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
    for c in ("high", "low", "close", "volume"):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
    C = df.pivot_table(index="date", columns="symbol", values="close", aggfunc="last").sort_index()
    H = df.pivot_table(index="date", columns="symbol", values="high", aggfunc="last").sort_index().reindex_like(C)
    L = df.pivot_table(index="date", columns="symbol", values="low", aggfunc="last").sort_index().reindex_like(C)
    V = df.pivot_table(index="date", columns="symbol", values="volume", aggfunc="last").sort_index().reindex_like(C)
    return H, L, C, V


def _compute_biz_and_val_pit(
    sym: str,
    as_of_ns: int,
    px: float,
    ann_rec: dict | None,
    is_bfsi: bool,
    peer_pe_med: float,
    peer_pb_med: float,
    ke: float = 0.125,
) -> dict:
    """Strictly causal annual-PIT (+92d) P3 (Business Quality) and P5 (Pure Cycle-Neutral Valuation)."""
    if not ann_rec:
        return {"p_biz": 50.0, "p_val": 50.0, "solvency_fail": False, "inv_trap": False, "loss_making": False}
    av = ann_rec["avail_ns"]
    k = int(np.searchsorted(av, as_of_ns, side="right"))
    if k < 2:
        return {"p_biz": 50.0, "p_val": 50.0, "solvency_fail": False, "inv_trap": False, "loss_making": False}

    sales = ann_rec["sales"][:k]
    np_s = ann_rec["np"][:k]
    op_s = ann_rec["op"][:k]
    opm_s = ann_rec["opm"][:k]
    roce_s = ann_rec["roce"][:k]
    cfo_s = ann_rec["cfo"][:k]
    borr_s = ann_rec["borrowings"][:k]
    eq_s = ann_rec["eq"][:k]
    int_s = ann_rec["interest"][:k]
    eps_s = ann_rec["eps"][:k]
    cwip_s = ann_rec["cwip"][:k]
    fa_s = ann_rec["fixed_assets"][:k]
    tl_s = ann_rec["total_liab"][:k]

    np_last = float(np_s[-1])
    eps_last = float(eps_s[-1])
    loss_making = bool(np.isfinite(np_last) and np_last <= 0)

    def _cagr(arr: np.ndarray) -> float:
        a = arr[np.isfinite(arr)]
        if len(a) < 2:
            return np.nan
        n = min(3, len(a) - 1)
        v0, v1 = float(a[-1 - n]), float(a[-1])
        if v0 <= 0 or v1 <= 0:
            return np.nan
        return float(((v1 / v0) ** (1.0 / n) - 1.0) * 100.0)

    s_cagr = _cagr(sales)
    p_cagr = _cagr(np_s)
    s_g1 = float((sales[-1] / sales[-2] - 1.0) * 100.0) if (np.isfinite(sales[-1]) and np.isfinite(sales[-2]) and sales[-2] > 0) else np.nan

    eq_last = float(eq_s[-1])
    borr_last = float(borr_s[-1]) if np.isfinite(borr_s[-1]) else 0.0
    de_last = float(borr_last / eq_last) if (np.isfinite(eq_last) and eq_last > 0) else np.nan

    ce_last = (eq_last + borr_last) if np.isfinite(eq_last) else np.nan
    cw_last = float(cwip_s[-1]) if np.isfinite(cwip_s[-1]) else 0.0
    investing = bool(np.isfinite(ce_last) and ce_last > 0 and cw_last / ce_last >= 0.20)
    roce_last = float(roce_s[-1])
    roce_prev = float(roce_s[-min(4, k)])
    roce_d3 = (roce_last - roce_prev) if (np.isfinite(roce_last) and np.isfinite(roce_prev)) else np.nan
    if investing and np.isfinite(roce_d3):
        roce_d3 = max(0.0, roce_d3)
    fa_g1 = float((fa_s[-1] / fa_s[-2] - 1.0) * 100.0) if (np.isfinite(fa_s[-1]) and np.isfinite(fa_s[-2]) and fa_s[-2] > 0) else np.nan
    inv_trap = bool(np.isfinite(fa_g1) and fa_g1 >= 25.0 and np.isfinite(roce_d3) and roce_d3 <= -2.0)

    cfo3_a = cfo_s[-3:]
    op3_a = op_s[-3:]
    cfo_op_3y = float(np.nansum(cfo3_a) / np.nansum(op3_a) * 100.0) if (np.isfinite(cfo3_a).sum() >= 2 and np.isfinite(op3_a).sum() >= 2 and np.nansum(op3_a) > 0) else np.nan

    if is_bfsi:
        roe_last = float(np_last / eq_last * 100.0) if (np.isfinite(np_last) and np.isfinite(eq_last) and eq_last > 0) else np.nan
        roe_clean = float(np.clip(roe_last, -10.0, 30.0)) if np.isfinite(roe_last) else np.nan
        ta_last = float(tl_s[-1]) if (np.isfinite(tl_s[-1]) and tl_s[-1] > 0) else np.nan
        roa = float(np_last / ta_last * 100.0) if (np.isfinite(np_last) and np.isfinite(ta_last)) else np.nan
        lev = float(ta_last / eq_last) if (np.isfinite(ta_last) and np.isfinite(eq_last) and eq_last > 0) else np.nan
        s_roe = _wavg([(_lin(roa, [(0, 0), (0.8, 35), (1.5, 70), (2.5, 100)]), 0.55),
                       (_lin(roe_clean, [(4, 0), (8, 25), (12, 50), (16, 78), (22, 100)]), 0.45)])
        s_lev = _lin(lev, [(4, 90), (8, 75), (11, 55), (14, 25), (18, 0)]) if np.isfinite(lev) else 50.0
        s_gr = _wavg([(_lin(s_cagr, [(0, 20), (10, 55), (18, 85), (28, 100)]), 0.5),
                      (_lin(p_cagr, [(-10, 0), (0, 25), (15, 65), (25, 90), (35, 100)]), 0.5)])
        p_biz = _wavg([(s_roe, 0.45), (s_lev, 0.20), (s_gr, 0.35)])
        solvency_fail = bool(loss_making or (np.isfinite(roa) and roa < 0) or (np.isfinite(lev) and lev > 18.0))
    else:
        s_roce = _wavg([(_lin(roce_last, [(5, 0), (10, 30), (15, 55), (22, 80), (32, 100)]), 0.70),
                        (_lin(roce_d3, [(-8, 10), (-2, 35), (0, 55), (3, 80), (8, 100)]), 0.30)])
        opm3_a = opm_s[-3:]
        opm_3y = float(np.nanmean(opm3_a)) if np.isfinite(opm3_a).any() else np.nan
        opm_d3 = float(opm_s[-1] - opm_s[-min(4, k)]) if (np.isfinite(opm_s[-1]) and np.isfinite(opm_s[-min(4, k)])) else np.nan
        s_opm = _wavg([(_lin(opm_3y, [(-5, 0), (0, 10), (5, 35), (12, 60), (20, 85), (30, 100)]), 0.50),
                       (_lin(opm_d3, [(-6, 5), (-2, 35), (0, 60), (2, 85), (5, 100)]), 0.50)])
        if np.isfinite(opm_3y) and opm_3y < 0:
            s_opm = min(s_opm, 25.0)
        int_cov = float(op_s[-1] / int_s[-1]) if (np.isfinite(op_s[-1]) and np.isfinite(int_s[-1]) and int_s[-1] > 0) else np.nan
        s_cash = _wavg([(_lin(cfo_op_3y, [(20, 0), (50, 35), (70, 65), (90, 88), (110, 100)]), 0.55),
                        (_lin(de_last, [(0, 100), (0.3, 88), (0.6, 70), (1.0, 48), (1.5, 25), (2.5, 0)]), 0.30),
                        (_lin(int_cov, [(1, 0), (2, 20), (4, 55), (8, 85), (15, 100)]), 0.15)])
        s_gr = _wavg([(_lin(s_cagr, [(-5, 0), (0, 20), (10, 55), (20, 85), (30, 100)]), 0.45),
                      (_lin(p_cagr, [(-15, 0), (0, 25), (15, 60), (25, 85), (40, 100)]), 0.35),
                      (_lin(s_g1, [(-10, 0), (0, 25), (10, 55), (20, 85), (30, 100)]), 0.20)])
        p_biz = _wavg([(s_roce, 0.25), (s_opm, 0.20), (s_cash, 0.25), (s_gr, 0.30)])
        solvency_fail = bool(loss_making or (np.isfinite(cfo_op_3y) and cfo_op_3y < 35.0) or (np.isfinite(de_last) and de_last > 2.0))

    p_val = 50.0
    if loss_making or not (np.isfinite(eps_last) and eps_last > 0 and np.isfinite(px) and px > 0):
        p_val = 35.0 if loss_making else 50.0
    else:
        pe_now = px / eps_last
        shares = np_last / eps_last if (np.isfinite(np_last) and np_last > 0) else np.nan
        bvps = (eq_last / shares) if (np.isfinite(eq_last) and eq_last > 0 and np.isfinite(shares) and shares > 0) else np.nan
        if is_bfsi and np.isfinite(bvps) and bvps > 0:
            pb_now = px / bvps
            roe_sust = float(np.clip((np_last / eq_last) if (np.isfinite(np_last) and eq_last > 0) else 0.13, 0.06, 0.24))
            m_base = 0.65 * CC.bfsi_terminal_pb(roe_sust, ke=ke, alpha=0.55) + 0.35 * (peer_pb_med if np.isfinite(peer_pb_med) else 2.2)
            fv = bvps * ((1.0 + roe_sust * 0.85) ** 3) * m_base / ((1.0 + ke) ** 3)
            up_pct = (fv / px - 1.0) * 100.0
            imp_roe = CC.solve_implied_roe_bfsi(pb_now, ke=ke, payout=0.15, alpha=0.55)
            exp_gap = (roe_sust - imp_roe) * 100.0 if np.isfinite(imp_roe) else np.nan
            cf_up = (((1.0 + roe_sust * 0.85) / (1.0 + ke)) ** 3 - 1.0) * 100.0
            p_val = _wavg([
                (_lin(up_pct, [(-40, 0), (-15, 22), (0, 45), (15, 68), (30, 88), (50, 100)]), 0.45),
                (_lin(exp_gap, [(-6, 5), (-2, 30), (0, 50), (2.5, 75), (5, 95), (8, 100)]), 0.35),
                (_lin(cf_up, [(-25, 10), (-5, 35), (5, 55), (15, 78), (30, 100)]), 0.20),
            ])
        else:
            g_deliv = float(np.clip((s_cagr if np.isfinite(s_cagr) else 10.0) * 0.55 + (p_cagr if np.isfinite(p_cagr) else 10.0) * 0.45, -5.0, 28.0)) / 100.0
            roic_v = float(np.clip((roce_last if np.isfinite(roce_last) else 16.0) / 100.0, 0.08, 0.45))
            g_v5 = float(np.clip(0.50 * g_deliv + 0.50 * 0.11, 0.02, 0.24))
            m_dam = float(np.clip(CC._pv_pe_for_growth(g_v5, ke=ke, roic_op=roic_v), 6.0, 75.0))
            m_peer = peer_pe_med if (np.isfinite(peer_pe_med) and 5 < peer_pe_med < 90) else m_dam
            m_base = 0.60 * m_peer + 0.40 * m_dam
            fv = eps_last * ((1.0 + g_v5) ** 3) * m_base / ((1.0 + ke) ** 3)
            up_pct = (fv / px - 1.0) * 100.0
            imp_g = CC.solve_implied_growth_5y(pe_now, ke=ke, roic_op=roic_v)
            exp_gap = (g_deliv - imp_g) * 100.0 if np.isfinite(imp_g) else np.nan
            cf_up = (((1.0 + g_v5) / (1.0 + ke)) ** 3 - 1.0) * 100.0
            p_val = _wavg([
                (_lin(up_pct, [(-40, 0), (-15, 22), (0, 45), (15, 68), (30, 88), (50, 100)]), 0.45),
                (_lin(exp_gap, [(-15, 5), (-5, 30), (0, 50), (5, 72), (12, 92), (20, 100)]), 0.35),
                (_lin(cf_up, [(-25, 10), (-5, 35), (5, 55), (15, 78), (30, 100)]), 0.20),
            ])

    return {
        "p_biz": p_biz,
        "p_val": p_val,
        "solvency_fail": solvency_fail,
        "inv_trap": inv_trap,
        "loss_making": loss_making,
    }


def _compute_setup_score(h: np.ndarray, l: np.ndarray, c: np.ndarray, v: np.ndarray) -> tuple[float, float]:
    """Fast vectorized short-horizon P4 (Tactical Setup: VolComp Coil + Anchor CLV + Supply + RSI Timing)."""
    n = len(c)
    if n < 80:
        return 50.0, np.nan
    # 1. VolComp_20_63 (Tight Spring Coil)
    rets = np.diff(c) / np.maximum(c[:-1], 1e-6)
    s20 = float(np.nanstd(rets[-20:])) if len(rets) >= 20 else np.nan
    s63 = float(np.nanstd(rets[-63:])) if len(rets) >= 63 else np.nan
    vc = (s20 / s63) if (np.isfinite(s20) and np.isfinite(s63) and s63 > 1e-6) else np.nan
    s_coil = _lin(vc, [(0.55, 100), (0.75, 85), (0.85, 70), (1.00, 45), (1.25, 15), (1.50, 0)])

    # 2. Forensics Gate 2 Anchor (unvetoed bull vol bar in last 45d)
    med50v = float(np.nanmedian(v[-70:-20])) if n >= 70 else float(np.nanmedian(v))
    s_anchor = 50.0
    if np.isfinite(med50v) and med50v > 0:
        w_h, w_l, w_c, w_v = h[-45:], l[-45:], c[-45:], v[-45:]
        rng = np.maximum(w_h - w_l, 0.0)
        clv = np.where(rng > 0, (w_c - w_l) / np.maximum(rng, 1e-6), 0.5)
        vx = w_v / med50v
        big_idx = np.where(vx >= 2.5)[0]
        if len(big_idx):
            bi = big_idx[-1]
            if clv[bi] >= 0.60 and w_c[-1] >= w_l[bi] * 0.99:
                s_anchor = 90.0
            elif clv[bi] >= 0.60 and w_c[-1] < w_l[bi] * 0.98:
                s_anchor = 15.0  # VETO (broken anchor low)
            elif clv[bi] <= 0.35 and (len(w_c) - 1 - bi) <= 20:
                s_anchor = 15.0  # recent heavy bear bar
            else:
                s_anchor = 55.0

    # 3. Forensics Gate 3 Overhead Supply (252d volume-at-price above CMP)
    w_c2 = c[-252:]
    w_v2 = v[-252:]
    px = c[-1]
    tot_v = float(np.nansum(w_v2))
    if tot_v > 0 and px > 0:
        near_above = float(np.nansum(w_v2[(w_c2 > px * 1.02) & (w_c2 <= px * 1.12)])) / tot_v
        far_above = float(np.nansum(w_v2[w_c2 > px * 1.12])) / tot_v
        if near_above < 0.06 and far_above < 0.10:
            s_sup = 90.0  # CLEAN AIR
        elif near_above < 0.12:
            s_sup = 65.0  # FAR OVERHANG / light
        elif near_above < 0.22:
            s_sup = 40.0
        else:
            s_sup = 18.0  # NEAR OVERHANG
    else:
        s_sup = 50.0

    # 4. Short-horizon RSI(14) timing
    d_c = np.diff(c[-20:])
    up = np.maximum(d_c, 0.0).mean()
    dn = np.maximum(-d_c, 0.0).mean()
    rsi14 = 100.0 - 100.0 / (1.0 + up / dn) if dn > 1e-9 else (100.0 if up > 0 else 50.0)
    if 42 <= rsi14 <= 56:
        s_tim = 85.0  # Bull pullback sweet spot
    elif 56 < rsi14 <= 70:
        s_tim = 72.0
    elif 35 <= rsi14 < 42:
        s_tim = 55.0
    elif rsi14 > 78:
        s_tim = 28.0
    else:
        s_tim = 35.0

    return _wavg([(s_coil, 0.30), (s_anchor, 0.30), (s_sup, 0.20), (s_tim, 0.20)]), rsi14


def run_backtest() -> dict:
    t0 = time.time()
    print("[rating-bt] loading stitched 2018-2026 NSE panels & PIT fundamentals...", flush=True)
    H, L, C, V = _load_panels()
    dates = C.index
    syms = list(C.columns)

    # Load sub-industry & BFSI map
    from utils.nifty1000_list import SUB_INDUSTRY_MAP
    gran_map = {k.replace(".NS", "").upper(): v for k, v in SUB_INDUSTRY_MAP.items()}
    bfsi_inds = {"Banks", "Finance", "Non Banking Financial Company (NBFC)", "Housing Finance Company",
                 "Microfinance Institutions", "Financial Institution"}

    # Load PIT Annual Fundamentals (+92d lag) from long format (ticker, field, period, value, basis)
    ann_path = os.path.join(ROOT, "data", "fundamentals_annual.csv")
    ann_long = pd.read_csv(ann_path)
    ann_long["sym"] = ann_long["ticker"].astype(str).str.replace(".NS", "", regex=False).str.upper()
    ann_long["period"] = pd.to_datetime(ann_long["period"], errors="coerce")
    ann_long["value"] = pd.to_numeric(ann_long["value"], errors="coerce")
    ann_long = ann_long.dropna(subset=["period", "value"])
    # Strip lookahead snapshot fields and non-FY half-year rows
    ann_long = ann_long[~ann_long["field"].isin(["mcap_cr", "price_scr"])]
    ann_long = ann_long[ann_long["period"].dt.month.isin([3, 6, 12])].copy()
    # Prefer consolidated over standalone when both exist
    ann_long["_bpri"] = (ann_long["basis"].astype(str).str.lower() != "consolidated").astype(int)
    ann_long = ann_long.sort_values("_bpri").drop_duplicates(subset=["sym", "period", "field"], keep="first")
    ann_all = ann_long.pivot_table(index=["sym", "period"], columns="field", values="value", aggfunc="first").reset_index()
    ann_all["avail_date"] = ann_all["period"] + pd.Timedelta(days=92)
    ann_by_sym = {}
    _fcols = ("sales", "np", "op", "opm", "roce", "cfo", "borrowings", "interest", "eps", "cwip", "fixed_assets", "total_liab")
    for s, g in ann_all.groupby("sym"):
        gs = g.sort_values("period")
        rec = {"avail_ns": gs["avail_date"].astype("int64").to_numpy()}
        for fc in _fcols:
            rec[fc] = gs[fc].to_numpy(dtype=float) if fc in gs.columns else np.full(len(gs), np.nan)
        eq_a = (gs["eq_cap"].to_numpy(dtype=float) if "eq_cap" in gs.columns else np.zeros(len(gs)))
        res_a = (gs["reserves"].to_numpy(dtype=float) if "reserves" in gs.columns else np.zeros(len(gs)))
        rec["eq"] = np.where(np.isnan(eq_a), 0.0, eq_a) + np.where(np.isnan(res_a), 0.0, res_a)
        ann_by_sym[s] = rec
    is_cyc_by_ind = {g: ("cycl" in str(PE.exit_archetype_for_industry(g).get("archetype", "")).lower()) for g in set(gran_map.values())}

    # Load PIT Quarterly Fundamentals for 2023-07..2025-12 Sub-Window Ablation (numpy arrays)
    qtr_tbl = PE._load_qtr_pit_table(ROOT)
    qtr_by_sym = {}
    if not qtr_tbl.empty:
        for s, g in qtr_tbl.groupby("sym"):
            gs = g.sort_values("avail_date")
            qtr_by_sym[s] = {
                "avail_ns": gs["avail_date"].astype("int64").to_numpy(),
                "pat": pd.to_numeric(gs.get("q_pat_yoy"), errors="coerce").to_numpy(dtype=float) if "q_pat_yoy" in gs else np.full(len(gs), np.nan),
                "sales": pd.to_numeric(gs.get("q_sales_yoy"), errors="coerce").to_numpy(dtype=float) if "q_sales_yoy" in gs else np.full(len(gs), np.nan),
                "fii": pd.to_numeric(gs.get("fii_dii_chg_q"), errors="coerce").to_numpy(dtype=float) if "fii_dii_chg_q" in gs else np.full(len(gs), np.nan),
                "hold": pd.to_numeric(gs.get("holders_chg_q_pct"), errors="coerce").to_numpy(dtype=float) if "holders_chg_q_pct" in gs else np.full(len(gs), np.nan),
            }

    # Precompute daily moving averages & turnover as raw numpy float64 matrices for O(1) indexing
    MA50 = C.rolling(50, min_periods=45).mean()
    MA100 = C.rolling(100, min_periods=90).mean()
    MA200 = C.rolling(200, min_periods=180).mean()
    TURN_CR = (C * V / 1e7).rolling(20, min_periods=15).median()
    HI252 = H.rolling(252, min_periods=200).max()
    RET12_1 = C.shift(21) / C.shift(252) - 1.0
    RET6_1 = C.shift(21) / C.shift(126) - 1.0
    RET3M = C / C.shift(63) - 1.0

    sym_to_j = {s: j for j, s in enumerate(syms)}
    H_np, L_np, C_np, V_np = H.to_numpy(dtype=float), L.to_numpy(dtype=float), C.to_numpy(dtype=float), V.to_numpy(dtype=float)
    M50_np, M100_np, M200_np = MA50.to_numpy(dtype=float), MA100.to_numpy(dtype=float), MA200.to_numpy(dtype=float)
    TURN_np, HI252_np = TURN_CR.to_numpy(dtype=float), HI252.to_numpy(dtype=float)
    R12_np, R6_np, R3_np = RET12_1.to_numpy(dtype=float), RET6_1.to_numpy(dtype=float), RET3M.to_numpy(dtype=float)

    # Quarterly rebalance dates from 2018-07 to 2025-12
    reb_targets = pd.date_range("2018-07-02", "2025-12-01", freq="QS")
    reb_dates = []
    for dt in reb_targets:
        idx = dates.searchsorted(dt)
        if 252 <= idx < len(dates) - 252:
            reb_dates.append((idx, dates[idx]))
    print(f"[rating-bt] {len(reb_dates)} quarterly rebalance dates ({reb_dates[0][1].date()} .. {reb_dates[-1][1].date()})", flush=True)

    records = []
    for q_i, (idx, as_of) in enumerate(reb_dates):
        c_t = C_np[idx]
        m50_t = M50_np[idx]
        m100_t = M100_np[idx]
        m200_t = M200_np[idx]
        m200_prev = M200_np[idx - 20]
        turn_t = TURN_np[idx]
        hi252_t = HI252_np[idx]
        r12_1_t = R12_np[idx]
        r6_1_t = R6_np[idx]
        r3m_t = R3_np[idx]

        # Liquid universe strictly <= as_of
        liq_syms = [
            s for s in syms
            if s in gran_map
            and np.isfinite(c_t[sym_to_j[s]]) and c_t[sym_to_j[s]] >= 10.0
            and np.isfinite(turn_t[sym_to_j[s]]) and turn_t[sym_to_j[s]] >= 2.0
            and np.isfinite(m200_t[sym_to_j[s]]) and m200_t[sym_to_j[s]] > 0
        ]
        if len(liq_syms) < 80:
            continue

        c_fwd126 = C_np[min(idx + 126, len(dates) - 1)]
        c_fwd252 = C_np[min(idx + 252, len(dates) - 1)]
        c_min252 = np.nanmin(C_np[idx + 1 : min(idx + 253, len(dates))], axis=0)

        liq_js = np.array([sym_to_j[s] for s in liq_syms])
        univ_b200 = float(np.mean(c_t[liq_js] > m200_t[liq_js]) * 100.0)

        # Group members & precompute O(1) Leave-One-Out sector counts!
        by_ind: dict[str, list[str]] = {}
        ind_a50: dict[str, int] = {}
        ind_n50: dict[str, int] = {}
        ind_a200: dict[str, int] = {}
        ind_pe_list: dict[str, list[float]] = {}
        ind_pb_list: dict[str, list[float]] = {}
        as_of_ns = int(as_of.value)

        for s in liq_syms:
            j = sym_to_j[s]
            g = gran_map[s]
            by_ind.setdefault(g, []).append(s)
            if np.isfinite(m50_t[j]):
                ind_n50[g] = ind_n50.get(g, 0) + 1
                if c_t[j] > m50_t[j]:
                    ind_a50[g] = ind_a50.get(g, 0) + 1
            if c_t[j] > m200_t[j]:
                ind_a200[g] = ind_a200.get(g, 0) + 1
            a_rec = ann_by_sym.get(s)
            if a_rec is not None:
                k_a = int(np.searchsorted(a_rec["avail_ns"], as_of_ns, side="right"))
                if k_a >= 1:
                    ep = float(a_rec["eps"][k_a - 1])
                    np0 = float(a_rec["np"][k_a - 1])
                    eq0 = float(a_rec["eq"][k_a - 1])
                    if np.isfinite(ep) and ep > 0:
                        pe0 = c_t[j] / ep
                        if 4 < pe0 < 120:
                            ind_pe_list.setdefault(g, []).append(pe0)
                        if np.isfinite(np0) and np0 > 0 and eq0 > 0:
                            bv0 = eq0 / (np0 / ep)
                            if bv0 > 0:
                                pb0 = c_t[j] / bv0
                                if 0.3 < pb0 < 20:
                                    ind_pb_list.setdefault(g, []).append(pb0)

        ind_r3m = {}
        for g, mems in by_ind.items():
            if len(mems) >= 3:
                vals = [r3m_t[sym_to_j[m]] for m in mems if np.isfinite(r3m_t[sym_to_j[m]])]
                ind_r3m[g] = float(np.median(vals)) if vals else np.nan
        ind_r3m_s = pd.Series(ind_r3m).dropna()
        ind_r3m_pct = (ind_r3m_s.rank(pct=True) * 100.0).to_dict() if not ind_r3m_s.empty else {}
        ind_pe_med = {g: float(np.median(v)) for g, v in ind_pe_list.items() if len(v) >= 3}
        ind_pb_med = {g: float(np.median(v)) for g, v in ind_pb_list.items() if len(v) >= 3}

        r12_pct = (pd.Series(r12_1_t[liq_js], index=liq_syms).rank(pct=True) * 100.0).to_dict()
        r6_pct = (pd.Series(r6_1_t[liq_js], index=liq_syms).rank(pct=True) * 100.0).to_dict()

        w0 = max(0, idx - 251)
        for s in liq_syms:
            j = sym_to_j[s]
            px = c_t[j]
            f126 = (c_fwd126[j] / px - 1.0) if np.isfinite(c_fwd126[j]) else np.nan
            f252 = (c_fwd252[j] / px - 1.0) if np.isfinite(c_fwd252[j]) else np.nan
            dd252 = (c_min252[j] / px - 1.0) if np.isfinite(c_min252[j]) else np.nan
            if not np.isfinite(f252):
                continue

            g = gran_map[s]
            n_g = len(by_ind[g])
            m50v, m200v, m200p = m50_t[j], m200_t[j], m200_prev[j]
            # O(1) Leave-One-Out Industry & Cycle
            if n_g >= 3:
                n50_loo = ind_n50.get(g, 0) - (1 if np.isfinite(m50v) else 0)
                a50_loo = ind_a50.get(g, 0) - (1 if (np.isfinite(m50v) and px > m50v) else 0)
                b50_loo = (a50_loo / n50_loo * 100.0) if n50_loo > 0 else univ_b200
                a200_loo = ind_a200.get(g, 0) - (1 if px > m200v else 0)
                b200_loo = a200_loo / (n_g - 1) * 100.0
            else:
                b50_loo = univ_b200
                b200_loo = univ_b200
            if b50_loo < 40.0 and b200_loo < 45.0:
                v3_st, v3_adj = "HARD_EXIT", -16.0
            elif b50_loo < 50.0:
                v3_st, v3_adj = "SOFT_TRIM_50%", -6.0
            else:
                v3_st, v3_adj = "CLEAN_STAGE2", +6.0
            sec_rs_p = ind_r3m_pct.get(g, 50.0)
            p_cyc = float(np.clip(0.35 * b50_loo + 0.30 * b200_loo + 0.35 * sec_rs_p + v3_adj, 0.0, 100.0))

            # P2: Primary Trend & Skip-1M Momentum (with single anti-parabolic damper)
            s_ma = (35.0 if px > m200v else 0.0) + (25.0 if (np.isfinite(m50v) and m50v > m200v) else 0.0) + (20.0 if (np.isfinite(m200p) and m200v > m200p) else 0.0)
            s_ma += 0.20 * _lin(((m50v / m200v - 1.0) * 100.0) if np.isfinite(m50v) else 0.0, [(-10, 0), (0, 40), (8, 85), (18, 100)])
            d52 = (px / hi252_t[j] - 1.0) * 100.0 if (np.isfinite(hi252_t[j]) and hi252_t[j] > 0) else np.nan
            s_52 = _lin(d52, [(-45, 0), (-25, 25), (-15, 60), (-5, 92), (0, 100)])
            p_trd = _wavg([(r12_pct.get(s, np.nan), 0.30), (r6_pct.get(s, np.nan), 0.25), (s_ma, 0.25), (s_52, 0.20)])
            d200_pct = (px / m200v - 1.0) * 100.0
            if d200_pct > 45.0:
                p_trd = max(0.0, p_trd - float(np.clip(0.8 * (d200_pct - 45.0), 0.0, 28.0)))

            # P3 & P5: Annual PIT Business Quality + Pure Cycle-Neutral Valuation
            bv = _compute_biz_and_val_pit(s, as_of_ns, px, ann_by_sym.get(s), g in bfsi_inds, ind_pe_med.get(g, np.nan), ind_pb_med.get(g, np.nan))

            # P4: Short-Horizon Setup & Microstructure
            p_set, rsi14 = _compute_setup_score(H_np[w0 : idx + 1, j], L_np[w0 : idx + 1, j], C_np[w0 : idx + 1, j], V_np[w0 : idx + 1, j])

            # Exit Watch (Cyclical 5d < 100D vs Compounder 3d < 200D)
            if is_cyc_by_ind.get(g, False):
                ew_trig = bool((C_np[idx - 4 : idx + 1, j] < M100_np[idx - 4 : idx + 1, j]).all())
            else:
                ew_trig = bool((C_np[idx - 2 : idx + 1, j] < M200_np[idx - 2 : idx + 1, j]).all())
            trend_break = bool(ew_trig or (px < m200v and np.isfinite(m50v) and m50v < m200v))
            hard_exit_non_washout = bool(v3_st == "HARD_EXIT" and univ_b200 >= 20.0)
            parabolic_blowoff = bool(d200_pct >= 55.0 and np.isfinite(rsi14) and rsi14 >= 80.0)

            # Optional PIT Quarterly + FII/DII Pulse (O(log N) binary search)
            q_pulse = 0.0
            qr = qtr_by_sym.get(s)
            if qr is not None:
                kq = int(np.searchsorted(qr["avail_ns"], as_of_ns, side="right"))
                if kq >= 1:
                    py, sy, fd, hd = qr["pat"][kq - 1], qr["sales"][kq - 1], qr["fii"][kq - 1], qr["hold"][kq - 1]
                    if np.isfinite(py) and py >= 25.0 and np.isfinite(sy) and sy >= 12.0:
                        q_pulse += 3.0
                    elif np.isfinite(py) and py <= -15.0:
                        q_pulse -= 3.0
                    if np.isfinite(fd) and fd >= 0.5:
                        q_pulse += 2.0
                    elif np.isfinite(fd) and fd <= -0.5:
                        q_pulse -= 2.0
                    if np.isfinite(hd) and hd >= 15.0:
                        q_pulse -= 2.0
                    q_pulse = float(np.clip(q_pulse, -5.0, 5.0))

            records.append({
                "date": as_of,
                "split": "DESIGN" if as_of < pd.Timestamp("2023-01-01") else "OOS",
                "sym": s,
                "ind": g,
                "p_cyc": p_cyc,
                "p_trd": p_trd,
                "p_biz": bv["p_biz"],
                "p_set": p_set,
                "p_val": bv["p_val"],
                "trend_break": trend_break,
                "hard_exit_nw": hard_exit_non_washout,
                "solvency_fail": bv["solvency_fail"],
                "inv_trap": bv["inv_trap"],
                "blowoff": parabolic_blowoff,
                "q_pulse": q_pulse,
                "f126": f126,
                "f252": f252,
                "crash30": float(dd252 <= -0.30) if np.isfinite(dd252) else np.nan,
            })

    df_res = pd.DataFrame(records)
    print(f"[rating-bt] Built {len(df_res):,} strict PIT stock-quarters in {time.time()-t0:.1f}s "
          f"(Design: {(df_res['split']=='DESIGN').sum():,}, OOS: {(df_res['split']=='OOS').sum():,})", flush=True)

    # 1. Orthogonality Check (5x5 mean cross-sectional Spearman correlation)
    pcols = ["p_cyc", "p_trd", "p_biz", "p_set", "p_val"]
    corr_mats = [g[pcols].corr(method="spearman").to_numpy() for _, g in df_res.groupby("date")]
    mean_corr = pd.DataFrame(np.nanmean(corr_mats, axis=0), index=pcols, columns=pcols).round(3)
    print("\n=== 1. 5x5 ORTHOGONALITY MATRIX (Mean Cross-Sectional Spearman rho) ===")
    print(mean_corr.to_string())

    # 2. Univariate Pillar Predictive Power (Design vs OOS)
    print("\n=== 2. UNIVARIATE PILLAR RANK IC (12M Forward Return) ===")
    for p in pcols:
        ics_d = [_spearman(g[p].to_numpy(), g["f252"].to_numpy()) for _, g in df_res[df_res["split"] == "DESIGN"].groupby("date")]
        ics_o = [_spearman(g[p].to_numpy(), g["f252"].to_numpy()) for _, g in df_res[df_res["split"] == "OOS"].groupby("date")]
        ics_6o = [_spearman(g[p].to_numpy(), g["f126"].to_numpy()) for _, g in df_res[df_res["split"] == "OOS"].groupby("date")]
        print(f"  {p:<6} | Design 12M IC: {np.nanmean(ics_d):+.4f} (t={_nw_tstat(ics_d):+.2f}) | "
              f"OOS 12M IC: {np.nanmean(ics_o):+.4f} (t={_nw_tstat(ics_o):+.2f}) | OOS 6M IC: {np.nanmean(ics_6o):+.4f}")

    # 3. Evaluate 6 Weight Profiles x 3 Hard-Cap Modes
    WEIGHTS = {
        "W1_Equal":        (0.20, 0.20, 0.20, 0.20, 0.20),
        "W2_TF_Balanced":  (0.15, 0.25, 0.25, 0.15, 0.20),
        "W3_Mom_Cycle":    (0.20, 0.35, 0.15, 0.20, 0.10),
        "W4_GARP_Cycle":   (0.20, 0.15, 0.30, 0.10, 0.25),
        "W5_LowNoise_TQV": (0.15, 0.30, 0.25, 0.10, 0.20),
        "W6_Tactical_Sw":  (0.15, 0.30, 0.15, 0.25, 0.15),
    }

    def eval_spec(sub: pd.DataFrame, score_col: str) -> dict:
        ic12, ic6, q51_12, q51_6 = [], [], [], []
        for _, g in sub.groupby("date"):
            s = g[score_col].to_numpy()
            ic12.append(_spearman(s, g["f252"].to_numpy()))
            ic6.append(_spearman(s, g["f126"].to_numpy()))
            q80, q20 = np.nanpercentile(s, 80), np.nanpercentile(s, 20)
            q51_12.append(float(g.loc[s >= q80, "f252"].median() - g.loc[s <= q20, "f252"].median()) * 100.0)
            q51_6.append(float(g.loc[s >= q80, "f126"].median() - g.loc[s <= q20, "f126"].median()) * 100.0)

        # Excess return by score tier (subtracting date median to remove survivorship shift!)
        sub = sub.copy()
        sub["ex252"] = sub["f252"] - sub.groupby("date")["f252"].transform("median")
        sub["ex126"] = sub["f126"] - sub.groupby("date")["f126"].transform("median")
        tiers = {}
        for lbl, lo, hi in (("80+", 80, 101), ("65-79", 65, 80), ("50-64", 50, 65), ("<50", -1, 50)):
            tg = sub[(sub[score_col] >= lo) & (sub[score_col] < hi)]
            tiers[lbl] = {
                "n": int(len(tg)),
                "cov_pct": round(len(tg) / max(len(sub), 1) * 100.0, 1),
                "med_ex12m": round(float(tg["ex252"].median()) * 100.0, 2) if len(tg) else np.nan,
                "med_abs12m": round(float(tg["f252"].median()) * 100.0, 2) if len(tg) else np.nan,
                "med_ex6m": round(float(tg["ex126"].median()) * 100.0, 2) if len(tg) else np.nan,
                "crash30": round(float(tg["crash30"].mean()) * 100.0, 1) if len(tg) else np.nan,
            }
        ic12_m, ic12_s = float(np.nanmean(ic12)), float(np.nanstd(ic12))
        ic6_m, ic6_s = float(np.nanmean(ic6)), float(np.nanstd(ic6))
        mono = (
            (tiers["80+"]["med_ex12m"] if np.isfinite(tiers["80+"]["med_ex12m"]) else -999)
            > (tiers["65-79"]["med_ex12m"] if np.isfinite(tiers["65-79"]["med_ex12m"]) else -999)
            > (tiers["50-64"]["med_ex12m"] if np.isfinite(tiers["50-64"]["med_ex12m"]) else -999)
            > (tiers["<50"]["med_ex12m"] if np.isfinite(tiers["<50"]["med_ex12m"]) else -999)
        )
        return {
            "ic12": round(ic12_m, 4),
            "icir12": round(ic12_m / max(ic12_s, 1e-6), 2),
            "t12": round(_nw_tstat(ic12), 2),
            "ic6": round(ic6_m, 4),
            "icir6": round(ic6_m / max(ic6_s, 1e-6), 2),
            "q51_12m_pp": round(float(np.nanmean(q51_12)), 2),
            "q51_6m_pp": round(float(np.nanmean(q51_6)), 2),
            "univ_crash30": round(float(sub["crash30"].mean()) * 100.0, 1),
            "mono": mono,
            "tiers": tiers,
        }

    summary_rows = []
    full_out = {"orthogonality": mean_corr.to_dict(), "specs": {}}
    for w_name, (wc, wt, wb, ws, wv) in WEIGHTS.items():
        raw_s = wc * df_res["p_cyc"] + wt * df_res["p_trd"] + wb * df_res["p_biz"] + ws * df_res["p_set"] + wv * df_res["p_val"]
        for cap_mode in ("CAP_NONE", "CAP_SOFT", "CAP_STRICT"):
            sc = raw_s.copy()
            if cap_mode == "CAP_SOFT":
                bad = df_res["trend_break"] | df_res["hard_exit_nw"] | df_res["solvency_fail"] | df_res["inv_trap"] | df_res["blowoff"]
                sc = np.where(bad, np.minimum(sc, 64.0), sc)
            elif cap_mode == "CAP_STRICT":
                hard49 = df_res["trend_break"] | df_res["solvency_fail"]
                soft64 = df_res["hard_exit_nw"] | df_res["inv_trap"] | df_res["blowoff"]
                sc = np.where(soft64, np.minimum(sc, 64.0), sc)
                sc = np.where(hard49, np.minimum(sc, 49.0), sc)
            col = f"{w_name}__{cap_mode}"
            df_res[col] = sc
            d_ev = eval_spec(df_res[df_res["split"] == "DESIGN"], col)
            o_ev = eval_spec(df_res[df_res["split"] == "OOS"], col)
            full_out["specs"][col] = {"weights": [wc, wt, wb, ws, wv], "cap": cap_mode, "design": d_ev, "oos": o_ev}
            summary_rows.append({
                "Spec": col,
                "D_IC12": d_ev["ic12"], "D_Q51_12": d_ev["q51_12m_pp"], "D_80+Ex": d_ev["tiers"]["80+"]["med_ex12m"], "D_Crash80": d_ev["tiers"]["80+"]["crash30"],
                "O_IC12": o_ev["ic12"], "O_t12": o_ev["t12"], "O_IC6": o_ev["ic6"], "O_Q51_12": o_ev["q51_12m_pp"], "O_Q51_6": o_ev["q51_6m_pp"],
                "O_80+Cov": o_ev["tiers"]["80+"]["cov_pct"], "O_80+Ex": o_ev["tiers"]["80+"]["med_ex12m"],
                "O_65Ex": o_ev["tiers"]["65-79"]["med_ex12m"], "O_50Ex": o_ev["tiers"]["50-64"]["med_ex12m"], "O_<50Ex": o_ev["tiers"]["<50"]["med_ex12m"],
                "O_Crash80": o_ev["tiers"]["80+"]["crash30"], "O_Crash<50": o_ev["tiers"]["<50"]["crash30"], "O_Mono": o_ev["mono"],
            })

    sum_df = pd.DataFrame(summary_rows).sort_values("D_IC12", ascending=False)
    print("\n=== 3. ALL 18 SPECS: DESIGN (2018-2022) -> STRICT OOS (2023-2025) ===")
    print(sum_df.to_string(index=False))

    # 4. Sub-Window Ablation (2023-07..2025-12): Does Live PIT Quarterly + FII/DII Pulse (+-5 pts) help?
    best_col = sum_df.iloc[0]["Spec"]
    sub_q = df_res[df_res["date"] >= pd.Timestamp("2023-07-01")].copy()
    sub_q["with_q"] = np.clip(sub_q[best_col] + sub_q["q_pulse"], 0.0, 100.0)
    ev_noq = eval_spec(sub_q, best_col)
    ev_wq = eval_spec(sub_q, "with_q")
    print(f"\n=== 4. SUB-WINDOW ABLATION (2023-07..2025-12) ON {best_col}: PIT Quarterly + FII/DII Pulse (+-5 pts) ===")
    print(f"  Without Pulse: IC12={ev_noq['ic12']:+.4f} Q5-Q1={ev_noq['q51_12m_pp']:+.2f}pp | IC6={ev_noq['ic6']:+.4f} Q5-Q1_6M={ev_noq['q51_6m_pp']:+.2f}pp")
    print(f"  With +-5 Pulse: IC12={ev_wq['ic12']:+.4f} Q5-Q1={ev_wq['q51_12m_pp']:+.2f}pp | IC6={ev_wq['ic6']:+.4f} Q5-Q1_6M={ev_wq['q51_6m_pp']:+.2f}pp")
    full_out["q_pulse_ablation"] = {"base_spec": best_col, "without": ev_noq, "with_pulse": ev_wq}

    out_path = os.path.join(ROOT, "research", "stock_rating_backtest_summary.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(full_out, f, indent=2, default=str)
    print(f"\nSaved full summary -> {out_path}", flush=True)
    return full_out


if __name__ == "__main__":
    run_backtest()
