"""
Strict Point-in-Time (PIT) Valuation v5.0 Empirical Validation (2016-2026).
===========================================================================
Zero lookahead bias:
  - Uses local NSE adjusted daily prices (`data/nse/prices/*.parquet` via `nse_prices.history`)
  - Uses `fundamentals_annual.csv` (+92d PIT lag) & `fundamentals_quarterly.csv` (+48d/+60d fin, +21d SHP)
  - Computes causal PIT V3-Cycle sector state (`b50`, `b200`, `HARD_EXIT` / `CLEAN_STAGE2`) at every rebalance date
  - Computes causal PIT Sector Capital-Cycle (`CAPITAL_GLUT` vs `NEUTRAL`/`SCARCITY`) at every rebalance date
  - Evaluates TWO temporal splits:
      * Window A1 (Train/Stress): 2016-07 to 2020-12 (includes 2018-20 NBFC & midcap bear market!)
      * Window A2 (Out-of-Sample): 2021-01 to 2025-12 (includes 2021-24 bull + 2024-26 midcap drawdown!)
  - Compares:
      1. Baseline v4.1 Proxy (Naive 5Y Own/Peer Multiple Reversion, unguarded)
      2. Valuation v5.0 (Damodaran ROIC/Excess-Return + Cycle-Aware + Capital-Cycle + Trap Guardrails)
      3. Expectations Gap Signal (`Delivered Growth/ROE - Market-Implied Growth/ROE`)

Outputs: `research/valuation_v5_backtest_summary.json` and console report.
"""
from __future__ import annotations

import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from utils import capital_cycle as CC
from utils import nse_prices as NP
from utils import valuation as VAL


def _load_daily_panel(tickers: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load full 2018-2026 split-adjusted daily close & turnover panel (peer_archive_2018_2024 + live NSE)."""
    from utils import pattern_engine as PE
    parts = []
    arch_p = os.path.join(ROOT, "data", "nse", "peer_archive_2018_2024.parquet")
    if os.path.exists(arch_p):
        da = pd.read_parquet(arch_p)
        da = da.rename(columns={c: c.lower() for c in da.columns})
        parts.append(da)
    dl = PE._load_local_nse_prices(root=ROOT)
    if isinstance(dl, pd.DataFrame) and not dl.empty:
        dl = dl.rename(columns={c: c.lower() for c in dl.columns})
        parts.append(dl)
    if not parts:
        return pd.DataFrame(), pd.DataFrame()
    df_all = pd.concat(parts, ignore_index=True)
    sym_col = "symbol" if "symbol" in df_all.columns else "sym"
    want = {t.replace(".NS", "").upper(): t for t in tickers}
    sub = df_all[df_all[sym_col].isin(want)].copy()
    sub["ticker"] = sub[sym_col].map(want)
    sub["date"] = pd.to_datetime(sub["date"]).dt.tz_localize(None)
    sub["turn_cr"] = (pd.to_numeric(sub["close"], errors="coerce") * pd.to_numeric(sub["volume"], errors="coerce") / 1e7).astype("float32")
    close_df = sub.pivot_table(index="date", columns="ticker", values="close", aggfunc="last").sort_index().astype("float32")
    turn_df = sub.pivot_table(index="date", columns="ticker", values="turn_cr", aggfunc="last").sort_index().astype("float32")
    return close_df, turn_df


def _pit_v3_pulse(close_df: pd.DataFrame, turn_df: pd.DataFrame, gran_map: dict, as_of: pd.Timestamp) -> dict[str, dict]:
    """Causal V3-Cycle sub-industry state strictly <= as_of (with >= Rs 2 Cr liquidity filter!)."""
    sub_c = close_df[close_df.index <= as_of].tail(220)
    sub_t = turn_df[turn_df.index <= as_of].tail(25)
    if len(sub_c) < 200:
        return {}
    last_c = sub_c.iloc[-1]
    ma50 = sub_c.tail(50).mean()
    ma200 = sub_c.tail(200).mean()
    med_turn = sub_t.median()
    liq = med_turn >= 2.0

    by_sec: dict[str, list[tuple[bool, bool]]] = {}
    for t in sub_c.columns:
        if not bool(liq.get(t, False)):
            continue
        g = gran_map.get(t, "")
        if not g:
            continue
        c_v, m50, m200 = last_c.get(t, np.nan), ma50.get(t, np.nan), ma200.get(t, np.nan)
        if not (np.isfinite(c_v) and np.isfinite(m50) and np.isfinite(m200) and m50 > 0 and m200 > 0):
            continue
        by_sec.setdefault(g, []).append((c_v > m50, c_v > m200))

    out = {}
    for g, pairs in by_sec.items():
        if len(pairs) < 3:
            continue
        b50 = float(np.mean([p[0] for p in pairs]) * 100.0)
        b200 = float(np.mean([p[1] for p in pairs]) * 100.0)
        if b50 < 40.0 and b200 < 45.0:
            st = "HARD_EXIT"
        elif b50 < 50.0:
            st = "SOFT_TRIM_50%"
        else:
            st = "CLEAN_STAGE2"
        out[g] = {"v3_state": st, "b50": b50, "b200": b200, "v3_crash_shield": bool(st == "HARD_EXIT" and b200 < 40.0)}
    return out


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 15:
        return np.nan
    rx = pd.Series(x[m]).rank().to_numpy()
    ry = pd.Series(y[m]).rank().to_numpy()
    if rx.std() < 1e-9 or ry.std() < 1e-9:
        return np.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def run_backtest() -> dict:
    print("[backtest] loading fundamentals & NSE daily price panel...", flush=True)
    ctx_base = VAL.load_context(root=ROOT)
    A = ctx_base.annual.copy()
    F = ctx_base.funda.copy()
    gran_map = F["sector_granular"].dropna().astype(str).to_dict() if "sector_granular" in F.columns else {}

    # Annual PIT table pivot per ticker (clean FY rows only)
    a_clean = A[~A["field"].isin(("mcap_cr", "price_scr"))].copy()
    a_clean["period"] = pd.to_datetime(a_clean["period"])
    tickers = sorted(set(a_clean["ticker"]) & set(F.index))
    close_df, turn_df = _load_daily_panel(tickers)
    tickers = [t for t in tickers if t in close_df.columns]
    print(f"[backtest] loaded {len(tickers)} stocks across {close_df.index.min():%Y-%m-%d} -> {close_df.index.max():%Y-%m-%d}", flush=True)

    # Pre-group annual pivots per ticker for fast causal slicing
    ann_piv: dict[str, pd.DataFrame] = {}
    for t, g in a_clean[a_clean["ticker"].isin(tickers)].groupby("ticker", sort=False):
        piv = g.pivot_table(index="period", columns="field", values="value", aggfunc="last").sort_index()
        if "sales" in piv.columns and "np" in piv.columns:
            piv = piv[piv["sales"].notna() | piv["np"].notna()]
        ann_piv[t] = piv

    # Quarterly PIT map (available reliably 2023-2026)
    Q = ctx_base.quarterly.copy()
    q_piv: dict[str, pd.DataFrame] = {}
    if not Q.empty:
        Q["period"] = pd.to_datetime(Q["period"])
        for t, g in Q[Q["ticker"].isin(tickers)].groupby("ticker", sort=False):
            q_piv[t] = g.pivot_table(index="period", columns="field", values="value", aggfunc="last").sort_index()

    # Semi-annual / quarterly rebalance dates: Jul 2016 .. Dec 2025 (252 trading days fwd available!)
    reb_dates = pd.date_range("2016-07-01", "2025-12-01", freq="QS")
    records = []

    for dt in reb_dates:
        # Snap to last trading day <= dt
        idx_le = close_df.index[close_df.index <= dt]
        if len(idx_le) < 220:
            continue
        t_dt = idx_le[-1]
        t_pos = close_df.index.get_loc(t_dt)
        if t_pos + 252 >= len(close_df.index):
            continue
        fwd_px_252 = close_df.iloc[t_pos + 252]
        fwd_min_252 = close_df.iloc[t_pos + 1 : t_pos + 253].min()
        cur_px_s = close_df.iloc[t_pos]
        med_turn_s = turn_df.iloc[max(0, t_pos - 20) : t_pos + 1].median()

        # Causal V3-Cycle & Sector Capital-Cycle strictly <= t_dt
        v3_map = _pit_v3_pulse(close_df, turn_df, gran_map, t_dt)
        cc_map = CC.compute_sector_capital_cycle(a_clean, F, as_of=t_dt)

        # First pass: compute PIT peer multiples & growth per sub-industry strictly <= t_dt
        pit_stats = {}
        sec_pe, sec_pb = {}, {}
        for t in tickers:
            px = float(cur_px_s.get(t, np.nan))
            if not (np.isfinite(px) and px > 0 and float(med_turn_s.get(t, 0.0)) >= 2.0):
                continue
            piv = ann_piv.get(t)
            if piv is None or piv.empty:
                continue
            p_pit = piv[piv.index + pd.Timedelta(days=92) <= t_dt]
            if len(p_pit) < 3 or "np" not in p_pit.columns or "eps" not in p_pit.columns:
                continue
            last = p_pit.iloc[-1]
            np_v = float(last.get("np", np.nan))
            eps_v = float(last.get("eps", np.nan))
            if not (np.isfinite(np_v) and np_v > 0 and np.isfinite(eps_v) and eps_v > 0):
                continue
            sh = np_v / eps_v
            if not (np.isfinite(sh) and sh > 0):
                continue
            gran = gran_map.get(t, "")
            is_bfsi = gran in VAL.BFSI_GRAN
            eq = float(last.get("eq_cap", 0.0)) if pd.notna(last.get("eq_cap")) else 0.0
            res = float(last.get("reserves", np.nan)) if pd.notna(last.get("reserves")) else np.nan
            book = eq + res if np.isfinite(res) else np.nan
            bvps = book / sh if (np.isfinite(book) and book > 0) else np.nan
            pe = px / eps_v
            pb = px / bvps if (np.isfinite(bvps) and bvps > 0) else np.nan
            if is_bfsi and np.isfinite(pb) and 0.2 < pb < 25:
                sec_pb.setdefault(gran, []).append(pb)
            elif not is_bfsi and np.isfinite(pe) and 2.0 < pe < 180:
                sec_pe.setdefault(gran, []).append(pe)
            pit_stats[t] = (p_pit, px, sh, eps_v, bvps, pe, pb, gran, is_bfsi)

        peer_pe_med = {g: float(np.median(v)) for g, v in sec_pe.items() if len(v) >= 3}
        peer_pb_med = {g: float(np.median(v)) for g, v in sec_pb.items() if len(v) >= 3}

        # Second pass: score every liquid stock on Baseline v4.1 vs Valuation v5.0
        for t, (p_pit, px, sh, eps_v, bvps, pe, pb, gran, is_bfsi) in pit_stats.items():
            f_px = float(fwd_px_252.get(t, np.nan))
            f_min = float(fwd_min_252.get(t, np.nan))
            if not (np.isfinite(f_px) and f_px > 0):
                continue
            ret_1y = f_px / px - 1.0
            max_dd_1y = (f_min / px - 1.0) if np.isfinite(f_min) else np.nan

            # Historical 5Y own multiple strictly <= t_dt
            hist_c = close_df[t].iloc[max(0, t_pos - 1260) : t_pos + 1].dropna()
            own_med = np.nan
            if len(hist_c) >= 250:
                # Sample quarterly points
                sample_c = hist_c.iloc[::63]
                lev_s = ((p_pit["eq_cap"].fillna(0) + p_pit["reserves"]) / sh) if is_bfsi else p_pit["eps"]
                lev_s = pd.Series(lev_s.values, index=lev_s.index + pd.Timedelta(days=92)).sort_index()
                lev_at = lev_s.reindex(sample_c.index, method="ffill")
                mm = (sample_c / lev_at)[lev_at > 0].dropna()
                mm = mm[mm < (15.0 if is_bfsi else 150.0)]
                if len(mm) >= 6:
                    own_med = float(mm.median())

            peer_m = peer_pb_med.get(gran, np.nan) if is_bfsi else peer_pe_med.get(gran, np.nan)
            spot_m = pb if is_bfsi else pe
            if not (np.isfinite(spot_m) and spot_m > 0):
                continue

            # Sales & NP 3Y CAGR
            sales_s = p_pit["sales"].dropna() if "sales" in p_pit.columns else pd.Series(dtype=float)
            np_s = p_pit["np"].dropna()
            g3 = (float(sales_s.iloc[-1] / sales_s.iloc[-4]) ** (1/3) - 1.0) if (len(sales_s) >= 4 and sales_s.iloc[-4] > 0 and sales_s.iloc[-1] > 0) else 0.10
            g3 = float(np.clip(g3, -0.05, 0.35))
            g1 = (float(sales_s.iloc[-1] / sales_s.iloc[-2]) - 1.0) if (len(sales_s) >= 2 and sales_s.iloc[-2] > 0 and sales_s.iloc[-1] > 0) else g3

            # --- 1. BASELINE v4.1 PROXY (50/50 Own5Y + Peer, unguarded) ---
            anch_v4 = [x for x in (own_med, peer_m) if np.isfinite(x)]
            if not anch_v4:
                continue
            m_base_v4 = float(np.mean(anch_v4))
            # v4.1 expected 3Y FV / CMP
            if is_bfsi:
                roe_v = float(np.clip(eps_v / bvps, 0.04, 0.30)) if (np.isfinite(bvps) and bvps > 0) else 0.13
                fv_v4 = bvps * ((1.0 + roe_v * 0.85) ** 3) * m_base_v4 / (1.13 ** 3)
            else:
                fv_v4 = eps_v * ((1.0 + g3) ** 3) * m_base_v4 / (1.12 ** 3)
            upside_v4 = fv_v4 / px - 1.0
            v4_buy = upside_v4 >= 0.25

            # --- 2. VALUATION v5.0 (Damodaran ROIC/Excess-Return + V3-Cycle + Capital-Cycle + Trap Guardrails) ---
            v3 = v3_map.get(gran, {})
            v3_st = v3.get("v3_state", "UNKNOWN")
            v3_shield = bool(v3.get("v3_crash_shield", False))
            cc_st = (cc_map.get(gran, {}) or {}).get("cap_cycle_state", "NEUTRAL")

            # Clean operating metrics
            roce_s = p_pit["roce"].dropna() if "roce" in p_pit.columns else pd.Series(dtype=float)
            roce_v = float(roce_s.iloc[-1]) / 100.0 if len(roce_s) else 0.15
            d_roce = float(roce_s.iloc[-1] - roce_s.iloc[-2]) if len(roce_s) >= 2 else 0.0
            fa_s = p_pit["fixed_assets"].dropna() if "fixed_assets" in p_pit.columns else pd.Series(dtype=float)
            cwip_s = p_pit["cwip"].fillna(0.0) if "cwip" in p_pit.columns else pd.Series(0.0, index=p_pit.index)
            cap_g1 = np.nan
            if len(fa_s) >= 2 and fa_s.iloc[-2] > 0:
                gb1 = float(fa_s.iloc[-1]) + float(cwip_s.get(fa_s.index[-1], 0.0))
                gb0 = float(fa_s.iloc[-2]) + float(cwip_s.get(fa_s.index[-2], 0.0))
                if gb0 > 0:
                    cap_g1 = gb1 / gb0 - 1.0
            inv_trap = bool(np.isfinite(cap_g1) and cap_g1 >= 0.25 and d_roce <= -2.0)

            # Quarterly PIT check (if available <= t_dt, Window B 2023-2026)
            q_pat_yoy, q_sales_yoy, fii_dii_2q, hold_1q = np.nan, np.nan, np.nan, np.nan
            qp = q_piv.get(t)
            if qp is not None and not qp.empty:
                qf = qp[qp.index + pd.Timedelta(days=48) <= t_dt]
                if "sales" in qf.columns and len(qf["sales"].dropna()) >= 5:
                    qs = qf["sales"].dropna()
                    if qs.iloc[-5] > 0:
                        q_sales_yoy = float(qs.iloc[-1] / qs.iloc[-5] - 1.0)
                if "np" in qf.columns and len(qf["np"].dropna()) >= 5:
                    qn = qf["np"].dropna()
                    if qn.iloc[-5] > 0:
                        q_pat_yoy = float(qn.iloc[-1] / qn.iloc[-5] - 1.0)
                qsh = qp[qp.index + pd.Timedelta(days=21) <= t_dt]
                if "fii" in qsh.columns and "dii" in qsh.columns:
                    inst = (qsh["fii"].fillna(0) + qsh["dii"].fillna(0)).dropna()
                    if len(inst) >= 3:
                        fii_dii_2q = float(inst.iloc[-1] - inst.iloc[-3])
                if "holders" in qsh.columns and len(qsh["holders"].dropna()) >= 2:
                    hs = qsh["holders"].dropna()
                    if hs.iloc[-2] > 0:
                        hold_1q = float(hs.iloc[-1] / hs.iloc[-2] - 1.0)

            # Recency-weighted growth with deceleration clamp
            g_recent = q_sales_yoy if np.isfinite(q_sales_yoy) else g1
            decel = bool(g3 > 0.12 and g_recent < 0.70 * g3)
            g_v5 = (0.60 * g_recent + 0.40 * g3) if decel else (0.50 * g_recent + 0.50 * g3)
            g_v5 = float(np.clip(g_v5, -0.05, 0.30))

            ke = 0.125 if is_bfsi else 0.118
            if is_bfsi:
                roe_3y = (p_pit["np"] / (p_pit["eq_cap"].fillna(0) + p_pit["reserves"]).replace(0, np.nan)).dropna().clip(-0.10, 0.30)
                roe_sust = float(np.clip(0.55 * (eps_v / bvps) + 0.45 * (roe_3y.tail(3).median() if len(roe_3y) else eps_v / bvps), 0.04, 0.26))
                just_pb = CC.bfsi_terminal_pb(roe_sust, ke, alpha=0.55)
                m_base_v5 = (0.65 * just_pb + 0.35 * peer_m) if np.isfinite(peer_m) else just_pb
                imp_v5 = CC.solve_implied_roe_bfsi(pb, ke, payout=0.15, alpha=0.55)
                exp_gap = (roe_sust - imp_v5) * 100.0 if np.isfinite(imp_v5) else np.nan
            else:
                own_eff = min(own_med, 1.25 * peer_m) if (v3_st == "HARD_EXIT" and np.isfinite(own_med) and np.isfinite(peer_m)) else own_med
                w_o = 0.25 if (v3_st == "HARD_EXIT" and np.isfinite(peer_m)) else 0.50
                anch = [(v_, w_) for v_, w_ in ((own_eff, w_o), (peer_m, 1 - w_o)) if np.isfinite(v_)]
                m_mkt = sum(v_ * w_ for v_, w_ in anch) / sum(w_ for _, w_ in anch)
                just_pe = CC._pv_pe_for_growth(g_v5, ke, max(roce_v, 0.10))
                m_base_v5 = 0.75 * m_mkt + 0.25 * float(np.clip(just_pe, 6.0, 80.0))
                imp_v5 = CC.solve_implied_growth_5y(pe, ke, max(roce_v, 0.10))
                exp_gap = (g_v5 - imp_v5) * 100.0 if np.isfinite(imp_v5) else np.nan

            # Cycle & Capital-Cycle Haircut
            cyc_f = 1.0
            if v3_st == "HARD_EXIT":
                cyc_f *= (0.86 if v3_shield else 0.92)
            elif v3_st == "SOFT_TRIM_50%":
                cyc_f *= 0.95
            elif v3_st == "CLEAN_STAGE2" and g_recent >= 0.15:
                cyc_f *= 1.06
            if cc_st == "CAPITAL_GLUT" or inv_trap:
                cyc_f *= 0.93
            elif cc_st == "CAPITAL_SCARCITY":
                cyc_f *= 1.04
            m_base_v5 *= cyc_f

            if is_bfsi:
                fv_v5 = bvps * ((1.0 + roe_sust * 0.85) ** 3) * m_base_v5 / ((1.0 + ke) ** 3)
            else:
                fv_v5 = eps_v * ((1.0 + g_v5) ** 3) * m_base_v5 / ((1.0 + ke) ** 3)
            upside_v5 = fv_v5 / px - 1.0

            # Trap Guardrails
            trap = False
            if v3_shield:
                trap = True
            if cc_st == "CAPITAL_GLUT" or inv_trap:
                trap = True
            if decel or (np.isfinite(q_pat_yoy) and q_pat_yoy <= 0.0):
                trap = True
            if np.isfinite(fii_dii_2q) and fii_dii_2q <= -1.0 and np.isfinite(hold_1q) and hold_1q >= 0.12:
                trap = True

            v5_buy = (upside_v5 >= 0.20) and (not trap)

            records.append({
                "date": t_dt,
                "half": "2016-2020" if t_dt.year <= 2020 else "2021-2025",
                "qtr_era": t_dt.year >= 2023,
                "ticker": t,
                "is_bfsi": is_bfsi,
                "v3_state": v3_st,
                "cc_state": cc_st,
                "upside_v4": upside_v4,
                "upside_v5": upside_v5,
                "exp_gap": exp_gap,
                "v4_buy": v4_buy,
                "v5_buy": v5_buy,
                "trap": trap,
                "ret_1y": ret_1y,
                "max_dd_1y": max_dd_1y,
            })

    res_df = pd.DataFrame(records)
    print(f"[backtest] evaluated {len(res_df):,} stock-quarters across {res_df['date'].nunique()} rebalance dates", flush=True)

    # Compute Excess 1Y Return vs cross-sectional median per date
    res_df["med_ret"] = res_df.groupby("date")["ret_1y"].transform("median")
    res_df["ex_1y"] = res_df["ret_1y"] - res_df["med_ret"]

    def _summarize(sub: pd.DataFrame, label: str) -> dict:
        if sub.empty:
            return {}
        # Quintile spreads per date -> average across dates
        q4_sp, q5_sp, eg_ic = [], [], []
        for _, g in sub.groupby("date"):
            if len(g) < 30:
                continue
            q4 = pd.qcut(g["upside_v4"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
            q5 = pd.qcut(g["upside_v5"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
            q4_sp.append(float(g.loc[q4 == 5, "ret_1y"].mean() - g.loc[q4 == 1, "ret_1y"].mean()))
            q5_sp.append(float(g.loc[q5 == 5, "ret_1y"].mean() - g.loc[q5 == 1, "ret_1y"].mean()))
            eg_ic.append(_spearman(g["exp_gap"].to_numpy(), g["ex_1y"].to_numpy()))

        b4 = sub[sub["v4_buy"]]
        b5 = sub[sub["v5_buy"]]
        traps_caught = sub[sub["v4_buy"] & sub["trap"]]
        return {
            "window": label,
            "n_obs": int(len(sub)),
            "v4_Q1_minus_Q5_1y_pct": round(float(np.nanmean(q4_sp)) * 100, 2) if q4_sp else np.nan,
            "v5_Q1_minus_Q5_1y_pct": round(float(np.nanmean(q5_sp)) * 100, 2) if q5_sp else np.nan,
            "spread_lift_pp": round((float(np.nanmean(q5_sp)) - float(np.nanmean(q4_sp))) * 100, 2) if (q4_sp and q5_sp) else np.nan,
            "exp_gap_rank_ic": round(float(np.nanmean(eg_ic)), 4) if eg_ic else np.nan,
            "v4_buy_n": int(len(b4)),
            "v4_buy_med_1y_pct": round(float(b4["ret_1y"].median()) * 100, 2) if len(b4) else np.nan,
            "v4_buy_p25_1y_pct": round(float(b4["ret_1y"].quantile(0.25)) * 100, 2) if len(b4) else np.nan,
            "v4_buy_crash30_rate_pct": round(float((b4["max_dd_1y"] <= -0.30).mean()) * 100, 1) if len(b4) else np.nan,
            "v5_buy_n": int(len(b5)),
            "v5_buy_med_1y_pct": round(float(b5["ret_1y"].median()) * 100, 2) if len(b5) else np.nan,
            "v5_buy_p25_1y_pct": round(float(b5["ret_1y"].quantile(0.25)) * 100, 2) if len(b5) else np.nan,
            "v5_buy_crash30_rate_pct": round(float((b5["max_dd_1y"] <= -0.30).mean()) * 100, 1) if len(b5) else np.nan,
            "traps_blocked_n": int(len(traps_caught)),
            "traps_blocked_med_1y_pct": round(float(traps_caught["ret_1y"].median()) * 100, 2) if len(traps_caught) else np.nan,
            "traps_blocked_crash30_pct": round(float((traps_caught["max_dd_1y"] <= -0.30).mean()) * 100, 1) if len(traps_caught) else np.nan,
        }

    summary = {
        "full_2016_2025": _summarize(res_df, "Full 2016-2025"),
        "train_2016_2020": _summarize(res_df[res_df["half"] == "2016-2020"], "Stress/Train 2016-2020"),
        "oos_2021_2025": _summarize(res_df[res_df["half"] == "2021-2025"], "Out-of-Sample 2021-2025"),
        "qtr_flow_2023_2025": _summarize(res_df[res_df["qtr_era"]], "PIT Qtr+Flows 2023-2025"),
        "bfsi_only_2016_2025": _summarize(res_df[res_df["is_bfsi"]], "BFSI Lenders 2016-2025"),
    }
    out_path = os.path.join(ROOT, "research", "valuation_v5_backtest_summary.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print("\n=== VALUATION v5.0 STRICT PIT BACKTEST SUMMARY ===")
    print(pd.DataFrame(summary).T.to_string())
    return summary


if __name__ == "__main__":
    run_backtest()
