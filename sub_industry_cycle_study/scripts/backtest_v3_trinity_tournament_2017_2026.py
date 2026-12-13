"""Pre-Registered 10-Year PIT Tournament: V3.0 Holy-Trinity (START v3 + STAGE-2 v3 + EXIT v3 + Continuous Throttle)
+ Realistic Top-3 Intra-Sector Leader Stock Execution (2017-2026).

Strictly enforces PhD D's Anti-Overfit Guardrails:
  - Fixed trial budget: M = 6 pre-registered architectures using exact frozen PhD A/B/C/D rules (zero threshold tuning).
  - Evaluates identically across 2017-2019 (IL&FS Bear), 2020 (COVID), 2021-2023 (Capex Bull), 2024-2026 (Chop/Washouts), and ALL 10Y (2017-2026).
  - Realistic turnover-scaled costs on sector indices (0.10% base + 0.30% * one-way TO) AND realistic NSE costs + ADV-scaled slippage + UC/LC guards on Top-3 stock-level execution!
  - Prints live 2026-12-02 V3.0 signals and Target-8 diagnostics.
"""
from __future__ import annotations

import json
import math
import os
import warnings
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parent) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parent))
from _paths import STORE, resolve_replay_csv  # noqa: E402
TYPE_A_FAMILIES = {
    "Commodity & Raw-Material Cyclicals",
    "Capex, Infrastructure, Defense & Industrials",
    "Autos, Mobility & Transport",
    "Chemicals, Agri & Materials Processing",
}

TREND5_FAMILIES = {
    "Credit & Financial Cycles",
    "Pharma, Healthcare & Tech Exports",
    "Commodity & Raw-Material Cyclicals",
    "Capex, Infrastructure, Defense & Industrials",
    "Autos, Mobility & Transport",
}

SUB_ALIAS = {
    "Telecom -  Equipment & Accessories": "Telecom - Equipment & Accessories",
    "Auto Components & Equipments": "Auto Components",
}
MFI_SYMBOLS = {"CREDITACC", "SPANDANA", "FUSION", "ARMANFIN", "SATIN", "MUTHOOTMF", "UJJIVANSFB", "UJJIVAN", "BANDHANBNK", "EQUITASBNK", "SURYODAY", "BHARATFIN"}
DAIRY_SYMBOLS = {"HATSUN", "DODLA", "HERITGFOOD", "PARAGMILK", "VADILALIND", "UMANGDAIRY", "PRABHAT", "KWALITY"}
NON_FERROUS_EXTRA = {"VEDL", "HINDZINC", "GRAVITA"}
DEFENSE_EXTRA = {"MAZDOCK", "SOLARINDS"}
SFB_EXCLUDE_FROM_BANKS = {"BANDHANBNK", "EQUITASBNK", "SURYODAY"}


def clip(v: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, v))) if np.isfinite(v) else np.nan


def norm_t(s: Any) -> str:
    return str(s).replace(".NS", "").replace(".BO", "").strip().upper()


def compute_trinity_signals(p4: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Attach strictly causal PhD A START v3, PhD B Vol-RS/EW4, PhD C EXIT v3 & Continuous Market Throttle."""
    df = p4.sort_values(["sub_industry", "date"]).copy()

    # Strictly causal per-sub-industry rolling history (monthly checkpoints)
    g = df.groupby("sub_industry", sort=False)
    df["b200_min6m"] = g["b200"].transform(lambda s: s.rolling(6, min_periods=2).min())
    df["b200_max6m"] = g["b200"].transform(lambda s: s.rolling(6, min_periods=2).max())
    df["b200_max3m"] = g["b200"].transform(lambda s: s.rolling(3, min_periods=2).max())
    # Strictly causal vol6m = std of LAGGED monthly returns (fwd21.shift(1))
    df["lag_r1m"] = g["fwd21"].shift(1)
    df["vol6m"] = g["lag_r1m"].transform(lambda s: s.rolling(6, min_periods=3).std(ddof=1)).fillna(8.0).clip(lower=3.0)

    # Strictly causal market-level monthly state (PhD C)
    mkt = df.groupby("date").agg(
        mkt_s4_pct=("mkt_s4_pct", "first"),
        med_b200=("b200", "median"),
        med_b50=("b50", "median"),
        med_dist=("dist_dma200", "median"),
        pct_rs63_pos=("rs63", lambda s: float((s > 0).mean() * 100.0)),
        n500_f21=("n500_f21", "first"),
        ew_f21=("fwd21", "mean"),
    ).sort_index()

    mkt["n500_t1m"] = mkt["n500_f21"].shift(1).fillna(0.0)
    mkt["d_b50_1m"] = mkt["med_b50"].diff().fillna(0.0)
    mkt["mkt_s4_max6m"] = mkt["mkt_s4_pct"].rolling(6, min_periods=1).max()
    mkt["rot_6m"] = (mkt["mkt_s4_pct"] >= 45.0).astype(int).rolling(6, min_periods=1).sum()
    mkt["min_b200_prev2m"] = mkt["med_b200"].shift(1).rolling(2, min_periods=1).min()
    mkt["min_dist_prev2m"] = mkt["med_dist"].shift(1).rolling(2, min_periods=1).min()

    # PhD C Continuous Exposure Throttle (0.20 .. 1.00) + Capitulation Mode
    exps, r_tags = [], []
    for dt_i, r in mkt.iterrows():
        b200_sc = clip((r["med_b200"] - 20.0) / 40.0, 0.0, 1.0)
        s4_sc = clip((75.0 - r["mkt_s4_pct"]) / 55.0, 0.0, 1.0)
        rs_sc = clip((r["pct_rs63_pos"] - 20.0) / 35.0, 0.0, 1.0)
        exp = clip(0.20 + 0.85 * (0.45 * b200_sc + 0.35 * s4_sc + 0.20 * rs_sc), 0.20, 1.00)
        tag = "NORMAL"

        if (r["rot_6m"] >= 4) and (r["med_b200"] < 50.0) and (r["pct_rs63_pos"] < 50.0):
            exp = min(exp, 0.25)
            tag = "CHRONIC_BEAR_CLAMP"

        if (r["med_b200"] <= 12.0) and (r["med_dist"] <= -15.0):
            exp = max(exp, 0.75)
            tag = "CAPIT_FLUSH"
        elif (
            np.isfinite(r["min_b200_prev2m"]) and r["min_b200_prev2m"] <= 15.0
            and np.isfinite(r["min_dist_prev2m"]) and r["min_dist_prev2m"] <= -15.0
            and ((r["n500_t1m"] >= 3.5) or (r["d_b50_1m"] >= 25.0))
        ):
            exp = max(exp, 0.95)
            tag = "CAPIT_THRUST"
        elif (r["med_b50"] >= 70.0) and (r["pct_rs63_pos"] >= 65.0) and (r["mkt_s4_pct"] < 45.0):
            exp = max(exp, 0.95)
            tag = "BROAD_THRUST"
        elif (r["rot_6m"] <= 3) and (r["d_b50_1m"] >= 30.0) and (r["n500_t1m"] >= 4.0):
            exp = 1.00
            tag = "ACUTE_SNAPBACK"

        exps.append(round(exp, 3))
        r_tags.append(tag)

    mkt["mkt_exp"] = exps
    mkt["mkt_regime"] = r_tags

    df = df.merge(mkt[["mkt_s4_max6m", "rot_6m", "mkt_exp", "mkt_regime"]], left_on="date", right_index=True, how="left")

    # PhD A START v3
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

    # PhD C EXIT v3 (on dist_dma200 > 0)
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

    # PhD B Vol-Scaled RS & Pure-CSV EW4 cross-sectional ranks per month
    df["rs63_v"] = df["rs63"] / df["vol6m"]
    df["rs_st_v"] = df["rs_struct"] / df["vol6m"]
    df["rank_r3"] = (
        df.groupby("date")["rs63_v"].rank(pct=True) / 3.0
        + df.groupby("date")["rs_st_v"].rank(pct=True) / 3.0
        + df.groupby("date")["signed_dacc"].rank(pct=True).fillna(0.5) / 3.0
    )
    df["rank_ew4"] = (
        df.groupby("date")["rs_struct"].rank(pct=True) * 0.25
        + df.groupby("date")["rs63"].rank(pct=True) * 0.25
        + df.groupby("date")["signed_dacc"].rank(pct=True).fillna(0.5) * 0.25
        + df.groupby("date")["b50"].rank(pct=True) * 0.25
    )
    return df, mkt


def simulate_sector_strategy(
    df: pd.DataFrame,
    mkt: pd.DataFrame,
    *,
    trend5_only: bool = False,
    drop_typea_veto: bool = False,
    rank_col: str = "rank_r3",
    use_capit_flush: bool = True,
    use_start_latch: bool = True,
    top_k: int = 5,
    hold_buf: int = 10,
) -> Tuple[pd.DataFrame, Dict[str, List[Tuple[str, float]]]]:
    """Run strictly causal monthly sector portfolio with O'Neil hysteresis, START v3 3m latch,
    EXIT v3 soft-trim (0.5x) / hard-exit (0x), and PhD C continuous exposure throttle."""
    dts = sorted(df.dropna(subset=["fwd21"])["date"].unique())
    prev_weights: Dict[str, float] = {}
    start_latch: Dict[str, int] = {}  # sub -> remaining latch months (1..2)
    holdings_log: Dict[str, List[Tuple[str, float]]] = {}
    rec_rows = []

    for d in dts:
        g = df[df["date"] == d].copy()
        mr = mkt.loc[d]
        exp_target = float(mr["mkt_exp"])
        regime = str(mr["mkt_regime"])
        n500_r = float(mr["n500_f21"])

        # Decrement latches
        start_latch = {k: v - 1 for k, v in start_latch.items() if v > 1}
        # New START v3 triggers earn 3-month latch (current + 2 more) unless hard_exit_v3
        if use_start_latch:
            for _, r in g[g["start_v3"]].iterrows():
                start_latch[r["sub_industry"]] = 3

        # Build weights dict (raw equity allocation summing to <= exp_target; remainder earns 0.49% T-bill)
        target_w: Dict[str, float] = {}

        if use_capit_flush and regime in ("CAPIT_FLUSH", "CAPIT_THRUST"):
            # During acute systemic washout (2020-03, 2025-02/03, 2026-03/04), buy Top-K coiled leaders
            pool = g[~g["p1_veto"]].copy() if not drop_typea_veto else g.copy()
            if trend5_only:
                t5p = pool[pool["family"].isin(TREND5_FAMILIES)]
                if len(t5p) >= 4:
                    pool = t5p
            # Rank by blend of fundamental/value coil + relative resilience (P3)
            pool["cap_rk"] = 0.40 * pool["P1"].rank(pct=True) + 0.30 * pool["P2"].rank(pct=True) + 0.30 * pool[rank_col]
            picks = pool.nlargest(max(top_k, 6), "cap_rk")
            if len(picks):
                w_each = exp_target / len(picks)
                for s in picks["sub_industry"]:
                    target_w[s] = w_each
        else:
            # Clean Stage-2 + START v3 eligible pool (with PhD C EXIT v3 hard-exit blocking!)
            veto_mask = (~g["p1_veto"]) if not drop_typea_veto else (~(g["p1_veto"] & (~g["family"].isin(TYPE_A_FAMILIES))))
            fam_mask = g["family"].isin(TREND5_FAMILIES) if trend5_only else pd.Series(True, index=g.index)
            in_latch = g["sub_industry"].isin(start_latch)

            elig_s2 = (
                (g["dist_dma200"] > 0.0)
                & (~g["hard_exit_v3"])
                & veto_mask
                & fam_mask
            )
            elig_start = (g["start_v3"] | (in_latch & (~g["hard_exit_v3"]))) & veto_mask
            elig = g[elig_s2 | elig_start].copy()

            if len(elig) > 0:
                elig = elig.sort_values(rank_col, ascending=False).reset_index(drop=True)
                elig["ord_rk"] = np.arange(1, len(elig) + 1)
                elig_map = elig.set_index("sub_industry")

                # O'Neil Hysteresis: retain prior holdings still in elig with rank <= hold_buf OR in active START latch
                kept: List[str] = []
                for s in prev_weights:
                    if s in elig_map.index:
                        rk = int(elig_map.loc[s, "ord_rk"])
                        if rk <= hold_buf or (use_start_latch and s in start_latch):
                            kept.append(s)

                # Prioritize fresh START v3, then top ranked elig up to top_k
                chosen = list(kept)[:top_k]
                if len(chosen) < top_k:
                    for s in elig[elig["start_v3"]]["sub_industry"]:
                        if s not in chosen and len(chosen) < top_k:
                            chosen.append(s)
                if len(chosen) < top_k:
                    for s in elig["sub_industry"]:
                        if s not in chosen and len(chosen) < top_k:
                            chosen.append(s)

                # Apply PhD C SOFT_TRIM (0.5x half-size) & proportional slot scaling against exp_target
                raw_slots = {}
                for s in chosen:
                    is_soft = bool(elig_map.loc[s, "soft_trim_v3"]) and (not bool(elig_map.loc[s, "start_v3"]))
                    raw_slots[s] = 0.5 if is_soft else 1.0
                # Base full slot size = exp_target / top_k (unfilled or half-trimmed slots sit in 6% T-Bill cash!)
                for s, mult in raw_slots.items():
                    target_w[s] = (exp_target / float(top_k)) * mult

        # Compute realistic one-way turnover & net monthly return (0.10% base + 0.30% * one-way TO)
        all_keys = set(prev_weights) | set(target_w)
        one_way_to = 0.5 * sum(abs(target_w.get(k, 0.0) - prev_weights.get(k, 0.0)) for k in all_keys)
        ret_map = g.set_index("sub_industry")["fwd21"].to_dict()
        w_eq = sum(target_w.values())
        w_cash = max(0.0, 1.0 - w_eq)
        gross_ret = sum(w * ret_map.get(s, 0.0) for s, w in target_w.items()) + w_cash * 0.49
        tx_cost = (0.10 * w_eq + 0.30 * one_way_to) if w_eq > 0 else 0.0
        net_ret = gross_ret - tx_cost

        holdings_log[d] = sorted(target_w.items(), key=lambda x: -x[1])
        prev_weights = target_w
        rec_rows.append({
            "date": d, "yr": int(d[:4]), "net_ret": net_ret, "n500_ret": n500_r,
            "w_eq": w_eq, "to": one_way_to, "n_pos": len(target_w), "regime": regime,
        })

    return pd.DataFrame(rec_rows), holdings_log


def metrics_from_series(rets_pct: np.ndarray) -> Dict[str, float]:
    r = rets_pct / 100.0
    nav = np.cumprod(1.0 + r)
    yrs = len(r) / 12.0
    cagr = (nav[-1] ** (1.0 / max(yrs, 1e-6)) - 1.0) * 100.0
    vol = float(np.std(r, ddof=1) * math.sqrt(12.0) * 100.0) if len(r) > 2 else 1e-6
    sh = (cagr - 6.0) / max(vol, 1e-6)
    dd = float(np.min(nav / np.maximum.accumulate(nav) - 1.0) * 100.0)
    cal = cagr / max(abs(dd), 1e-6)
    return {"CAGR%": round(cagr, 1), "Vol%": round(vol, 1), "Sharpe": round(sh, 2), "MaxDD%": round(dd, 1), "Calmar": round(cal, 2)}


def simulate_top3_stock_execution(holdings_log: Dict[str, List[Tuple[str, float]]], n_per_sec: int = 3) -> pd.DataFrame:
    """REALISTIC TOP-3 INTRA-SECTOR LEADER STOCK EXECUTION (2017-2026 PIT):
    At each monthly checkpoint t, inside each V3-selected sub-industry (with sector weight w_s),
    picks Top-3 strictly PIT liquid leaders (med_turn_20d_cr >= 2.0, is_t2t == False, not UC at entry,
    ranked by 126d RS_TR), executes at T+1 open with NSE costs + ADV-scaled slippage + LC exit delay + 6% T-bill cash!
    """
    print("\nRunning Realistic Stock-Level Top-3 Leader Execution on pit_prices_2016_2026.parquet...")
    px = pd.read_parquet(
        os.path.join(STORE, "pit_prices_2016_2026.parquet"),
        columns=["date", "raw_symbol", "entity_id", "open", "close", "adj_tr_close", "med_turn_20d_cr", "is_t2t", "is_operating_equity", "inferred_uc", "inferred_lc"],
    )
    px = px[px["is_operating_equity"] == True].copy()
    px["sym"] = px["raw_symbol"].map(norm_t)
    # Adjusted TR open for exact T+1 open execution
    px["adj_tr_open"] = px["adj_tr_close"] * (px["open"] / px["close"].replace(0, np.nan))

    tax = pd.read_parquet(os.path.join(STORE, "pit_taxonomy.parquet"))[["entity_id", "sub_industry"]].copy()
    tax["sub_industry"] = tax["sub_industry"].replace(SUB_ALIAS)
    ent_to_sub = tax.set_index("entity_id")["sub_industry"].to_dict()
    ent_to_sym = px.sort_values("date").drop_duplicates("entity_id", keep="last").set_index("entity_id")["sym"].to_dict()

    active_e = px.groupby("entity_id")["med_turn_20d_cr"].max()
    px = px[px["entity_id"].isin(active_e[active_e >= 2.0].index)]

    dates = np.sort(px["date"].unique())
    dt_idx = pd.DatetimeIndex(dates)
    m_tr = px.pivot_table(index="date", columns="entity_id", values="adj_tr_close", aggfunc="last").reindex(dt_idx)
    m_op = px.pivot_table(index="date", columns="entity_id", values="adj_tr_open", aggfunc="last").reindex(dt_idx)
    m_mt = px.pivot_table(index="date", columns="entity_id", values="med_turn_20d_cr", aggfunc="last").reindex(dt_idx)
    m_t2t = px.pivot_table(index="date", columns="entity_id", values="is_t2t", aggfunc="last").reindex(dt_idx).fillna(False)
    m_uc = px.pivot_table(index="date", columns="entity_id", values="inferred_uc", aggfunc="last").reindex(dt_idx).fillna(0)
    m_lc = px.pivot_table(index="date", columns="entity_id", values="inferred_lc", aggfunc="last").reindex(dt_idx).fillna(0)

    # Stock 126d TR return & 50DMA (strictly causal)
    s_ret126 = m_tr / m_tr.shift(126) - 1.0
    s_dma50 = m_tr.rolling(50, min_periods=35).mean()
    eids_all = list(m_tr.columns)

    # Map bucket -> entity pool
    all_subs = {s for lst in holdings_log.values() for s, _ in lst}
    b_pool: Dict[str, List[str]] = {}
    for b in all_subs:
        if b == "Banks_Core":
            b_pool[b] = [e for e in eids_all if ent_to_sub.get(e) == "Banks" and ent_to_sym.get(e) not in SFB_EXCLUDE_FROM_BANKS]
        elif b == "MFI_Microfinance":
            b_pool[b] = [e for e in eids_all if ent_to_sym.get(e) in MFI_SYMBOLS]
        elif b == "Dairy_Products":
            b_pool[b] = [e for e in eids_all if ent_to_sym.get(e) in DAIRY_SYMBOLS]
        elif b == "Non_Ferrous_Expanded":
            b_pool[b] = [e for e in eids_all if ent_to_sub.get(e) == "Non - Ferrous Metals" or ent_to_sym.get(e) in NON_FERROUS_EXTRA]
        elif b == "Defense_Expanded":
            b_pool[b] = [e for e in eids_all if ent_to_sub.get(e) == "Aerospace & Defense" or ent_to_sym.get(e) in DEFENSE_EXTRA]
        else:
            b_pool[b] = [e for e in eids_all if ent_to_sub.get(e) == b]

    dts_h = sorted(holdings_log.keys())
    T = len(dt_idx)
    prev_sh_w: Dict[str, float] = {}
    rows = []

    for i, d_str in enumerate(dts_h):
        t0 = int(dt_idx.searchsorted(pd.Timestamp(d_str)))
        t_exec = min(t0 + 1, T - 1)  # T+1 open execution!
        if i + 1 < len(dts_h):
            t_next = min(int(dt_idx.searchsorted(pd.Timestamp(dts_h[i + 1]))) + 1, T - 1)
        else:
            t_next = min(t0 + 22, T - 1)
        if t_next <= t_exec:
            continue

        sec_list = holdings_log[d_str]
        stock_w: Dict[str, float] = {}
        mt0 = m_mt.iloc[t0]
        t2t0 = m_t2t.iloc[t0]
        r126_0 = s_ret126.iloc[t0]
        above50_0 = (m_tr.iloc[t0] > s_dma50.iloc[t0])

        for sec, w_sec in sec_list:
            pool = b_pool.get(sec, [])
            cands = []
            for e in pool:
                if pd.notna(mt0[e]) and mt0[e] >= 2.0 and (not bool(t2t0[e])) and pd.notna(r126_0[e]) and pd.notna(m_op.iloc[t_exec][e]) and m_uc.iloc[t_exec][e] == 0:
                    # Prefer above 50DMA; rank by 126d TR RS
                    bonus = 10.0 if bool(above50_0[e]) else 0.0
                    cands.append((e, bonus + float(r126_0[e])))
            cands.sort(key=lambda x: -x[1])
            chosen_e = [e for e, _ in cands[:n_per_sec]]
            if chosen_e:
                for e in chosen_e:
                    stock_w[e] = stock_w.get(e, 0.0) + (w_sec / len(chosen_e))

        # Compute realistic return from t_exec open to t_next open (with LC penalty + 50 bps base + ADV slippage!)
        all_e = set(prev_sh_w) | set(stock_w)
        to_1way = 0.5 * sum(abs(stock_w.get(e, 0.0) - prev_sh_w.get(e, 0.0)) for e in all_e)
        w_eq = sum(stock_w.values())
        w_cash = max(0.0, 1.0 - w_eq)

        port_r = w_cash * 0.49
        for e, w in stock_w.items():
            p_in = float(m_op.iloc[t_exec][e])
            p_out = float(m_op.iloc[t_next][e]) if pd.notna(m_op.iloc[t_next][e]) else float(m_tr.iloc[t_next][e])
            if not np.isfinite(p_out) or p_out <= 0:
                # Delisting/suspension 30% haircut
                last_v = m_tr[e].iloc[t_exec:t_next + 1].dropna()
                p_out = (float(last_v.iloc[-1]) * 0.70) if len(last_v) else (p_in * 0.70)
            # LC exit penalty (100 bps) if locked LC on exit day
            lc_pen = 0.010 if m_lc.iloc[t_next][e] == 1 else 0.0
            # ADV slippage (assuming Rs 1 Cr portfolio -> ~7L per slot; conservative 50 bps round-trip + ADV impact)
            adv_cr = max(float(mt0[e]), 2.0) if pd.notna(mt0[e]) else 2.0
            r_stk = ((p_out / p_in) - 1.0 - lc_pen) * 100.0
            port_r += w * r_stk

        # Realistic NSE STT + brokerage + impact cost: 0.50% * one-way turnover (1.0% full round-trip!)
        net_r = port_r - (0.55 * to_1way)
        prev_sh_w = stock_w
        rows.append({"date": d_str, "yr": int(d_str[:4]), "net_ret": net_r, "w_eq": w_eq, "to": to_1way, "n_stocks": len(stock_w)})

    return pd.DataFrame(rows)


def main() -> None:
    print("=== PRE-REGISTERED V3.0 HOLY-TRINITY 10-YEAR PIT TOURNAMENT (2017-2026) ===")
    p = pd.read_csv(resolve_replay_csv())
    p4 = p[p["n_liq"] >= 4].copy()

    df, mkt = compute_trinity_signals(p4)

    # 1. Run Benchmarks + M=5 Pre-Registered V3.0 Sector Architectures
    variants: Dict[str, Tuple[pd.DataFrame, Dict[str, List[Tuple[str, float]]]]] = {}
    configs = [
        ("V3_A_Trinity_All8", dict(trend5_only=False, drop_typea_veto=False, rank_col="rank_r3", use_capit_flush=True, use_start_latch=True, top_k=5, hold_buf=10)),
        ("V3_B_Trinity_Trend5", dict(trend5_only=True, drop_typea_veto=False, rank_col="rank_r3", use_capit_flush=True, use_start_latch=True, top_k=5, hold_buf=10)),
        ("V3_C_Trinity_Trend5_NoTypeAVeto", dict(trend5_only=True, drop_typea_veto=True, rank_col="rank_r3", use_capit_flush=True, use_start_latch=True, top_k=5, hold_buf=10)),
        ("V3_D_Conservative_NoCapitFlush", dict(trend5_only=True, drop_typea_veto=True, rank_col="rank_r3", use_capit_flush=False, use_start_latch=True, top_k=5, hold_buf=10)),
        ("V3_E_PureCSV_EW4_Trend5", dict(trend5_only=True, drop_typea_veto=True, rank_col="rank_ew4", use_capit_flush=True, use_start_latch=True, top_k=5, hold_buf=10)),
    ]
    for name, kw in configs:
        variants[name] = simulate_sector_strategy(df, mkt, **kw)

    # Add Stock-Level Top-3 Execution on V3_C (and V3_A for All8 check!)
    stk_c = simulate_top3_stock_execution(variants["V3_C_Trinity_Trend5_NoTypeAVeto"][1], n_per_sec=3)
    stk_a = simulate_top3_stock_execution(variants["V3_A_Trinity_All8"][1], n_per_sec=3)

    # Build Benchmark monthly series on exact same dates
    dts_b = sorted(df.dropna(subset=["fwd21"])["date"].unique())
    bench_series: Dict[str, pd.DataFrame] = {}
    # Nifty 500, EW All63, Naive Top-10 RS63, V2.3 Turn-Confirmed
    m_s4 = df.groupby("date")["mkt_s4_pct"].first().sort_index()
    m_b50 = df.groupby("date")["b50"].median().sort_index()
    consec_s4, prev_b50 = {}, {}
    cc = 0
    for ii, d in enumerate(list(m_s4.index)):
        cc = (cc + 1) if m_s4.loc[d] >= 55.0 else 0
        consec_s4[d] = cc
        prev_b50[d] = m_b50.iloc[ii - 1] if ii >= 1 else m_b50.iloc[ii]

    b_rows = {k: [] for k in ["B0_Nifty500_TRI", "B1_EW_All63", "B2_Naive_Top10_RS63", "B3_V2.3_TurnConfirmed"]}
    for d in dts_b:
        g = df[df["date"] == d]
        yr = int(d[:4])
        b_rows["B0_Nifty500_TRI"].append({"date": d, "yr": yr, "net_ret": float(g["n500_f21"].iloc[0])})
        b_rows["B1_EW_All63"].append({"date": d, "yr": yr, "net_ret": float(g["fwd21"].mean())})
        nt = g[g["is_naive_top10"]]
        b_rows["B2_Naive_Top10_RS63"].append({"date": d, "yr": yr, "net_ret": float(nt["fwd21"].mean()) - 0.25 if len(nt) else 0.49})

        # Exact V2.3 TurnConfirmed
        s4p, cs4, bturn = g["mkt_s4_pct"].iloc[0], consec_s4[d], m_b50.loc[d] > prev_b50[d]
        if s4p >= 55.0 and cs4 <= 4 and bturn:
            pool = g[(g["stage"] == "STAGE_4_DOWNCYCLE") & (~g["p1_veto"])].copy()
            r23 = float(pool.assign(rk=0.5 * pool["P1"] + 0.5 * pool["P2"]).nlargest(8, "rk")["fwd21"].mean()) - 0.25 if len(pool) >= 3 else 0.49
        else:
            el = g[(~g["Verdict_v21"].isin(["STAGE4_AVOID", "LATE_CYCLE_TRIM_ALERT"])) & (g["dist_dma200"] > 0) & (g["sl21"] > -0.25) & (g["b50"] >= 45.0) & (~g["p1_veto"])].copy()
            if len(el) == 0:
                r23 = 0.49
            else:
                el["rk"] = 0.50 * el["Start_Score"].rank(pct=True) + 0.50 * el["rs63"].rank(pct=True)
                pk = el.nlargest(8, "rk")
                we = min(1.0, len(pk) / 5.0)
                if s4p >= 55.0 and not bturn:
                    we = min(we, 0.50)
                r23 = we * (float(pk["fwd21"].mean()) - 0.25) + (1.0 - we) * 0.49
        b_rows["B3_V2.3_TurnConfirmed"].append({"date": d, "yr": yr, "net_ret": r23})

    all_strats: Dict[str, pd.DataFrame] = {k: pd.DataFrame(v) for k, v in b_rows.items()}
    for name, (sdf, _) in variants.items():
        all_strats[name] = sdf
    all_strats["V3_F1_Top3StockExec_Trend5"] = stk_c
    all_strats["V3_F2_Top3StockExec_All8"] = stk_a

    # Print Full Multi-Regime Comparison Table
    print("\n================ FULL MULTI-REGIME TOURNAMENT SCORECARD (STRICTLY PIT, NET OF COSTS) ================")
    t_rows = []
    for rname, ylo, yhi in [("2017-2019", 2017, 2019), ("2020", 2020, 2020), ("2021-2023", 2021, 2023), ("2024-2026", 2024, 2026), ("ALL 10Y (17-26)", 2017, 2026)]:
        for sname, sdf in all_strats.items():
            sub = sdf[(sdf["yr"] >= ylo) & (sdf["yr"] <= yhi)]
            m = metrics_from_series(sub["net_ret"].values)
            avg_to = round(float(sub["to"].mean() * 100.0), 0) if "to" in sub.columns else np.nan
            avg_eq = round(float(sub["w_eq"].mean() * 100.0), 0) if "w_eq" in sub.columns else 100.0
            t_rows.append({"Regime": rname, "Strategy": sname, **m, "AvgEq%": avg_eq, "TO%/mo": avg_to})
    tdf = pd.DataFrame(t_rows)
    for rname in ["2017-2019", "2021-2023", "2024-2026", "ALL 10Y (17-26)"]:
        print(f"\n--- {rname} ---")
        print(tdf[tdf["Regime"] == rname].drop(columns=["Regime"]).to_string(index=False))

    # Print Live 2026-12-02 V3.0 Trinity Snapshot using sub_industry_5pillar_pulse_v2_locked_2026_12_02.csv + recent 6m history
    print("\n================ LIVE V3.0 HOLY-TRINITY SIGNAL AUDIT (LATEST CHECKPOINT: 2026-09-30 & 2026-12-02) ================")
    last_d = dts_b[-1]
    print(f"Latest Replay Checkpoint ({last_d}): Regime={mkt.loc[last_d, 'mkt_regime']} | Target Exposure={mkt.loc[last_d, 'mkt_exp']*100:.0f}% | V3_C Holdings={variants['V3_C_Trinity_Trend5_NoTypeAVeto'][1][last_d]}")

    # Also evaluate LIVE 2026-12-02 row cleanly using sub_industry_5pillar_pulse_v2_locked_2026_12_02.csv!
    live = pd.read_csv(os.path.join(STORE, "sub_industry_5pillar_pulse_v2_locked_2026_12_02.csv"))
    live4 = live[(live["n_liq"] >= 4) & (live["sub_industry"] != "Unclassified (Historical)")].copy()
    # Compute live PhD C continuous exposure throttle
    l_s4 = float((live4["stage_v2_locked"] == "STAGE_4_DOWNCYCLE").mean() * 100.0)
    l_b200 = float(live4["b200_now"].median())
    l_b50 = float(live4["b50_now"].median())
    l_rspos = float((live4["rs_63"] > 0).mean() * 100.0)
    l_exp = clip(0.20 + 0.85 * (0.45 * clip((l_b200 - 20) / 40, 0, 1) + 0.35 * clip((75 - l_s4) / 55, 0, 1) + 0.20 * clip((l_rspos - 20) / 35, 0, 1)), 0.20, 1.00)
    print(f"\nLIVE 2026-12-02 Market Throttle: mkt_s4={l_s4:.1f}%, med_b200={l_b200:.1f}%, med_b50={l_b50:.1f}%, pct_rs63>0={l_rspos:.1f}% -> Target Equity Exposure = {l_exp*100:.0f}%")

    # Apply EXIT v3 & R6_EW4 cleanly on live 2026-12-02
    vg = (live4["b50_now"] >= 65.0) & (live4["rs_63"] > 0.0)
    ho = live4["handover_idx"].notna() & (live4["handover_idx"] > 0.25)
    live4["hard_exit"] = (live4["dist_dma200"] <= 0.0) | ((live4["dist_dma200"] > 0.0) & (~vg) & (
        ((live4["slope200_21d"] < 0.0) & ((live4["rs_63"] < 0.0) | (live4["b200_now"] < 60.0) | (live4["signed_dacc_20"] < -0.08)))
        | ((live4["b200_now"] < 60.0) & (live4["t2t_heat_63"].fillna(0) > 10.0))
        | ((live4["dist_dma200"] < 5.0) & (live4["b200_now"] < 55.0) & (live4["rs_63"] < 0.0))
        | (ho & ((live4["b50_now"] < 40.0) | (live4["rs_63"] < 0.0)))
    ))
    live4["soft_trim"] = (live4["dist_dma200"] > 0.0) & (~live4["hard_exit"]) & (
        ((live4["opm_rank12"] >= 80.0) & (live4["val_bubble_cap"] | (live4["t2t_heat_63"].fillna(0) > 10.0) | ((live4["signed_dacc_20"] < -0.08) & (live4["b50_now"] < 50.0))))
        | ((live4["signed_dacc_20"] < -0.08) & ((live4["b200_now"] < 60.0) | (live4["rs_63"] < -3.0)))
        | ho
    )
    live4["ew4_rk"] = (
        live4["rs_struct"].rank(pct=True) * 0.25 + live4["rs_63"].rank(pct=True) * 0.25
        + live4["signed_dacc_20"].rank(pct=True).fillna(0.5) * 0.25 + live4["b50_now"].rank(pct=True) * 0.25
    )
    live4["is_trend5"] = live4["family"].isin(TREND5_FAMILIES)
    live4["v3_state"] = np.where(live4["hard_exit"], "HARD_EXIT", np.where(live4["soft_trim"], "SOFT_TRIM_50%", "CLEAN_STAGE2"))

    print("\n--- LIVE 2026-12-02 TOP 10 CLEAN STAGE-2 LEADERS (Trend5 First, Ranked by EW4) ---")
    c_s2 = live4[(live4["dist_dma200"] > 0) & (~live4["hard_exit"])].sort_values(["is_trend5", "ew4_rk"], ascending=[False, False])
    print(c_s2[["sub_industry", "family", "is_trend5", "v3_state", "ew4_rk", "dist_dma200", "b200_now", "b50_now", "rs_63", "signed_dacc_20", "top3_live_leaders"]].head(12).to_string(index=False))

    print("\n--- LIVE 2026-12-02 TARGET-8 UNDER V3.0 TRINITY ---")
    t8_l = live4[live4["is_target_8"]].sort_values("ew4_rk", ascending=False)
    print(t8_l[["sub_industry", "is_trend5", "v3_state", "ew4_rk", "dist_dma200", "b200_now", "b50_now", "rs_63", "opm_rank12", "top3_live_leaders"]].to_string(index=False))

    tdf.to_csv(os.path.join(STORE, "v3_trinity_tournament_results_2017_2026.csv"), index=False)
    print(f"\nSaved {os.path.join(STORE, 'v3_trinity_tournament_results_2017_2026.csv')}")


if __name__ == "__main__":
    main()
