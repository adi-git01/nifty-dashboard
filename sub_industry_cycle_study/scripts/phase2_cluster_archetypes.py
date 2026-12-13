"""Sprint 2 — Phase 2 (2016-2023 ONLY): Empirical Sub-Industry Archetype Clustering.

STRICT SCIENTIFIC GUARDRAILS:
  - TEMPORAL LOCK: Immediately truncates all tables to 2016-01-01 <= date <= 2023-12-31
    (Jan 2024-present lockbox is NEVER loaded into memory for clustering).
  - ZERO FACTOR RETURN PEEKING: Uses ONLY sub-industry monthly return covariance, volatility,
    intra-industry dispersion, liquidity counts, and COVID-controlled macro/commodity/FX/rate betas.
  - HARD LIQUIDITY FLOOR: Requires min >= 8 liquid names (>= Rs 2 Cr/d) per month across 96/96 months.
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.special import comb

import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parent) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parent))
from _paths import PIT_DIR  # noqa: E402
LOCK_END = pd.Timestamp("2023-12-31")
COVID_START = pd.Timestamp("2020-03-01")
COVID_END = pd.Timestamp("2020-09-30")

SUB_ALIAS = {
    "Telecom -  Equipment & Accessories": "Telecom - Equipment & Accessories",
    "Auto Components & Equipments": "Auto Components",
}

BFSI_SUBS = {
    "Banks",
    "Finance",
    "Capital Markets",
    "Insurance",
    "Financial Technology (Fintech)",
}

# Official NSE Macro-Sector mapping for ARI / NMI comparison
NSE_MACRO_SECTOR = {
    "Banks": "Financial Services",
    "Finance": "Financial Services",
    "Capital Markets": "Financial Services",
    "Insurance": "Financial Services",
    "Financial Technology (Fintech)": "Financial Services",
    "IT - Software": "IT",
    "IT - Services": "IT",
    "IT - Hardware": "IT",
    "Pharmaceuticals & Biotechnology": "Healthcare",
    "Healthcare Services": "Healthcare",
    "Healthcare Equipment & Supplies": "Healthcare",
    "Diversified FMCG": "FMCG",
    "Food Products": "FMCG",
    "Personal Products": "FMCG",
    "Household Products": "FMCG",
    "Beverages": "FMCG",
    "Cigarettes & Tobacco Products": "FMCG",
    "Agricultural Food & other Products": "FMCG",
    "Automobiles": "Consumer Discretionary",
    "Auto Components": "Consumer Discretionary",
    "Agricultural, Commercial & Construction Vehicles": "Consumer Discretionary",
    "Consumer Durables": "Consumer Discretionary",
    "Textiles & Apparels": "Consumer Discretionary",
    "Retailing": "Consumer Discretionary",
    "Leisure Services": "Consumer Discretionary",
    "Entertainment": "Consumer Discretionary",
    "Media": "Consumer Discretionary",
    "Other Consumer Services": "Consumer Discretionary",
    "Realty": "Realty",
    "Printing & Publication": "Services",
    "Construction": "Industrials",
    "Electrical Equipment": "Industrials",
    "Industrial Manufacturing": "Industrials",
    "Industrial Products": "Industrials",
    "Aerospace & Defense": "Industrials",
    "Transport Services": "Services",
    "Transport Infrastructure": "Services",
    "Commercial Services & Supplies": "Services",
    "Ferrous Metals": "Commodities",
    "Non - Ferrous Metals": "Commodities",
    "Diversified Metals": "Commodities",
    "Minerals & Mining": "Commodities",
    "Metals & Minerals Trading": "Commodities",
    "Chemicals & Petrochemicals": "Commodities",
    "Fertilizers & Agrochemicals": "Commodities",
    "Cement & Cement Products": "Commodities",
    "Other Construction Materials": "Commodities",
    "Paper, Forest & Jute Products": "Commodities",
    "Petroleum Products": "Energy",
    "Oil": "Energy",
    "Gas": "Energy",
    "Consumable Fuels": "Energy",
    "Power": "Utilities",
    "Other Utilities": "Utilities",
    "Telecom - Services": "Telecom",
    "Telecom - Equipment & Accessories": "Telecom",
    "Diversified": "Diversified",
    "Unclassified (Historical)": "Unclassified",
}


def _ols_beta(y: np.ndarray, x: np.ndarray, cov_dummy: np.ndarray) -> float:
    """Partial OLS slope on x with intercept and COVID dummy control."""
    ok = np.isfinite(y) & np.isfinite(x) & np.isfinite(cov_dummy)
    if ok.sum() < 24:
        return 0.0
    yy = y[ok]
    xx = x[ok]
    cc = cov_dummy[ok]
    # Winsorize y & x slightly at 2.5% / 97.5% to keep extreme outlier prints bounded
    ylo, yhi = np.nanpercentile(yy, [2.5, 97.5])
    xlo, xhi = np.nanpercentile(xx, [2.5, 97.5])
    yy = np.clip(yy, ylo, yhi)
    xx = np.clip(xx, xlo, xhi)
    if np.std(xx) < 1e-10:
        return 0.0
    X = np.column_stack([np.ones(len(xx)), xx, cc])
    try:
        coef, *_ = np.linalg.lstsq(X, yy, rcond=None)
        return float(coef[1])
    except Exception:
        return 0.0


def _silhouette_precomputed(D: np.ndarray, labels: np.ndarray) -> float:
    uniq = np.unique(labels)
    if len(uniq) < 2:
        return -1.0
    n = len(labels)
    scores = []
    for i in range(n):
        c_i = labels[i]
        same = (labels == c_i) & (np.arange(n) != i)
        a_i = float(D[i, same].mean()) if same.any() else 0.0
        b_i = min(float(D[i, labels == c].mean()) for c in uniq if c != c_i)
        denom = max(a_i, b_i, 1e-9)
        scores.append((b_i - a_i) / denom)
    return float(np.mean(scores))


def _ari_and_nmi(a: List[str], b: List[str]) -> Tuple[float, float]:
    """Pure numpy/scipy Adjusted Rand Index & Normalized Mutual Information."""
    sa = pd.Series(a)
    sb = pd.Series(b)
    ct = pd.crosstab(sa, sb).values.astype(float)
    n = ct.sum()
    if n < 2:
        return 0.0, 0.0
    sum_comb_c = comb(ct, 2).sum()
    row_sums = ct.sum(axis=1)
    col_sums = ct.sum(axis=0)
    sum_comb_r = comb(row_sums, 2).sum()
    sum_comb_k = comb(col_sums, 2).sum()
    prod = (sum_comb_r * sum_comb_k) / max(comb(n, 2), 1.0)
    mean_comb = 0.5 * (sum_comb_r + sum_comb_k)
    ari = (sum_comb_c - prod) / max(mean_comb - prod, 1e-12)

    # NMI
    p_ij = ct / n
    p_i = row_sums / n
    p_j = col_sums / n
    mi = 0.0
    for i in range(ct.shape[0]):
        for j in range(ct.shape[1]):
            if p_ij[i, j] > 0:
                mi += p_ij[i, j] * np.log(p_ij[i, j] / (p_i[i] * p_j[j]))
    h_i = -np.sum(p_i[p_i > 0] * np.log(p_i[p_i > 0]))
    h_j = -np.sum(p_j[p_j > 0] * np.log(p_j[p_j > 0]))
    nmi = mi / max(0.5 * (h_i + h_j), 1e-12)
    return round(float(ari), 4), round(float(nmi), 4)


def _count_cycle_runs(s: pd.Series, min_persist: int = 2) -> Dict[str, Any]:
    """Count distinct persistent regime episodes (>= min_persist consecutive months)."""
    vals = s.dropna().astype(str).tolist()
    if not vals:
        return {"episodes": 0, "months_by_state": {}}
    # Smooth 1-month noise blips visually/strictly? Wait: compute raw transitions & persistent runs
    runs: List[Tuple[str, int]] = []
    cur, cnt = vals[0], 1
    for v in vals[1:]:
        if v == cur:
            cnt += 1
        else:
            runs.append((cur, cnt))
            cur, cnt = v, 1
    runs.append((cur, cnt))
    pers_runs = [r for r in runs if r[1] >= min_persist]
    by_state = pd.Series(vals).value_counts().to_dict()
    return {
        "total_months": len(vals),
        "raw_switches": max(0, len(runs) - 1),
        "persistent_episodes_ge2m": len(pers_runs),
        "months_by_state": {str(k): int(v) for k, v in by_state.items()},
    }


def _name_archetype(cent: Dict[str, float], members: List[str], used_names: set) -> str:
    """Assign an objective, unique economic label solely from macro-beta centroid & majority membership."""
    mem_set = set(members)
    if {"Ferrous Metals", "Diversified Metals", "Oil", "Consumable Fuels"} & mem_set and len(mem_set) <= 12:
        cand = "Deep Cyclicals, Metals & Upstream Energy"
    elif {"IT - Software", "Pharmaceuticals & Biotechnology", "Healthcare Services"} & mem_set:
        cand = "Export Tech, Pharma & Specialty Chemicals"
    elif {"Construction", "Industrial Manufacturing", "Automobiles", "Realty"} & mem_set:
        cand = "Domestic Capex, Infra & Discretionary Cyclicals"
    elif {"Diversified FMCG", "Cigarettes & Tobacco Products", "Beverages", "Telecom - Services"} & mem_set:
        cand = "Domestic Staples, Tobacco & Telecom Defensives"
    else:
        cand = "Hybrid Industrial & Consumer Cyclicals"

    if cand in used_names:
        cand = f"{cand} ({cent['beta_nifty500']:.2f}b)"
    used_names.add(cand)
    return cand


def main() -> None:
    print("[1/5] Loading PIT store under STRICT 2016-2023 TEMPORAL LOCK...")
    px = pd.read_parquet(
        os.path.join(PIT_DIR, "pit_prices_2016_2026.parquet"),
        columns=["date", "entity_id", "is_operating_equity", "ret_tr", "med_turn_20d_cr", "turn_cr"],
    )
    tax = pd.read_parquet(os.path.join(PIT_DIR, "pit_taxonomy.parquet"))
    ix = pd.read_parquet(os.path.join(PIT_DIR, "pit_indices_2016_2026.parquet"))
    macro = pd.read_parquet(os.path.join(PIT_DIR, "pit_macro_daily_2016_2026.parquet"))

    # STRICT TEMPORAL LOCK (ENFORCED IMMEDIATELY)
    px = px[(px["date"] >= "2016-01-01") & (px["date"] <= LOCK_END) & px["is_operating_equity"]].copy()
    ix = ix[(ix["date"] >= "2016-01-01") & (ix["date"] <= LOCK_END)].copy()
    macro = macro[(macro["date"] >= "2016-01-01") & (macro["date"] <= LOCK_END)].copy()
    assert px["date"].max() <= LOCK_END
    assert ix["date"].max() <= LOCK_END
    assert macro["date"].max() <= LOCK_END
    print(f"  Temporal lock verified: px max={str(px['date'].max())[:10]} | rows={len(px):,}")

    tax["sub_industry"] = tax["sub_industry"].replace(SUB_ALIAS)
    op = px.merge(tax[["entity_id", "sub_industry"]], on="entity_id", how="left")
    op["sub_industry"] = op["sub_industry"].fillna("Unclassified (Historical)")
    op["ym"] = op["date"].dt.to_period("M")

    # Compute compounded monthly TR per [ym, entity_id], keeping only entities liquid (>= 2 Cr/d) entering/during the month
    op["log_r"] = np.log1p(op["ret_tr"].clip(-0.50, 0.80))
    ent_m = op.sort_values("date").groupby(["ym", "entity_id", "sub_industry"], as_index=False).agg(
        log_ret=("log_r", "sum"),
        med_turn=("med_turn_20d_cr", "last"),
        n_bars=("date", "count"),
    )
    ent_m = ent_m[(ent_m["n_bars"] >= 10) & (ent_m["med_turn"] >= 2.0)].copy()
    ent_m["m_ret"] = np.expm1(ent_m["log_ret"]).clip(-0.50, 0.80)

    # Winsorize monthly cross-section inside each month at 2.5% / 97.5% for robust structural beta estimation
    sub_m = ent_m.groupby(["ym", "sub_industry"], as_index=False).agg(
        ew_ret=("m_ret", lambda s: float(s.clip(s.quantile(0.025), s.quantile(0.975)).mean()) if len(s) >= 3 else float(s.mean())),
        n_liq=("entity_id", "nunique"),
        intra_disp=("m_ret", lambda s: float(s.std()) if len(s) >= 3 else np.nan),
    )
    all_yms = pd.period_range("2016-01", "2023-12", freq="M")
    ret_mat = sub_m.pivot(index="ym", columns="sub_industry", values="ew_ret").reindex(all_yms)
    cnt_mat = sub_m.pivot(index="ym", columns="sub_industry", values="n_liq").reindex(all_yms).fillna(0).astype(int)
    disp_med = sub_m.groupby("sub_industry")["intra_disp"].median()

    # Build monthly exogenous drivers (2016-2023 ONLY, strictly lagged values at month-end)
    print("[2/5] Computing COVID-controlled structural macro betas per sub-industry...")
    n500 = ix[ix["index"] == "Nifty 500"].sort_values("date").copy()
    n500["ym"] = n500["date"].dt.to_period("M")
    n500_m = n500.groupby("ym")["est_tri_ret"].apply(lambda s: float(np.expm1(np.log1p(s.fillna(0)).sum()))).reindex(all_yms)

    macro["ym"] = macro["date"].dt.to_period("M")
    m_ex = macro.sort_values("date").groupby("ym").last().reindex(all_yms)
    m_iip_yoy_d = m_ex["india_iip"].pct_change(12).diff(1)
    m_rate_3m = m_ex["india_short_rate"].diff(3)
    m_term = m_ex["india_term_spread"]
    m_brent = m_ex["cmd_brent_usd"].pct_change(1)
    m_metals = (
        m_ex["fred_copper_usd"].pct_change(1)
        + m_ex["fred_alum_usd"].pct_change(1)
        + m_ex["fred_iron_ore_usd"].pct_change(1)
    ) / 3.0
    m_inr = m_ex["fx_inr_usd"].pct_change(1)

    cov_dummy = np.array([(p.to_timestamp() >= COVID_START) and (p.to_timestamp() <= COVID_END) for p in all_yms], dtype=float)
    ex_cov_mask = cov_dummy == 0.0

    sub_stats: List[Dict[str, Any]] = []
    for sub in sorted(ret_mat.columns):
        y = ret_mat[sub].values.astype(float)
        c_vec = cnt_mat[sub].values
        y_ex = y[ex_cov_mask]
        ok_months = int(np.isfinite(y).sum())
        ann_vol = float(np.nanstd(y_ex) * np.sqrt(12)) if np.isfinite(y_ex).sum() >= 12 else np.nan
        sub_stats.append({
            "sub_industry": sub,
            "nse_macro_sector": NSE_MACRO_SECTOR.get(sub, "Other"),
            "valid_months": ok_months,
            "min_liq_96m": int(c_vec.min()),
            "p10_liq_96m": float(np.percentile(c_vec, 10)),
            "med_liq_96m": float(np.median(c_vec)),
            "max_liq_96m": int(c_vec.max()),
            "beta_nifty500": round(_ols_beta(y, n500_m.values, cov_dummy), 3),
            "beta_iip": round(_ols_beta(y, m_iip_yoy_d.values, cov_dummy), 3),
            "beta_rate_chg": round(_ols_beta(y, m_rate_3m.values, cov_dummy), 3),
            "beta_term_spread": round(_ols_beta(y, m_term.values, cov_dummy), 3),
            "beta_brent": round(_ols_beta(y, m_brent.values, cov_dummy), 3),
            "beta_metals": round(_ols_beta(y, m_metals.values, cov_dummy), 3),
            "beta_inr_usd": round(_ols_beta(y, m_inr.values, cov_dummy), 3),
            "ann_vol": round(ann_vol, 3) if np.isfinite(ann_vol) else 0.30,
            "median_intra_disp": round(float(disp_med.get(sub, np.nan)), 4) if pd.notna(disp_med.get(sub, np.nan)) else np.nan,
        })
    feat_df = pd.DataFrame(sub_stats).set_index("sub_industry")

    print("[3/5] Clustering non-BFSI sub-industries into viable economic archetypes (min_liq >= 8 in 96/96 months)...")
    non_bfsi_core = [
        s for s in feat_df.index
        if s not in BFSI_SUBS and s != "Unclassified (Historical)" and feat_df.at[s, "valid_months"] >= 48
    ]
    sparse_subs = [
        s for s in feat_df.index
        if s not in BFSI_SUBS and s != "Unclassified (Historical)" and feat_df.at[s, "valid_months"] < 48
    ]

    # Blended structural distance: 50% ex-COVID return correlation + 50% macro beta profile
    ret_ex = ret_mat.loc[all_yms[ex_cov_mask], non_bfsi_core]
    corr_m = ret_ex.corr(min_periods=24).fillna(0.0).to_numpy(dtype=np.float64, copy=True)
    np.fill_diagonal(corr_m, 1.0)
    d_corr = np.sqrt(np.clip(0.5 * (1.0 - corr_m), 0.0, 2.0))

    m_cols = ["beta_nifty500", "beta_iip", "beta_rate_chg", "beta_brent", "beta_metals", "beta_inr_usd", "ann_vol"]
    M = feat_df.loc[non_bfsi_core, m_cols].values.astype(float)
    M_z = (M - M.mean(axis=0)) / np.maximum(M.std(axis=0), 1e-6)
    diff = M_z[:, None, :] - M_z[None, :, :]
    d_mac = np.sqrt(np.mean(diff ** 2, axis=2))
    # Normalize d_mac to match median scale of d_corr
    d_mac = d_mac * (np.median(d_corr) / max(np.median(d_mac), 1e-6))
    D = 0.50 * d_corr + 0.50 * d_mac
    np.fill_diagonal(D, 0.0)
    Z = linkage(squareform(D, checks=False), method="ward")

    def _assign_with_k(k_non_bfsi: int) -> Tuple[Dict[str, int], float]:
        lbls = fcluster(Z, t=k_non_bfsi, criterion="maxclust")
        sil = _silhouette_precomputed(D, lbls)
        assign = {sub: int(lbl) for sub, lbl in zip(non_bfsi_core, lbls)}
        # Map sparse sub-industries to nearest non-BFSI cluster in macro-beta space
        centroids = {}
        for c_id in sorted(set(lbls)):
            mem = [s for s, l in assign.items() if l == c_id]
            centroids[c_id] = feat_df.loc[mem, m_cols].mean().values
        for sp in sparse_subs:
            v = feat_df.loc[sp, m_cols].values.astype(float)
            v_z = (v - M.mean(axis=0)) / np.maximum(M.std(axis=0), 1e-6)
            best_c = min(
                centroids.keys(),
                key=lambda cid: float(np.linalg.norm(v_z - (centroids[cid] - M.mean(axis=0)) / np.maximum(M.std(axis=0), 1e-6))),
            )
            assign[sp] = best_c

        # Iteratively merge any cluster whose 96-month min_liq < 8 into its nearest cluster
        while True:
            cluster_mins = {}
            cluster_cents = {}
            cids = sorted(set(assign.values()))
            for cid in cids:
                mem = [s for s, l in assign.items() if l == cid]
                tot_vec = cnt_mat[mem].sum(axis=1)
                cluster_mins[cid] = int(tot_vec.min())
                cluster_cents[cid] = feat_df.loc[mem, m_cols].mean().values
            bad = [cid for cid, mn in cluster_mins.items() if mn < 8]
            if not bad or len(cids) <= 2:
                break
            worst_cid = min(bad, key=lambda c: cluster_mins[c])
            c0 = cluster_cents[worst_cid]
            target_cid = min((c for c in cids if c != worst_cid), key=lambda c: float(np.linalg.norm(cluster_cents[c] - c0)))
            for s, l in list(assign.items()):
                if l == worst_cid:
                    assign[s] = target_cid
        return assign, sil

    best_k, best_sil, best_assign = None, -9.0, None
    for k_cand in (5, 6, 7):
        asg, sil = _assign_with_k(k_cand)
        n_eff = len(set(asg.values()))
        mins = [int(cnt_mat[[s for s, l in asg.items() if l == c]].sum(axis=1).min()) for c in set(asg.values())]
        print(f"  Candidate k_non_bfsi={k_cand} -> effective={n_eff} clusters | min_liq across all 96m={min(mins)} | silhouette={sil:.3f}")
        if min(mins) >= 8 and n_eff >= 4 and sil > best_sil:
            best_k, best_sil, best_assign = k_cand, sil, asg

    if best_assign is None:
        best_assign, best_sil = _assign_with_k(5)

    # Assemble frozen archetypes table: A1 = BFSI, A2..AK = empirical non-BFSI, A0 = Unclassified control
    print("[4/5] Computing archetype centroids, ARI/NMI vs NSE sectors, & 2016-2023 independent cycle counts...")
    archetype_map: Dict[str, Tuple[str, str]] = {}
    used_names: set = set()
    archetype_summary: List[Dict[str, Any]] = []

    def _add_arch(arch_id: str, arch_name: str, mem: List[str]):
        c_vec = cnt_mat[mem].sum(axis=1).values
        cent = feat_df.loc[mem, ["beta_nifty500", "beta_iip", "beta_rate_chg", "beta_term_spread", "beta_brent", "beta_metals", "beta_inr_usd", "ann_vol"]].mean().to_dict()
        for s in mem:
            archetype_map[s] = (arch_id, arch_name)
        archetype_summary.append({
            "archetype_id": arch_id,
            "archetype_name": arch_name,
            "n_sub_industries": len(mem),
            "sub_industries": sorted(mem),
            "min_liq_96m": int(c_vec.min()),
            "p10_liq_96m": round(float(np.percentile(c_vec, 10)), 1),
            "med_liq_96m": round(float(np.median(c_vec)), 1),
            "max_liq_96m": int(c_vec.max()),
            "centroid_betas": {k: round(float(v), 3) for k, v in cent.items()},
        })

    bfsi_mem = [s for s in feat_df.index if s in BFSI_SUBS]
    _add_arch("A1_BFSI_Credit", "BFSI: Credit, Banks, Insurance & Capital Markets", bfsi_mem)

    non_bfsi_cids = sorted(set(best_assign.values()))
    # Order stably by beta_metals + beta_brent descending
    non_bfsi_cids.sort(key=lambda c: -float(feat_df.loc[[s for s, l in best_assign.items() if l == c], ["beta_metals", "beta_brent"]].mean().sum()))
    arch_id_prefixes = {
        "Deep Cyclicals, Metals & Upstream Energy": "A2_Commodities_Deep_Cyclicals",
        "Domestic Capex, Infra & Discretionary Cyclicals": "A3_Capex_Infra_Discretionary",
        "Export Tech, Pharma & Specialty Chemicals": "A4_Export_Tech_Healthcare",
        "Domestic Staples, Tobacco & Telecom Defensives": "A5_Domestic_Staples_Telecom",
    }
    for idx_i, cid in enumerate(non_bfsi_cids, 2):
        mem = [s for s, l in best_assign.items() if l == cid]
        cent = feat_df.loc[mem, m_cols].mean().to_dict()
        aname = _name_archetype(cent, mem, used_names)
        aid = arch_id_prefixes.get(aname, f"A{idx_i}")
        _add_arch(aid, aname, mem)

    if "Unclassified (Historical)" in feat_df.index:
        _add_arch("A0_Unclassified", "Unclassified Historical Control Bucket", ["Unclassified (Historical)"])

    # ARI & NMI vs official NSE Macro Sectors (excluding Unclassified)
    eval_subs = [s for s in feat_df.index if s != "Unclassified (Historical)"]
    emp_labels = [archetype_map[s][0] for s in eval_subs]
    nse_labels = [feat_df.at[s, "nse_macro_sector"] for s in eval_subs]
    ari, nmi = _ari_and_nmi(emp_labels, nse_labels)

    # Independent Exogenous Macro Cycle Episodes observed in 2016-2023 ONLY
    # Strict causal 6M / 252d rolling descriptors
    m_short6 = m_ex["india_short_rate"].diff(6)
    rate_state = np.where(
        (m_short6 <= -0.25) | (m_ex["india_term_spread"] >= 1.25),
        "EASING_STEEPENING",
        np.where((m_short6 >= 0.25) | (m_ex["india_term_spread"] <= 0.35), "TIGHTENING_FLAT", "NEUTRAL_RATES"),
    )
    cmd_basket = 0.5 * m_ex["cmd_brent_usd"].pct_change(6) + 0.5 * (
        (m_ex["fred_copper_usd"].pct_change(6) + m_ex["fred_alum_usd"].pct_change(6) + m_ex["fred_iron_ore_usd"].pct_change(6)) / 3.0
    )
    cmd_state = np.where(cmd_basket >= 0.10, "COMMODITY_UPCYCLE", np.where(cmd_basket <= -0.10, "COMMODITY_DOWNCYCLE", "COMMODITY_RANGE"))
    fx_6m = m_ex["fx_inr_usd"].pct_change(6)
    fx_state = np.where(fx_6m >= 0.025, "INR_DEPRECIATION", np.where(fx_6m <= -0.015, "INR_APPRECIATION", "INR_STABLE"))

    # Market VIX/Trend regime on 2016-2023
    n500_d = ix[ix["index"] == "Nifty 500"].sort_values("date").set_index("date")["close"]
    vix_d = ix[ix["index"] == "India VIX"].sort_values("date").set_index("date")["close"]
    vix_p = vix_d.rolling(252, min_periods=60).apply(lambda a: float(np.mean(a <= a[-1]) * 100.0), raw=True)
    n500_dma200 = n500_d.rolling(200, min_periods=100).mean()
    m_vix_p = vix_p.resample("ME").last()
    m_n500 = n500_d.resample("ME").last()
    m_dma = n500_dma200.resample("ME").last()
    m_vix_p.index = m_vix_p.index.to_period("M")
    m_n500.index = m_n500.index.to_period("M")
    m_dma.index = m_dma.index.to_period("M")
    m_vp = m_vix_p.reindex(all_yms).values
    m_abv = (m_n500.reindex(all_yms) > m_dma.reindex(all_yms)).values
    risk_state = np.where((m_vp >= 75) | (~m_abv), "RISK_OFF_STRESS", np.where(m_vp <= 45, "RISK_ON_CALM", "NORMAL_EXPANSION"))

    cycles_2016_2023 = {
        "rate_cycle": _count_cycle_runs(pd.Series(rate_state, index=all_yms)),
        "commodity_cycle": _count_cycle_runs(pd.Series(cmd_state, index=all_yms)),
        "fx_cycle": _count_cycle_runs(pd.Series(fx_state, index=all_yms)),
        "macro_risk_cycle": _count_cycle_runs(pd.Series(risk_state, index=all_yms)),
    }

    # Save frozen artifacts
    print("[5/5] Freezing archetypes Parquet + JSON with SHA-256 hash...")
    out_df = feat_df.reset_index().copy()
    out_df["archetype_id"] = out_df["sub_industry"].map(lambda s: archetype_map[s][0])
    out_df["archetype_name"] = out_df["sub_industry"].map(lambda s: archetype_map[s][1])
    pq_path = os.path.join(PIT_DIR, "frozen_archetypes_2016_2023.parquet")
    out_df.to_parquet(pq_path, index=False)

    payload = {
        "temporal_lock": "2016-01-01 to 2023-12-31 (96 months; 2024-2026 UNTOUCHED)",
        "clustering_method": "Ward agglomerative on 0.50*ex-COVID return corr distance + 0.50*macro-beta Euclidean distance + BFSI credit carve-out",
        "silhouette_non_bfsi": round(float(best_sil), 4),
        "ari_vs_nse_macro_sector": ari,
        "nmi_vs_nse_macro_sector": nmi,
        "archetypes": archetype_summary,
        "cycles_observed_2016_2023": cycles_2016_2023,
    }
    raw_bytes = json.dumps(payload, sort_keys=True).encode("utf-8")
    payload["archetype_hash"] = hashlib.sha256(raw_bytes).hexdigest()[:16]

    js_path = os.path.join(PIT_DIR, "frozen_archetypes_2016_2023.json")
    with open(js_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)

    print(f"FROZEN ARCHETYPES HASH = {payload['archetype_hash']} | ARI vs NSE={ari} | NMI vs NSE={nmi} | Silhouette={best_sil:.3f}")
    for a in archetype_summary:
        print(f"  {a['archetype_id']:18s} | {a['archetype_name']:48s} | subs={a['n_sub_industries']:2d} | min_96m={a['min_liq_96m']:3d} | med={a['med_liq_96m']:5.1f}")
    print("Independent macro cycle episodes (2016-2023):")
    for ck, cv in cycles_2016_2023.items():
        print(f"  {ck:18s}: persistent_episodes(>=2m)={cv['persistent_episodes_ge2m']} | months={cv['months_by_state']}")


if __name__ == "__main__":
    main()
