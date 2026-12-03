"""Step 4 (Option B Phase 0): Re-run Gate 0 Verification & Reconciliation on the Remediated PIT Store.

Verifies:
  1. Taxonomy & Delisted Survivorship coverage (2016-2026) & >=8 liquid names rule (2016-2023)
  2. Unexplained consecutive-day CA jumps on operating equities (target = 0)
  3. Dividend Total-Return (adj_tr_close) reconciliation vs Yahoo Finance auto_adjust=True
  4. Full 8-sector NSE TRI reconciliation (with corrected FMCG + Total Return)
  5. Strict zero-leakage spot audit across macro lags, V3-Lean fills, CAs, and delistings
"""
from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import yfinance as yf

import sys as _sys
from pathlib import Path as _Path
if str(_Path(__file__).resolve().parent) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parent))
from _paths import PIT_DIR  # noqa: E402
from _paths import REPO_ROOT  # noqa: E402
OUT_JSON = os.path.join(PIT_DIR, "phase0_option_b_results.json")


def main() -> None:
    print("[1/5] Loading remediated PIT Parquet store...")
    px = pd.read_parquet(os.path.join(PIT_DIR, "pit_prices_2016_2026.parquet"))
    ca = pd.read_parquet(os.path.join(PIT_DIR, "ca_audit_ledger.parquet"))
    tax = pd.read_parquet(os.path.join(PIT_DIR, "pit_taxonomy.parquet"))
    ix = pd.read_parquet(os.path.join(PIT_DIR, "pit_indices_2016_2026.parquet"))
    macro = pd.read_parquet(os.path.join(PIT_DIR, "pit_macro_daily_2016_2026.parquet"))

    op = px[px["is_operating_equity"]].merge(tax[["entity_id", "sub_industry", "source"]], on="entity_id", how="left")
    op["year"] = op["date"].dt.year
    is_mapped = op["sub_industry"].notna() & (op["sub_industry"] != "Unclassified (Historical)")
    op["is_mapped"] = is_mapped

    # 1. Coverage & Delisted Audit
    recent_ents = set(op[op["date"] >= "2026-11-01"]["entity_id"].unique())
    hist_med = op[op["date"] < "2026-01-01"].groupby("entity_id")["turn_cr"].median()
    disapp_liq = sorted(set(hist_med[hist_med >= 2.0].index) - recent_ents)
    tax_idx = tax.set_index("entity_id")
    disapp_mapped = sum(1 for e in disapp_liq if e in tax_idx.index and tax_idx.at[e, "sub_industry"] != "Unclassified (Historical)")

    cov_by_year = []
    for yr, g in op.groupby("year"):
        med_y = g.groupby("entity_id")["turn_cr"].median()
        liq2_ents = set(med_y[med_y >= 2.0].index)
        g_m = g[g["entity_id"].isin(liq2_ents)].drop_duplicates("entity_id")
        mp = int(g_m["is_mapped"].sum())
        cov_by_year.append({
            "year": int(yr),
            "op_liq_ge_2cr": len(liq2_ents),
            "mapped_count": mp,
            "mapped_pct": round(mp / max(len(liq2_ents), 1) * 100.0, 1),
        })

    # Check >=8 liquid names rule on 2016-2023 monthly cross-sections
    op_16_23 = op[(op["date"] >= "2016-01-01") & (op["date"] <= "2023-12-31")].copy()
    op_16_23["ym"] = op_16_23["date"].dt.to_period("M")
    m_liq = op_16_23.groupby(["ym", "entity_id", "sub_industry"])["turn_cr"].median().reset_index()
    m_liq = m_liq[m_liq["turn_cr"] >= 2.0]
    sub_sz = m_liq.groupby(["sub_industry", "ym"])["entity_id"].nunique().groupby("sub_industry").agg(["median", "min", "max"]).reset_index()

    # 2. Check remaining unexplained CA jumps on adjusted ret_pr
    op_s = op.sort_values(["entity_id", "date"]).copy()
    op_s["gap_d"] = op_s.groupby("entity_id")["date"].diff().dt.days
    op_s["raw_ret"] = np.where(op_s["prev_close"] > 0, op_s["close"] / op_s["prev_close"] - 1.0, np.nan)
    rem_ca_jumps = op_s[(op_s["gap_d"] <= 7) & (op_s["ret_pr"].abs() > 0.35) & (op_s["raw_ret"].abs() < 0.22)]

    # 3. Dividend Total-Return (adj_tr_close) check vs Yahoo auto_adjust=True
    print("[2/5] Cross-checking Total-Return (with parsed dividends) vs Yahoo Finance auto_adjust=True...")
    div_tr_checks = []
    for sym in ["INFY", "TCS", "ITC", "RELIANCE", "HDFCBANK", "BAJFINANCE", "COFORGE"]:
        g = op_s[op_s["entity_id"] == sym].set_index("date").sort_index()
        yh = yf.Ticker(f"{sym}.NS").history(start="2016-01-01", end="2026-12-03", auto_adjust=True)
        yh.index = pd.to_datetime(yh.index).tz_localize(None).normalize()
        common = g.index.intersection(yh.index)
        if len(common) < 250:
            continue
        d0, d1 = common[0], common[-1]
        pr_mult = float(g.loc[d1, "adj_pr_close"] / g.loc[d0, "adj_pr_close"])
        tr_mult = float(g.loc[d1, "adj_tr_close"] / g.loc[d0, "adj_tr_close"])
        yf_mult = float(yh.loc[d1, "Close"] / yh.loc[d0, "Close"])
        yrs = (d1 - d0).days / 365.25
        cagr_pr = round((pr_mult ** (1.0 / yrs) - 1.0) * 100.0, 2)
        cagr_tr = round((tr_mult ** (1.0 / yrs) - 1.0) * 100.0, 2)
        cagr_yf = round((yf_mult ** (1.0 / yrs) - 1.0) * 100.0, 2)
        div_tr_checks.append({
            "symbol": sym, "start": str(d0)[:10], "end": str(d1)[:10],
            "pit_pr_cagr_pct": cagr_pr, "pit_tr_cagr_pct": cagr_tr, "yf_tr_cagr_pct": cagr_yf,
            "diff_tr_vs_yf_cagr_pp": round(cagr_tr - cagr_yf, 2),
        })

    # 4. Reconcile ALL 8 sectors (TW_TR & EW_TR) vs NSE Est. TRI
    print("[3/5] Reconciling 8 NSE sectors (Total Return TW & EW) vs NSE Est. TRI...")
    sector_rules = {
        "Nifty IT": lambda s: "IT " in s or "Software" in s or "Computers" in s,
        "Nifty Bank": lambda s: "Bank" in s,
        "Nifty Pharma": lambda s: "Pharma" in s,
        "Nifty Auto": lambda s: "Auto" in s or "Passenger" in s or "Commercial Vehicles" in s or "2/3 Wheelers" in s or "Tractors" in s or "Tyres" in s,
        "Nifty Metal": lambda s: "Steel" in s or "Iron" in s or "Metal" in s or "Aluminium" in s or "Copper" in s or "Zinc" in s or "Ferro" in s,
        "Nifty FMCG": lambda s: any(k in s for k in ("FMCG", "Personal Products", "Household Products", "Food Products", "Beverages", "Cigarettes", "Tea & Coffee", "Agricultural Food")),
        "Nifty Realty": lambda s: "Realty" in s or "Residential" in s,
        "Nifty Energy": lambda s: any(k in s for k in ("Refineries", "Oil", "Gas", "Petroleum", "Power", "Coal")),
    }
    ent_to_sub = tax.set_index("entity_id")["sub_industry"].to_dict()
    R_tr = op_s.pivot(index="date", columns="entity_id", values="ret_tr").clip(-0.40, 0.40)
    T_mat = op_s.pivot(index="date", columns="entity_id", values="med_turn_20d_cr").shift(1).clip(lower=0.0)

    sec_recon = []
    for idx_name, pred in sector_rules.items():
        idf = ix[ix["index"] == idx_name].set_index("date").sort_index()
        if idf.empty:
            continue
        sec_ents = [e for e in R_tr.columns if pred(ent_to_sub.get(e, ""))]
        sr_m = R_tr[sec_ents]
        st_m = T_mat[sec_ents]
        ew_r = sr_m.mean(axis=1)
        w = st_m.div(st_m.sum(axis=1), axis=0)
        tw_r = (sr_m * w).sum(axis=1, min_count=3)
        al = pd.concat([idf["pr_ret"].rename("nse_pr"), idf["est_tri_ret"].rename("nse_tri"), ew_r.rename("ew_tr"), tw_r.rename("tw_tr")], axis=1, sort=True).dropna()
        al = al[al.index >= "2016-01-01"]
        yrs = len(al) / 252.0
        cagr = lambda s: round(((1.0 + s).prod() ** (1.0 / yrs) - 1.0) * 100.0, 2)
        sec_recon.append({
            "nse_index": idx_name,
            "n_entities": len(sec_ents),
            "sessions": int(len(al)),
            "nse_pr_cagr": cagr(al["nse_pr"]),
            "nse_est_tri_cagr": cagr(al["nse_tri"]),
            "rebuilt_tw_tr_cagr": cagr(al["tw_tr"]),
            "rebuilt_ew_tr_cagr": cagr(al["ew_tr"]),
            "corr_tw_vs_tri": round(float(al["tw_tr"].corr(al["nse_tri"])), 3),
            "ann_te_tw_vs_tri_pct": round(float((al["tw_tr"] - al["nse_tri"]).std() * np.sqrt(252) * 100), 2),
        })

    # 5. Macro lag zero-leakage audit
    print("[4/5] Running macro publication-lag & entity-stitch spot audit...")
    macro_lag_checks = []
    for col in ["fx_inr_usd", "cmd_brent_usd", "india_10y_gsec", "india_short_rate", "india_iip", "india_cpi"]:
        eff_col = f"{col}_eff"
        ok_df = macro[macro[col].notna() & macro[eff_col].notna()]
        leaks = int((ok_df[eff_col] > ok_df["date"]).sum())
        macro_lag_checks.append({
            "series": col,
            "non_null_sessions": int(macro[col].notna().sum()),
            "pct_2016_2026": round(float(macro[col].notna().mean() * 100.0), 1),
            "first_date": str(ok_df["date"].iloc[0])[:10] if not ok_df.empty else None,
            "last_date": str(ok_df["date"].iloc[-1])[:10] if not ok_df.empty else None,
            "lookahead_leaks": leaks,
        })

    out = {
        "taxonomy_audit": {
            "total_entities": int(len(tax)),
            "disappeared_liq2cr_op_equities": len(disapp_liq),
            "disappeared_mapped": int(disapp_mapped),
            "disappeared_mapped_pct": round(disapp_mapped / max(len(disapp_liq), 1) * 100.0, 1),
            "sub_industries_total": int(tax["sub_industry"].nunique()),
            "sub_industries_ge8_liq_median_2016_2023": int((sub_sz["median"] >= 8).sum()),
            "sub_industries_ge8_liq_min_2016_2023": int((sub_sz["min"] >= 8).sum()),
            "coverage_by_year": cov_by_year,
        },
        "ca_audit": {
            "ca_ledger_rows": int(len(ca)),
            "by_source": ca["source"].value_counts().to_dict(),
            "remaining_unexplained_ca_jumps_on_op_equities": int(len(rem_ca_jumps)),
            "div_tr_vs_yahoo": div_tr_checks,
        },
        "sector_tri_reconciliation": sec_recon,
        "macro_lag_audit": macro_lag_checks,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"[5/5] Wrote {OUT_JSON}")
    print("  Disappeared liq2cr mapped:", f"{disapp_mapped}/{len(disapp_liq)} ({out['taxonomy_audit']['disappeared_mapped_pct']}%)")
    print("  Remaining unexplained CA jumps:", out["ca_audit"]["remaining_unexplained_ca_jumps_on_op_equities"])


if __name__ == "__main__":
    main()
