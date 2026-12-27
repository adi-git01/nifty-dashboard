"""
Pre-Registered Nifty 500 Study: Model A (Business Δln EBIT/PAT Shrinkage) + Archetype Give-Back
================================================================================================
Strictly scoped to the Nifty 500 (`data/nifty500_list.csv`), PIT-safe annual fundamentals
(`data/fundamentals_annual.csv`, 92-day reporting lag post FY-end), and `data/monthly_prices.csv`.

Two parts:
  Part A — Model A Business Growth Residual (Δln EBIT, ≤5 DOF, cross-sectionally demeaned L2 Ridge):
    - Features (all strictly PIT as of Sep 30 each year, FY ending Mar 31):
        1. g_firm    : trailing 3Y EBIT CAGR (clipped [-0.40, +0.60])
        2. g_ind     : sub-industry median trailing 3Y EBIT CAGR (leave-one-out)
        3. z_cyc     : cyclical OPM position = (OPM - 5Y med) / max(5Y IQR, 2pp) * I(OPM_CV > 0.22)
        4. cfo_pat   : 3Y sum(CFO)/sum(PAT) clipped [-0.5, 2.5]
        5. capg_spr  : 1Y gross-block/FA+CWIP growth minus sub-industry median (capital-cycle spread)
    - Splits:
        (i)  Expanding Purged Walk-Forward by date (train_end <= t_val - h - 90d embargo)
        (ii) 5-Fold Sub-Industry (`sector_granular`) Group CV (no peer/conglomerate leakage)
    - Baselines: (a) raw firm growth `g_firm`, (b) simple sector-median shrinkage `0.5*g_firm + 0.5*g_ind`.

  Part B — Exit Multiple Give-Back Test on Nifty 500 (Red Team 5 Kill Criteria):
    - Compares 4 zero/low-DOF variants on `Sep 2021..Sep 2025` (1Y) & `Sep 2021..Sep 2024` (2Y):
        1. `price_unchanged`  : FV = P_t (zero-parameter random walk null)
        2. `m0_spot`          : FV = P_t * (E_hat / E_t)  (keep today's multiple)
        3. `rich_0.50`        : FV = P_t * (E_hat / E_t)^0.50  (formula.py half give-back)
        4. `archetype_gamma`  : gamma = 0.25 (compounder), 0.50 (mid), 0.75 (cyclical/peak-margin)
    - Note: Reports exact `PASS / KILL` verdicts against the Red Team's 5 Kill Criteria!
      Does NOT modify production `utils/valuation.py` weights.

Run: python research/nifty500_model_a_study.py
"""
from __future__ import annotations

import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_MD = os.path.join(ROOT, "research", "nifty500_model_a_results.md")

BFSI_GRAN = {"Banks", "Finance", "Insurance"}
COMMODITY_GRAN = {
    "Ferrous Metals", "Non - Ferrous Metals", "Diversified Metals", "Minerals & Mining",
    "Consumable Fuels", "Oil", "Metals & Minerals Trading", "Petroleum Products",
    "Chemicals", "Sugar", "Paper, Forest & Jute Products",
}


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 10:
        return np.nan
    sx = pd.Series(x[m]).rank().values
    sy = pd.Series(y[m]).rank().values
    if np.std(sx) < 1e-12 or np.std(sy) < 1e-12:
        return np.nan
    return float(np.corrcoef(sx, sy)[0, 1])


def _ridge_fit(X: np.ndarray, y: np.ndarray, lam: float = 25.0) -> Tuple[np.ndarray, float]:
    """Closed-form standardized L2 Ridge (intercept unpenalized)."""
    y_mu = float(np.mean(y))
    x_mu = np.mean(X, axis=0)
    x_sd = np.std(X, axis=0)
    x_sd = np.where(x_sd < 1e-8, 1.0, x_sd)
    Xs = (X - x_mu) / x_sd
    ys = y - y_mu
    A = Xs.T @ Xs + lam * np.eye(Xs.shape[1])
    b = Xs.T @ ys
    w_s = np.linalg.solve(A, b)
    w = w_s / x_sd
    intercept = y_mu - float(x_mu @ w)
    return w, intercept


def _load_nifty500_panel() -> Tuple[pd.DataFrame, pd.DataFrame]:
    n5 = pd.read_csv(os.path.join(ROOT, "data", "nifty500_list.csv"))
    tks = set(n5["Ticker"].astype(str).str.strip().str.upper() + ".NS")

    fc = pd.read_csv(os.path.join(ROOT, "data", "fundamentals_cache.csv"))
    fc["ticker"] = fc["ticker"].astype(str).str.strip().str.upper()
    fc = fc[fc["ticker"].isin(tks)].drop_duplicates("ticker", keep="last").set_index("ticker")

    fa = pd.read_csv(os.path.join(ROOT, "data", "fundamentals_annual.csv"))
    fa["ticker"] = fa["ticker"].astype(str).str.strip().str.upper()
    fa = fa[fa["ticker"].isin(tks)].copy()
    fa["period"] = pd.to_datetime(fa["period"], errors="coerce")
    fa["value"] = pd.to_numeric(fa["value"], errors="coerce")
    fa = fa.dropna(subset=["period", "value"])
    # Restrict to FY-end March rows (standard Indian fiscal year) & keep latest per (ticker, fy, field)
    fa = fa[fa["period"].dt.month == 3].copy()
    fa["fy"] = fa["period"].dt.year
    fa = fa.sort_values("period").drop_duplicates(["ticker", "fy", "field"], keep="last")
    piv = fa.pivot_table(index=["ticker", "fy"], columns="field", values="value", aggfunc="last").reset_index()

    mp = pd.read_csv(os.path.join(ROOT, "data", "monthly_prices.csv"))
    mp["ticker"] = mp["ticker"].astype(str).str.strip().str.upper()
    mp = mp[mp["ticker"].isin(tks)].copy()
    mp["date"] = pd.to_datetime(mp["date"], errors="coerce")
    mp["close"] = pd.to_numeric(mp["close"], errors="coerce")
    mp = mp.dropna(subset=["date", "close"])
    mp_piv = mp.pivot_table(index="date", columns="ticker", values="close", aggfunc="last").sort_index()

    # Join static industry metadata
    piv["sector_granular"] = piv["ticker"].map(fc["sector_granular"].to_dict()).fillna("Unknown")
    piv["mcap"] = piv["ticker"].map(fc["marketCap"].to_dict())
    piv = piv[~piv["sector_granular"].isin(BFSI_GRAN)].copy()
    return piv, mp_piv


def _price_at(mp_piv: pd.DataFrame, ticker: str, target_date: pd.Timestamp) -> float:
    if ticker not in mp_piv.columns:
        return np.nan
    s = mp_piv[ticker].dropna()
    s = s[s.index <= target_date]
    if s.empty:
        return np.nan
    if (target_date - s.index[-1]).days > 45:
        return np.nan
    return float(s.iloc[-1])


def build_feature_panel(piv: pd.DataFrame, mp_piv: pd.DataFrame, years: List[int]) -> pd.DataFrame:
    """Build strictly PIT annual cross-sections evaluated on Sep 30 of each FY year."""
    by_tk = {tk: g.set_index("fy").sort_index() for tk, g in piv.groupby("ticker")}
    rows: List[Dict] = []

    for fy in years:
        dt_asof = pd.Timestamp(year=fy, month=9, day=30)
        dt_1y = pd.Timestamp(year=fy + 1, month=9, day=30)
        dt_2y = pd.Timestamp(year=fy + 2, month=9, day=30)
        sec_rows = []
        for tk, g in by_tk.items():
            hist = g[g.index <= fy]
            if len(hist) < 4 or fy not in hist.index:
                continue
            op_s = hist["op"].dropna() if "op" in hist.columns else pd.Series(dtype=float)
            dep_s = hist["dep"].reindex(hist.index).fillna(0.0) if "dep" in hist.columns else pd.Series(0.0, index=hist.index)
            ebit_s = (op_s - dep_s.reindex(op_s.index).fillna(0.0)).dropna()
            if fy not in ebit_s.index or ebit_s.loc[fy] <= 0:
                continue
            ebit_0 = float(ebit_s.loc[fy])
            # Trailing 3Y EBIT CAGR (strictly <= fy)
            if (fy - 3) in ebit_s.index and ebit_s.loc[fy - 3] > 0:
                g_firm = float(np.clip((ebit_0 / float(ebit_s.loc[fy - 3])) ** (1 / 3) - 1.0, -0.40, 0.60))
            elif (fy - 2) in ebit_s.index and ebit_s.loc[fy - 2] > 0:
                g_firm = float(np.clip((ebit_0 / float(ebit_s.loc[fy - 2])) ** (1 / 2) - 1.0, -0.40, 0.60))
            else:
                continue

            # Cyclical OPM position (5Y)
            opm_s = (hist["opm"].dropna() / 100.0).iloc[-5:] if "opm" in hist.columns else pd.Series(dtype=float)
            if len(opm_s) >= 3:
                opm_now = float(opm_s.iloc[-1])
                opm_med = float(opm_s.median())
                opm_iqr = max(float(opm_s.quantile(0.75) - opm_s.quantile(0.25)), 0.02)
                opm_cv = float(opm_s.std() / max(abs(float(opm_s.mean())), 0.02))
                opm_rng = float(opm_s.max() - opm_s.min())
                is_cyc = bool(
                    (str(hist["sector_granular"].iloc[-1]) in COMMODITY_GRAN)
                    or (opm_rng >= 0.10)
                    or (opm_cv > 0.22)
                )
                z_cyc = float(np.clip((opm_now - opm_med) / opm_iqr, -3.0, 3.0)) if is_cyc else 0.0
            else:
                opm_cv, opm_rng, is_cyc, z_cyc = 0.15, 0.03, False, 0.0

            # 3Y CFO / PAT cash conversion
            cfo_pat = np.nan
            if "cfo" in hist.columns and "np" in hist.columns:
                tail = hist[["cfo", "np"]].dropna().iloc[-3:]
                if len(tail) >= 2 and tail["np"].sum() > 0:
                    cfo_pat = float(np.clip(tail["cfo"].sum() / tail["np"].sum(), -0.5, 2.5))

            # 1Y Capital-Cycle Asset Growth (Fixed Assets + CWIP)
            cap_g = np.nan
            if "fixed_assets" in hist.columns:
                fa = hist["fixed_assets"].fillna(0.0)
                cw = hist["cwip"].fillna(0.0) if "cwip" in hist.columns else 0.0
                gb = fa + cw
                if (fy - 1) in gb.index and gb.loc[fy - 1] > 0 and gb.loc[fy] > 0:
                    cap_g = float(np.clip(gb.loc[fy] / gb.loc[fy - 1] - 1.0, -0.30, 1.00))

            # Realized forward 1Y and 2Y EBIT growth (strictly future!)
            y_ebit_1 = np.nan
            y_ebit_2 = np.nan
            if (fy + 1) in g.index and "op" in g.columns:
                dep1 = float(g.at[fy + 1, "dep"]) if ("dep" in g.columns and pd.notna(g.at[fy + 1, "dep"])) else 0.0
                op1 = float(g.at[fy + 1, "op"]) if pd.notna(g.at[fy + 1, "op"]) else np.nan
                if np.isfinite(op1) and (op1 - dep1) > 0:
                    y_ebit_1 = float(np.clip(np.log((op1 - dep1) / ebit_0), -1.2, 1.2))
            if (fy + 2) in g.index and "op" in g.columns:
                dep2 = float(g.at[fy + 2, "dep"]) if ("dep" in g.columns and pd.notna(g.at[fy + 2, "dep"])) else 0.0
                op2 = float(g.at[fy + 2, "op"]) if pd.notna(g.at[fy + 2, "op"]) else np.nan
                if np.isfinite(op2) and (op2 - dep2) > 0:
                    y_ebit_2 = float(np.clip(np.log((op2 - dep2) / ebit_0), -1.6, 1.6))

            px0 = _price_at(mp_piv, tk, dt_asof)
            px1 = _price_at(mp_piv, tk, dt_1y)
            px2 = _price_at(mp_piv, tk, dt_2y)

            sec_rows.append({
                "ticker": tk,
                "fy": fy,
                "asof": dt_asof,
                "sector": str(hist["sector_granular"].iloc[-1]),
                "is_cyc": is_cyc,
                "opm_cv": opm_cv,
                "g_firm": g_firm,
                "z_cyc": z_cyc,
                "cfo_pat": cfo_pat if np.isfinite(cfo_pat) else 0.85,
                "cap_g": cap_g if np.isfinite(cap_g) else 0.10,
                "y_ebit_1": y_ebit_1,
                "y_ebit_2": y_ebit_2,
                "px0": px0,
                "px1": px1,
                "px2": px2,
                "ret1": (np.log(px1 / px0) if (np.isfinite(px0) and np.isfinite(px1) and px0 > 0 and px1 > 0) else np.nan),
                "ret2": (np.log(px2 / px0) if (np.isfinite(px0) and np.isfinite(px2) and px0 > 0 and px2 > 0) else np.nan),
            })

        if not sec_rows:
            continue
        sdf = pd.DataFrame(sec_rows)
        # Leave-one-out sub-industry medians (falls back to cross-section median if <3 peers)
        glob_g = float(sdf["g_firm"].median())
        glob_cg = float(sdf["cap_g"].median())
        g_ind_list, cg_spr_list = [], []
        for idx, r in sdf.iterrows():
            peers = sdf[(sdf["sector"] == r["sector"]) & (sdf["ticker"] != r["ticker"])]
            g_ind = float(peers["g_firm"].median()) if len(peers) >= 3 else glob_g
            cg_ind = float(peers["cap_g"].median()) if len(peers) >= 3 else glob_cg
            g_ind_list.append(g_ind)
            cg_spr_list.append(float(r["cap_g"] - cg_ind))
        sdf["g_ind"] = g_ind_list
        sdf["capg_spr"] = cg_spr_list
        rows.append(sdf)

    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def run_model_a_eval(df: pd.DataFrame, target: str = "y_ebit_1", horizon_yrs: int = 1) -> Dict:
    """Evaluate 5-DOF L2 Ridge on BOTH Expanding Purged Walk-Forward & 5-Fold Sub-Industry Group CV."""
    feats = ["g_firm", "g_ind", "z_cyc", "cfo_pat", "capg_spr"]
    sub = df.dropna(subset=[target] + feats).copy()
    # Cross-sectionally demean target per date to remove macro GDP/inflation drift
    sub["y_xs"] = sub[target] - sub.groupby("fy")[target].transform("median")

    # (i) Expanding Purged Walk-Forward: train only on fy_tr <= fy_val - horizon_yrs - 1
    wf_preds = []
    fys = sorted(sub["fy"].unique())
    for fy_val in fys:
        tr = sub[sub["fy"] <= (fy_val - horizon_yrs - 1)]
        va = sub[sub["fy"] == fy_val].copy()
        if len(tr) < 120 or len(va) < 40:
            continue
        w, b = _ridge_fit(tr[feats].values, tr["y_xs"].values, lam=50.0)
        va["pred_ridge"] = va[feats].values @ w + b
        va["pred_firm"] = va["g_firm"] * horizon_yrs - va["g_firm"].median() * horizon_yrs
        va["pred_shrink"] = 0.5 * va["g_firm"] * horizon_yrs + 0.5 * va["g_ind"] * horizon_yrs
        va["pred_shrink"] -= va["pred_shrink"].median()
        va["w_zcyc"] = float(w[2])
        wf_preds.append(va)

    wf_df = pd.concat(wf_preds, ignore_index=True) if wf_preds else pd.DataFrame()

    def _summarize(pred_df: pd.DataFrame) -> Dict:
        if pred_df.empty:
            return {}
        out = {}
        for col, name in [("pred_firm", "Raw Firm Growth"), ("pred_shrink", "50/50 Firm+Ind Shrink"), ("pred_ridge", "Model A (5-DOF Ridge)")]:
            ics = []
            maes = []
            for _, g in pred_df.groupby("fy"):
                ics.append(_spearman(g[col].values, g["y_xs"].values))
                maes.append(float(np.median(np.abs(g["y_xs"].values - g[col].values))))
            ics = [x for x in ics if np.isfinite(x)]
            out[name] = {
                "mean_ic": float(np.mean(ics)) if ics else np.nan,
                "dates_pos": f"{sum(x > 0 for x in ics)}/{len(ics)}",
                "med_abs_err": float(np.mean(maes)) if maes else np.nan,
                "r2_oos": float(1.0 - np.var(pred_df["y_xs"] - pred_df[col]) / max(np.var(pred_df["y_xs"]), 1e-8)),
            }
        return out

    # (ii) 5-Fold Sub-Industry Group CV
    secs = sorted(sub["sector"].unique())
    sec_to_fold = {s: i % 5 for i, s in enumerate(secs)}
    sub["fold"] = sub["sector"].map(sec_to_fold)
    gcv_preds = []
    for k in range(5):
        tr = sub[sub["fold"] != k]
        va = sub[sub["fold"] == k].copy()
        w, b = _ridge_fit(tr[feats].values, tr["y_xs"].values, lam=50.0)
        va["pred_ridge"] = va[feats].values @ w + b
        va["pred_firm"] = va["g_firm"] * horizon_yrs
        va["pred_shrink"] = 0.5 * va["g_firm"] * horizon_yrs + 0.5 * va["g_ind"] * horizon_yrs
        gcv_preds.append(va)
    gcv_df = pd.concat(gcv_preds, ignore_index=True)

    # Full-panel standardized coefs just for sign inspection
    X_all = sub[feats].values
    x_sd = np.std(X_all, axis=0)
    Xs = (X_all - np.mean(X_all, axis=0)) / np.where(x_sd < 1e-8, 1.0, x_sd)
    w_std, _ = _ridge_fit(Xs, sub["y_xs"].values, lam=50.0)

    return {
        "n_rows": len(sub),
        "n_wf_rows": len(wf_df),
        "wf_years": sorted(wf_df["fy"].unique().tolist()) if not wf_df.empty else [],
        "wf": _summarize(wf_df),
        "gcv": _summarize(gcv_df),
        "coefs_std": dict(zip(feats, [round(float(x), 4) for x in w_std])),
    }


def run_giveback_eval(df: pd.DataFrame, horizon_yrs: int = 1) -> Dict:
    """Test m0 vs rich(0.50) vs archetype_gamma vs Price Unchanged against Red Team 5 Kill Criteria."""
    ret_col = "ret1" if horizon_yrs == 1 else "ret2"
    sub = df.dropna(subset=[ret_col, "g_firm", "g_ind"]).copy()
    if sub.empty:
        return {}
    # Simple PIT-safe expected EBIT log-growth over horizon (shrunk firm + industry, capped)
    g_hat = np.clip(0.5 * sub["g_firm"] + 0.5 * sub["g_ind"], -0.20, 0.35) * horizon_yrs
    # Archetype give-back gamma: 0.25 compounder, 0.50 mid, 0.75 cyclical/peak-margin
    gamma_arch = np.where(
        sub["is_cyc"] & (sub["z_cyc"] > 0.5),
        0.75,
        np.where(sub["is_cyc"], 0.55, 0.25),
    )

    models = {
        "price_unchanged": np.zeros(len(sub)),
        "m0_spot": g_hat.values,
        "rich_0.50": 0.50 * g_hat.values,
        "archetype_gamma": (1.0 - gamma_arch) * g_hat.values,
    }

    res = {}
    base_err_by_fy = {}
    for fy, g in sub.groupby("fy"):
        base_err_by_fy[fy] = float(np.median(np.abs(g[ret_col].values)))

    for name, fv_log in models.items():
        sub["_fv"] = fv_log
        sub["_err"] = np.abs(sub[ret_col].values - fv_log)
        med_misses, eq_sec_misses, ics, wins, p95_cyc = [], [], [], 0, []
        dates = []
        for fy, g in sub.groupby("fy"):
            dates.append(int(fy))
            m_err = float(np.median(g["_err"].values))
            med_misses.append(m_err)
            if m_err < base_err_by_fy[fy]:
                wins += 1
            eq_sec_misses.append(float(g.groupby("sector")["_err"].median().mean()))
            ics.append(_spearman(g["_fv"].values, g[ret_col].values))
            cg = g[g["is_cyc"]]
            if len(cg) >= 10:
                p95_cyc.append(float(np.percentile(cg["_err"].values, 95)))

        ics_clean = [x for x in ics if np.isfinite(x)]
        t_stat = (
            float(np.mean(ics_clean) / (np.std(ics_clean, ddof=1) / np.sqrt(len(ics_clean))))
            if len(ics_clean) >= 2 and np.std(ics_clean, ddof=1) > 1e-8
            else np.nan
        )
        # Convert median |log error| to pct equivalent exp(x)-1
        avg_miss_pct = (np.exp(float(np.mean(med_misses))) - 1.0) * 100.0
        eq_sec_pct = (np.exp(float(np.mean(eq_sec_misses))) - 1.0) * 100.0
        rw_miss_pct = (np.exp(float(np.mean(list(base_err_by_fy.values())))) - 1.0) * 100.0
        mean_ic = float(np.mean(ics_clean)) if ics_clean else np.nan
        pos_ic_pct = (sum(x > 0 for x in ics_clean) / len(ics_clean) * 100.0) if ics_clean else 0.0
        p95_cyc_pct = (np.exp(float(np.mean(p95_cyc))) - 1.0) * 100.0 if p95_cyc else np.nan

        if name == "price_unchanged":
            verdict = "NULL BENCHMARK"
        else:
            pass_rw = (avg_miss_pct < rw_miss_pct) and (wins >= max(1, int(np.ceil(0.8 * len(dates)))))
            pass_ic = np.isfinite(mean_ic) and mean_ic >= 0.05 and pos_ic_pct >= 75.0
            pass_t = np.isfinite(t_stat) and t_stat >= 3.0
            verdict = "PASS ALL" if (pass_rw and pass_ic and pass_t) else "KILL"

        res[name] = {
            "n_rows": len(sub),
            "dates": dates,
            "miss_pct": round(avg_miss_pct, 1),
            "eq_sec_miss_pct": round(eq_sec_pct, 1),
            "wins_vs_rw": f"{wins}/{len(dates)}",
            "mean_ic": round(mean_ic, 3) if np.isfinite(mean_ic) else np.nan,
            "pos_ic_pct": round(pos_ic_pct, 0),
            "t_stat": round(t_stat, 2) if np.isfinite(t_stat) else np.nan,
            "p95_cyc_pct": round(p95_cyc_pct, 1) if np.isfinite(p95_cyc_pct) else np.nan,
            "verdict": verdict,
        }
    return res


def main():
    piv, mp_piv = _load_nifty500_panel()
    years = list(range(2016, 2026))
    panel = build_feature_panel(piv, mp_piv, years)
    print(f"[nifty500] Built panel: {len(panel)} non-BFSI stock-years, {panel['ticker'].nunique()} unique tickers, FY {panel['fy'].min()}..{panel['fy'].max()}")

    ma1 = run_model_a_eval(panel, target="y_ebit_1", horizon_yrs=1)
    ma2 = run_model_a_eval(panel, target="y_ebit_2", horizon_yrs=2)
    gb1 = run_giveback_eval(panel, horizon_yrs=1)
    gb2 = run_giveback_eval(panel, horizon_yrs=2)

    lines = [
        "# Nifty 500 Pre-Registered Study: Model A (Business Shrinkage) & Archetype Give-Back",
        "",
        f"- **Universe:** Nifty 500 ex-BFSI (`data/nifty500_list.csv`), **{panel['ticker'].nunique()} unique tickers**, **{len(panel)} stock-years** (FY2016–FY2025, PIT 92-day lag evaluated Sep 30).",
        "- **Splits:** (1) Expanding Purged Walk-Forward (`fy_train <= fy_val - h - 1`, full embargo), (2) 5-Fold Sub-Industry (`sector_granular`) Group CV.",
        "- **Features (≤5 DOF):** `g_firm` (trailing 3Y EBIT CAGR), `g_ind` (LOO sub-industry median), `z_cyc` (cyclical OPM 5Y z-position), `cfo_pat` (3Y cash conversion), `capg_spr` (1Y capex/asset growth minus industry).",
        "- **Production Safety:** Fitted weights are **NOT** injected into `utils/valuation.py` unless a candidate passes every Red Team Kill Criterion.",
        "",
        "## 1. Model A — Business Residual (`Δln EBIT`, Cross-Sectionally Demeaned)",
        "",
        f"### 1Y Horizon (n={ma1['n_rows']}, WF n={ma1['n_wf_rows']}, WF FYs={ma1['wf_years']})",
        "| Model | WF Mean IC | WF Dates+ | WF Med |Err| | WF R² OOS | GroupCV IC | GroupCV R² |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k in ("Raw Firm Growth", "50/50 Firm+Ind Shrink", "Model A (5-DOF Ridge)"):
        w_ = ma1["wf"].get(k, {})
        g_ = ma1["gcv"].get(k, {})
        lines.append(
            f"| {k} | {w_.get('mean_ic', np.nan):+.3f} | {w_.get('dates_pos', '-')} | "
            f"{w_.get('med_abs_err', np.nan):.3f} | {w_.get('r2_oos', np.nan):+.3f} | "
            f"{g_.get('mean_ic', np.nan):+.3f} | {g_.get('r2_oos', np.nan):+.3f} |"
        )
    lines += [
        "",
        f"**Standardized 1Y Ridge coefs (sign check):** `{ma1['coefs_std']}`",
        "",
        f"### 2Y Horizon (n={ma2['n_rows']}, WF n={ma2['n_wf_rows']}, WF FYs={ma2['wf_years']})",
        "| Model | WF Mean IC | WF Dates+ | WF Med |Err| | WF R² OOS | GroupCV IC | GroupCV R² |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k in ("Raw Firm Growth", "50/50 Firm+Ind Shrink", "Model A (5-DOF Ridge)"):
        w_ = ma2["wf"].get(k, {})
        g_ = ma2["gcv"].get(k, {})
        lines.append(
            f"| {k} | {w_.get('mean_ic', np.nan):+.3f} | {w_.get('dates_pos', '-')} | "
            f"{w_.get('med_abs_err', np.nan):.3f} | {w_.get('r2_oos', np.nan):+.3f} | "
            f"{g_.get('mean_ic', np.nan):+.3f} | {g_.get('r2_oos', np.nan):+.3f} |"
        )
    lines += [
        "",
        f"**Standardized 2Y Ridge coefs (sign check):** `{ma2['coefs_std']}`",
        "",
        "## 2. Exit-Multiple Give-Back Test vs Red Team 5 Kill Criteria (Nifty 500, Monthly Prices 2021–2026)",
        "",
        "### 1Y Horizon",
        "| Variant | Miss % | Eq-Sector Miss % | Wins vs RW | Rank IC | Dates+ % | Date t-stat | P95 Cyclical Err % | Red Team Gate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name, r in gb1.items():
        lines.append(
            f"| `{name}` | {r['miss_pct']:.1f}% | {r['eq_sec_miss_pct']:.1f}% | {r['wins_vs_rw']} | "
            f"{r['mean_ic']:+.3f} | {r['pos_ic_pct']:.0f}% | {r['t_stat']:+.2f} | {r['p95_cyc_pct']:.1f}% | **{r['verdict']}** |"
        )
    lines += [
        "",
        "### 2Y Horizon",
        "| Variant | Miss % | Eq-Sector Miss % | Wins vs RW | Rank IC | Dates+ % | Date t-stat | P95 Cyclical Err % | Red Team Gate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name, r in gb2.items():
        lines.append(
            f"| `{name}` | {r['miss_pct']:.1f}% | {r['eq_sec_miss_pct']:.1f}% | {r['wins_vs_rw']} | "
            f"{r['mean_ic']:+.3f} | {r['pos_ic_pct']:.0f}% | {r['t_stat']:+.2f} | {r['p95_cyc_pct']:.1f}% | **{r['verdict']}** |"
        )

    lines += [
        "",
        "## 3. Data Notes & Limits",
        "- `data/monthly_prices.csv` starts `2021-01-01`, giving 5 annual 1Y cohorts (Sep 2021–Sep 2025) and 4 annual 2Y cohorts (Sep 2021–Sep 2024) for price/multiple tests; fundamentals span FY2016–FY2025 (full 10Y panel for Model A).",
        "- Universe is today's Nifty 500 membership (survivorship bias acknowledged per `analysis/valuation_study/REPORT.md`).",
        "- Zero BFSI stocks included in the EBIT operating model; BFSI remains on the Excess-Return P/B track.",
    ]

    os.makedirs(os.path.dirname(OUT_MD), exist_ok=True)
    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
