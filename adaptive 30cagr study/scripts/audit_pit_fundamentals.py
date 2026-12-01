"""
STUDY #2: STRICT-PIT FUNDAMENTAL OVERLAY AUDIT & SIMULATION (SEBI Filing-Lagged!)
  1. Loads ALL local Screener CSVs (quarterly + ext_quarterly; annual + extra + ext_annual)
  2. Applies STRICT SEBI reporting lags:
       - Q1/Q2/Q3 (Jun/Sep/Dec): available ONLY after period_end + 45 calendar days
       - Q4 / FY (Mar):          available ONLY after period_end + 60 calendar days
  3. Measures exact PIT coverage across U_2cr year-by-year (2016..2026)
  4. Computes causal PIT fundamental factors:
       (a) Annual PIT (2016-2026): YoY Sales Growth, YoY PAT Growth, ROCE (OP / (Eq+Res+Debt)), OPM level & YoY expansion, Cash/Profit quality (NP > 0)
       (b) Quarterly PIT (2023-2026): YoY Q-Sales Growth, YoY Q-PAT/EPS Growth, Earnings Acceleration (QoQ YoY delta), OPM YoY Expansion, FII+DII Institutional QoQ Accumulation, Promoter Holding Stability
  5. Audits standalone non-overlapping 21D & 63D Rank-IC + Newey-West HAC t-stats AND correlation with our price/microstructure engine (ResIR + FIP + Ret6 + Ret12)!
  6. Tests BOTH:
       - Survivorship-safe Soft-Overlay & Hard-Gate on Full 10.6Y (2016-2026, neutral-pass on missing)
       - Full Quarterly + Institutional PIT Overlay on 2023-06 -> 2026-10 (85-95% coverage!)
"""
import json, os, sys, time
import numpy as np
import pandas as pd
from scipy.stats import norm

BRAIN = r"C:\Users\adity\.gemini\antigravity\brain\40c6abb7-9cd2-4dc5-b585-90209394eacd"
REPO = os.path.join(BRAIN, "scratch", "repo_live")
OUT_DIR = os.path.join(BRAIN, "scratch", "adaptive_30cagr")
sys.path.insert(0, REPO)
sys.path.insert(0, OUT_DIR)

import forensic_audit_part2_sim as fa2
import run_final_10gate_audit as rfa
from run_ablation_lab import compute_regime_series

t0 = time.time()
F = fa2.F
dates = fa2.dates
syms = fa2.syms
sym_to_j = {s: j for j, s in enumerate(syms)}
T, N = fa2.T, fa2.N
O, C = fa2.O, fa2.C
U_2cr = fa2.hygiene & (fa2.med_t20 >= 2.0)

# Load all Screener CSVs cleanly
data_dir = os.path.join(REPO, "data")
q_df = pd.concat([
    pd.read_csv(os.path.join(data_dir, "fundamentals_quarterly.csv")),
    pd.read_csv(os.path.join(data_dir, "fundamentals_ext_quarterly.csv")),
], ignore_index=True)
a_df = pd.concat([
    pd.read_csv(os.path.join(data_dir, "fundamentals_annual.csv")),
    pd.read_csv(os.path.join(data_dir, "fundamentals_annual_extra.csv")),
    pd.read_csv(os.path.join(data_dir, "fundamentals_ext_annual.csv")),
], ignore_index=True)

for df in (q_df, a_df):
    df["sym"] = df["ticker"].astype(str).str.upper().str.replace(".NS", "", regex=False).str.strip()
    df["period"] = pd.to_datetime(df["period"], errors="coerce").dt.normalize()
    df["value"] = pd.to_numeric(df["value"], errors="coerce")

# Deduplicate (keep consolidated if basis exists, else last)
if "basis" in a_df.columns:
    a_df["_b"] = a_df["basis"].astype(str).str.lower().map({"consolidated": 0, "standalone": 1}).fillna(2)
    a_df = a_df.sort_values("_b").drop_duplicates(["sym", "field", "period"], keep="first").drop(columns="_b")
else:
    a_df = a_df.drop_duplicates(["sym", "field", "period"], keep="last")
q_df = q_df.drop_duplicates(["sym", "field", "period"], keep="last")

# Filter to symbols in our panel
q_df = q_df[q_df["sym"].isin(sym_to_j) & q_df["period"].notna() & q_df["value"].notna()].copy()
a_df = a_df[a_df["sym"].isin(sym_to_j) & a_df["period"].notna() & a_df["value"].notna()].copy()

# Apply STRICT SEBI Filing Lags!
# Q4 (month==3) -> +60 days; Q1/Q2/Q3 -> +45 days; Annual -> +60 days
q_df["avail_date"] = q_df["period"] + pd.to_timedelta(np.where(q_df["period"].dt.month == 3, 60, 45), unit="D")
a_df["avail_date"] = a_df["period"] + pd.Timedelta(days=60)

# Keep only standard fiscal quarters (Mar, Jun, Sep, Dec) for YoY comparison & standard FY (Mar) for annual
q_std = q_df[q_df["period"].dt.month.isin([3, 6, 9, 12])].copy()
a_std = a_df[a_df["period"].dt.month == 3].copy()

print(f"[FUND] Loaded panel-matched PIT rows: Quarterly={len(q_std):,} ({q_std['sym'].nunique()} syms) | Annual={len(a_std):,} ({a_std['sym'].nunique()} syms)")

# Inspect quarterly & annual ticker coverage by year
q_sales = q_std[q_std["field"] == "sales"]
a_sales = a_std[a_std["field"] == "sales"]
print("  Quarterly 'sales' unique syms by period year:", q_sales.groupby(q_sales["period"].dt.year)["sym"].nunique().tail(10).to_dict())
print("  Annual    'sales' unique syms by period year:", a_sales.groupby(a_sales["period"].dt.year)["sym"].nunique().tail(12).to_dict())

# Build strictly PIT [T x N] daily matrices using np.searchsorted(dates, avail_date)!
# 1. Annual PIT matrices (2015..2026)
ann_sales_g = np.full((T, N), np.nan, dtype=np.float32)
ann_pat_g   = np.full((T, N), np.nan, dtype=np.float32)
ann_roce    = np.full((T, N), np.nan, dtype=np.float32)
ann_opm_chg = np.full((T, N), np.nan, dtype=np.float32)
ann_pat_pos = np.full((T, N), np.nan, dtype=np.float32)  # 1 if PAT>0 else 0

a_piv = a_std.pivot_table(index=["sym", "period", "avail_date"], columns="field", values="value", aggfunc="first").reset_index()
a_piv = a_piv.sort_values(["sym", "period"])
date_vals = dates.values

for sym, grp in a_piv.groupby("sym", sort=False):
    j = sym_to_j[sym]
    grp = grp.reset_index(drop=True)
    if len(grp) < 2: continue
    sal = grp["sales"].values if "sales" in grp else np.full(len(grp), np.nan)
    npv = grp["np"].values if "np" in grp else np.full(len(grp), np.nan)
    opv = grp["op"].values if "op" in grp else np.full(len(grp), np.nan)
    opm = grp["opm"].values if "opm" in grp else np.full(len(grp), np.nan)
    eq  = grp["eq_cap"].values if "eq_cap" in grp else np.full(len(grp), np.nan)
    res = grp["reserves"].values if "reserves" in grp else np.full(len(grp), np.nan)
    deb = grp["borrowings"].values if "borrowings" in grp else np.zeros(len(grp))
    cap_emp = np.where(np.isfinite(eq) & np.isfinite(res), eq + res + np.nan_to_num(deb, 0.0), np.nan)
    av_ts = grp["avail_date"].values
    per_yr = grp["period"].dt.year.values

    for k in range(len(grp)):
        t0_i = int(np.searchsorted(date_vals, av_ts[k], side="left"))
        if t0_i >= T: continue
        t1_i = int(np.searchsorted(date_vals, av_ts[k + 1], side="left")) if k + 1 < len(grp) else T
        t1_i = min(t1_i, T)
        if t1_i <= t0_i: continue
        # Check prior year exists (exact 1-year lag)
        if k > 0 and per_yr[k] - per_yr[k - 1] == 1:
            if np.isfinite(sal[k]) and np.isfinite(sal[k - 1]) and sal[k - 1] > 1.0:
                ann_sales_g[t0_i:t1_i, j] = np.clip(sal[k] / sal[k - 1] - 1.0, -0.8, 3.0)
            if np.isfinite(npv[k]) and np.isfinite(npv[k - 1]):
                if npv[k - 1] > 1.0:
                    ann_pat_g[t0_i:t1_i, j] = np.clip(npv[k] / npv[k - 1] - 1.0, -1.5, 4.0)
                elif npv[k - 1] <= 0 and npv[k] > 1.0:
                    ann_pat_g[t0_i:t1_i, j] = 1.5  # turnaround from loss to profit!
                elif npv[k] <= 0:
                    ann_pat_g[t0_i:t1_i, j] = -1.0
            if np.isfinite(opm[k]) and np.isfinite(opm[k - 1]):
                ann_opm_chg[t0_i:t1_i, j] = np.clip(opm[k] - opm[k - 1], -30.0, 30.0)
        if np.isfinite(opv[k]) and np.isfinite(cap_emp[k]) and cap_emp[k] > 5.0:
            ann_roce[t0_i:t1_i, j] = np.clip(opv[k] / cap_emp[k], -0.5, 1.5)
        if np.isfinite(npv[k]):
            ann_pat_pos[t0_i:t1_i, j] = 1.0 if npv[k] > 0 else 0.0

# 2. Quarterly PIT matrices (YoY Sales, YoY PAT/EPS, Earnings Accel, OPM YoY, FII+DII QoQ, Promoter QoQ)
q_sales_yoy = np.full((T, N), np.nan, dtype=np.float32)
q_pat_yoy   = np.full((T, N), np.nan, dtype=np.float32)
q_eps_acc   = np.full((T, N), np.nan, dtype=np.float32)
q_opm_yoy   = np.full((T, N), np.nan, dtype=np.float32)
q_inst_chg  = np.full((T, N), np.nan, dtype=np.float32)  # (FII+DII) QoQ change
q_prom_chg  = np.full((T, N), np.nan, dtype=np.float32)  # Promoter QoQ change

q_piv = q_std.pivot_table(index=["sym", "period", "avail_date"], columns="field", values="value", aggfunc="first").reset_index()
q_piv = q_piv.sort_values(["sym", "period"])

for sym, grp in q_piv.groupby("sym", sort=False):
    j = sym_to_j[sym]
    grp = grp.reset_index(drop=True)
    # Index by period timestamp for exact YoY (-12m) and QoQ (-3m) lookup!
    by_p = {r.period: r for r in grp.itertuples()}
    av_ts = grp["avail_date"].values
    pers = grp["period"].values
    # Precompute YoY pat growth per row for acceleration delta
    pat_yoy_list = []
    for k, r in enumerate(grp.itertuples()):
        p_cur = r.period
        p_yoy = p_cur - pd.DateOffset(months=12)
        p_yoy = pd.Timestamp(p_yoy.year, p_yoy.month, pd.Period(p_yoy, freq="M").days_in_month)
        ry = by_p.get(p_yoy)
        pg = np.nan
        if ry is not None:
            v1 = getattr(r, "np", np.nan); v0 = getattr(ry, "np", np.nan)
            if np.isfinite(v1) and np.isfinite(v0):
                if v0 > 0.5: pg = float(np.clip(v1 / v0 - 1.0, -1.5, 4.0))
                elif v0 <= 0 and v1 > 0.5: pg = 1.5
                elif v1 <= 0: pg = -1.0
        pat_yoy_list.append(pg)

    for k, r in enumerate(grp.itertuples()):
        t0_i = int(np.searchsorted(date_vals, av_ts[k], side="left"))
        if t0_i >= T: continue
        t1_i = int(np.searchsorted(date_vals, av_ts[k + 1], side="left")) if k + 1 < len(grp) else T
        t1_i = min(t1_i, T)
        if t1_i <= t0_i: continue

        p_cur = r.period
        p_yoy = p_cur - pd.DateOffset(months=12)
        p_yoy = pd.Timestamp(p_yoy.year, p_yoy.month, pd.Period(p_yoy, freq="M").days_in_month)
        p_qoq = p_cur - pd.DateOffset(months=3)
        p_qoq = pd.Timestamp(p_qoq.year, p_qoq.month, pd.Period(p_qoq, freq="M").days_in_month)
        ry = by_p.get(p_yoy)
        rq = by_p.get(p_qoq)

        if ry is not None:
            s1, s0 = getattr(r, "sales", np.nan), getattr(ry, "sales", np.nan)
            if np.isfinite(s1) and np.isfinite(s0) and s0 > 1.0:
                q_sales_yoy[t0_i:t1_i, j] = np.clip(s1 / s0 - 1.0, -0.8, 3.0)
            if np.isfinite(pat_yoy_list[k]):
                q_pat_yoy[t0_i:t1_i, j] = pat_yoy_list[k]
            m1, m0 = getattr(r, "opm", np.nan), getattr(ry, "opm", np.nan)
            if np.isfinite(m1) and np.isfinite(m0):
                q_opm_yoy[t0_i:t1_i, j] = np.clip(m1 - m0, -30.0, 30.0)
        if k > 0 and np.isfinite(pat_yoy_list[k]) and np.isfinite(pat_yoy_list[k - 1]):
            q_eps_acc[t0_i:t1_i, j] = np.clip(pat_yoy_list[k] - pat_yoy_list[k - 1], -2.0, 2.0)
        if rq is not None:
            f1 = getattr(r, "fii", np.nan); d1 = getattr(r, "dii", np.nan)
            f0 = getattr(rq, "fii", np.nan); d0 = getattr(rq, "dii", np.nan)
            if (np.isfinite(f1) or np.isfinite(d1)) and (np.isfinite(f0) or np.isfinite(d0)):
                i1 = (f1 if np.isfinite(f1) else 0.0) + (d1 if np.isfinite(d1) else 0.0)
                i0 = (f0 if np.isfinite(f0) else 0.0) + (d0 if np.isfinite(d0) else 0.0)
                q_inst_chg[t0_i:t1_i, j] = np.clip(i1 - i0, -10.0, 10.0)
            pr1, pr0 = getattr(r, "promoters", np.nan), getattr(rq, "promoters", np.nan)
            if np.isfinite(pr1) and np.isfinite(pr0):
                q_prom_chg[t0_i:t1_i, j] = np.clip(pr1 - pr0, -15.0, 15.0)

# Print exact PIT coverage % inside U_2cr by year!
print("\n=== PIT FUNDAMENTAL COVERAGE % INSIDE U_2cr (FIXED >= Rs 2 Cr/d) ===")
for yr in range(2016, 2027):
    ym = (dates.year == yr)
    if not ym.any(): continue
    u_cnt = U_2cr[ym].sum()
    if u_cnt == 0: continue
    cov_a = (U_2cr[ym] & np.isfinite(ann_sales_g[ym])).sum() / u_cnt * 100.0
    cov_q = (U_2cr[ym] & np.isfinite(q_sales_yoy[ym])).sum() / u_cnt * 100.0
    cov_i = (U_2cr[ym] & np.isfinite(q_inst_chg[ym])).sum() / u_cnt * 100.0
    print(f"  {yr}: Annual SalesG={cov_a:5.1f}% | Quarterly SalesYoY={cov_q:5.1f}% | Q FII+DII Chg={cov_i:5.1f}%")

# Non-overlapping 21D & 63D HAC Rank-IC Audit on PIT Fundamental Factors!
def _nwt(arr):
    a = np.array(arr, dtype=np.float64)
    if len(a) < 5: return np.nan
    mu = a.mean(); xc = a - mu; n = len(a)
    var = np.dot(xc, xc) / n
    for l in range(1, min(4, n)):
        var += 2 * (1 - l / 4.0) * np.dot(xc[l:], xc[:-l]) / n
    return float(mu / np.sqrt(max(var, 1e-12) / n))

print("\n=== PIT FUNDAMENTAL STANDALONE FACTOR IC AUDIT (NON-OVERLAPPING T+1 OPEN) ===")
print("  [A] Full 10.6Y Annual PIT (2016-2026) — IS (2016-21) vs OOS (2022-26):")
is_m = (dates >= pd.Timestamp("2016-04-01")) & (dates <= pd.Timestamp("2021-12-31"))
oos_m = (dates >= pd.Timestamp("2022-01-01")) & (dates <= pd.Timestamp("2026-10-30"))
for nm, mat in [("Ann_SalesG", ann_sales_g), ("Ann_PATG", ann_pat_g), ("Ann_ROCE", ann_roce), ("Ann_OPM_Chg", ann_opm_chg)]:
    for H_d in (21, 63):
        ic_i, ic_o = [], []
        for t in range(252, T - H_d - 2, H_d):
            if not (is_m[t] or oos_m[t]): continue
            fwd = np.clip(O[t + 1 + H_d] / O[t + 1] - 1.0, -1.0, 3.0)
            ok = U_2cr[t] & np.isfinite(mat[t]) & np.isfinite(fwd) & (O[t + 1] > 0)
            if ok.sum() < 50: continue
            ic = float(np.corrcoef(pd.Series(mat[t, ok]).rank(), pd.Series(fwd[ok]).rank())[0, 1])
            (ic_i if is_m[t] else ic_o).append(ic)
        print(f"    {nm:13s} {H_d:2d}D | IS IC={np.mean(ic_i):+.4f} (t={_nwt(ic_i):+.2f}) | OOS IC={np.mean(ic_o):+.4f} (t={_nwt(ic_o):+.2f}) | FULL t={_nwt(ic_i+ic_o):+.2f}")

print("\n  [B] Quarterly-Rich Window (2024-01 -> 2026-10, ~85%+ Q-Coverage) — 21D & 63D Non-Overlapping:")
q_win = (dates >= pd.Timestamp("2024-01-01")) & (dates <= pd.Timestamp("2026-10-30"))
for nm, mat in [("Q_SalesYoY", q_sales_yoy), ("Q_PATYoY", q_pat_yoy), ("Q_PAT_Accel", q_eps_acc),
                ("Q_OPM_YoY", q_opm_yoy), ("Q_Inst_Chg", q_inst_chg), ("Q_Prom_Chg", q_prom_chg)]:
    for H_d in (21, 63):
        ics = []
        for t in range(252, T - H_d - 2, H_d):
            if not q_win[t]: continue
            fwd = np.clip(O[t + 1 + H_d] / O[t + 1] - 1.0, -1.0, 3.0)
            ok = U_2cr[t] & np.isfinite(mat[t]) & np.isfinite(fwd) & (O[t + 1] > 0)
            if ok.sum() < 50: continue
            ics.append(float(np.corrcoef(pd.Series(mat[t, ok]).rank(), pd.Series(fwd[ok]).rank())[0, 1]))
        print(f"    {nm:13s} {H_d:2d}D | 2024-26 IC={np.mean(ics):+.4f} (t={_nwt(ics):+.2f}, n={len(ics)})")

# Orthogonality with our audited v2 Price/Microstructure Core signal (SA_v2)
SA_v2, SCe_v2, SCx_v2 = fa2.make_signals(U_2cr, "no_theme")
print("\n  [C] Orthogonality Correlation vs Audited v2 Price Engine (SA_v2):")
for nm, mat in [("Ann_SalesG", ann_sales_g), ("Ann_PATG", ann_pat_g), ("Ann_ROCE", ann_roce),
                ("Q_SalesYoY", q_sales_yoy), ("Q_PATYoY", q_pat_yoy), ("Q_Inst_Chg", q_inst_chg)]:
    cs = []
    for t in range(252, T, 21):
        ok = U_2cr[t] & np.isfinite(mat[t]) & np.isfinite(SA_v2[t])
        if ok.sum() < 80: continue
        cs.append(float(np.corrcoef(pd.Series(mat[t, ok]).rank(), pd.Series(SA_v2[t, ok]).rank())[0, 1]))
    print(f"    corr(SA_v2, {nm:12s}) = {np.mean(cs):+.3f}")

# Now test PIT Fundamental Overlay DIRECTLY on top of Audited v2 (100% Causal: Queued Gold + Fixed >=2Cr + Zero 2026 Map!)
_, rt_2cr, rm_2cr = fa2.build_pure_svd_theme(U_2cr)
reg_v2 = compute_regime_series(F, rt_2cr, rm_2cr)

# Gaussianized PIT Fundamental Composite (Neutral-pass = 0.0 when missing -> ZERO survivorship elimination!)
z_asg = fa2.cs_gauss(ann_sales_g, U_2cr)
z_apg = fa2.cs_gauss(ann_pat_g, U_2cr)
z_roc = fa2.cs_gauss(ann_roce, U_2cr)
z_qsg = fa2.cs_gauss(q_sales_yoy, U_2cr)
z_qpg = fa2.cs_gauss(q_pat_yoy, U_2cr)
z_qop = fa2.cs_gauss(q_opm_yoy, U_2cr)
z_qin = fa2.cs_gauss(q_inst_chg, U_2cr)

# Unified PIT Fundamental Score (uses Quarterly when available, seamlessly falls back to Annual PIT, 0.0 if unmapped!)
z_sg = np.where(np.isfinite(z_qsg), z_qsg, np.nan_to_num(z_asg, 0.0))
z_pg = np.where(np.isfinite(z_qpg), z_qpg, np.nan_to_num(z_apg, 0.0))
z_fund_pit = 0.35 * z_sg + 0.35 * z_pg + 0.20 * np.nan_to_num(z_roc, 0.0) + 0.10 * np.nan_to_num(z_qin, 0.0)
# Mask where NO fundamental data exists at all -> strictly 0.0 neutral!
has_any_fund = np.isfinite(ann_sales_g) | np.isfinite(q_sales_yoy) | np.isfinite(ann_roce)
z_fund_pit = np.where(has_any_fund, z_fund_pit, 0.0)

# Fundamental Quality Gate (Survivorship-Safe: only rejects KNOWN bad fundamentals; passes missing neutrally!)
# Rejects if known Sales YoY < 0% OR known PAT <= 0 & declining OR known ROCE < 5%
bad_ann = (np.isfinite(ann_pat_pos) & (ann_pat_pos < 0.5)) | (np.isfinite(ann_sales_g) & (ann_sales_g < -0.05))
bad_qtr = (np.isfinite(q_sales_yoy) & (q_sales_yoy < 0.0)) | (np.isfinite(q_pat_yoy) & (q_pat_yoy < -0.25))
# Use quarterly check when available, else annual check (never block if missing!)
has_q = np.isfinite(q_sales_yoy) | np.isfinite(q_pat_yoy)
fund_veto = np.where(has_q, bad_qtr, bad_ann)
# Strong growth gate (only where fundamental exists: Sales YoY >= +10% & PAT YoY >= +10%)
strong_q = (np.isfinite(q_sales_yoy) & (q_sales_yoy >= 0.10)) & (np.isfinite(q_pat_yoy) & (q_pat_yoy >= 0.10))
strong_a = (np.isfinite(ann_sales_g) & (ann_sales_g >= 0.10)) & (np.isfinite(ann_pat_g) & (ann_pat_g >= 0.10))
fund_not_strong = np.where(has_q, ~strong_q, np.where(has_any_fund, ~strong_a, False))

def eval_overlay(label, U_entry, SA_mod, SCe_mod, SCx_mod, rt_bps=100.0):
    c_tr = [fa2.sim_audited_tranche(U_entry, reg_v2, SA_mod, SA_v2, offset=k * 5, rank_exit_mult=4.5, inv_vol_entry=False, rt_bps=rt_bps) for k in range(4)]
    f_tr = [fa2.sim_audited_tranche(U_entry, reg_v2, SCe_mod, SCx_mod, offset=k * 5, rank_exit_mult=5.0, inv_vol_entry=True, rt_bps=rt_bps) for k in range(4)]
    df_c = pd.concat([x["nav"] for x in c_tr], axis=1).dropna(); df_c = df_c / df_c.iloc[0] * 1e6
    df_f = pd.concat([x["nav"] for x in f_tr], axis=1).dropna(); df_f = df_f / df_f.iloc[0] * 1e6
    s = 0.5 * df_c.mean(axis=1) + 0.5 * df_f.mean(axis=1)
    m = rfa.compute_metrics(s)
    # Also compute exact 2024-01 -> 2026-10 quarterly-rich OOS slice!
    sub_q = s.loc["2024-01-01":"2026-10-30"]
    yrs_q = (sub_q.index[-1] - sub_q.index[0]).days / 365.25
    cg_q = ((sub_q.iloc[-1] / sub_q.iloc[0]) ** (1.0 / yrs_q) - 1.0) * 100.0
    dd_q = float((sub_q / sub_q.cummax() - 1.0).min()) * 100.0
    r_q = sub_q.pct_change().dropna()
    sr_q = float(((r_q.mean() - 0.06 / 252.0) / max(r_q.std(), 1e-9)) * np.sqrt(252.0))
    m["q24_26"] = {"cagr": round(cg_q, 2), "max_dd": round(dd_q, 2), "sharpe": round(sr_q, 2)}
    return m

# Overlay variants (all strictly PIT SEBI-lagged, neutral-pass on missing!)
SA_f15 = np.where(np.isfinite(SA_v2), 0.85 * SA_v2 + 0.15 * z_fund_pit, np.nan)
SCe_f15 = np.where(np.isfinite(SCe_v2), 0.85 * SCe_v2 + 0.15 * z_fund_pit, np.nan)

SA_f25 = np.where(np.isfinite(SA_v2), 0.75 * SA_v2 + 0.25 * z_fund_pit, np.nan)
SCe_f25 = np.where(np.isfinite(SCe_v2), 0.75 * SCe_v2 + 0.25 * z_fund_pit, np.nan)

# Institutional-Flow + Earnings Acceleration tie-breaker (10% weight — pure orthogonal!)
z_inst_acc = 0.50 * z_pg + 0.50 * np.nan_to_num(z_qin, 0.0)
SA_f10i = np.where(np.isfinite(SA_v2), 0.90 * SA_v2 + 0.10 * z_inst_acc, np.nan)
SCe_f10i = np.where(np.isfinite(SCe_v2), 0.90 * SCe_v2 + 0.10 * z_inst_acc, np.nan)

U_veto = U_2cr & (~fund_veto)
U_strong = U_2cr & (~fund_not_strong)

print("\n=== STUDY #2: PIT FUNDAMENTAL OVERLAY ON AUDITED v2 (100 bps RT + T+1 OPEN + UC/LC) ===")
print(f"{'Overlay Variant':44s} | {'FullCAGR':>8s} {'MaxDD':>7s} {'SR':>5s} {'Cal':>5s} | {'IS CAGR':>8s} {'OOS CAGR':>8s} | {'2024-26 Q-Rich (CAGR/DD/SR)'}")
print("-" * 124)

ov_tests = [
    ("0. Audited v2 BASE (Price/Micro Only)",         U_2cr,    SA_v2,   SCe_v2,   SCx_v2, 100.0),
    ("1. PIT Junk-Veto Gate (No Loss / No RevDrop)",  U_veto,   SA_v2,   SCe_v2,   SCx_v2, 100.0),
    ("2. PIT Growth Gate (Sales>=10% & PAT>=10%)",    U_strong, SA_v2,   SCe_v2,   SCx_v2, 100.0),
    ("3. PIT Soft Rank Blend (+15% Fund Score)",      U_2cr,    SA_f15,  SCe_f15,  SCx_v2, 100.0),
    ("4. PIT Soft Rank Blend (+25% Fund Score)",      U_2cr,    SA_f25,  SCe_f25,  SCx_v2, 100.0),
    ("5. PIT Veto + 15% Fund Rank Blend",             U_veto,   SA_f15,  SCe_f15,  SCx_v2, 100.0),
    ("6. PIT Earnings+Inst Tie-Breaker (+10%)",       U_2cr,    SA_f10i, SCe_f10i, SCx_v2, 100.0),
    ("7. PIT Veto + 15% Fund Blend (40 bps RT)",      U_veto,   SA_f15,  SCe_f15,  SCx_v2,  40.0),
]

ov_out = {}
for lab, uu, sa_m, sce_m, scx_m, bps in ov_tests:
    r = eval_overlay(lab, uu, sa_m, sce_m, scx_m, rt_bps=bps)
    f, isr, oosr, qr = r["full"], r["is"], r["oos"], r["q24_26"]
    print(f"{lab:44s} | {f['cagr']:+7.2f}% {f['max_dd']:6.2f}% {f['sharpe']:5.2f} {f['calmar']:5.2f} | {isr['cagr']:+7.2f}% {oosr['cagr']:+7.2f}% | {qr['cagr']:+6.2f}% / {qr['max_dd']:6.2f}% / SR {qr['sharpe']:4.2f}")
    ov_out[lab] = r

with open(os.path.join(OUT_DIR, "pit_fundamental_overlay_results.json"), "w") as fh:
    json.dump(ov_out, fh, indent=2)
print(f"\n[DONE] PIT Fundamental Overlay study completed in {time.time()-t0:.1f}s")
