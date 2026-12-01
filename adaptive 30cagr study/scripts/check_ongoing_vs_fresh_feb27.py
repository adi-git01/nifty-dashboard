"""
Direct Audit of User's Exact Point:
Compare:
  (A) Fresh-Cash Start on 2026-02-27 (starts 100% cash -> E_entry=11% keeps 89% cash in March!)
  (B) Already-Invested Ongoing Portfolio (running continuously since 2025-11-12 -> enters Feb 27 holding stocks!)
across March 2026 AND the full 2026-02-27 -> 2026-11-30 window (airtight ETF-free, 100 bps RT).
"""
import os, re, sys
import numpy as np
import pandas as pd
from scipy.stats import norm

BRAIN = r"C:\Users\adity\.gemini\antigravity\brain\40c6abb7-9cd2-4dc5-b585-90209394eacd"
REPO = os.path.join(BRAIN, "scratch", "repo_live")
OUT_DIR = os.path.join(BRAIN, "scratch", "adaptive_30cagr")
sys.path.insert(0, REPO)
sys.path.insert(0, OUT_DIR)

import run_live_feb27_to_nov30_2026 as rl

# Airtight ETF-free + vol>=12%
eq_l = pd.read_csv(os.path.join(REPO, "EQUITY_L.csv"))
eq_l.columns = [c.strip().upper() for c in eq_l.columns]
eq_l_set = set(eq_l["SYMBOL"].astype(str).str.strip().str.upper())
bad_liq = [j for j, s in enumerate(rl.syms) if (s not in eq_l_set and re.search(r"(LIQ|GOLD|SILV|GILT|ETF|BEES|NIFTY|SENSEX|CASH|SDL|BOND|DEBT|OVERNIGHT|MID150|SML250|ALPHA|LOWVOL|MOM)", s, re.I))]
U_air = rl.U_2cr.copy()
for j in bad_liq:
    U_air[:, j] = False
U_air &= (np.isfinite(rl.vol_63) & (rl.vol_63 >= 0.12))

z_res = rl.cs_gauss(rl.res_ir, U_air); z_fj = rl.cs_gauss(rl.fip_j, U_air); z_fp = rl.cs_gauss(rl.fip_ppos, U_air)
z_fip = z_fp - z_fj
z_res_d = z_res * (1.0 - 0.5 * np.where(np.isfinite(norm.cdf(z_fj)), norm.cdf(z_fj), 0.5))
z_r6 = rl.cs_gauss(rl.ret_6_10, U_air); z_r12 = rl.cs_gauss(rl.ret_12_1, U_air); z_52 = rl.cs_gauss(rl.prox_52w, U_air)
valid = np.isfinite(z_res_d) & np.isfinite(z_fip)

SA_cl = np.where(valid, (0.30 * np.nan_to_num(z_res_d, 0.0) + 0.25 * np.nan_to_num(z_fip, 0.0)
                         + 0.15 * np.nan_to_num(z_r6, 0.0) + 0.15 * np.nan_to_num(z_r12, 0.0)) / 0.85, np.nan)
q_sc = 0.55 * np.nan_to_num(z_res_d, 0.0) + 0.45 * np.nan_to_num(z_fip, 0.0)
v_sc = (0.35 * np.nan_to_num(z_r6, 0.0) + 0.30 * np.nan_to_num(z_r12, 0.0) + 0.15 * np.nan_to_num(z_52, 0.0)) / 0.80
SCe_cl = np.full((rl.T, rl.N), np.nan, dtype=np.float32)
for t in range(252, rl.T):
    ok = U_air[t] & valid[t]
    if ok.sum() < 40: continue
    m = ok & (q_sc[t] >= np.nanpercentile(q_sc[t, ok], 75.0))
    SCe_cl[t, m] = v_sc[t, m]
SCx_cl = np.where(valid, 0.45 * q_sc + 0.55 * v_sc, np.nan)
SA_f25 = np.where(np.isfinite(SA_cl), 0.75 * SA_cl + 0.25 * rl.z_fund, np.nan)
SCe_f25 = np.where(np.isfinite(SCe_cl), 0.75 * SCe_cl + 0.25 * rl.z_fund, np.nan)

rl.U_2cr = U_air
cal = rl.cal
t_feb27 = int(np.searchsorted(cal, pd.Timestamp("2026-02-27"), side="left"))
t_mar31 = int(np.searchsorted(cal, pd.Timestamp("2026-03-31"), side="right")) - 1
t_end = rl.T - 1
d_feb27, d_mar31, d_end = cal[t_feb27], cal[t_mar31], cal[t_end]

# (A) Fresh cash starting on 2026-02-27
rl.t_feb27 = t_feb27
fresh_v2 = rl.run_live_dual(SA_cl, SCe_cl, SCx_cl, stagger=4, rt_bps=100.0)
fresh_f25 = rl.run_live_dual(SA_f25, SCe_f25, SCx_cl, stagger=4, rt_bps=100.0)

# (B) Ongoing portfolio running continuously since t=253 (2025-11-18)!
rl.t_feb27 = 253
ongo_v2 = rl.run_live_dual(SA_cl, SCe_cl, SCx_cl, stagger=4, rt_bps=100.0)
ongo_f25 = rl.run_live_dual(SA_f25, SCe_f25, SCx_cl, stagger=4, rt_bps=100.0)

# Measure equity exposure specifically at 2026-02-27 and during March 2026!
def _slice_stats(nav_s, label):
    sub_all = nav_s.loc[d_feb27:d_end]
    sub_mar = nav_s.loc[d_feb27:d_mar31]
    mar_ret = (sub_mar.iloc[-1] / sub_mar.iloc[0] - 1.0) * 100.0
    mar_dd = float((sub_mar / sub_mar.cummax() - 1.0).min()) * 100.0
    m = rl.metrics_window(sub_all)
    print(f"  {label:38s} | Mar Ret={mar_ret:+6.2f}% (Mar DD={mar_dd:6.2f}%) | 9M Tot={m['tot_ret']:+6.2f}% (CAGR {m['cagr']:+6.2f}%) | 9M MaxDD={m['max_dd']:6.2f}% | SR={m['sharpe']:4.2f}")

# Check exact E_cont on 2026-02-27 & throughout Feb/Mar 2026
reg = rl.reg
E_raw = np.maximum(reg["H_macro"], 0.85 * reg["R_narrow"])
E_cont = np.clip(np.maximum(E_raw, reg["E_floor"]), 0.0, 1.0)
print(f"\n=== E_cont ON 2026-02-27: {E_cont[t_feb27]*100:.1f}% | Avg Feb 2026: {E_cont[t_feb27-19:t_feb27+1].mean()*100:.1f}% | Avg Mar 2026: {E_cont[t_feb27+1:t_mar31+1].mean()*100:.1f}% | Max P_stress Mar: {reg['P_stress'][t_feb27+1:t_mar31+1].max():.2f} ===")
print(f"=== Nifty 50 March 2026: {(rl.n50[t_mar31]/rl.n50[t_feb27]-1)*100:+.2f}% | Nifty 500 March 2026: {(rl.n500[t_mar31]/rl.n500[t_feb27]-1)*100:+.2f}% ===\n")

print("=== FRESH-CASH START (27 FEB) vs ALREADY-INVESTED ONGOING PORTFOLIO (SINCE NOV 2025) ===")
_slice_stats(fresh_v2["nav"],  "A1. Fresh Cash on Feb 27: v2")
_slice_stats(ongo_v2["nav"],   "B1. ALREADY INVESTED:     v2")
_slice_stats(fresh_f25["nav"], "A2. Fresh Cash on Feb 27: v2+PIT25")
_slice_stats(ongo_f25["nav"],  "B2. ALREADY INVESTED:     v2+PIT25")
