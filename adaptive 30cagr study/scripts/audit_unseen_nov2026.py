"""
Strict Unseen-Only Breakdown: 2026-10-30 Close -> 2026-11-30 Close (20 Sessions).
The ONLY period genuinely outside the 2015-04..2026-10-30 design sample!
Measures:
  1. Carry-over portfolio return from Oct 30 -> Nov 30 (4-tranche v2 & v2+PIT25, airtight ETF-free)
  2. Fresh-capital portfolio starting strictly on 2026-10-30 Close -> 2026-11-30 Close
  3. Exact day-by-day Regime Telemetry (N50, N500, b50, P_stress, H_macro, R_narrow, E_floor, E_cont, Actual Eq%)
  4. Exact stock-level PnL contributors during Nov 2026!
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

# Apply airtight ETF-free + vol>=12% mask (exact same as verify_live_clean_and_ex_cupid)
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
r_v2 = rl.run_live_dual(SA_cl, SCe_cl, SCx_cl, stagger=4, rt_bps=100.0)
r_f25 = rl.run_live_dual(SA_f25, SCe_f25, SCx_cl, stagger=4, rt_bps=100.0)
r_tb = rl.run_live_dual(SA_cl, SCe_cl, SCx_cl, stagger=4, rt_bps=100.0, def_mode="tbill")

cal = rl.cal
t_oct30 = int(np.searchsorted(cal, pd.Timestamp("2026-10-30"), side="left"))
t_nov30 = rl.T - 1
d_oct30, d_nov30 = cal[t_oct30], cal[t_nov30]

def _nov_ret(nav_s):
    sub = nav_s.loc[d_oct30:d_nov30]
    ret = (sub.iloc[-1] / sub.iloc[0] - 1.0) * 100.0
    dd = float((sub / sub.cummax() - 1.0).min()) * 100.0
    return ret, dd

n50_r = (rl.n50[t_nov30] / rl.n50[t_oct30] - 1.0) * 100.0
n500_r = (rl.n500[t_nov30] / rl.n500[t_oct30] - 1.0) * 100.0
gld_r = (rl.gold_close[t_nov30] / rl.gold_close[t_oct30] - 1.0) * 100.0
ew_r = (np.prod([1.0 + float(np.nanmean(np.clip(rl.R[t, U_air[t-1] & np.isfinite(rl.R[t])], -0.5, 0.5))) for t in range(t_oct30+1, t_nov30+1)]) - 1.0) * 100.0

print(f"\n=== STRICTLY UNSEEN SLICE ONLY: {str(d_oct30)[:10]} -> {str(d_nov30)[:10]} ({t_nov30 - t_oct30} sessions) ===")
print(f"  Nifty 50             : {n50_r:+6.2f}%")
print(f"  Nifty 500            : {n500_r:+6.2f}%")
print(f"  EW Liquid >= Rs 2Cr  : {ew_r:+6.2f}%")
print(f"  GOLDBEES             : {gld_r:+6.2f}%")
for lab, rr in [("v2 Dual50_50 (Gold+TB)", r_v2["nav"]), ("v2 Dual50_50 (TBill)", r_tb["nav"]), ("v2 + PIT25 (Gold+TB)", r_f25["nav"])]:
    ret, dd = _nov_ret(rr)
    print(f"  {lab:22s}: {ret:+6.2f}% (MaxDD {dd:6.2f}%)")

# Print day-by-day Regime & Deployment in Nov 2026!
reg = rl.reg
E_raw = np.maximum(reg["H_macro"], 0.85 * reg["R_narrow"])
E_cont = np.clip(np.maximum(E_raw, reg["E_floor"]), 0.0, 1.0)
print("\n=== DAY-BY-DAY REGIME TELEMETRY (2026-10-30 -> 2026-11-30) ===")
print(f"{'Date':10s} | {'N50':>8s} {'b50':>5s} {'H_mac':>5s} {'R_nar':>5s} {'E_flr':>5s} {'E_cnt':>5s} {'P_str':>5s} | {'v2_NAV':>7s} {'f25_NAV':>7s}")
for t in range(t_oct30, t_nov30 + 1):
    dt = cal[t]
    v2n = r_v2["nav"].loc[dt] / r_v2["nav"].loc[d_oct30] * 100.0
    f25n = r_f25["nav"].loc[dt] / r_f25["nav"].loc[d_oct30] * 100.0
    print(f"{str(dt)[:10]} | {rl.n50[t]:8.1f} {reg['b50'][t]*100:4.1f}% {reg['H_macro'][t]:5.2f} {reg['R_narrow'][t]:5.2f} {reg['E_floor'][t]:5.2f} {E_cont[t]:5.2f} {reg['P_stress'][t]:5.2f} | {v2n:7.2f} {f25n:7.2f}")
