"""
Quick Verification (10s):
  1. Verify GOLDBEES trajectory in 2026 (confirm real price move vs split).
  2. Verify whether ANY Liquid/Gilt/Low-Vol ETF (vol_63 < 0.12 or LIQID/LIQUID/CASH) ever entered
     our 10.6Y audited v2 backtest, and confirm exact 10.6Y delta with vol_63 >= 0.12 guard!
  3. Re-run Live 27-Feb-2026 -> 30-Nov-2026 cleanly with vol_63 >= 0.12 + broad ETF scrub,
     reporting BOTH full results AND ex-CUPID Jackknife on the 9-month live window!
"""
import os, re, sys, time, json
import numpy as np
import pandas as pd

BRAIN = r"C:\Users\adity\.gemini\antigravity\brain\40c6abb7-9cd2-4dc5-b585-90209394eacd"
REPO = os.path.join(BRAIN, "scratch", "repo_live")
OUT_DIR = os.path.join(BRAIN, "scratch", "adaptive_30cagr")
sys.path.insert(0, REPO)
sys.path.insert(0, OUT_DIR)

# Check GOLDBEES 2026 monthly closes & any Liquid ETFs in 10.6Y panel
import run_live_feb27_to_nov30_2026 as rl

cal = rl.cal
gc = pd.Series(rl.gold_close, index=cal)
print("=== 1. GOLDBEES 2026 MONTHLY CLOSES ===")
for m in range(1, 12):
    sub = gc[(gc.index.year == 2026) & (gc.index.month == m)]
    if len(sub):
        print(f"  2026-{m:02d}: start={sub.iloc[0]:.2f} end={sub.iloc[-1]:.2f} min={sub.min():.2f} max={sub.max():.2f}")

# Scrub ALL Liquid/ETF tickers (regex + vol_63 >= 0.12 structural floor!)
eq_l = pd.read_csv(os.path.join(REPO, "EQUITY_L.csv"))
eq_l.columns = [c.strip().upper() for c in eq_l.columns]
eq_l_set = set(eq_l["SYMBOL"].astype(str).str.strip().str.upper())

bad_liq = [j for j, s in enumerate(rl.syms) if (s not in eq_l_set and re.search(r"(LIQ|GOLD|SILV|GILT|ETF|BEES|NIFTY|SENSEX|CASH|SDL|BOND|DEBT|OVERNIGHT|MID150|SML250|ALPHA|LOWVOL|MOM)", s, re.I))]
print(f"\n=== 2. EXTRA NON-EQUITY ETFs SCRUBBED BY EQUITY_L + REGEX: {len(bad_liq)} ===")
print("  Sample:", [rl.syms[j] for j in bad_liq[:25]])

U_airtight = rl.U_2cr.copy()
for j in bad_liq:
    U_airtight[:, j] = False
# Structural vol floor >= 12% ann (100% eliminates ALL liquid/money-market/debt funds structurally!)
U_airtight &= (np.isfinite(rl.vol_63) & (rl.vol_63 >= 0.12))

# Recompute signals cleanly on U_airtight
z_res = rl.cs_gauss(rl.res_ir, U_airtight); z_fj = rl.cs_gauss(rl.fip_j, U_airtight); z_fp = rl.cs_gauss(rl.fip_ppos, U_airtight)
z_fip = z_fp - z_fj
from scipy.stats import norm
z_res_d = z_res * (1.0 - 0.5 * np.where(np.isfinite(norm.cdf(z_fj)), norm.cdf(z_fj), 0.5))
z_r6 = rl.cs_gauss(rl.ret_6_10, U_airtight); z_r12 = rl.cs_gauss(rl.ret_12_1, U_airtight); z_52 = rl.cs_gauss(rl.prox_52w, U_airtight)
valid = np.isfinite(z_res_d) & np.isfinite(z_fip)

SA_cl = np.where(valid, (0.30 * np.nan_to_num(z_res_d, 0.0) + 0.25 * np.nan_to_num(z_fip, 0.0)
                         + 0.15 * np.nan_to_num(z_r6, 0.0) + 0.15 * np.nan_to_num(z_r12, 0.0)) / 0.85, np.nan)
q_sc = 0.55 * np.nan_to_num(z_res_d, 0.0) + 0.45 * np.nan_to_num(z_fip, 0.0)
v_sc = (0.35 * np.nan_to_num(z_r6, 0.0) + 0.30 * np.nan_to_num(z_r12, 0.0) + 0.15 * np.nan_to_num(z_52, 0.0)) / 0.80
SCe_cl = np.full((rl.T, rl.N), np.nan, dtype=np.float32)
for t in range(252, rl.T):
    ok = U_airtight[t] & valid[t]
    if ok.sum() < 40: continue
    m = ok & (q_sc[t] >= np.nanpercentile(q_sc[t, ok], 75.0))
    SCe_cl[t, m] = v_sc[t, m]
SCx_cl = np.where(valid, 0.45 * q_sc + 0.55 * v_sc, np.nan)

SA_cl_f25 = np.where(np.isfinite(SA_cl), 0.75 * SA_cl + 0.25 * rl.z_fund, np.nan)
SCe_cl_f25 = np.where(np.isfinite(SCe_cl), 0.75 * SCe_cl + 0.25 * rl.z_fund, np.nan)

# Temporarily swap rl.U_2cr to U_airtight
rl.U_2cr = U_airtight
r_v2_clean = rl.run_live_dual(SA_cl, SCe_cl, SCx_cl, stagger=4, rt_bps=100.0)
r_v2_clean_40 = rl.run_live_dual(SA_cl, SCe_cl, SCx_cl, stagger=4, rt_bps=40.0)
r_v2_clean_tb = rl.run_live_dual(SA_cl, SCe_cl, SCx_cl, stagger=4, rt_bps=100.0, def_mode="tbill")
r_v2_1t = rl.run_live_dual(SA_cl, SCe_cl, SCx_cl, stagger=1, rt_bps=100.0)
r_f25_clean = rl.run_live_dual(SA_cl_f25, SCe_cl_f25, SCx_cl, stagger=4, rt_bps=100.0)
r_f25_clean_40 = rl.run_live_dual(SA_cl_f25, SCe_cl_f25, SCx_cl, stagger=4, rt_bps=40.0)
r_f25_1t = rl.run_live_dual(SA_cl_f25, SCe_cl_f25, SCx_cl, stagger=1, rt_bps=100.0)

# Ex-CUPID Jackknife on Live 9M Window!
U_ex_cupid = U_airtight.copy()
if "CUPID" in rl.syms:
    U_ex_cupid[:, rl.syms.index("CUPID")] = False
rl.U_2cr = U_ex_cupid
r_v2_excup = rl.run_live_dual(SA_cl, SCe_cl, SCx_cl, stagger=4, rt_bps=100.0)
r_f25_excup = rl.run_live_dual(SA_cl_f25, SCe_cl_f25, SCx_cl, stagger=4, rt_bps=100.0)

print("\n=== 3. AIRTIGHT CLEAN LIVE-WINDOW (2026-02-27 -> 2026-11-30, ZERO LIQUID ETFs, vol>=12%) ===")
print(f"{'Strategy (Airtight ETF-Free)':46s} | {'9M TotRet':>9s} {'Ann CAGR':>9s} {'MaxDD':>7s} {'Vol':>5s} {'Sharpe':>6s} {'Calmar':>6s}")
print("-" * 100)
for lab, rr in [
    ("Audited v2 Dual50_50 (4-Tr, 100bps, Gold+TB)",  r_v2_clean["dual"]),
    ("  -> v2 Core Sleeve (4-Tr, 100bps)",            r_v2_clean["core"]),
    ("  -> v2 Funnel Sleeve (4-Tr, 100bps)",          r_v2_clean["funnel"]),
    ("Audited v2 Dual50_50 (4-Tr, 100bps, TBill)",    r_v2_clean_tb["dual"]),
    ("Audited v2 Dual50_50 (4-Tr, 40bps, Gold+TB)",   r_v2_clean_40["dual"]),
    ("Audited v2 Dual50_50 (1-Tr Day1, 100bps)",      r_v2_1t["dual"]),
    ("v2 + 25% PIT Fund Blend (4-Tr, 100bps)",        r_f25_clean["dual"]),
    ("v2 + 25% PIT Fund Blend (4-Tr, 40bps)",         r_f25_clean_40["dual"]),
    ("v2 + 25% PIT Fund Blend (1-Tr Day1, 100bps)",   r_f25_1t["dual"]),
    ("JACKKNIFE ex-CUPID: v2 Dual50_50 (4-Tr, 100b)", r_v2_excup["dual"]),
    ("JACKKNIFE ex-CUPID: v2+PIT25 (4-Tr, 100bps)",   r_f25_excup["dual"]),
]:
    print(f"{lab:46s} | {rr['tot_ret']:+8.2f}% {rr['cagr']:+8.2f}% {rr['max_dd']:6.2f}% {rr['vol']:4.1f}% {rr['sharpe']:6.2f} {rr['calmar']:6.2f}")

# Print Clean Live Holdings as of 2026-11-30 (v2 + PIT25)
hold_wt, hold_meta = {}, {}
for tr_obj in r_f25_clean["all_tr"]:
    for op in tr_obj["open_pos"]:
        hold_wt[op["sym"]] = hold_wt.get(op["sym"], 0.0) + op["wt_pct"] / 8.0
        hold_meta[op["sym"]] = (op["cur_px"], op["ret_pct"], op["en"])
print("\n=== 4. AIRTIGHT CLEAN LIVE PORTFOLIO AS OF 2026-11-30 (v2 + PIT25) ===")
for sym, wt in sorted(hold_wt.items(), key=lambda kv: -kv[1])[:15]:
    px, rp, en = hold_meta[sym]
    print(f"  {sym:14s}: Wt={wt:5.2f}% | Close=Rs {px:8.2f} | Sample Ret={rp:+6.1f}% (since {en})")

# Check 10.6Y impact of vol_63 >= 0.12 + EQUITY_L ETF scrub on audited v2!
import forensic_audit_part2_sim as fa2
import run_final_10gate_audit as rfa
from run_ablation_lab import compute_regime_series

F10 = fa2.F
bad10 = [j for j, s in enumerate(fa2.syms) if (s not in eq_l_set and re.search(r"(LIQ|GOLD|SILV|GILT|ETF|BEES|NIFTY|SENSEX|CASH|SDL|BOND|DEBT|OVERNIGHT|MID150|SML250|ALPHA|LOWVOL|MOM)", s, re.I))]
U10_air = fa2.hygiene & (fa2.med_t20 >= 2.0) & np.isfinite(fa2.vol_63) & (fa2.vol_63 >= 0.12)
for j in bad10:
    U10_air[:, j] = False
_, rt10, rm10 = fa2.build_pure_svd_theme(U10_air)
reg10 = compute_regime_series(F10, rt10, rm10)
SA10, SCe10, SCx10 = fa2.make_signals(U10_air, "no_theme")
m10 = fa2.run_dual_audited(U10_air, reg10, SA10, SCe10, SCx10)
print(f"\n=== 5. 10.6Y AUDITED v2 WITH AIRTIGHT vol>=12% + EQUITY_L SCRUB ({len(bad10)} extra ETFs dropped) ===")
print(f"  Full={m10['full']} | IS={m10['is']['cagr']:+.2f}% | OOS={m10['oos']['cagr']:+.2f}% (OOS SR {m10['oos']['sharpe']:.2f})")
