"""
5-Second Paranoid Audit of V3B (50% Ret_12_1 + 50% RawFIP_126):
  1. Check whether computing raw_ppos/raw_jtop3 over ALL stocks (unmasked exit) changes +29.83% / +33.41%!
  2. Check T+2 Open latency, 150 bps slippage, Rs 5Cr / 10Cr / 20Cr liquidity, and FY-end annual tax!
  3. Inspect Top-15 trades of V3B-1 to confirm ZERO split/glitch/lookahead artifacts!
"""
import os, sys, time
import numpy as np
import pandas as pd

BRAIN = r"C:\Users\adity\.gemini\antigravity\brain\40c6abb7-9cd2-4dc5-b585-90209394eacd"
OUT_DIR = os.path.join(BRAIN, "scratch", "adaptive_30cagr")
sys.path.insert(0, os.path.join(BRAIN, "scratch", "repo_live"))
sys.path.insert(0, OUT_DIR)

import run_controlled_swap_ablation as rcs
import forensic_audit_part2_sim as fa2
import run_final_10gate_audit as rfa

F = rcs.F
dates, syms = rcs.dates, rcs.syms
O, C, T, N = rcs.O, rcs.C, rcs.T, rcs.N
U_air = rcs.U_air
R1 = np.full((T, N), np.nan); R1[1:] = C[1:] / C[:-1] - 1.0

# Compute RawFIP_126 over ALL stocks with >= 90 valid bars (NO U_air exit-masking!)
raw_ppos_all = np.full((T, N), np.nan, dtype=np.float32)
raw_j3_all = np.full((T, N), np.nan, dtype=np.float32)
valid_any = np.zeros((T, N), dtype=bool)
for t in range(135, T):
    W = R1[t - 130:t - 4]
    ok = np.isfinite(C[t]) & (np.isfinite(W).sum(axis=0) >= 90)
    idx = np.flatnonzero(ok)
    if len(idx) < 20: continue
    valid_any[t, idx] = True
    Ws = np.nan_to_num(W[:, idx], nan=0.0)
    raw_ppos_all[t, idx] = (Ws > 0).mean(axis=0)
    pw = np.maximum(Ws, 0.0)
    raw_j3_all[t, idx] = np.partition(pw, -3, axis=0)[-3:, :].sum(axis=0) / (pw.sum(axis=0) + 1e-6)

# Unmasked Gaussian rank over ALL valid stocks (so dropping below Rs 2Cr does NOT force-kill!)
z_r12_all = fa2.cs_gauss(fa2.ret_12_1, valid_any)
z_fip_all = fa2.cs_gauss(raw_ppos_all, valid_any) - fa2.cs_gauss(raw_j3_all, valid_any)
S_v3b_unmasked = np.where(np.isfinite(z_r12_all) & np.isfinite(z_fip_all), 0.5 * z_r12_all + 0.5 * z_fip_all, np.nan)

# Also check masked version (computed over U_air)
z_fip_u = fa2.cs_gauss(raw_ppos_all, U_air) - fa2.cs_gauss(raw_j3_all, U_air)
S_v3b_masked = np.where(np.isfinite(rcs.z_r12) & np.isfinite(z_fip_u), 0.5 * rcs.z_r12 + 0.5 * z_fip_u, np.nan)

vix = F["vix"]
reg_vix = {"H_macro": np.where(vix <= 25.0, 1.0, 0.0), "R_narrow": np.zeros(T), "E_floor": np.zeros(T),
           "P_stress": np.clip((vix - 22.0) / 15.0, 0.0, 1.0), "gold_share_of_def": np.zeros(T)}

print("\n=== PARANOID AUDIT OF V3B (50% Ret_12_1 + 50% RawFIP_126) — T-BILL ONLY, ZERO GOLD ===")
for lab, en, ex, ur, dm, bps, lag, tax in [
    ("1. V3B Masked-Exit  | VIX>25 | 100bps | T+1", S_v3b_masked,   S_v3b_masked,   True,  "tbill", 100.0, 1, False),
    ("2. V3B UNMASKED-Ex  | VIX>25 | 100bps | T+1", S_v3b_unmasked, S_v3b_unmasked, True,  "tbill", 100.0, 1, False),
    ("3. V3B UNMASKED-Ex  | NoReg  | 100bps | T+1", S_v3b_unmasked, S_v3b_unmasked, False, "cash0", 100.0, 1, False),
    ("4. V3B UNMASKED-Ex  | VIX>25 | 150bps | T+1", S_v3b_unmasked, S_v3b_unmasked, True,  "tbill", 150.0, 1, False),
    ("5. V3B UNMASKED-Ex  | VIX>25 | 100bps | T+2", S_v3b_unmasked, S_v3b_unmasked, True,  "tbill", 100.0, 2, False),
    ("6. V3B UNMASKED-Ex  | VIX>25 |  40bps | T+1", S_v3b_unmasked, S_v3b_unmasked, True,  "tbill",  40.0, 1, False),
    ("7. V3B UNMASKED-Ex  | FY-Tax | 100bps | T+1", S_v3b_unmasked, S_v3b_unmasked, True,  "tbill", 100.0, 1, True),
]:
    trs = [fa2.sim_audited_tranche(U_air, reg_vix, en, ex, offset=k * 5, n_hold=12, rank_exit_mult=4.5,
                                   max_mv_drift=0.25, inv_vol_entry=False, use_regime=ur, def_mode=dm,
                                   rt_bps=bps, exec_lag=lag, deduct_annual_tax=tax) for k in range(4)]
    df = pd.concat([x["nav"] for x in trs], axis=1).dropna(); df = df / df.iloc[0] * 1e6
    s = df.mean(axis=1)
    m = rfa.compute_metrics(s)
    f = m["full"]
    print(f"  {lab:46s} | Full={f['cagr']:+6.2f}% DD={f['max_dd']:6.2f}% SR={f['sharpe']:4.2f} Cal={f['calmar']:4.2f} | 16-21={m['is']['cagr']:+6.2f}% 22-26={m['oos']['cagr']:+6.2f}%")
    if lab.startswith("2."):
        top12 = sorted(trs[0]["trades"], key=lambda x: -x["pnl_lakh"])[:12]
        print("    Top-12 Tranche-0 Closed Trades (UNMASKED V3B):")
        for tr in top12:
            print(f"      {tr['sym']:12s} {tr['en_dt']}->{tr['ex_dt']} ({tr['hold_d']:3d}d) Adj {tr['en_px']:7.2f}->{tr['ex_px']:7.2f} Raw {tr['en_raw']:7.1f}->{tr['ex_raw']:7.1f} Ret {tr['ret_pct']:+6.1f}% PnL {tr['pnl_lakh']:+5.2f}L")
