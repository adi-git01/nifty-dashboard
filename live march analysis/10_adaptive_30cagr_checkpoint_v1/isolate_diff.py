import os, sys, re
import numpy as np, pandas as pd

BRAIN = r"C:\Users\adity\.gemini\antigravity\brain\40c6abb7-9cd2-4dc5-b585-90209394eacd"
REPO = os.path.join(BRAIN, "scratch", "repo_live")
OUT_DIR = os.path.join(BRAIN, "scratch", "adaptive_30cagr")
sys.path.insert(0, REPO)
sys.path.insert(0, OUT_DIR)

from run_ablation_lab import load_panel, build_industry_rs_hybrid, compute_regime_series
import run_flagship_and_adversarial_audit as rf

F = load_panel()
syms = F["symbols"]
dates = F["dates"]

# Mask A: run_pure_signal_lab mask
eq_l = pd.read_csv(os.path.join(REPO, "EQUITY_L.csv"))
eq_l.columns = [c.strip().upper() for c in eq_l.columns]
eq_l_set = set(eq_l["SYMBOL"].astype(str).str.strip().str.upper())
etf_re = re.compile(r"(BEES|ETF|GOLD|SILVER|LIQUID|GILT|NIFTY|SENSEX|JUNIOR|MID150|SML250|ITBEES|BANKBEES|PHARMABEES|AUTOBEES|PSUBNK|SDL|BHARAT|CPSE|MOM100|MON100|MAFANG|HNGSN|ALPHA|LOWVOL|NV20|VAL30|QUAL30|DIVOPP|CONSUM|INFRA|MNC|PVTBANI|ICICIB22|HDFCGOLD|AXISGOLD|SBIGOLD|KOTAKGOLD|BSLGOLD|QGOLD|TATAGOLD|SILVERIETF|GOLDIETF|TATSILV|ESILVER|EGOLD|IVZINGOLD)", re.I)
bad_pure = [j for j, s in enumerate(syms) if (s not in eq_l_set and etf_re.search(s)) or re.search(r"(IETF|BEES|ETF|GOLD1|SILVERAXIS|LIQUID|GILT)", s, re.I)]
U_pure = F["U_2cr"].copy()
for j in bad_pure:
    U_pure[:, j] = False

# Mask B: run_flagship mask
U_flag = rf.clean_etf_mask(F)

diff_j = [j for j in range(len(syms)) if (U_flag[:, j].any() != U_pure[:, j].any())]
print(f"Mask diff count: {len(diff_j)} symbols:")
for j in diff_j[:30]:
    print(f"  {syms[j]:16s} in_pure={bool(U_pure[:,j].any())} in_flag={bool(U_flag[:,j].any())} in_EQUITY_L={syms[j] in eq_l_set}")

# Check E_regime vs E_raw
F["U_2cr"] = U_flag
z_ind, grp_hot, rt, rm = build_industry_rs_hybrid(F)
reg = compute_regime_series(F, rt, rm)
E_raw = np.maximum(reg["H_macro"], 0.85 * reg["R_narrow"])
E_from_rf = np.clip(np.maximum(E_raw, reg["E_floor"]), 0.0, 1.0)
print("E_regime mean:", np.nanmean(reg["E_regime"]), "| E_from_rf mean:", np.nanmean(E_from_rf))
print("Max diff reg['E_regime'] vs E_from_rf:", np.nanmax(np.abs(reg["E_regime"] - E_from_rf)))

score_flag = np.where(
    U_flag & np.isfinite(F["z_resir_damped"]) & np.isfinite(F["z_fip"]),
    0.45 * np.nan_to_num(F["z_resir_damped"], 0.0)
    + 0.30 * np.nan_to_num(F["z_fip"], 0.0)
    + 0.15 * np.nan_to_num(0.65 * np.nan_to_num(z_ind, 0.0) + 0.35 * np.nan_to_num(F["z_lcm"], 0.0), 0.0)
    + 0.10 * np.nan_to_num(-F["z_rsv"], 0.0),
    np.nan,
)

# Check why run_flagship gave +11% vs run_pure_signal_lab +25%:
# Test 1: run_flagship with U_flag
r_a = rf.run_flagship(F, U_flag, score_flag, grp_hot, reg, n_hold=10, n_hold_narrow=10, rank_exit_mult=4.0,
                      pyramid_add=0.0, use_regime="continuous", def_mode="gold_tbill")
print("A. rf + U_flag (as-is):", r_a["full"], "IS:", r_a["is"]["cagr"], "OOS:", r_a["oos"]["cagr"], "n_closed:", r_a["n_closed"], "eq%:", r_a["avg_eq_pct"])

# Test 2: run_flagship with U_pure
F["U_2cr"] = U_pure
z_ind2, grp_hot2, rt2, rm2 = build_industry_rs_hybrid(F)
reg2 = compute_regime_series(F, rt2, rm2)
score_pure = np.where(
    U_pure & np.isfinite(F["z_resir_damped"]) & np.isfinite(F["z_fip"]),
    0.45 * np.nan_to_num(F["z_resir_damped"], 0.0)
    + 0.30 * np.nan_to_num(F["z_fip"], 0.0)
    + 0.15 * np.nan_to_num(0.65 * np.nan_to_num(z_ind2, 0.0) + 0.35 * np.nan_to_num(F["z_lcm"], 0.0), 0.0)
    + 0.10 * np.nan_to_num(-F["z_rsv"], 0.0),
    np.nan,
)
r_b = rf.run_flagship(F, U_pure, score_pure, grp_hot2, reg2, n_hold=10, n_hold_narrow=10, rank_exit_mult=4.0,
                      pyramid_add=0.0, use_regime="continuous", def_mode="gold_tbill")
print("B. rf + U_pure (as-is):", r_b["full"], "IS:", r_b["is"]["cagr"], "OOS:", r_b["oos"]["cagr"], "n_closed:", r_b["n_closed"], "eq%:", r_b["avg_eq_pct"])

# Test 3: Check what happens when we pass reg["E_regime"] directly and disable thrust_now!
reg_patch = dict(reg2)
reg_patch["E_floor"] = np.zeros_like(reg2["E_floor"])  # disable thrust_now trigger
r_c = rf.run_flagship(F, U_pure, score_pure, grp_hot2, reg_patch, n_hold=10, n_hold_narrow=10, rank_exit_mult=4.0,
                      pyramid_add=0.0, use_regime="continuous", def_mode="gold_tbill")
print("C. rf + U_pure + no thrust_now:", r_c["full"], "IS:", r_c["is"]["cagr"], "OOS:", r_c["oos"]["cagr"], "n_closed:", r_c["n_closed"], "eq%:", r_c["avg_eq_pct"])
