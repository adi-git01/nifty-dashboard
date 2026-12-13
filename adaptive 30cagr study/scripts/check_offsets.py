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
O, C = F["O"].astype(np.float64), F["C"].astype(np.float64)

eq_l = pd.read_csv(os.path.join(REPO, "EQUITY_L.csv"))
eq_l.columns = [c.strip().upper() for c in eq_l.columns]
eq_l_set = set(eq_l["SYMBOL"].astype(str).str.strip().str.upper())
etf_re = re.compile(r"(BEES|ETF|GOLD|SILVER|LIQUID|GILT|NIFTY|SENSEX|JUNIOR|MID150|SML250|ITBEES|BANKBEES|PHARMABEES|AUTOBEES|PSUBNK|SDL|BHARAT|CPSE|MOM100|MON100|MAFANG|HNGSN|ALPHA|LOWVOL|NV20|VAL30|QUAL30|DIVOPP|CONSUM|INFRA|MNC|PVTBANI|ICICIB22|HDFCGOLD|AXISGOLD|SBIGOLD|KOTAKGOLD|BSLGOLD|QGOLD|TATAGOLD|SILVERIETF|GOLDIETF|TATSILV|ESILVER|EGOLD|IVZINGOLD)", re.I)
bad_pure = [j for j, s in enumerate(syms) if (s not in eq_l_set and etf_re.search(s)) or re.search(r"(IETF|BEES|ETF|GOLD1|SILVERAXIS|LIQUID|GILT)", s, re.I)]
U_pure = F["U_2cr"].copy()
for j in bad_pure:
    U_pure[:, j] = False

F["U_2cr"] = U_pure
z_ind, grp_hot, rt, rm = build_industry_rs_hybrid(F)
reg = compute_regime_series(F, rt, rm)
score = np.where(
    U_pure & np.isfinite(F["z_resir_damped"]) & np.isfinite(F["z_fip"]),
    0.45 * np.nan_to_num(F["z_resir_damped"], 0.0)
    + 0.30 * np.nan_to_num(F["z_fip"], 0.0)
    + 0.15 * np.nan_to_num(0.65 * np.nan_to_num(z_ind, 0.0) + 0.35 * np.nan_to_num(F["z_lcm"], 0.0), 0.0)
    + 0.10 * np.nan_to_num(-F["z_rsv"], 0.0),
    np.nan,
)

# WAIT A SECOND! Look at dates[242] vs dates[253] AND check ALL 21 start offsets (0..20) in run_flagship!!
for offset in range(21):
    ts = 252 + offset
    sd = str(dates[ts])[:10]
    r = rf.run_flagship(F, U_pure, score, grp_hot, reg, n_hold=10, n_hold_narrow=10, rank_exit_mult=4.0,
                        pyramid_add=0.0, use_regime="continuous", def_mode="gold_tbill", start_date=sd)
    print(f"offset={offset:2d} start={sd} (t={ts}): Full={r['full']['cagr']:+6.2f}% DD={r['full']['max_dd']:6.2f}% SR={r['full']['sharpe']:5.2f} | IS={r['is']['cagr']:+6.2f}% OOS={r['oos']['cagr']:+6.2f}% | Trd={r['n_closed']}")
