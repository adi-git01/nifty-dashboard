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
C = F["C"].astype(np.float64)
O = F["O"].astype(np.float64)
U_flag = rf.clean_etf_mask(F)
# Also scrub the 7 remaining ETFs we saw in isolate_diff
extra_etf = {"LIQUIDSHRI", "LOWVOL1", "MONIFTY500", "NIFTYBETA", "SILVERAG", "SILVERBETA", "SILVERBND"}
for j, s in enumerate(syms):
    if s in extra_etf:
        U_flag[:, j] = False

# Check ALL extreme 1-day drops/spikes inside U_flag!
R1 = np.full_like(C, np.nan)
R1[1:] = C[1:] / C[:-1] - 1.0
bad_dn = np.argwhere(U_flag[252:] & (R1[252:] < -0.35))
bad_up = np.argwhere(U_flag[252:] & (R1[252:] > 0.35))
print(f"[DATA AUDIT] Days with R1 < -35% in U_flag: {len(bad_dn)} | R1 > +35%: {len(bad_up)}")
for r in bad_dn[:25]:
    t, j = r[0] + 252, r[1]
    print(f"  DN {str(dates[t])[:10]} {syms[j]:14s} ret={R1[t,j]*100:+.1f}% C[{t-1}]={C[t-1,j]:.2f} -> C[{t}]={C[t,j]:.2f}")
for r in bad_up[:15]:
    t, j = r[0] + 252, r[1]
    print(f"  UP {str(dates[t])[:10]} {syms[j]:14s} ret={R1[t,j]*100:+.1f}% C[{t-1}]={C[t-1,j]:.2f} -> C[{t}]={C[t,j]:.2f}")

F["U_2cr"] = U_flag
z_ind, grp_hot, rt, rm = build_industry_rs_hybrid(F)
reg = compute_regime_series(F, rt, rm)
score = np.where(
    U_flag & np.isfinite(F["z_resir_damped"]) & np.isfinite(F["z_fip"]),
    0.45 * np.nan_to_num(F["z_resir_damped"], 0.0)
    + 0.30 * np.nan_to_num(F["z_fip"], 0.0)
    + 0.15 * np.nan_to_num(0.65 * np.nan_to_num(z_ind, 0.0) + 0.35 * np.nan_to_num(F["z_lcm"], 0.0), 0.0)
    + 0.10 * np.nan_to_num(-F["z_rsv"], 0.0),
    np.nan,
)

# 1. Compare offset=11 vs offset=18 regimes & worst stocks
for off in (11, 18):
    sd = str(dates[252 + off])[:10]
    r = rf.run_flagship(F, U_flag, score, grp_hot, reg, n_hold=10, n_hold_narrow=10, rank_exit_mult=4.0,
                        pyramid_add=0.0, use_regime="continuous", def_mode="gold_tbill", start_date=sd)
    print(f"\n--- OFFSET {off} ({sd}) Full={r['full']['cagr']:+.2f}% DD={r['full']['max_dd']:.2f}% ---")
    for rn, rm_d in r["regimes"].items():
        print(f"  {rn:24s}: {rm_d['cagr']:+6.2f}% / {rm_d['max_dd']:6.2f}%")
    worst = sorted(r["stock_pnl_all"].items(), key=lambda kv: kv[1])[:8]
    print("  Top5 best :", r["top_winners"][:5])
    print("  Top8 worst:", [(s, round(v/1e5, 2)) for s, v in worst])

# 2. Check use_regime="none" across 7 offsets (0,3,6,9,12,15,18) AND Top-20 EW across 7 offsets!
print("\n=== REGIME=NONE Top-10 Buf4x vs Top-20 Buf3x ACROSS OFFSETS ===")
for n_h, b_m in [(10, 4.0), (15, 3.0), (20, 2.5)]:
    cs, dds, srs, oos_cs = [], [], [], []
    for off in range(0, 21, 3):
        sd = str(dates[252 + off])[:10]
        r = rf.run_flagship(F, U_flag, score, grp_hot, reg, n_hold=n_h, n_hold_narrow=n_h, rank_exit_mult=b_m,
                            pyramid_add=0.0, use_regime="none", def_mode="cash0", start_date=sd)
        cs.append(r["full"]["cagr"]); dds.append(r["full"]["max_dd"]); srs.append(r["full"]["sharpe"]); oos_cs.append(r["oos"]["cagr"])
    print(f"  Reg=NONE N={n_h:2d} Buf={b_m:.1f}x: Full CAGR med={np.median(cs):+5.2f}% (min={np.min(cs):+5.2f}%, max={np.max(cs):+5.2f}%) | OOS med={np.median(oos_cs):+5.2f}% | SR med={np.median(srs):.2f}")

# 3. Check WHAT HAPPENS with rebal_every=1 (DAILY event-driven rank-buffer check!) vs rebal_every=5 (weekly)!
print("\n=== REBAL_EVERY = 1 (DAILY EVENT-DRIVEN) vs 5 (WEEKLY) vs 21 (MONTHLY) ===")
for rb in (1, 5, 10, 21):
    cs, dds, srs, oos_cs, trds = [], [], [], [], []
    for off in [0, 3, 7, 11, 15, 18]:
        sd = str(dates[252 + off])[:10]
        r = rf.run_flagship(F, U_flag, score, grp_hot, reg, n_hold=10, n_hold_narrow=10, rank_exit_mult=4.0,
                            rebal_every=rb, pyramid_add=0.0, use_regime="continuous", def_mode="gold_tbill", start_date=sd)
        cs.append(r["full"]["cagr"]); dds.append(r["full"]["max_dd"]); srs.append(r["full"]["sharpe"]); oos_cs.append(r["oos"]["cagr"]); trds.append(r["n_closed"])
    print(f"  rebal={rb:2d}d: Full med={np.median(cs):+5.2f}% [min={np.min(cs):+5.2f}%, max={np.max(cs):+5.2f}%] | DD med={np.median(dds):6.2f}% | SR med={np.median(srs):.2f} | OOS med={np.median(oos_cs):+5.2f}% | Trd={int(np.median(trds))}")
