"""
V3-LEAN MINIMALISM CHECK + DAY-0 PRE-REGISTERED FORWARD SNAPSHOT (2026-11-30 Close -> 2026-12-01 Open).

Strips away ~30+ unnecessary constants from v2 (NO 2-Stage Funnel, NO InvVol clip, NO Dual50_50,
NO tuned signal weights, NO 16-constant regime controller, NO Gold EMA/vol rules!) and evaluates
two radically simple, literature-standard equal-weight designs on 2016-2026 (strictly labeled
In-Sample Development, NOT OOS!) BEFORE generating their exact frozen Day-0 picks for 2026-12-01:

  V3A (Ultra-Lean 1-Factor):
    - Signal: 100% Ret_12_1 (12M minus 10d skip — Jegadeesh & Titman 1993)
    - Exit: Hold until Full-Universe Rank > 54 (4.5x N=12); drift cap 25% MV (trim to 20%)
    - Execution: 4 weekly staggered tranches (every 21d), T+1 Open, 100 bps RT, UC/LC blocked
    - Regime options: (a) Always Invested (0 regime params!) vs (b) Simple VIX > 25 Crisis Pause -> TBill

  V3B (Lean Equal-Weight 2-Factor):
    - Signal: 50% Z(Ret_12_1) + 50% Z(FIP_126_raw) [pure raw return % positive days minus top-3 jump share — ZERO EWLS regression!]
    - Same ultra-simple exit, execution, and 0-param or VIX-only regime!

Outputs Day-0 pre-registered picks as of 2026-11-30 Close (for 2026-12-01 Open execution) -> JSON + CSV!
"""
import hashlib, json, os, re, sys, time
import numpy as np
import pandas as pd
from scipy.stats import norm

BRAIN = r"C:\Users\adity\.gemini\antigravity\brain\40c6abb7-9cd2-4dc5-b585-90209394eacd"
REPO = os.path.join(BRAIN, "scratch", "repo_live")
OUT_DIR = os.path.join(BRAIN, "scratch", "adaptive_30cagr")
sys.path.insert(0, REPO)
sys.path.insert(0, OUT_DIR)

import run_controlled_swap_ablation as rcs
import run_final_10gate_audit as rfa

t0 = time.time()
F = rcs.F
dates, syms = rcs.dates, rcs.syms
O, C, T, N = rcs.O, rcs.C, rcs.T, rcs.N
U_air = rcs.U_air

# Pure raw FIP_126 (ZERO 2-factor EWLS regression — computed straight from raw daily returns!)
R1 = np.full((T, N), np.nan)
R1[1:] = C[1:] / C[:-1] - 1.0
# Raw FIP over [t-130 .. t-5] (126d, skip last 5d): % positive days minus top-3 positive-day concentration
raw_ppos = np.full((T, N), np.nan, dtype=np.float32)
raw_jtop3 = np.full((T, N), np.nan, dtype=np.float32)
for t in range(135, T):
    W = R1[t - 130:t - 4]  # [126 x N]
    ok = U_air[t] & (np.isfinite(W).sum(axis=0) >= 90)
    idx = np.flatnonzero(ok)
    if len(idx) < 20: continue
    Ws = np.nan_to_num(W[:, idx], nan=0.0)
    raw_ppos[t, idx] = (Ws > 0).mean(axis=0)
    pos_w = np.maximum(Ws, 0.0)
    part = np.partition(pos_w, -3, axis=0)[-3:, :]
    raw_jtop3[t, idx] = part.sum(axis=0) / (pos_w.sum(axis=0) + 1e-6)

z_r12 = rcs.z_r12
z_fip_raw = rcs.fa2.cs_gauss(raw_ppos, U_air) - rcs.fa2.cs_gauss(raw_jtop3, U_air)
S_v3a = np.where(np.isfinite(z_r12), z_r12, np.nan)
S_v3b = np.where(np.isfinite(z_r12) & np.isfinite(z_fip_raw), 0.5 * z_r12 + 0.5 * z_fip_raw, np.nan)

# Ultra-Simple 1-Parameter VIX Shield (ZERO breadth/EMA/SVD/Gold tuning!):
# If India VIX > 25 -> pause new buys & cut held slots linearly; idle cash sits in 6% LIQUIDBEES/T-Bills only!
vix = F["vix"]
reg_vix_only = {
    "H_macro": np.where(vix <= 25.0, 1.0, 0.0),
    "R_narrow": np.zeros(T),
    "E_floor": np.zeros(T),
    "P_stress": np.clip((vix - 22.0) / 15.0, 0.0, 1.0),  # >0.55 when VIX > 30.25!
    "gold_share_of_def": np.zeros(T),  # ZERO Gold! 100% LIQUIDBEES/T-Bills!
}

print("\n=== V3-LEAN MINIMALIST COMPARISON (2016-2026 IN-SAMPLE DEV, 100 bps RT, Fixed >=2Cr, T-Bill ONLY, ZERO Gold!) ===")
print(f"{'Minimalist Strategy':48s} | {'FullCAGR':>8s} {'MaxDD':>7s} {'Vol':>5s} {'SR':>5s} {'Cal':>5s} | {'16-21':>7s} {'22-26':>7s} | {'ex-Top3'}")
print("-" * 116)

v3_rows = {}
for lab, sc, ur, r_obj, dm in [
    ("V3A-0: 1F Ret_12_1 ONLY | Always-In (0 Reg)",    S_v3a, False, reg_vix_only, "cash0"),
    ("V3A-1: 1F Ret_12_1 ONLY | VIX>25 Shield (TBill)",S_v3a, True,  reg_vix_only, "tbill"),
    ("V3B-0: 2F EqWt (R12+RawFIP) | Always-In (0 Reg)",S_v3b, False, reg_vix_only, "cash0"),
    ("V3B-1: 2F EqWt (R12+RawFIP) | VIX>25 (TBill)",   S_v3b, True,  reg_vix_only, "tbill"),
    ("V3B-2: 2F EqWt (R12+RawFIP) | VIX>25 (40 bps)",  S_v3b, True,  reg_vix_only, "tbill"),
]:
    bps = 40.0 if "40 bps" in lab else 100.0
    kw = dict(reg=r_obj, en_sc=sc, ex_sc=sc, n_hold=12, rank_exit_mult=4.5, max_mv_drift=0.25, trim_to=0.20,
              trail_stop_pct=0.0, use_regime=ur, def_mode=dm, rt_bps=bps)
    m = rcs.eval_single(U_air, **kw)
    ex3 = rcs.eval_ex_top3(U_air, top3=m["top3"], **kw)
    f = m["full"]
    print(f"{lab:48s} | {f['cagr']:+7.2f}% {f['max_dd']:6.2f}% {f['vol']:4.1f}% {f['sharpe']:5.2f} {f['calmar']:5.2f} | {m['is']['cagr']:+6.2f}% {m['oos']['cagr']:+6.2f}% | {ex3:+6.2f}% ({','.join(m['top3'])})")
    v3_rows[lab] = {"full": f, "is": m["is"], "oos": m["oos"], "ex_top3": ex3, "top3": m["top3"]}

# NOW GENERATE FROZEN DAY-0 PRE-REGISTERED PICKS AS OF 2026-11-30 CLOSE (FOR 2026-12-01 OPEN)!
import run_live_feb27_to_nov30_2026 as rl

eq_l = pd.read_csv(os.path.join(REPO, "EQUITY_L.csv"))
eq_l.columns = [c.strip().upper() for c in eq_l.columns]
eq_l_set = set(eq_l["SYMBOL"].astype(str).str.strip().str.upper())
bad_l = [j for j, s in enumerate(rl.syms) if (s not in eq_l_set and re.search(r"(LIQ|GOLD|SILV|GILT|ETF|BEES|NIFTY|SENSEX|CASH|SDL|BOND|DEBT|OVERNIGHT|MID150|SML250|ALPHA|LOWVOL|MOM)", s, re.I))]
U_live = rl.U_2cr.copy()
for j in bad_l:
    U_live[:, j] = False
U_live &= (np.isfinite(rl.vol_63) & (rl.vol_63 >= 0.12))

t_now = rl.T - 1  # 2026-11-30
dt_now = str(rl.cal[t_now])[:10]
R1_l = np.full((rl.T, rl.N), np.nan)
R1_l[1:] = rl.C[1:] / rl.C[:-1] - 1.0
W_now = R1_l[t_now - 130:t_now - 4]
ok_fip = U_live[t_now] & (np.isfinite(W_now).sum(axis=0) >= 90)
ppos_n = np.full(rl.N, np.nan); j3_n = np.full(rl.N, np.nan)
idx_f = np.flatnonzero(ok_fip)
Ws = np.nan_to_num(W_now[:, idx_f], nan=0.0)
ppos_n[idx_f] = (Ws > 0).mean(axis=0)
pw = np.maximum(Ws, 0.0)
j3_n[idx_f] = np.partition(pw, -3, axis=0)[-3:, :].sum(axis=0) / (pw.sum(axis=0) + 1e-6)

def _z1d(arr, mask):
    out = np.full(len(arr), np.nan)
    ok = mask & np.isfinite(arr)
    n = int(ok.sum())
    if n < 20: return out
    oi = np.argsort(arr[ok], kind="mergesort")
    rk = np.empty(n); rk[oi] = np.arange(1, n + 1)
    out[ok] = norm.ppf(rk / (n + 1.0))
    return out

zr12_n = _z1d(rl.ret_12_1[t_now], U_live[t_now])
zfip_n = _z1d(ppos_n, U_live[t_now]) - _z1d(j3_n, U_live[t_now])
sv3a_n = zr12_n
sv3b_n = 0.5 * zr12_n + 0.5 * zfip_n

en_mask = U_live[t_now] & np.isfinite(rl.dma100[t_now]) & (rl.C[t_now] > rl.dma100[t_now])

def top_picks(sc_vec, k=15):
    ok = en_mask & np.isfinite(sc_vec)
    cands = np.flatnonzero(ok)
    ord_i = cands[np.argsort(sc_vec[cands])[::-1]][:k]
    rows = []
    for rk, j in enumerate(ord_i, 1):
        rows.append({
            "rank": rk, "symbol": rl.syms[j],
            "close_nov30": round(float(rl.C[t_now, j]), 2),
            "ret_12m_10d_pct": round(float(rl.ret_12_1[t_now, j]) * 100.0, 1),
            "fip_ppos_pct": round(float(ppos_n[j]) * 100.0, 1) if np.isfinite(ppos_n[j]) else None,
            "med_turn_20d_cr": round(float(rl.med_t20[t_now, j]), 1),
            "vol_63d_pct": round(float(rl.vol_63[t_now, j]) * 100.0, 1),
            "score": round(float(sc_vec[j]), 3),
        })
    return rows

vix_now = float(rl.vix_v[t_now])
n50_now = float(rl.n50[t_now])
picks_a = top_picks(sv3a_n, 15)
picks_b = top_picks(sv3b_n, 15)

spec_str = json.dumps({"version": "v3-Lean-Frozen-2026-12-01", "V3A": "100% Ret_12_1", "V3B": "50% Ret_12_1 + 50% RawFIP_126",
                       "universe": "EQ-only, EQUITY_L/no-ETF, med_turn_20>=2Cr, RC>=20, vol_63>=12%, lock_63<=10%, rho1<=0.35, C>DMA100",
                       "portfolio": "N=12, Rank-Exit>54, DriftCap=25%->20%, 4-tranche weekly stagger (21d), VIX>25 shield -> TBill"}, sort_keys=True)
rule_hash = hashlib.sha256(spec_str.encode()).hexdigest()[:12]

print(f"\n=== FROZEN DAY-0 PRE-REGISTERED SIGNAL SNAPSHOT ({dt_now} Close -> 2026-12-01 Open) | Rule Hash: {rule_hash} ===")
print(f"  Market State: Nifty 50 = {n50_now:.2f} | India VIX = {vix_now:.2f} | VIX Shield (<=25): {'RISK-ON (100%)' if vix_now <= 25 else 'DEFENSIVE'}")
print("\n  [V3B: Lean 2-Factor Equal-Weight (50% Ret_12_1 + 50% RawFIP_126)] Top 12 Entries (+ 3 Reserves):")
for r in picks_b:
    tag = "BUY (8.33%)" if r["rank"] <= 12 else "RESERVE"
    print(f"    #{r['rank']:2d} {r['symbol']:14s} [{tag:11s}] | Close={r['close_nov30']:8.2f} | R12-10d={r['ret_12m_10d_pct']:+6.1f}% | FIP+={r['fip_ppos_pct']:4.1f}% | Turn={r['med_turn_20d_cr']:6.1f}Cr | Vol={r['vol_63d_pct']:4.1f}%")

print("\n  [V3A: Ultra-Lean 1-Factor (100% Ret_12_1)] Top 12 Entries (+ 3 Reserves):")
for r in picks_a:
    tag = "BUY (8.33%)" if r["rank"] <= 12 else "RESERVE"
    print(f"    #{r['rank']:2d} {r['symbol']:14s} [{tag:11s}] | Close={r['close_nov30']:8.2f} | R12-10d={r['ret_12m_10d_pct']:+6.1f}% | Turn={r['med_turn_20d_cr']:6.1f}Cr | Vol={r['vol_63d_pct']:4.1f}%")

snapshot = {
    "frozen_rule_hash": rule_hash,
    "signal_date": dt_now,
    "target_execution": "2026-12-01 Open (Tranche 1 of 4; Tranches 2-4 weekly on Dec 8, Dec 15, Dec 22)",
    "market_state": {"nifty50": round(n50_now, 2), "india_vix": round(vix_now, 2), "vix_regime": "RISK_ON" if vix_now <= 25.0 else "DEFENSIVE"},
    "in_sample_dev_2016_2026": v3_rows,
    "day0_picks_V3B_EqWt_2F": picks_b,
    "day0_picks_V3A_Plain_1F": picks_a,
}
with open(os.path.join(OUT_DIR, "v3_lean_day0_frozen_20261201.json"), "w") as fh:
    json.dump(snapshot, fh, indent=2)
print(f"\n[DONE] Saved frozen Day-0 snapshot in {time.time()-t0:.1f}s")
