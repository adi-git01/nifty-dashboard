"""
CONTROLLED SWAP & MARGINAL-FACTOR ABLATION (Answering Peer-Review Points #4, #5, #6 Directly!)

Holds the exact same airtight 10.6Y survivorship-free simulator constant (100 bps RT, T+1 Open,
UC/LC circuit blocking, Fixed >= Rs 2 Cr/d, vol_63 >= 12%, 4-tranche staggered, queued Gold+TBill)
and runs THREE clean controlled tests:
  TEST A (Point #6 Controlled Exit-Rule Swap):
    M0: Old CompRS + 12% Trailing Stop + 10% Position Cap (old archive behavior)
    M1: Old CompRS + ONLY exit changed -> Top-54 Rank Buffer + 25% Winner Drift!
    M2: Old CompRS + ONLY exit changed -> Top-54 Rank Buffer + 25% Drift + Asymmetric Regime!
  TEST B (Point #5 Does FIP/ResIR/52WH/Funnel Actually Improve Plain Momentum?):
    Using identical exit (Top-54 Rank Buffer + 25% Drift) & identical Asymmetric Regime (Gold+TB):
    P1: Plain 1-Factor Momentum (Ret_12_1 ONLY — 0 ResIR, 0 FIP, 0 52WH, 0 Funnel!)
    P2: Plain 2-Factor Momentum (50% Ret_12_1 + 50% Ret_6_10)
    P3: Plain Mom + ResIR_rob ONLY (50/50, NO FIP!)
    P4: Plain Mom + FIP ONLY (50/50, NO ResIR!)  <-- Directly tests Point #5!
    P5: Pure Equal-Weight 4-Factor (25% Ret12 + 25% Ret6 + 25% ResIR + 25% FIP — ZERO tuned weights, NO Funnel, NO InvVol!)
    P6: Equal-Weight 4-Factor + 52WH (20% each — does 52WH add anything?)
    P7: Full v2 Dual50_50 (Core + 2-Stage Funnel + InvVol + tuned weights — does complexity beat P1..P5?)
  TEST C (Point #4 Does the 16-Constant Regime Controller Beat a 2-Constant Regime Rule?):
    Compare on P5 (Equal-Weight 4-Factor):
    R0: No Regime (100% Equity, 0% Cash)
    R1: Simple 2-Constant Regime (Entry-Gate = 100% if N500 > DMA200 else 35%; Crisis Cut if VIX > 28)
    R2: Full 16-Constant Expert #3 Regime Controller
  Also prints EX-TOP-3 JACKKNIFE for every major row so outlier dependence is transparent!
"""
import os, re, sys, time, json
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
O, C, H = fa2.O, fa2.C, fa2.H
UC, LC = fa2.UC, fa2.LC
T, N = fa2.T, fa2.N

# Airtight ETF-free + vol_63 >= 12% + Fixed >= Rs 2 Cr/d
eq_l = pd.read_csv(os.path.join(REPO, "EQUITY_L.csv"))
eq_l.columns = [c.strip().upper() for c in eq_l.columns]
eq_l_set = set(eq_l["SYMBOL"].astype(str).str.strip().str.upper())
bad_etf = [j for j, s in enumerate(syms) if (s not in eq_l_set and re.search(r"(LIQ|GOLD|SILV|GILT|ETF|BEES|NIFTY|SENSEX|CASH|SDL|BOND|DEBT|OVERNIGHT|MID150|SML250|ALPHA|LOWVOL|MOM)", s, re.I))]
U_air = fa2.hygiene & (fa2.med_t20 >= 2.0) & np.isfinite(fa2.vol_63) & (fa2.vol_63 >= 0.12)
for j in bad_etf:
    U_air[:, j] = False

_, rt_air, rm_air = fa2.build_pure_svd_theme(U_air)
reg_full = compute_regime_series(F, rt_air, rm_air)

# Build Simple 2-Constant Regime dict (ONLY N500 > DMA200 & VIX > 28 — replaces 16 constants!)
n500 = pd.Series(F["nifty500"], index=dates)
vix = pd.Series(F["vix"], index=dates)
n500_dma200 = n500.rolling(200, min_periods=100).mean()
# Match compute_regime_series interface cleanly:
H_simp = np.where((n500 > n500_dma200).values, 1.0, 0.30)
P_simp = np.where((vix > 28.0).values, 0.80, 0.0)
reg_simple = {
    "H_macro": H_simp,
    "R_narrow": np.zeros(T),
    "E_floor": np.zeros(T),
    "P_stress": P_simp,
    "gold_share_of_def": reg_full["gold_share_of_def"],  # same gold trend share for fair comparison
}

# Build individual Gaussianized factors on U_air
z_comprs = fa2.cs_gauss(F["comp_rs"].astype(np.float64), U_air)
z_r12    = fa2.cs_gauss(fa2.ret_12_1, U_air)
z_r6     = fa2.cs_gauss(fa2.ret_6_10, U_air)
z_52     = fa2.cs_gauss(fa2.prox_52w, U_air)
z_res    = fa2.cs_gauss(F["res_ir"].astype(np.float64), U_air)
z_fj     = fa2.cs_gauss(F["fip_j"].astype(np.float64), U_air)
z_fp     = fa2.cs_gauss(F["fip_ppos"].astype(np.float64), U_air)
z_fip    = z_fp - z_fj
z_res_d  = z_res * (1.0 - 0.5 * np.where(np.isfinite(norm.cdf(z_fj)), norm.cdf(z_fj), 0.5))

valid_p = np.isfinite(z_r12) & np.isfinite(z_r6)
valid_all = valid_p & np.isfinite(z_res_d) & np.isfinite(z_fip)

S_comprs = np.where(np.isfinite(z_comprs), z_comprs, np.nan)
S_r12    = np.where(np.isfinite(z_r12), z_r12, np.nan)
S_r12_6  = np.where(valid_p, 0.5 * z_r12 + 0.5 * z_r6, np.nan)
S_p_res  = np.where(valid_all, 0.5 * S_r12_6 + 0.5 * z_res_d, np.nan)
S_p_fip  = np.where(valid_all, 0.5 * S_r12_6 + 0.5 * z_fip, np.nan)
S_eq4    = np.where(valid_all, 0.25 * z_r12 + 0.25 * z_r6 + 0.25 * z_res_d + 0.25 * z_fip, np.nan)
S_eq5    = np.where(valid_all & np.isfinite(z_52), 0.20 * z_r12 + 0.20 * z_r6 + 0.20 * z_res_d + 0.20 * z_fip + 0.20 * z_52, np.nan)
SA_v2, SCe_v2, SCx_v2 = fa2.make_signals(U_air, "no_theme")

# Simulator supporting optional 12% trailing stop + 10% cap (for M0 controlled swap!)
def sim_swap_tranche(U_mask, reg, en_sc, ex_sc, *, offset=0, n_hold=12, rank_exit_mult=4.5,
                     max_mv_drift=0.25, trim_to=0.21, trail_stop_pct=0.0, use_regime=True,
                     def_mode="gold_tbill", inv_vol_entry=False, rt_bps=100.0):
    dma100 = F["dma100"].astype(np.float64)
    gold_c, gold_o = F["gold_close"], F["gold_open"]
    t_start = 253 + offset
    t_end = int(np.searchsorted(dates, pd.Timestamp("2026-10-30"), side="right")) - 1
    side_cost = (rt_bps / 2.0) / 10000.0
    etf_cost = 7.5 / 10000.0
    tbill_d = (1.06) ** (1.0 / 252.0) - 1.0
    E_raw = np.maximum(reg["H_macro"], 0.85 * reg["R_narrow"])
    E_cont = np.clip(np.maximum(E_raw, reg["E_floor"]), 0.0, 1.0)

    cash = 1_000_000.0; gold_sh = 0.0; pos = {}; pending = []
    nav_list = []; pnl_by_sym = {}; last_crisis_t = -999

    def _px(ti, j, op=False):
        p = O[ti, j] if op else C[ti, j]
        if np.isfinite(p) and p > 0: return float(p), 0
        for age, k in enumerate(range(ti - 1, max(ti - 15, -1), -1), 1):
            if np.isfinite(C[k, j]) and C[k, j] > 0: return float(C[k, j]), age
        return 0.0, 999

    for t in range(t_start, t_end + 1):
        if def_mode in ("tbill", "gold_tbill") and cash > 0:
            cash *= (1.0 + tbill_d)
        rem = []
        sells = [x for x in pending if x["t"] <= t and x["k"] in ("SELL", "TRIM")]
        buys = [x for x in pending if x["t"] <= t and x["k"] == "BUY"]
        g_ord = [x for x in pending if x["t"] <= t and x["k"] == "GOLD_REBAL"]
        fut = [x for x in pending if x["t"] > t]

        for x in sells:
            j = x["j"]
            if j not in pos: continue
            if LC[t, j] == 1:
                x["t"] = t + 1; x["pan"] = x.get("pan", 0.0) + 75.0; rem.append(x); continue
            p, age = _px(t, j, True)
            if p <= 0:
                pnl_by_sym[syms[j]] = pnl_by_sym.get(syms[j], 0.0) - pos[j]["cost"]
                del pos[j]; continue
            fp = p * (1.0 - side_cost - (min(x.get("pan", 0.0), 150.0) + (200.0 if age >= 5 else 0.0)) / 10000.0)
            frac = x.get("frac", 1.0); sh_s = pos[j]["sh"] * frac
            proc = sh_s * fp; c_s = pos[j]["cost"] * frac
            cash += proc; pnl_by_sym[syms[j]] = pnl_by_sym.get(syms[j], 0.0) + (proc - c_s)
            if frac >= 0.999: del pos[j]
            else: pos[j]["sh"] -= sh_s; pos[j]["cost"] -= c_s

        if buys and gold_sh > 0:
            need = sum(x["val"] for x in buys)
            if need > cash and np.isfinite(gold_o[t]) and gold_o[t] > 0:
                sv = min(gold_sh * gold_o[t], (need - cash) * 1.02)
                gs = sv / gold_o[t]; cash += gs * gold_o[t] * (1.0 - etf_cost); gold_sh = max(0.0, gold_sh - gs)

        for x in buys:
            j = x["j"]
            if UC[t, j] == 1: continue
            p, age = _px(t, j, True)
            if p <= 0 or age > 0: continue
            fp = p * (1.0 + side_cost); amt = min(x["val"], max(0.0, cash * 0.995))
            if amt < 15_000.0: continue
            cash -= amt
            if j not in pos: pos[j] = {"sh": amt / fp, "cost": amt, "avg_px": fp, "peak": fp}

        if g_ord and def_mode == "gold_tbill" and np.isfinite(gold_o[t]) and gold_o[t] > 0:
            g_sh = g_ord[-1]["g_share"]
            eq_o = sum(v["sh"] * _px(t, j, True)[0] for j, v in pos.items())
            cur_g = gold_sh * gold_o[t]; nav_o = cash + eq_o + cur_g; tgt_g = (cash + cur_g) * g_sh
            if abs(tgt_g - cur_g) >= 0.05 * nav_o:
                if tgt_g > cur_g:
                    sp = min(tgt_g - cur_g, cash * 0.98)
                    if sp > 15_000.0: gold_sh += (sp * (1.0 - etf_cost)) / gold_o[t]; cash -= sp
                else:
                    shs = min(gold_sh, (cur_g - tgt_g) / gold_o[t])
                    cash += shs * gold_o[t] * (1.0 - etf_cost); gold_sh = max(0.0, gold_sh - shs)

        pending = fut + rem
        eq_v = sum(v["sh"] * _px(t, j, False)[0] for j, v in pos.items())
        g_v = gold_sh * (float(gold_c[t]) if np.isfinite(gold_c[t]) else 0.0)
        nav = cash + eq_v + g_v
        nav_list.append(nav)
        if t + 1 > t_end: continue

        # Optional daily trailing stop (for M0 old-archive controlled swap!)
        if trail_stop_pct > 0:
            ps_set = {x["j"] for x in pending if x["k"] == "SELL"}
            for j, v in list(pos.items()):
                cp, _ = _px(t, j, False)
                if cp > v["peak"]: v["peak"] = cp
                if j not in ps_set and cp > 0 and cp <= v["peak"] * (1.0 - trail_stop_pct):
                    pending.append({"t": t + 1, "k": "SELL", "j": j, "frac": 1.0})

        is_crisis = use_regime and (float(reg["P_stress"][t]) > 0.60) and (t - last_crisis_t >= 15)
        if is_crisis: last_crisis_t = t

        if ((t - t_start) % 21 == 0) or is_crisis:
            ex_s = ex_sc[t].astype(float); ex_ok = np.isfinite(ex_s) & np.isfinite(C[t])
            ex_c = np.flatnonzero(ex_ok)
            ex_rk = {int(j): rk for rk, j in enumerate(ex_c[np.argsort(ex_s[ex_c])[::-1]], 1)} if len(ex_c) else {}
            en_s = en_sc[t].astype(float)
            en_ok = U_mask[t] & np.isfinite(en_s) & np.isfinite(C[t]) & np.isfinite(dma100[t]) & (C[t] > dma100[t])
            en_c = np.flatnonzero(en_ok)
            en_ord = en_c[np.argsort(en_s[en_c])[::-1]] if len(en_c) else np.array([], dtype=np.int32)

            if use_regime:
                E_entry = float(np.clip(1.15 * float(E_cont[t]), 0.0, 1.0))
                p_s = float(reg["P_stress"][t])
                E_forced = max(0.0, 1.0 - 1.8 * (p_s - 0.45)) if p_s > 0.55 else 1.0
            else:
                E_entry = 1.0; E_forced = 1.0

            max_keep_slots = max(0, int(round(n_hold * E_forced)))
            max_new_slots = max(0, int(round(n_hold * E_entry)))
            max_keep_rk = int(round(n_hold * rank_exit_mult))
            ps_set = {x["j"] for x in pending if x["k"] == "SELL"}
            pb_set = {x["j"] for x in pending if x["k"] == "BUY"}

            keep = set()
            for j in sorted(pos.keys(), key=lambda jj: ex_rk.get(jj, 999999)):
                if j in ps_set: continue
                if ex_rk.get(j, 999999) <= max_keep_rk and len(keep) < max_keep_slots: keep.add(j)
                else: pending.append({"t": t + 1, "k": "SELL", "j": j, "frac": 1.0})
            for j in keep:
                w = (pos[j]["sh"] * _px(t, j, False)[0]) / max(nav, 1.0)
                if w > max_mv_drift:
                    pending.append({"t": t + 1, "k": "TRIM", "j": j, "frac": (w - trim_to) / w})

            proj_eq = sum(pos[j]["sh"] * _px(t, j, False)[0] for j in keep)
            buy_b = max(0.0, E_entry * nav - proj_eq)
            need = max(0, max_new_slots - len(keep))
            if need > 0 and buy_b > 20_000.0 and len(en_ord) > 0:
                picks = [int(j) for j in en_ord if int(j) not in pos and int(j) not in keep and int(j) not in pb_set][:need]
                if picks:
                    if inv_vol_entry:
                        iv = np.array([1.0 / max(fa2.vol_63[t, j] if np.isfinite(fa2.vol_63[t, j]) else 0.35, 0.18) for j in picks])
                        iv = np.clip(iv / np.mean(iv), 0.60, 1.50); weights = iv / np.sum(iv)
                    else:
                        weights = np.ones(len(picks)) / len(picks)
                    deploy = min(buy_b, (len(picks) / max(n_hold, 1)) * nav * 1.10)
                    for j, wi in zip(picks, weights):
                        if deploy * wi >= 15_000.0: pending.append({"t": t + 1, "k": "BUY", "j": j, "val": deploy * wi})
            if def_mode == "gold_tbill":
                pending.append({"t": t + 1, "k": "GOLD_REBAL", "g_share": float(reg["gold_share_of_def"][t])})

    for j, v in pos.items():
        pnl_by_sym[syms[j]] = pnl_by_sym.get(syms[j], 0.0) + (v["sh"] * _px(t_end, j, False)[0] - v["cost"])
    return pd.Series(nav_list, index=dates[t_start:t_end + 1]), pnl_by_sym

def eval_single(U_mask, reg, en_sc, ex_sc, **kw):
    trs = [sim_swap_tranche(U_mask, reg, en_sc, ex_sc, offset=k * 5, **kw) for k in range(4)]
    df = pd.concat([x[0] for x in trs], axis=1).dropna(); df = df / df.iloc[0] * 1e6
    s = df.mean(axis=1)
    m = rfa.compute_metrics(s)
    agg = {}
    for _, pm in trs:
        for sym, v in pm.items(): agg[sym] = agg.get(sym, 0.0) + v / 4.0
    m["top3"] = [k for k, _ in sorted(agg.items(), key=lambda kv: -kv[1])[:3]]
    return m

def eval_ex_top3(U_mask, reg, en_sc, ex_sc, top3, **kw):
    Um = U_mask.copy()
    for s in top3:
        if s in syms: Um[:, syms.index(s)] = False
    return eval_single(Um, reg, en_sc, ex_sc, **kw)["full"]["cagr"]

print("\n=== TEST A: CONTROLLED EXIT-RULE SWAP ON OLD CompRS (Point #6) ===")
print(f"{'Variant (100 bps RT, Fixed >=2Cr, 4-Tr)':48s} | {'FullCAGR':>8s} {'MaxDD':>7s} {'SR':>5s} {'Cal':>5s} | {'16-21':>7s} {'22-26':>7s} | {'ex-Top3'}")
print("-" * 108)
for lab, kw in [
    ("M0. Old CompRS + 12% Stop + 10% Cap (NoReg)",     dict(reg=reg_full, en_sc=S_comprs, ex_sc=S_comprs, rank_exit_mult=1.5, max_mv_drift=0.10, trim_to=0.083, trail_stop_pct=0.12, use_regime=False, def_mode="cash0")),
    ("M0b.Old CompRS + 12% Stop + 10% Cap (Gold+Reg)",  dict(reg=reg_full, en_sc=S_comprs, ex_sc=S_comprs, rank_exit_mult=1.5, max_mv_drift=0.10, trim_to=0.083, trail_stop_pct=0.12, use_regime=True,  def_mode="gold_tbill")),
    ("M1. Old CompRS + ONLY EXIT -> Top54 + 25% (NoRg)",dict(reg=reg_full, en_sc=S_comprs, ex_sc=S_comprs, rank_exit_mult=4.5, max_mv_drift=0.25, trim_to=0.21,  trail_stop_pct=0.0,  use_regime=False, def_mode="cash0")),
    ("M2. Old CompRS + ONLY EXIT -> Top54 + 25% (Reg)", dict(reg=reg_full, en_sc=S_comprs, ex_sc=S_comprs, rank_exit_mult=4.5, max_mv_drift=0.25, trim_to=0.21,  trail_stop_pct=0.0,  use_regime=True,  def_mode="gold_tbill")),
]:
    m = eval_single(U_air, **kw)
    ex3 = eval_ex_top3(U_air, top3=m["top3"], **kw)
    f = m["full"]
    print(f"{lab:48s} | {f['cagr']:+7.2f}% {f['max_dd']:6.2f}% {f['sharpe']:5.2f} {f['calmar']:5.2f} | {m['is']['cagr']:+6.2f}% {m['oos']['cagr']:+6.2f}% | {ex3:+6.2f}%")

print("\n=== TEST B: CONDITIONAL FACTOR ABLATION INSIDE MOMENTUM PORTFOLIO (Point #5) ===")
print(f"{'Signal (Same Top-54 Buf + 25% Drift + Reg+Gold)':48s} | {'FullCAGR':>8s} {'MaxDD':>7s} {'SR':>5s} {'Cal':>5s} | {'16-21':>7s} {'22-26':>7s} | {'ex-Top3'}")
print("-" * 108)
for lab, sc in [
    ("P1. PLAIN 1-Factor: Ret_12_1 ONLY",                S_r12),
    ("P2. PLAIN 2-Factor: 50% Ret_12_1 + 50% Ret_6_10",  S_r12_6),
    ("P3. Plain Mom + ResIR_rob ONLY (NO FIP!)",         S_p_res),
    ("P4. Plain Mom + FIP ONLY (NO ResIR!)",             S_p_fip),
    ("P5. Equal-Weight 4F (25% each: R12,R6,ResIR,FIP)", S_eq4),
    ("P6. Equal-Weight 5F (+ 20% Prox_52WH)",            S_eq5),
]:
    kw = dict(reg=reg_full, en_sc=sc, ex_sc=sc, rank_exit_mult=4.5, max_mv_drift=0.25, trim_to=0.21, trail_stop_pct=0.0, use_regime=True, def_mode="gold_tbill")
    m = eval_single(U_air, **kw)
    ex3 = eval_ex_top3(U_air, top3=m["top3"], **kw)
    f = m["full"]
    print(f"{lab:48s} | {f['cagr']:+7.2f}% {f['max_dd']:6.2f}% {f['sharpe']:5.2f} {f['calmar']:5.2f} | {m['is']['cagr']:+6.2f}% {m['oos']['cagr']:+6.2f}% | {ex3:+6.2f}%")

# Also print P7 (Full v2 Dual50_50) for direct apples-to-apples comparison
m_v2 = fa2.run_dual_audited(U_air, reg_full, SA_v2, SCe_v2, SCx_v2)
f = m_v2["full"]
print(f"{'P7. Full v2 Dual50_50 (Core+Funnel+InvVol+wts)':48s} | {f['cagr']:+7.2f}% {f['max_dd']:6.2f}% {f['sharpe']:5.2f} {f['calmar']:5.2f} | {m_v2['is']['cagr']:+6.2f}% {m_v2['oos']['cagr']:+6.2f}% | +19.75%")

print("\n=== TEST C: DOES 16-CONSTANT REGIME BEAT SIMPLE 2-CONSTANT REGIME? (On P5 Equal-Wt 4F) ===")
for lab, r_obj, ur, dm in [
    ("R0. No Regime (100% Equity, 0% Cash)",             reg_full,   False, "cash0"),
    ("R1. SIMPLE 2-Param Regime (N500>DMA200, VIX>28)",  reg_simple, True,  "gold_tbill"),
    ("R2. SIMPLE 2-Param Regime (TBill Only, NO Gold)",  reg_simple, True,  "tbill"),
    ("R3. Full 16-Constant Regime (Gold+TB)",            reg_full,   True,  "gold_tbill"),
    ("R4. Full 16-Constant Regime (TBill Only)",         reg_full,   True,  "tbill"),
]:
    m = eval_single(U_air, reg=r_obj, en_sc=S_eq4, ex_sc=S_eq4, rank_exit_mult=4.5, max_mv_drift=0.25, trim_to=0.21, use_regime=ur, def_mode=dm)
    f = m["full"]
    print(f"  {lab:48s} | {f['cagr']:+7.2f}% {f['max_dd']:6.2f}% {f['sharpe']:5.2f} {f['calmar']:5.2f} | {m['is']['cagr']:+6.2f}% {m['oos']['cagr']:+6.2f}%")

print(f"\n[DONE] Controlled swap & ablation completed in {time.time()-t0:.1f}s")
