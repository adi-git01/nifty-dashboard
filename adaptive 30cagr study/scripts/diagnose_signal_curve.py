"""
Diagnostic & Signal Architecture Lab (5-Phase Staggered Average — ZERO Calendar-Day Luck!):
1. Fix the DMA50 instant-kill bug (separate entry filter from full-universe exit rank!).
2. Compute causal raw-magnitude & 52W-high features from raw_11y_panel.pkl & audit non-overlapping IS/OOS HAC t-stats.
3. Compare pure Smoothness (Combo4) vs Magnitude+Quality vs Two-Stage Quality-Gated Velocity Funnel
   across 5 staggered rebalance phases (offsets 0, 4, 8, 12, 16) at 100 bps RT + T+1 Open + UC/LC blocking!
"""
import os, sys, re, time
import numpy as np
import pandas as pd
from scipy.stats import norm

BRAIN = r"C:\Users\adity\.gemini\antigravity\brain\40c6abb7-9cd2-4dc5-b585-90209394eacd"
REPO = os.path.join(BRAIN, "scratch", "repo_live")
OUT_DIR = os.path.join(BRAIN, "scratch", "adaptive_30cagr")
sys.path.insert(0, REPO)
sys.path.insert(0, OUT_DIR)

from run_ablation_lab import load_panel, build_industry_rs_hybrid, compute_regime_series, REGIMES_7

t0 = time.time()
F = load_panel()
syms = F["symbols"]
dates = F["dates"]
O, C, H, L = F["O"].astype(np.float64), F["C"].astype(np.float64), F["H"].astype(np.float64), F["L"].astype(np.float64)
UC, LC = F["UC"], F["LC"]
T, N = C.shape

# Ultra-clean ETF scrub (keeps ALL real delisted equities!)
etf_strict = re.compile(
    r"(BEES$|ETF$|IETF$|^SETF|^NETF|^UTINIFT|^UTIBANK|^ICICIB22|^CPSEETF|^BHARAT22|"
    r"^GOLD\d*$|^GOLD(ADD|AXIS|BETA|BND|CASE|SHARE|360)$|^QGOLD|^HDFCGOLD|^AXISGOLD|^SBIGOLD|^KOTAKGOLD|^BSLGOLD|^TATAGOLD|^EGOLD|^IVZINGOLD|"
    r"^SILVER(AXIS|ADD|AG|BETA|BND|CASE|360|1)?$|^TATSILV|^ESILVER|^GROWWSLVR|^GROWWGOLD|^HDFCSILVER|^SBISILVER|^AXISSILVER|"
    r"^LIQUID\d*$|^LIQUID(ADD|CASE|1|PLUS|BETA|SHR|SHRI)$|^GILT\d*|"
    r"^NIFTY\d*$|^NIFTYBETA$|^MONIFTY|^BANKNIFTY\d*$|^JUNIOR\d*$|^HDFCMID150$|^HDFCSML250$|^HDFCNIF|^MON100$|^MAFANG$|^HNGSN|^MOM100$|^NV20$|^ALPHA$|^LOWVOL\d*$)",
    re.I,
)
U_clean = F["U_2cr"].copy()
n_drop = 0
for j, s in enumerate(syms):
    if etf_strict.search(s):
        U_clean[:, j] = False
        n_drop += 1
print(f"[CLEAN] Scrubbed {n_drop} ETFs cleanly.")

F["U_2cr"] = U_clean
z_ind, grp_hot, r_top_63, r_med_63 = build_industry_rs_hybrid(F)
reg = compute_regime_series(F, r_top_63, r_med_63)

# Build causal Magnitude / 52W-High / Vol-Adjusted Momentum features from raw OHLC
def cs_gauss(arr, mask):
    out = np.full((T, N), np.nan, dtype=np.float32)
    for t in range(252, T):
        v = arr[t]
        ok = mask[t] & np.isfinite(v)
        n = int(ok.sum())
        if n < 20: continue
        order = np.argsort(v[ok], kind="mergesort")
        rk = np.empty(n, dtype=np.float64)
        rk[order] = np.arange(1, n + 1, dtype=np.float64)
        out[t, ok] = norm.ppf(rk / (n + 1.0))
    return out

# 1. Ret_12M_1M (skip last 10 trading days — classic Jagadeesh-Titman with India 10d skip)
ret_12_1 = np.full((T, N), np.nan)
ret_12_1[252:] = C[242:-10] / C[:-252] - 1.0

# 2. Ret_6M_10d (skip last 10d)
ret_6_10 = np.full((T, N), np.nan)
ret_6_10[126:] = C[116:-10] / C[:-126] - 1.0

# 3. 52-Week High Proximity: C[t] / max(H[t-251:t+1])
df_H = pd.DataFrame(H)
high_252 = df_H.rolling(252, min_periods=126).max().values
prox_52w = C / np.where(high_252 > 0, high_252, np.nan)

# 4. Realized 63D Vol & Sharpe-Momentum (Ret_6M / Vol_63, Ret_12M / Vol_126)
df_lr = pd.DataFrame(np.log(np.where(C > 0, C, np.nan))).diff()
vol_63 = (df_lr.rolling(63, min_periods=40).std() * np.sqrt(252.0)).values
vol_126 = (df_lr.rolling(126, min_periods=63).std() * np.sqrt(252.0)).values
sh_mom6 = ret_6_10 / np.maximum(vol_63, 0.15)
sh_mom12 = ret_12_1 / np.maximum(vol_126, 0.15)

# 5. Raw Residual Alpha (not divided by sigma!) = Ret_6M - beta*N500_6M (approximated simply via ret_6_10 + ret_12_1)
raw_mom = 0.5 * ret_6_10 + 0.5 * ret_12_1

z_r12_1 = cs_gauss(ret_12_1, U_clean)
z_r6_10 = cs_gauss(ret_6_10, U_clean)
z_52w   = cs_gauss(prox_52w, U_clean)
z_shm6  = cs_gauss(sh_mom6, U_clean)
z_shm12 = cs_gauss(sh_mom12, U_clean)

# Quick non-overlapping 21D & 63D HAC audit on the new raw features!
is_m = (dates >= pd.Timestamp("2016-04-01")) & (dates <= pd.Timestamp("2021-12-31"))
oos_m = (dates >= pd.Timestamp("2022-01-01")) & (dates <= pd.Timestamp("2026-10-30"))
def _nwt(arr):
    a = np.array(arr, dtype=np.float64)
    if len(a) < 5: return np.nan
    mu = a.mean(); xc = a - mu; n = len(a)
    var = np.dot(xc, xc) / n
    for l in range(1, min(4, n)):
        var += 2 * (1 - l / 4.0) * np.dot(xc[l:], xc[:-l]) / n
    return float(mu / np.sqrt(max(var, 1e-12) / n))

print("\n=== NEW RAW FEATURE NON-OVERLAPPING HAC AUDIT (21D & 63D, T+1 OPEN) ===")
for fname, fmat in [("Ret_12_1", z_r12_1), ("Ret_6_10", z_r6_10), ("Prox_52WH", z_52w), ("ShMom_6M", z_shm6), ("ShMom_12M", z_shm12), ("ResIR_rob", F["z_resir_damped"]), ("FIP", F["z_fip"])]:
    for H_d in (21, 63):
        ic_is, ic_oos = [], []
        for t in range(252, T - H_d - 2, H_d):
            if not (is_m[t] or oos_m[t]): continue
            fwd = np.clip(O[t + 1 + H_d] / O[t + 1] - 1.0, -1.0, 3.0)
            ok = U_clean[t] & np.isfinite(fmat[t]) & np.isfinite(fwd) & (O[t + 1] > 0)
            if ok.sum() < 50: continue
            ic = float(np.corrcoef(pd.Series(fmat[t, ok]).rank(), pd.Series(fwd[ok]).rank())[0, 1])
            (ic_is if is_m[t] else ic_oos).append(ic)
        print(f"  {fname:11s} {H_d:2d}D | IS IC={np.mean(ic_is):+.4f} (t={_nwt(ic_is):+.2f}) | OOS IC={np.mean(ic_oos):+.4f} (t={_nwt(ic_oos):+.2f}) | FULL t={_nwt(ic_is+ic_oos):+.2f}")

# Clean Bug-Free Rank-Buffer Simulator:
# KEY FIX #1: Exit rank is computed over ALL valid stocks (NEVER kicks a winner out because it dipped 0.5% below DMA50 for 1 day!)
# KEY FIX #2: Check pending orders so consecutive-day crash/thrust NEVER queues duplicate BUY/SELL orders!
# KEY FIX #3: Optional structural DMA200 trend break (2 consecutive closes below DMA200) instead of noisy DMA50!
dma50 = F["dma50"].astype(np.float64)
dma100 = F["dma100"].astype(np.float64)
dma150 = F["dma150"].astype(np.float64)
dma200 = pd.DataFrame(C).rolling(200, min_periods=120).mean().values
gold_c, gold_o = F["gold_close"], F["gold_open"]

def sim_clean(
    entry_score: np.ndarray,
    exit_score: np.ndarray,
    *,
    n_hold: int = 10,
    n_hold_narrow: int = 8,
    rank_exit_mult: float = 4.0,
    rebal_every: int = 21,
    offset: int = 0,
    max_mv_drift: float = 0.25,
    pyramid_add: float = 0.0,
    use_regime: str = "continuous",   # "none" | "continuous" | "cont_high_util" | "soft_vix"
    def_mode: str = "gold_tbill",     # "cash0" | "tbill" | "gold_tbill"
    entry_trend: str = "dma100",      # "none" | "dma50" | "dma100" | "dma150"
    exit_dma200: bool = False,
    rt_bps: float = 100.0,
    exec_lag: int = 1,
    stagger_subports: int = 1,        # >1 splits capital equally across K staggered phases (eliminates rebalance-day luck!)
):
    if stagger_subports > 1:
        # True institutional staggered-tranche portfolio (e.g., 4 weekly tranches each rebalancing every 20 days)
        step = max(1, rebal_every // stagger_subports)
        navs, eqws, oos_cagrs = [], [], []
        for k in range(stagger_subports):
            res_k = sim_clean(
                entry_score, exit_score,
                n_hold=n_hold, n_hold_narrow=n_hold_narrow, rank_exit_mult=rank_exit_mult,
                rebal_every=rebal_every, offset=offset + k * step, max_mv_drift=max_mv_drift,
                pyramid_add=pyramid_add, use_regime=use_regime, def_mode=def_mode,
                entry_trend=entry_trend, exit_dma200=exit_dma200, rt_bps=rt_bps,
                exec_lag=exec_lag, stagger_subports=1,
            )
            navs.append(res_k["nav"])
            eqws.append(res_k["eq_pct"])
        # Align on common index and average NAV (equal capital per tranche, no cross-tranche rebalancing)
        df_n = pd.concat(navs, axis=1).dropna()
        s = df_n.mean(axis=1)
        def _m(x):
            yrs = (x.index[-1] - x.index[0]).days / 365.25
            cg = ((x.iloc[-1] / x.iloc[0]) ** (1.0 / max(yrs, 0.1)) - 1.0) * 100.0
            r = x.pct_change().dropna()
            sr = float(((r.mean() - 0.06 / 252.0) / max(r.std(), 1e-9)) * np.sqrt(252.0))
            dd = float((x / x.cummax() - 1.0).min()) * 100.0
            return {"cagr": round(cg, 2), "max_dd": round(dd, 2), "sharpe": round(sr, 2), "calmar": round(cg / max(abs(dd), 0.1), 2)}
        return {"full": _m(s), "is": _m(s.loc[:"2021-12-31"]), "oos": _m(s.loc["2022-01-01":]), "eq_pct": round(float(np.mean(eqws)), 1), "nav": s}

    t_start = 253 + offset
    t_end = int(np.searchsorted(dates, pd.Timestamp("2026-10-30"), side="right")) - 1
    side_cost = (rt_bps / 2.0) / 10000.0
    etf_cost = 7.5 / 10000.0
    tbill_d = (1.06) ** (1.0 / 252.0) - 1.0

    E_raw = np.maximum(reg["H_macro"], 0.85 * reg["R_narrow"])
    if use_regime == "continuous":
        E_reg = np.clip(np.maximum(E_raw, reg["E_floor"]), 0.0, 1.0)
    elif use_regime == "cont_high_util":
        E_reg = np.clip(np.maximum(np.clip(1.25 * E_raw, 0.0, 1.0), reg["E_floor"]), 0.0, 1.0)
    elif use_regime == "soft_vix":
        E_reg = np.ones(T, dtype=np.float64)
        for ti in range(T):
            ps, b2, dd = reg["P_stress"][ti], reg["b200"][ti], reg["D_disp"][ti]
            ef = reg["E_floor"][ti]
            if ps > 0.50:
                et = max(0.0, 1.0 - 1.5 * (ps - 0.35))
            elif b2 < 0.25 and dd < 0.30 and ef < 0.5:
                et = 0.35
            elif b2 < 0.35 and dd < 0.40 and ef < 0.5:
                et = 0.65
            else:
                et = 1.0
            E_reg[ti] = np.clip(max(et, ef), 0.0, 1.0)
    else:
        E_reg = np.ones(T, dtype=np.float64)

    cash = 1_000_000.0
    gold_sh = 0.0
    pos = {}
    pending = []
    nav_list, eq_w_list = [], []
    last_crash_t = -999

    def _px(t_i, j, op=False):
        p = O[t_i, j] if op else C[t_i, j]
        if np.isfinite(p) and p > 0: return float(p)
        for k in range(t_i - 1, max(t_i - 15, -1), -1):
            if np.isfinite(C[k, j]) and C[k, j] > 0: return float(C[k, j])
        return 0.0

    for t in range(t_start, t_end + 1):
        if def_mode in ("tbill", "gold_tbill") and cash > 0:
            cash *= (1.0 + tbill_d)

        rem = []
        sells = [x for x in pending if x["t"] <= t and x["k"] in ("SELL", "TRIM")]
        buys = [x for x in pending if x["t"] <= t and x["k"] in ("BUY", "PYR")]
        fut = [x for x in pending if x["t"] > t]

        for x in sells:
            j = x["j"]
            if j not in pos: continue
            if LC[t, j] == 1:
                x["t"] = t + 1
                x["pan"] = x.get("pan", 0.0) + 75.0
                rem.append(x)
                continue
            p = _px(t, j, True)
            if p <= 0: continue
            fp = p * (1.0 - side_cost - min(x.get("pan", 0.0), 150.0) / 10000.0)
            frac = x.get("frac", 1.0)
            sh_s = pos[j]["sh"] * frac
            cash += sh_s * fp
            if frac >= 0.999:
                del pos[j]
            else:
                pos[j]["sh"] -= sh_s
                pos[j]["cost"] *= (1.0 - frac)

        if buys and gold_sh > 0:
            need = sum(x["val"] for x in buys)
            if need > cash and np.isfinite(gold_o[t]) and gold_o[t] > 0:
                sv = min(gold_sh * gold_o[t], (need - cash) * 1.02)
                gs = sv / gold_o[t]
                cash += gs * gold_o[t] * (1.0 - etf_cost)
                gold_sh = max(0.0, gold_sh - gs)

        for x in buys:
            j = x["j"]
            if UC[t, j] == 1:
                continue
            p = _px(t, j, True)
            if p <= 0: continue
            fp = p * (1.0 + side_cost)
            amt = min(x["val"], max(0.0, cash * 0.995))
            if amt < 15_000.0: continue
            sh = amt / fp
            cash -= amt
            if x["k"] == "BUY" and j not in pos:
                pos[j] = {"sh": sh, "cost": amt, "avg_px": fp, "entry_t": t, "pyr_cnt": 0}
            elif x["k"] == "PYR" and j in pos:
                pos[j]["sh"] += sh
                pos[j]["cost"] += amt
                pos[j]["avg_px"] = pos[j]["cost"] / pos[j]["sh"]
                pos[j]["pyr_cnt"] += 1

        pending = fut + rem

        eq_v = sum(v["sh"] * _px(t, j, False) for j, v in pos.items())
        g_v = gold_sh * (float(gold_c[t]) if np.isfinite(gold_c[t]) else 0.0)
        nav = cash + eq_v + g_v
        nav_list.append(nav)
        eq_w_list.append(eq_v / max(nav, 1.0))

        if t + exec_lag > t_end:
            continue

        E_tgt = float(E_reg[t])
        narr = float(reg["narrowness"][t])

        # Edge-triggered crash cut (at most once per 10 days to prevent daily churn!)
        crash_fire = (use_regime != "none") and (float(reg["P_stress"][t]) > 0.65) and (t - last_crash_t >= 10)
        if crash_fire:
            last_crash_t = t

        if ((t - t_start) % rebal_every == 0) or crash_fire:
            # 1. EXIT RANKS over ALL valid universe stocks (NO DMA50 instant-kill!)
            ex_sc = exit_score[t].astype(np.float64)
            ex_ok = np.isfinite(ex_sc) & np.isfinite(C[t])
            ex_cands = np.flatnonzero(ex_ok)
            ex_ranks = {}
            if len(ex_cands) > 0:
                ex_ord = ex_cands[np.argsort(ex_sc[ex_cands])[::-1]]
                for rk, j in enumerate(ex_ord, 1):
                    ex_ranks[int(j)] = rk

            # 2. ENTRY CANDIDATES require strict U_clean + trend filter!
            en_sc = entry_score[t].astype(np.float64)
            en_ok = U_clean[t] & np.isfinite(en_sc) & np.isfinite(C[t])
            if entry_trend == "dma50":
                en_ok = en_ok & np.isfinite(dma50[t]) & (C[t] > dma50[t])
            elif entry_trend == "dma100":
                en_ok = en_ok & np.isfinite(dma100[t]) & (C[t] > dma100[t])
            elif entry_trend == "dma150":
                en_ok = en_ok & np.isfinite(dma150[t]) & (C[t] > dma150[t])
            en_cands = np.flatnonzero(en_ok)
            en_ord = en_cands[np.argsort(en_sc[en_cands])[::-1]] if len(en_cands) > 0 else np.array([], dtype=np.int32)

            base_slots = int(round(n_hold - (n_hold - n_hold_narrow) * narr))
            eff_slots = max(0, int(round(base_slots * E_tgt)))
            max_keep_rk = int(round(base_slots * rank_exit_mult))

            pend_sells = {x["j"] for x in pending if x["k"] == "SELL"}
            pend_buys = {x["j"] for x in pending if x["k"] in ("BUY", "PYR")}

            held_sorted = sorted(pos.keys(), key=lambda j: ex_ranks.get(j, 999999))
            keep_set = set()
            for j in held_sorted:
                if j in pend_sells: continue
                rk = ex_ranks.get(j, 999999)
                dma_br = exit_dma200 and np.isfinite(dma200[t, j]) and (C[t, j] < dma200[t, j])
                if (not dma_br) and rk <= max_keep_rk and len(keep_set) < eff_slots:
                    keep_set.add(j)
                else:
                    pending.append({"t": t + exec_lag, "k": "SELL", "j": j, "frac": 1.0})

            for j in keep_set:
                w = (pos[j]["sh"] * _px(t, j, False)) / max(nav, 1.0)
                if w > max_mv_drift:
                    pending.append({"t": t + exec_lag, "k": "TRIM", "j": j, "frac": (w - (max_mv_drift - 0.04)) / w})

            proj_eq = sum(pos[j]["sh"] * _px(t, j, False) for j in keep_set)
            buy_budget = max(0.0, E_tgt * nav - proj_eq)

            if pyramid_add > 0 and buy_budget > 20_000.0 and E_tgt >= 0.55:
                for j in sorted(keep_set, key=lambda x: ex_ranks.get(x, 9999)):
                    if pos[j]["pyr_cnt"] >= 2 or j in pend_buys or buy_budget < 20_000.0: continue
                    ct = _px(t, j, False)
                    w = (pos[j]["sh"] * ct) / max(nav, 1.0)
                    if (ct / pos[j]["avg_px"] - 1.0) >= 0.20 and ex_ranks.get(j, 9999) <= base_slots * 2 and w < 0.18:
                        add_v = min(pyramid_add * nav, buy_budget)
                        pending.append({"t": t + exec_lag, "k": "PYR", "j": j, "val": add_v})
                        buy_budget -= add_v

            need_slots = eff_slots - len(keep_set)
            if need_slots > 0 and buy_budget > 20_000.0 and len(en_ord) > 0:
                per_slot = min((E_tgt / max(eff_slots, 1)) * nav, buy_budget / need_slots)
                added = 0
                for j in en_ord:
                    j = int(j)
                    if j in pos or j in keep_set or j in pend_buys: continue
                    pending.append({"t": t + exec_lag, "k": "BUY", "j": j, "val": per_slot})
                    buy_budget -= per_slot
                    added += 1
                    if added >= need_slots or buy_budget < 15_000.0:
                        break

            if def_mode == "gold_tbill" and np.isfinite(gold_c[t]) and gold_c[t] > 0:
                w_def = max(0.0, 1.0 - E_tgt)
                tgt_g = w_def * float(reg["gold_share_of_def"][t]) * nav
                cur_g = gold_sh * float(gold_c[t])
                if abs(tgt_g - cur_g) >= 0.05 * nav:
                    gn = float(gold_o[t + exec_lag]) if t + exec_lag < T and np.isfinite(gold_o[t + exec_lag]) else float(gold_c[t])
                    if tgt_g > cur_g:
                        sp = min(tgt_g - cur_g, max(0.0, cash - buy_budget) * 0.98)
                        if sp > 15_000.0:
                            gold_sh += (sp * (1.0 - etf_cost)) / gn
                            cash -= sp
                    else:
                        shs = min(gold_sh, (cur_g - tgt_g) / float(gold_c[t]))
                        cash += shs * gn * (1.0 - etf_cost)
                        gold_sh -= shs

    s = pd.Series(nav_list, index=dates[t_start:t_end + 1])
    def _m(x):
        yrs = (x.index[-1] - x.index[0]).days / 365.25
        cg = ((x.iloc[-1] / x.iloc[0]) ** (1.0 / max(yrs, 0.1)) - 1.0) * 100.0
        r = x.pct_change().dropna()
        sr = float(((r.mean() - 0.06 / 252.0) / max(r.std(), 1e-9)) * np.sqrt(252.0))
        dd = float((x / x.cummax() - 1.0).min()) * 100.0
        return {"cagr": round(cg, 2), "max_dd": round(dd, 2), "sharpe": round(sr, 2), "calmar": round(cg / max(abs(dd), 0.1), 2)}
    return {"full": _m(s), "is": _m(s.loc[:"2021-12-31"]), "oos": _m(s.loc["2022-01-01":]), "eq_pct": round(float(np.mean(eq_w_list)) * 100.0, 1), "nav": s}

# Build candidate signal architectures (compute exit_score on ALL stocks with finite data, not masked by DMA50!)
valid_any = np.isfinite(F["z_resir_damped"]) & np.isfinite(F["z_fip"])
z_ind_hyb = 0.65 * np.nan_to_num(z_ind, 0.0) + 0.35 * np.nan_to_num(F["z_lcm"], 0.0)

# S1: Pure Smoothness (Old Combo4, now with FIXED exit rank!)
S1 = np.where(valid_any, 0.45 * np.nan_to_num(F["z_resir_damped"], 0.0) + 0.30 * np.nan_to_num(F["z_fip"], 0.0) + 0.15 * z_ind_hyb + 0.10 * np.nan_to_num(-F["z_rsv"], 0.0), np.nan)

# S2: Balanced Quality + Velocity + Theme (ResIR + FIP + Raw 6M/12M Mom + IndRS)
S2 = np.where(valid_any, 0.30 * np.nan_to_num(F["z_resir_damped"], 0.0) + 0.25 * np.nan_to_num(F["z_fip"], 0.0) + 0.15 * np.nan_to_num(z_r6_10, 0.0) + 0.15 * np.nan_to_num(z_r12_1, 0.0) + 0.15 * z_ind_hyb, np.nan)

# S3: Quality + 52W-High Proximity + Sharpe-Mom + Theme
S3 = np.where(valid_any, 0.30 * np.nan_to_num(F["z_resir_damped"], 0.0) + 0.25 * np.nan_to_num(F["z_fip"], 0.0) + 0.20 * np.nan_to_num(z_52w, 0.0) + 0.10 * np.nan_to_num(z_shm6, 0.0) + 0.15 * z_ind_hyb, np.nan)

# S4: TWO-STAGE FUNNEL (Stage 1: Top-25% Quality Gate by ResIR+FIP; Stage 2: Rank by Raw Momentum + 52W-High + IndRS!)
q_score = 0.55 * np.nan_to_num(F["z_resir_damped"], 0.0) + 0.45 * np.nan_to_num(F["z_fip"], 0.0)
v_score = 0.35 * np.nan_to_num(z_r6_10, 0.0) + 0.25 * np.nan_to_num(z_r12_1, 0.0) + 0.20 * np.nan_to_num(z_52w, 0.0) + 0.20 * z_ind_hyb
S4_entry = np.full((T, N), np.nan, dtype=np.float32)
for t in range(252, T):
    ok = U_clean[t] & valid_any[t]
    if ok.sum() < 40: continue
    q75 = np.nanpercentile(q_score[t, ok], 75)
    pass_q = ok & (q_score[t] >= q75)
    S4_entry[t, pass_q] = v_score[t, pass_q]
S4_exit = np.where(valid_any, 0.50 * q_score + 0.50 * v_score, np.nan)

# S5: Top-35% Quality Gate + Pure Velocity (Ret_6_10 + Ret_12_1 + IndRS)
S5_entry = np.full((T, N), np.nan, dtype=np.float32)
v_pure = 0.40 * np.nan_to_num(z_r6_10, 0.0) + 0.35 * np.nan_to_num(z_r12_1, 0.0) + 0.25 * z_ind_hyb
for t in range(252, T):
    ok = U_clean[t] & valid_any[t]
    if ok.sum() < 40: continue
    q65 = np.nanpercentile(q_score[t, ok], 65)
    pass_q = ok & (q_score[t] >= q65)
    S5_entry[t, pass_q] = v_pure[t, pass_q]
S5_exit = np.where(valid_any, 0.45 * q_score + 0.55 * v_pure, np.nan)

print("\n=== 4-TRANCHE STAGGERED PORTFOLIO COMPARISON (ZERO PHASE LUCK! 100 bps RT + T+1 OPEN + UC/LC) ===")
print(f"{'Architecture':36s} | {'FullCAGR':>8s} {'MaxDD':>7s} {'SR':>5s} {'Cal':>5s} | {'IS CAGR':>8s} {'OOS CAGR':>8s} {'OOS SR':>6s} | {'Eq%':>5s}")
print("-" * 108)

specs = [
    ("S1_Combo4_FixedExit_N10_None",       S1, S1, dict(n_hold=10, n_hold_narrow=10, rank_exit_mult=4.0, use_regime="none", def_mode="cash0")),
    ("S1_Combo4_FixedExit_N10_RegGD",      S1, S1, dict(n_hold=10, n_hold_narrow=8,  rank_exit_mult=4.0, use_regime="continuous", def_mode="gold_tbill")),
    ("S1_Combo4_FixedExit_N15_RegGD",      S1, S1, dict(n_hold=15, n_hold_narrow=10, rank_exit_mult=3.5, use_regime="continuous", def_mode="gold_tbill")),
    ("S2_QualVel_N10_None",                S2, S2, dict(n_hold=10, n_hold_narrow=10, rank_exit_mult=4.0, use_regime="none", def_mode="cash0")),
    ("S2_QualVel_N10_RegGD",               S2, S2, dict(n_hold=10, n_hold_narrow=8,  rank_exit_mult=4.0, use_regime="continuous", def_mode="gold_tbill")),
    ("S2_QualVel_N10_HighUtil_GD",         S2, S2, dict(n_hold=10, n_hold_narrow=7,  rank_exit_mult=5.0, use_regime="cont_high_util", def_mode="gold_tbill", pyramid_add=0.05)),
    ("S2_QualVel_N15_HighUtil_GD",         S2, S2, dict(n_hold=15, n_hold_narrow=10, rank_exit_mult=4.0, use_regime="cont_high_util", def_mode="gold_tbill")),
    ("S3_Qual52W_N10_RegGD",               S3, S3, dict(n_hold=10, n_hold_narrow=8,  rank_exit_mult=4.0, use_regime="continuous", def_mode="gold_tbill")),
    ("S3_Qual52W_N10_HighUtil_GD",         S3, S3, dict(n_hold=10, n_hold_narrow=7,  rank_exit_mult=5.0, use_regime="cont_high_util", def_mode="gold_tbill", pyramid_add=0.05)),
    ("S4_2Stage_Q25_Vel52W_N10_None",      S4_entry, S4_exit, dict(n_hold=10, n_hold_narrow=10, rank_exit_mult=5.0, use_regime="none", def_mode="cash0")),
    ("S4_2Stage_Q25_Vel52W_N10_RegGD",     S4_entry, S4_exit, dict(n_hold=10, n_hold_narrow=8,  rank_exit_mult=5.0, use_regime="continuous", def_mode="gold_tbill")),
    ("S4_2Stage_Q25_Vel52W_N10_HU_GD",     S4_entry, S4_exit, dict(n_hold=10, n_hold_narrow=7,  rank_exit_mult=5.0, use_regime="cont_high_util", def_mode="gold_tbill", pyramid_add=0.05)),
    ("S4_2Stage_Q25_Vel52W_N10_SVIX_GD",   S4_entry, S4_exit, dict(n_hold=10, n_hold_narrow=8,  rank_exit_mult=5.0, use_regime="soft_vix", def_mode="gold_tbill", pyramid_add=0.05)),
    ("S5_2Stage_Q35_PureVel_N10_RegGD",    S5_entry, S5_exit, dict(n_hold=10, n_hold_narrow=8,  rank_exit_mult=5.0, use_regime="continuous", def_mode="gold_tbill")),
    ("S5_2Stage_Q35_PureVel_N10_HU_GD",    S5_entry, S5_exit, dict(n_hold=10, n_hold_narrow=7,  rank_exit_mult=5.0, use_regime="cont_high_util", def_mode="gold_tbill", pyramid_add=0.05)),
    ("S5_2Stage_Q35_PureVel_N8_SVIX_GD",   S5_entry, S5_exit, dict(n_hold=8,  n_hold_narrow=6,  rank_exit_mult=6.0, use_regime="soft_vix", def_mode="gold_tbill", pyramid_add=0.05)),
]

for name, es, xs, kw in specs:
    r = sim_clean(es, xs, stagger_subports=4, **kw)
    f, isr, oosr = r["full"], r["is"], r["oos"]
    print(f"{name:36s} | {f['cagr']:+7.2f}% {f['max_dd']:6.2f}% {f['sharpe']:5.2f} {f['calmar']:5.2f} | {isr['cagr']:+7.2f}% {oosr['cagr']:+7.2f}% {oosr['sharpe']:6.2f} | {r['eq_pct']:4.1f}%")

print(f"\nDone in {time.time()-t0:.1f}s")
