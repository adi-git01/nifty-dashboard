"""
Clean Staggered-Tranche Architectural Lab (Zero Rebalance-Day Luck!):
Tests our 5 HAC-verified (t=3.7..6.05 in BOTH IS & OOS) factors with:
  1. Asymmetric Regime De-Risking (NEVER forced-sell healthy winners on mild wobbles; pause/shrink new entries + only cut on true crisis!)
  2. Bottom-Up Structural Trend Floor (2d close < DMA150 or DMA200) -> self-adjusting cash/Gold allocation!
  3. Inverse-Volatility Initial Entry Sizing (clipped 0.6x..1.5x) + Uncapped Winner Drift (to 25% MV) + Profit-Funded Pyramiding!
All evaluated as 4-tranche staggered portfolios (zero calendar-day phase luck!) at 100 bps RT + T+1 Open + UC/LC blocking.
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
O, C, H = F["O"].astype(np.float64), F["C"].astype(np.float64), F["H"].astype(np.float64)
UC, LC = F["UC"], F["LC"]
T, N = C.shape

etf_strict = re.compile(
    r"(BEES$|ETF$|IETF$|^SETF|^NETF|^UTINIFT|^UTIBANK|^ICICIB22|^CPSEETF|^BHARAT22|"
    r"^GOLD\d*$|^GOLD(ADD|AXIS|BETA|BND|CASE|SHARE|360)$|^QGOLD|^HDFCGOLD|^AXISGOLD|^SBIGOLD|^KOTAKGOLD|^BSLGOLD|^TATAGOLD|^EGOLD|^IVZINGOLD|"
    r"^SILVER(AXIS|ADD|AG|BETA|BND|CASE|360|1)?$|^TATSILV|^ESILVER|^GROWWSLVR|^GROWWGOLD|^HDFCSILVER|^SBISILVER|^AXISSILVER|"
    r"^LIQUID\d*$|^LIQUID(ADD|CASE|1|PLUS|BETA|SHR|SHRI)$|^GILT\d*|"
    r"^NIFTY\d*$|^NIFTYBETA$|^MONIFTY|^BANKNIFTY\d*$|^JUNIOR\d*$|^HDFCMID150$|^HDFCSML250$|^HDFCNIF|^MON100$|^MAFANG$|^HNGSN|^MOM100$|^NV20$|^ALPHA$|^LOWVOL\d*$)",
    re.I,
)
U_clean = F["U_2cr"].copy()
for j, s in enumerate(syms):
    if etf_strict.search(s):
        U_clean[:, j] = False

F["U_2cr"] = U_clean
z_ind, grp_hot, r_top_63, r_med_63 = build_industry_rs_hybrid(F)
reg = compute_regime_series(F, r_top_63, r_med_63)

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

ret_12_1 = np.full((T, N), np.nan); ret_12_1[252:] = C[242:-10] / C[:-252] - 1.0
ret_6_10 = np.full((T, N), np.nan); ret_6_10[126:] = C[116:-10] / C[:-126] - 1.0
high_252 = pd.DataFrame(H).rolling(252, min_periods=126).max().values
prox_52w = C / np.where(high_252 > 0, high_252, np.nan)
df_lr = pd.DataFrame(np.log(np.where(C > 0, C, np.nan))).diff()
vol_63 = (df_lr.rolling(63, min_periods=40).std() * np.sqrt(252.0)).values

z_r12_1 = cs_gauss(ret_12_1, U_clean)
z_r6_10 = cs_gauss(ret_6_10, U_clean)
z_52w   = cs_gauss(prox_52w, U_clean)

dma50 = F["dma50"].astype(np.float64)
dma100 = F["dma100"].astype(np.float64)
dma150 = F["dma150"].astype(np.float64)
dma200 = pd.DataFrame(C).rolling(200, min_periods=120).mean().values
gold_c, gold_o = F["gold_close"], F["gold_open"]

valid_any = np.isfinite(F["z_resir_damped"]) & np.isfinite(F["z_fip"])
z_ind_hyb = 0.65 * np.nan_to_num(z_ind, 0.0) + 0.35 * np.nan_to_num(F["z_lcm"], 0.0)

# Signal A (S2): Balanced Quality + Velocity + Theme (no 52W)
SA = np.where(valid_any,
    0.30 * np.nan_to_num(F["z_resir_damped"], 0.0)
    + 0.25 * np.nan_to_num(F["z_fip"], 0.0)
    + 0.15 * np.nan_to_num(z_r6_10, 0.0)
    + 0.15 * np.nan_to_num(z_r12_1, 0.0)
    + 0.15 * z_ind_hyb, np.nan)

# Signal B (S6): 5-Factor Quality + Velocity + 52W-High + Theme (all 5 factors HAC t=2.8..6.05!)
SB = np.where(valid_any,
    0.25 * np.nan_to_num(F["z_resir_damped"], 0.0)
    + 0.20 * np.nan_to_num(F["z_fip"], 0.0)
    + 0.20 * np.nan_to_num(z_r12_1, 0.0)
    + 0.15 * np.nan_to_num(z_r6_10, 0.0)
    + 0.10 * np.nan_to_num(z_52w, 0.0)
    + 0.10 * z_ind_hyb, np.nan)

# Signal C (S4 2-Stage Funnel): Top-25% (ResIR+FIP) Quality Gate -> Rank by Velocity + 52W-High + Theme!
q_sc = 0.55 * np.nan_to_num(F["z_resir_damped"], 0.0) + 0.45 * np.nan_to_num(F["z_fip"], 0.0)
v_sc = 0.35 * np.nan_to_num(z_r6_10, 0.0) + 0.30 * np.nan_to_num(z_r12_1, 0.0) + 0.15 * np.nan_to_num(z_52w, 0.0) + 0.20 * z_ind_hyb
SC_en = np.full((T, N), np.nan, dtype=np.float32)
for t in range(252, T):
    ok = U_clean[t] & valid_any[t]
    if ok.sum() < 40: continue
    q75 = np.nanpercentile(q_sc[t, ok], 75)
    m = ok & (q_sc[t] >= q75)
    SC_en[t, m] = v_sc[t, m]
SC_ex = np.where(valid_any, 0.45 * q_sc + 0.55 * v_sc, np.nan)

# Signal D (S4-Top30% Quality Gate + Pure Velocity+Theme — slightly wider quality pool)
SD_en = np.full((T, N), np.nan, dtype=np.float32)
for t in range(252, T):
    ok = U_clean[t] & valid_any[t]
    if ok.sum() < 40: continue
    q70 = np.nanpercentile(q_sc[t, ok], 70)
    m = ok & (q_sc[t] >= q70)
    SD_en[t, m] = v_sc[t, m]
SD_ex = SC_ex


def sim_asym(
    en_score: np.ndarray,
    ex_score: np.ndarray,
    *,
    n_hold: int = 12,
    rank_exit_mult: float = 4.5,
    rebal_every: int = 21,
    offset: int = 0,
    max_mv_drift: float = 0.25,
    pyramid_add: float = 0.0,
    inv_vol_entry: bool = False,
    regime_mode: str = "asym_gate",   # "none" | "asym_gate" | "asym_crisis" | "stock_dma150" | "stock_dma200" | "combo_dma150_crisis"
    def_mode: str = "gold_tbill",     # "cash0" | "tbill" | "gold_tbill"
    rt_bps: float = 100.0,
    stagger: int = 4,
):
    if stagger > 1:
        step = max(1, rebal_every // stagger)
        navs, eqws, gws = [], [], []
        for k in range(stagger):
            rk = sim_asym(
                en_score, ex_score,
                n_hold=n_hold, rank_exit_mult=rank_exit_mult, rebal_every=rebal_every,
                offset=offset + k * step, max_mv_drift=max_mv_drift, pyramid_add=pyramid_add,
                inv_vol_entry=inv_vol_entry, regime_mode=regime_mode, def_mode=def_mode,
                rt_bps=rt_bps, stagger=1,
            )
            navs.append(rk["nav"]); eqws.append(rk["eq_pct"]); gws.append(rk["g_pct"])
        s = pd.concat(navs, axis=1).dropna().mean(axis=1)
        def _m(x):
            yrs = (x.index[-1] - x.index[0]).days / 365.25
            cg = ((x.iloc[-1] / x.iloc[0]) ** (1.0 / max(yrs, 0.1)) - 1.0) * 100.0
            r = x.pct_change().dropna()
            sr = float(((r.mean() - 0.06 / 252.0) / max(r.std(), 1e-9)) * np.sqrt(252.0))
            dd = float((x / x.cummax() - 1.0).min()) * 100.0
            return {"cagr": round(cg, 2), "max_dd": round(dd, 2), "sharpe": round(sr, 2), "calmar": round(cg / max(abs(dd), 0.1), 2)}
        return {"full": _m(s), "is": _m(s.loc[:"2021-12-31"]), "oos": _m(s.loc["2022-01-01":]),
                "regimes": {rn: _m(s.loc[d1:d2]) for rn, d1, d2 in REGIMES_7},
                "eq_pct": round(float(np.mean(eqws)), 1), "g_pct": round(float(np.mean(gws)), 1), "nav": s}

    t_start = 253 + offset
    t_end = int(np.searchsorted(dates, pd.Timestamp("2026-10-30"), side="right")) - 1
    side_cost = (rt_bps / 2.0) / 10000.0
    etf_cost = 7.5 / 10000.0
    tbill_d = (1.06) ** (1.0 / 252.0) - 1.0

    E_raw = np.maximum(reg["H_macro"], 0.85 * reg["R_narrow"])
    E_cont = np.clip(np.maximum(E_raw, reg["E_floor"]), 0.0, 1.0)

    cash = 1_000_000.0
    gold_sh = 0.0
    pos = {}
    pending = []
    nav_list, eq_w_list, g_w_list = [], [], []
    last_crisis_t = -999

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
                x["t"] = t + 1; x["pan"] = x.get("pan", 0.0) + 75.0; rem.append(x); continue
            p = _px(t, j, True)
            if p <= 0: continue
            fp = p * (1.0 - side_cost - min(x.get("pan", 0.0), 150.0) / 10000.0)
            frac = x.get("frac", 1.0)
            sh_s = pos[j]["sh"] * frac
            cash += sh_s * fp
            if frac >= 0.999: del pos[j]
            else: pos[j]["sh"] -= sh_s; pos[j]["cost"] *= (1.0 - frac)

        if buys and gold_sh > 0:
            need = sum(x["val"] for x in buys)
            if need > cash and np.isfinite(gold_o[t]) and gold_o[t] > 0:
                sv = min(gold_sh * gold_o[t], (need - cash) * 1.02)
                gs = sv / gold_o[t]
                cash += gs * gold_o[t] * (1.0 - etf_cost)
                gold_sh = max(0.0, gold_sh - gs)

        for x in buys:
            j = x["j"]
            if UC[t, j] == 1: continue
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
                pos[j]["sh"] += sh; pos[j]["cost"] += amt
                pos[j]["avg_px"] = pos[j]["cost"] / pos[j]["sh"]; pos[j]["pyr_cnt"] += 1

        pending = fut + rem

        eq_v = sum(v["sh"] * _px(t, j, False) for j, v in pos.items())
        g_v = gold_sh * (float(gold_c[t]) if np.isfinite(gold_c[t]) else 0.0)
        nav = cash + eq_v + g_v
        nav_list.append(nav); eq_w_list.append(eq_v / max(nav, 1.0)); g_w_list.append(g_v / max(nav, 1.0))

        if t + 1 > t_end: continue

        # Daily bottom-up structural trend exit (ONLY if enabled: 2 consecutive closes below DMA150 or DMA200!)
        use_dma = 150 if regime_mode in ("stock_dma150", "combo_dma150_crisis") else (200 if regime_mode == "stock_dma200" else 0)
        if use_dma > 0:
            dm = dma150 if use_dma == 150 else dma200
            pend_s = {x["j"] for x in pending if x["k"] == "SELL"}
            for j in list(pos.keys()):
                if j in pend_s: continue
                if (np.isfinite(C[t, j]) and np.isfinite(C[t - 1, j]) and np.isfinite(dm[t, j]) and np.isfinite(dm[t - 1, j])
                        and C[t, j] < dm[t, j] and C[t - 1, j] < dm[t - 1, j]):
                    pending.append({"t": t + 1, "k": "SELL", "j": j, "frac": 1.0})

        # Crisis cut (ONLY true systemic VIX panic > 0.60, edge-triggered max once per 15 days!)
        is_crisis = (regime_mode in ("asym_crisis", "combo_dma150_crisis")) and (float(reg["P_stress"][t]) > 0.60) and (t - last_crisis_t >= 15)
        if is_crisis:
            last_crisis_t = t

        if ((t - t_start) % rebal_every == 0) or is_crisis:
            # Exit ranks over ALL valid equities (no DMA50 kill!)
            ex_sc = ex_score[t].astype(np.float64)
            ex_ok = np.isfinite(ex_sc) & np.isfinite(C[t])
            ex_cands = np.flatnonzero(ex_ok)
            ex_ranks = {}
            if len(ex_cands) > 0:
                for rk, j in enumerate(ex_cands[np.argsort(ex_sc[ex_cands])[::-1]], 1):
                    ex_ranks[int(j)] = rk

            # Entry candidates: strict U_clean + Close > DMA100 (or DMA150 if stock_dma150)
            en_sc = en_score[t].astype(np.float64)
            en_ok = U_clean[t] & np.isfinite(en_sc) & np.isfinite(C[t]) & np.isfinite(dma100[t]) & (C[t] > dma100[t])
            if use_dma == 150:
                en_ok = en_ok & (np.isnan(dma150[t]) | (C[t] > dma150[t]))
            en_cands = np.flatnonzero(en_ok)
            en_ord = en_cands[np.argsort(en_sc[en_cands])[::-1]] if len(en_cands) > 0 else np.array([], dtype=np.int32)

            # Determine entry equity cap vs forced-sell cap (ASYMMETRIC!)
            E_c = float(E_cont[t])
            p_s = float(reg["P_stress"][t])
            if regime_mode == "none":
                E_entry = 1.0; E_forced = 1.0
            elif regime_mode == "asym_gate":
                # NEVER force-sell winners on breadth wobble! Only cap NEW entries by E_cont!
                E_entry = float(np.clip(1.15 * E_c, 0.0, 1.0))
                E_forced = 1.0
            elif regime_mode in ("asym_crisis", "combo_dma150_crisis"):
                # Cap new entries smoothly by 1.15*E_cont; ONLY force-cut holdings when P_stress > 0.55 (systemic crash!)
                E_entry = float(np.clip(1.15 * E_c, 0.0, 1.0))
                E_forced = max(0.0, 1.0 - 1.8 * (p_s - 0.45)) if p_s > 0.55 else 1.0
            else:
                # Pure bottom-up stock_dma150 / stock_dma200 (only block new entries in extreme VIX > 0.65)
                E_entry = 0.0 if p_s > 0.65 else 1.0
                E_forced = 1.0

            max_keep_slots = max(0, int(round(n_hold * E_forced)))
            max_new_slots = max(0, int(round(n_hold * E_entry)))
            max_keep_rk = int(round(n_hold * rank_exit_mult))

            pend_sells = {x["j"] for x in pending if x["k"] == "SELL"}
            pend_buys = {x["j"] for x in pending if x["k"] in ("BUY", "PYR")}

            held_sorted = sorted(pos.keys(), key=lambda j: ex_ranks.get(j, 999999))
            keep_set = set()
            for j in held_sorted:
                if j in pend_sells: continue
                rk = ex_ranks.get(j, 999999)
                if rk <= max_keep_rk and len(keep_set) < max_keep_slots:
                    keep_set.add(j)
                else:
                    pending.append({"t": t + 1, "k": "SELL", "j": j, "frac": 1.0})

            for j in keep_set:
                w = (pos[j]["sh"] * _px(t, j, False)) / max(nav, 1.0)
                if w > max_mv_drift:
                    pending.append({"t": t + 1, "k": "TRIM", "j": j, "frac": (w - (max_mv_drift - 0.04)) / w})

            proj_eq = sum(pos[j]["sh"] * _px(t, j, False) for j in keep_set)
            buy_budget = max(0.0, E_entry * nav - proj_eq)

            # Profit-funded winner pyramid
            if pyramid_add > 0 and buy_budget > 20_000.0 and E_entry >= 0.65:
                for j in sorted(keep_set, key=lambda x: ex_ranks.get(x, 9999)):
                    if pos[j]["pyr_cnt"] >= 2 or j in pend_buys or buy_budget < 20_000.0: continue
                    ct = _px(t, j, False)
                    w = (pos[j]["sh"] * ct) / max(nav, 1.0)
                    if (ct / pos[j]["avg_px"] - 1.0) >= 0.20 and ex_ranks.get(j, 9999) <= n_hold * 2 and w < 0.18:
                        add_v = min(pyramid_add * nav, buy_budget)
                        pending.append({"t": t + 1, "k": "PYR", "j": j, "val": add_v})
                        buy_budget -= add_v

            need_slots = max(0, max_new_slots - len(keep_set))
            if need_slots > 0 and buy_budget > 20_000.0 and len(en_ord) > 0:
                picks = []
                for j in en_ord:
                    j = int(j)
                    if j in pos or j in keep_set or j in pend_buys: continue
                    picks.append(j)
                    if len(picks) >= need_slots: break
                if picks:
                    if inv_vol_entry:
                        iv = np.array([1.0 / max(vol_63[t, j] if np.isfinite(vol_63[t, j]) else 0.35, 0.18) for j in picks])
                        iv = np.clip(iv / np.mean(iv), 0.60, 1.50)
                        weights = iv / np.sum(iv)
                    else:
                        weights = np.ones(len(picks)) / len(picks)
                    # Total deployable capped at need_slots * (nav / n_hold) or buy_budget
                    deploy = min(buy_budget, (len(picks) / max(n_hold, 1)) * nav * 1.10)
                    for j, w_i in zip(picks, weights):
                        amt_j = deploy * w_i
                        if amt_j >= 15_000.0:
                            pending.append({"t": t + 1, "k": "BUY", "j": j, "val": amt_j})
                            buy_budget -= amt_j

            # Defensive Gold allocation on actual uninvested cash!
            if def_mode == "gold_tbill" and np.isfinite(gold_c[t]) and gold_c[t] > 0:
                proj_idle = max(0.0, nav - (proj_eq + max(0.0, E_entry * nav - proj_eq - buy_budget)))
                tgt_g = proj_idle * float(reg["gold_share_of_def"][t])
                cur_g = gold_sh * float(gold_c[t])
                if abs(tgt_g - cur_g) >= 0.05 * nav:
                    gn = float(gold_o[t + 1]) if t + 1 < T and np.isfinite(gold_o[t + 1]) else float(gold_c[t])
                    if tgt_g > cur_g:
                        sp = min(tgt_g - cur_g, max(0.0, cash - buy_budget) * 0.95)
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
    return {"full": _m(s), "is": _m(s.loc[:"2021-12-31"]), "oos": _m(s.loc["2022-01-01":]),
            "eq_pct": round(float(np.mean(eq_w_list)) * 100.0, 1), "g_pct": round(float(np.mean(g_w_list)) * 100.0, 1), "nav": s}

print("\n=== ASYMMETRIC REGIME + QUALITY-VELOCITY LAB (4-TRANCHE STAGGERED, 100 bps RT + T+1 OPEN + UC/LC) ===")
print(f"{'Candidate':40s} | {'FullCAGR':>8s} {'MaxDD':>7s} {'SR':>5s} {'Cal':>5s} | {'IS CAGR':>8s} {'OOS CAGR':>8s} {'OOS SR':>6s} | {'Eq%':>5s} {'Gld%':>5s}")
print("-" * 120)

tests = [
    # Test asymmetric regime modes on SA (Qual+Vel+Theme), SB (5-Factor), SC (2-Stage Q25), SD (2-Stage Q30)
    ("SA_N12_AsymGate_GD",          SA, SA, dict(n_hold=12, regime_mode="asym_gate")),
    ("SA_N12_AsymCrisis_GD",        SA, SA, dict(n_hold=12, regime_mode="asym_crisis")),
    ("SA_N12_StockDMA150_GD",       SA, SA, dict(n_hold=12, regime_mode="stock_dma150")),
    ("SA_N12_ComboDMA150Cris_GD",   SA, SA, dict(n_hold=12, regime_mode="combo_dma150_crisis")),
    ("SA_N12_ComboDMA150Cris_IVol", SA, SA, dict(n_hold=12, regime_mode="combo_dma150_crisis", inv_vol_entry=True, pyramid_add=0.05)),
    ("SB_5F_N12_AsymCrisis_GD",     SB, SB, dict(n_hold=12, regime_mode="asym_crisis")),
    ("SB_5F_N12_StockDMA150_GD",    SB, SB, dict(n_hold=12, regime_mode="stock_dma150")),
    ("SB_5F_N12_ComboDMA150Cris_GD",SB, SB, dict(n_hold=12, regime_mode="combo_dma150_crisis", inv_vol_entry=True, pyramid_add=0.05)),
    ("SC_2Stg25_N10_AsymGate_GD",   SC_en, SC_ex, dict(n_hold=10, rank_exit_mult=5.0, regime_mode="asym_gate")),
    ("SC_2Stg25_N10_AsymCrisis_GD", SC_en, SC_ex, dict(n_hold=10, rank_exit_mult=5.0, regime_mode="asym_crisis")),
    ("SC_2Stg25_N10_StockDMA150_GD",SC_en, SC_ex, dict(n_hold=10, rank_exit_mult=5.0, regime_mode="stock_dma150")),
    ("SC_2Stg25_N10_Combo150Cris",  SC_en, SC_ex, dict(n_hold=10, rank_exit_mult=5.0, regime_mode="combo_dma150_crisis")),
    ("SC_2Stg25_N12_Combo150Cris",  SC_en, SC_ex, dict(n_hold=12, rank_exit_mult=5.0, regime_mode="combo_dma150_crisis", inv_vol_entry=True, pyramid_add=0.05)),
    ("SC_2Stg25_N12_Combo150_TBill",SC_en, SC_ex, dict(n_hold=12, rank_exit_mult=5.0, regime_mode="combo_dma150_crisis", inv_vol_entry=True, pyramid_add=0.05, def_mode="tbill")),
    ("SC_2Stg25_N12_AsymCris_IVol", SC_en, SC_ex, dict(n_hold=12, rank_exit_mult=5.0, regime_mode="asym_crisis", inv_vol_entry=True, pyramid_add=0.05)),
    ("SD_2Stg30_N12_Combo150Cris",  SD_en, SD_ex, dict(n_hold=12, rank_exit_mult=5.0, regime_mode="combo_dma150_crisis", inv_vol_entry=True, pyramid_add=0.05)),
    ("SC_2Stg25_N12_Combo150_40bps",SC_en, SC_ex, dict(n_hold=12, rank_exit_mult=5.0, regime_mode="combo_dma150_crisis", inv_vol_entry=True, pyramid_add=0.05, rt_bps=40.0)),
]

saved = {}
for name, es, xs, kw in tests:
    r = sim_asym(es, xs, **kw)
    f, isr, oosr = r["full"], r["is"], r["oos"]
    print(f"{name:40s} | {f['cagr']:+7.2f}% {f['max_dd']:6.2f}% {f['sharpe']:5.2f} {f['calmar']:5.2f} | {isr['cagr']:+7.2f}% {oosr['cagr']:+7.2f}% {oosr['sharpe']:6.2f} | {r['eq_pct']:4.1f}% {r['g_pct']:4.1f}%")
    saved[name] = r

print("\n=== 7-REGIME BREAKDOWN OF TOP 3 ===")
top3 = ["SA_N12_ComboDMA150Cris_IVol", "SC_2Stg25_N12_Combo150Cris", "SC_2Stg25_N12_AsymCris_IVol"]
for rn, _, _ in REGIMES_7:
    bits = [f"{saved[k]['regimes'][rn]['cagr']:+6.1f}/{saved[k]['regimes'][rn]['max_dd']:5.1f}%" for k in top3]
    print(f"  {rn:26s} | " + " | ".join(bits))
print(f"\nDone in {time.time()-t0:.1f}s")
