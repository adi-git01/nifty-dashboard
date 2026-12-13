"""
Pure-Signal Diagnostic & Data Hygiene Audit on raw_11y_panel.pkl:
1. Audit any remaining ETFs or abnormal single-day return glitches in U_2cr.
2. Measure PURE, zero-complexity Top-N (N=8, 10, 15, 20) portfolio CAGR/MaxDD/Sharpe/IS/OOS
   at 100 bps RT + T+1 Open + UC/LC circuit blocking for:
   - CompRS (baseline)
   - ResIR_rob (5.6-sigma)
   - FIP (5.95-sigma)
   - ResIR + FIP + IndRS + (-RSV_Skew)
   comparing:
   (a) Monthly Rebalance (21d)
   (b) Quarterly Rebalance (63d)
   (c) Rank-Buffer / Hysteresis Hold (Enter Top-N, Hold while Rank <= 3*N AND Close > DMA100 — natural winner-let-run, ZERO breakeven whipsaw!)
   (d) Pure Equity vs Continuous Regime (NO CPPI cash-lock!) + T-Bill vs Gold+T-Bill!
"""
import os, sys, pickle, re, time
import numpy as np
import pandas as pd

BRAIN = r"C:\Users\adity\.gemini\antigravity\brain\40c6abb7-9cd2-4dc5-b585-90209394eacd"
REPO = os.path.join(BRAIN, "scratch", "repo_live")
OUT_DIR = os.path.join(BRAIN, "scratch", "adaptive_30cagr")
sys.path.insert(0, REPO)

from run_ablation_lab import load_panel, build_industry_rs_hybrid, compute_regime_series, REGIMES_7

F = load_panel()
syms = F["symbols"]
dates = F["dates"]
O, C, H, L = F["O"].astype(np.float64), F["C"].astype(np.float64), F["H"].astype(np.float64), F["L"].astype(np.float64)
UC, LC = F["UC"], F["LC"]
T, N = C.shape

# 1. Audit ETFs / non-equities that slipped past naive filter using official EQUITY_L + regex
eq_l = pd.read_csv(os.path.join(REPO, "EQUITY_L.csv"))
eq_l.columns = [c.strip().upper() for c in eq_l.columns]
eq_l_set = set(eq_l["SYMBOL"].astype(str).str.strip().str.upper())

etf_re = re.compile(r"(BEES|ETF|GOLD|SILVER|LIQUID|GILT|NIFTY|SENSEX|JUNIOR|MID150|SML250|ITBEES|BANKBEES|PHARMABEES|AUTOBEES|PSUBNK|SDL|BHARAT|CPSE|MOM100|MON100|MAFANG|HNGSN|ALPHA|LOWVOL|NV20|VAL30|QUAL30|DIVOPP|CONSUM|INFRA|MNC|PVTBANI|ICICIB22|HDFCGOLD|AXISGOLD|SBIGOLD|KOTAKGOLD|BSLGOLD|QGOLD|TATAGOLD|SILVERIETF|GOLDIETF|TATSILV|ESILVER|EGOLD|IVZINGOLD)", re.I)
# Allow genuine equity companies whose name happens to contain GOLD/INFRA/AUTO/etc. if they are in EQUITY_L!
bad_etfs = [j for j, s in enumerate(syms) if (s not in eq_l_set and etf_re.search(s)) or re.search(r"(IETF|BEES|ETF|GOLD1|SILVERAXIS|LIQUID|GILT)", s, re.I)]
print(f"[HYGIENE] Found {len(bad_etfs)} ETF/non-equity symbols to scrub, sample: {[syms[j] for j in bad_etfs[:20]]}")

# Check extreme 1-day returns (>+40% or <-40%) inside U_2cr
R1 = np.full((T, N), np.nan)
R1[1:] = C[1:] / C[:-1] - 1.0
U_clean = F["U_2cr"].copy()
for j in bad_etfs:
    U_clean[:, j] = False

ext_up = np.argwhere(U_clean[252:] & (R1[252:] > 0.45))
ext_dn = np.argwhere(U_clean[252:] & (R1[252:] < -0.45))
print(f"[HYGIENE] Extreme 1-day moves inside U_clean (>+45%): {len(ext_up)} | (<-45%): {len(ext_dn)}")
for r in ext_up[:10]:
    t, j = r[0] + 252, r[1]
    print(f"  UP  {str(dates[t])[:10]} {syms[j]:14s} ret={R1[t,j]*100:+.1f}% C[{t-1}]={C[t-1,j]:.2f} -> C[{t}]={C[t,j]:.2f}")
for r in ext_dn[:10]:
    t, j = r[0] + 252, r[1]
    print(f"  DN  {str(dates[t])[:10]} {syms[j]:14s} ret={R1[t,j]*100:+.1f}% C[{t-1}]={C[t-1,j]:.2f} -> C[{t}]={C[t,j]:.2f}")

# 2. Build hybrid industry RS & clean regime
F["U_2cr"] = U_clean
F["U_5cr"] = F["U_5cr"] & U_clean
z_ind, grp_hot, r_top_63, r_med_63 = build_industry_rs_hybrid(F)
reg = compute_regime_series(F, r_top_63, r_med_63)

# Alpha signals
sig_comprs = np.where(U_clean, F["z_comprs"], np.nan)
sig_resir = np.where(U_clean, F["z_resir_damped"], np.nan)
sig_fip = np.where(U_clean, F["z_fip"], np.nan)
sig_combo = np.where(
    U_clean & np.isfinite(F["z_resir_damped"]) & np.isfinite(F["z_fip"]),
    0.45 * np.nan_to_num(F["z_resir_damped"], 0.0)
    + 0.30 * np.nan_to_num(F["z_fip"], 0.0)
    + 0.15 * np.nan_to_num(0.65 * np.nan_to_num(z_ind, 0.0) + 0.35 * np.nan_to_num(F["z_lcm"], 0.0), 0.0)
    + 0.10 * np.nan_to_num(-F["z_rsv"], 0.0),
    np.nan,
)

# 3. Clean Rank-Buffer / Hysteresis Simulator (NO CPPI cash lock, NO premature breakeven whipsaw!)
def sim_rank_buffer(
    score: np.ndarray,
    n_hold: int = 12,
    rank_exit_mult: float = 3.0,   # hold until rank > n_hold * rank_exit_mult
    rebal_every: int = 21,         # 21d monthly or 10d biweekly or 5d weekly
    let_run_drift: bool = True,    # True = DO NOT trim winners below 25% MV!
    max_mv_drift: float = 0.25,
    use_regime: str = "none",      # "none" | "continuous" | "soft_vix"
    def_mode: str = "cash0",       # "cash0" | "tbill" | "gold_tbill"
    rt_bps: float = 100.0,
    use_u5: bool = False,
    dma_exit: int = 0,             # 0=none, 100=2d below DMA100, 150=2d below DMA150
    trend_filter: bool = True,     # entry requires Close > DMA50 & Close > DMA150
    pyramid_winners: bool = False, # add +50% on winners up +20% with top-2*N rank
):
    U = F["U_5cr"] if use_u5 else U_clean
    dma50 = F["dma50"].astype(np.float64)
    dma100 = F["dma100"].astype(np.float64)
    dma150 = F["dma150"].astype(np.float64)
    gold_c, gold_o = F["gold_close"], F["gold_open"]

    t_start = int(np.searchsorted(dates, pd.Timestamp("2016-04-01")))
    t_end = int(np.searchsorted(dates, pd.Timestamp("2026-10-30"), side="right")) - 1
    side_cost = (rt_bps / 2.0) / 10000.0
    etf_cost = 7.5 / 10000.0
    tbill_d = (1.06) ** (1.0 / 252.0) - 1.0

    cash = 1_000_000.0
    gold_sh = 0.0
    # pos: j -> dict(sh, cost, avg_px, peak_c, entry_t, pyr_done)
    pos = {}
    pending = []
    nav_list, eq_w_list = [], []
    uc_b = lc_d = n_trades = 0
    stock_pnl = {}

    def _px(t, j, op=False):
        p = O[t, j] if op else C[t, j]
        if np.isfinite(p) and p > 0: return float(p)
        for k in range(t - 1, max(t - 15, -1), -1):
            if np.isfinite(C[k, j]) and C[k, j] > 0: return float(C[k, j])
        return 0.0

    for t in range(t_start, t_end + 1):
        if def_mode in ("tbill", "gold_tbill") and cash > 0:
            cash *= (1.0 + tbill_d)

        # Execute pending at Open t
        rem = []
        sells = [x for x in pending if x["t"] <= t and x["k"] in ("SELL", "TRIM")]
        buys = [x for x in pending if x["t"] <= t and x["k"] in ("BUY", "PYR")]
        fut = [x for x in pending if x["t"] > t]

        for x in sells:
            j = x["j"]
            if j not in pos: continue
            if LC[t, j] == 1:
                lc_d += 1
                x["t"] = t + 1
                x["pan"] = x.get("pan", 0.0) + 75.0
                rem.append(x)
                continue
            p = _px(t, j, True)
            if p <= 0: continue
            fp = p * (1.0 - side_cost - min(x.get("pan", 0.0), 150.0) / 10000.0)
            frac = x.get("frac", 1.0)
            sh_s = pos[j]["sh"] * frac
            proc = sh_s * fp
            c_s = pos[j]["cost"] * frac
            cash += proc
            stock_pnl[syms[j]] = stock_pnl.get(syms[j], 0.0) + (proc - c_s)
            if frac >= 0.999:
                del pos[j]
                n_trades += 1
            else:
                pos[j]["sh"] -= sh_s
                pos[j]["cost"] -= c_s

        if buys and gold_sh > 0:
            need = sum(x["val"] for x in buys)
            if need > cash and np.isfinite(gold_o[t]) and gold_o[t] > 0:
                sv = min(gold_sh * gold_o[t], (need - cash) * 1.02)
                g_s = sv / gold_o[t]
                cash += g_s * gold_o[t] * (1.0 - etf_cost)
                gold_sh = max(0.0, gold_sh - g_s)

        for x in buys:
            j = x["j"]
            if UC[t, j] == 1:
                uc_b += 1
                continue
            p = _px(t, j, True)
            if p <= 0: continue
            fp = p * (1.0 + side_cost)
            amt = min(x["val"], max(0.0, cash * 0.995))
            if amt < 15_000.0: continue
            sh = amt / fp
            cash -= amt
            if x["k"] == "BUY" and j not in pos:
                pos[j] = {"sh": sh, "cost": amt, "avg_px": fp, "peak_c": fp, "entry_t": t, "pyr_done": False}
            elif x["k"] == "PYR" and j in pos:
                pos[j]["sh"] += sh
                pos[j]["cost"] += amt
                pos[j]["avg_px"] = pos[j]["cost"] / pos[j]["sh"]
                pos[j]["pyr_done"] = True

        pending = fut + rem

        # Mark to market
        eq_v = sum(v["sh"] * _px(t, j, False) for j, v in pos.items())
        g_v = gold_sh * (float(gold_c[t]) if np.isfinite(gold_c[t]) else 0.0)
        nav = cash + eq_v + g_v
        nav_list.append(nav)
        eq_w_list.append(eq_v / max(nav, 1.0))

        if t + 1 > t_end:
            continue

        # Update peaks & optional daily structural DMA exit (2 consecutive closes below DMA100/150)
        if dma_exit in (100, 150):
            dma_m = dma100 if dma_exit == 100 else dma150
            for j, v in list(pos.items()):
                ct = C[t, j]
                if np.isfinite(ct) and ct > v["peak_c"]: v["peak_c"] = ct
                if (np.isfinite(ct) and np.isfinite(C[t - 1, j]) and np.isfinite(dma_m[t, j]) and np.isfinite(dma_m[t - 1, j])
                        and ct < dma_m[t, j] and C[t - 1, j] < dma_m[t - 1, j]):
                    if not any(x["j"] == j and x["k"] == "SELL" for x in pending):
                        pending.append({"t": t + 1, "k": "SELL", "j": j, "frac": 1.0})

        # Regime equity target
        if use_regime == "none":
            E_tgt = 1.0
        elif use_regime == "continuous":
            # Expert #3 continuous E_regime (NO CPPI cash-lock!)
            E_tgt = float(reg["E_regime"][t])
        elif use_regime == "soft_vix":
            # Only de-risk in confirmed systemic bear/crash (P_stress > 0.35 or broad bear b200 < 0.25 & D_disp < 0.30)
            p_s = float(reg["P_stress"][t])
            b2 = float(reg["b200"][t])
            d_d = float(reg["D_disp"][t])
            if p_s > 0.50:
                E_tgt = max(0.0, 1.0 - 1.5 * (p_s - 0.35))
            elif b2 < 0.25 and d_d < 0.30 and float(reg["E_floor"][t]) < 0.5:
                E_tgt = 0.35
            elif b2 < 0.35 and d_d < 0.40 and float(reg["E_floor"][t]) < 0.5:
                E_tgt = 0.65
            else:
                E_tgt = 1.0
            E_tgt = float(np.clip(max(E_tgt, float(reg["E_floor"][t])), 0.0, 1.0))

        # Rebalance gate (or crash override if E_tgt < 0.30)
        crash_cut = (use_regime != "none") and (float(reg["P_stress"][t]) > 0.65)
        if ((t - t_start) % rebal_every == 0) or crash_cut:
            sc = score[t].astype(np.float64)
            ok = U[t] & np.isfinite(sc) & np.isfinite(C[t])
            if trend_filter:
                ok = ok & np.isfinite(dma50[t]) & (C[t] > dma50[t]) & (np.isnan(dma150[t]) | (C[t] > dma150[t]))
            cands = np.flatnonzero(ok)
            ranks = {}
            if len(cands) > 0:
                order = cands[np.argsort(sc[cands])[::-1]]
                for rk, j in enumerate(order, 1):
                    ranks[int(j)] = rk
            else:
                order = np.array([], dtype=np.int32)

            # Determine active slot cap from E_tgt
            eff_slots = max(0, int(round(n_hold * E_tgt)))
            max_keep_rk = int(round(n_hold * rank_exit_mult))

            # Sell holdings that dropped out of rank buffer OR exceed eff_slots
            held_sorted = sorted(pos.keys(), key=lambda j: ranks.get(j, 999999))
            keep_set = set()
            for j in held_sorted:
                if any(x["j"] == j and x["k"] == "SELL" for x in pending):
                    continue
                rk = ranks.get(j, 999999)
                # Keep if inside rank buffer AND we still have slot capacity
                if rk <= max_keep_rk and len(keep_set) < eff_slots:
                    keep_set.add(j)
                else:
                    pending.append({"t": t + 1, "k": "SELL", "j": j, "frac": 1.0})

            # Trim overweight positions ONLY if equal-weight mode OR above max_mv_drift
            for j in keep_set:
                mv = pos[j]["sh"] * _px(t, j, False)
                w = mv / max(nav, 1.0)
                if not let_run_drift:
                    tgt_w = E_tgt / max(eff_slots, 1)
                    if w > tgt_w * 1.15:
                        pending.append({"t": t + 1, "k": "TRIM", "j": j, "frac": (w - tgt_w) / w})
                elif w > max_mv_drift:
                    pending.append({"t": t + 1, "k": "TRIM", "j": j, "frac": (w - (max_mv_drift - 0.04)) / w})

            # Compute projected equity after planned sells/trims
            proj_eq = sum(pos[j]["sh"] * _px(t, j, False) for j in keep_set)
            buy_budget = max(0.0, E_tgt * nav - proj_eq)

            # Optional winner pyramid: add +4% NAV to held winners up >= +20% still in Top-2*N
            if pyramid_winners and buy_budget > 20_000.0:
                for j in sorted(keep_set, key=lambda x: ranks.get(x, 9999)):
                    if pos[j]["pyr_done"] or buy_budget < 20_000.0: continue
                    ct = _px(t, j, False)
                    w = pos[j]["sh"] * ct / max(nav, 1.0)
                    if (ct / pos[j]["avg_px"] - 1.0) >= 0.20 and ranks.get(j, 9999) <= n_hold * 2 and w < 0.16:
                        add_v = min(0.05 * nav, buy_budget)
                        pending.append({"t": t + 1, "k": "PYR", "j": j, "val": add_v})
                        buy_budget -= add_v

            # Fill empty slots from top of order
            need_slots = eff_slots - len(keep_set)
            if need_slots > 0 and buy_budget > 20_000.0 and len(order) > 0:
                per_slot = min((E_tgt / max(eff_slots, 1)) * nav, buy_budget / need_slots)
                added = 0
                for j in order:
                    j = int(j)
                    if j in pos or j in keep_set: continue
                    pending.append({"t": t + 1, "k": "BUY", "j": j, "val": per_slot})
                    buy_budget -= per_slot
                    added += 1
                    if added >= need_slots or buy_budget < 15_000.0:
                        break

            # Defensive Gold allocation on unused cash
            if def_mode == "gold_tbill" and np.isfinite(gold_c[t]) and gold_c[t] > 0:
                w_def = max(0.0, 1.0 - E_tgt)
                tgt_g = w_def * float(reg["gold_share_of_def"][t]) * nav
                cur_g = gold_sh * float(gold_c[t])
                if abs(tgt_g - cur_g) >= 0.05 * nav:
                    gn = float(gold_o[t + 1]) if t + 1 < T and np.isfinite(gold_o[t + 1]) else float(gold_c[t])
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
        cagr = ((x.iloc[-1] / x.iloc[0]) ** (1.0 / max(yrs, 0.1)) - 1.0) * 100.0
        r = x.pct_change().dropna()
        sr = float(((r.mean() - 0.06 / 252.0) / max(r.std(), 1e-9)) * np.sqrt(252.0))
        dd = float((x / x.cummax() - 1.0).min()) * 100.0
        return cagr, dd, sr, cagr / max(abs(dd), 0.1)
    fc, fd, fs, fcal = _m(s)
    ic, idd, isr, _ = _m(s.loc["2016-04-01":"2021-12-31"])
    oc, odd, osr, _ = _m(s.loc["2022-01-01":"2026-10-30"])
    top5 = sorted(stock_pnl.items(), key=lambda kv: -kv[1])[:5]
    return fc, fd, fs, fcal, ic, oc, osr, float(np.mean(eq_w_list)) * 100.0, n_trades, uc_b, lc_d, top5, s

print("\n=== PURE-SIGNAL & RANK-BUFFER LAB (100 bps RT + T+1 OPEN + UC/LC BLOCKING) ===")
print(f"{'Variant':34s} | {'FullCAGR':>8s} {'MaxDD':>7s} {'SR':>5s} {'Cal':>5s} | {'IS CAGR':>8s} {'OOS CAGR':>8s} {'OOS SR':>6s} | {'Eq%':>5s} {'Trd':>4s} {'UC/LC':>7s}")
print("-" * 124)

tests = [
    ("T0_CompRS_Top12_Mo_EW",            dict(score=sig_comprs, n_hold=12, rank_exit_mult=1.0, rebal_every=21, let_run_drift=False)),
    ("T1_ResIR_Top12_Mo_EW",             dict(score=sig_resir,  n_hold=12, rank_exit_mult=1.0, rebal_every=21, let_run_drift=False)),
    ("T2_FIP_Top12_Mo_EW",               dict(score=sig_fip,    n_hold=12, rank_exit_mult=1.0, rebal_every=21, let_run_drift=False)),
    ("T3_Combo4_Top12_Mo_EW",            dict(score=sig_combo,  n_hold=12, rank_exit_mult=1.0, rebal_every=21, let_run_drift=False)),
    ("T4_Combo4_Top12_RankBuf3x_LetRun", dict(score=sig_combo,  n_hold=12, rank_exit_mult=3.0, rebal_every=21, let_run_drift=True)),
    ("T5_Combo4_Top10_RankBuf4x_LetRun", dict(score=sig_combo,  n_hold=10, rank_exit_mult=4.0, rebal_every=21, let_run_drift=True)),
    ("T6_Combo4_Top8_RankBuf4x_LetRun",  dict(score=sig_combo,  n_hold=8,  rank_exit_mult=4.0, rebal_every=21, let_run_drift=True)),
    ("T7_Combo4_Top10_Buf4x_RegCont_TB", dict(score=sig_combo,  n_hold=10, rank_exit_mult=4.0, rebal_every=21, let_run_drift=True, use_regime="continuous", def_mode="tbill")),
    ("T8_Combo4_Top10_Buf4x_RegCont_GD", dict(score=sig_combo,  n_hold=10, rank_exit_mult=4.0, rebal_every=21, let_run_drift=True, use_regime="continuous", def_mode="gold_tbill")),
    ("T9_Combo4_Top10_Buf4x_SoftVIX_TB", dict(score=sig_combo,  n_hold=10, rank_exit_mult=4.0, rebal_every=21, let_run_drift=True, use_regime="soft_vix", def_mode="tbill")),
    ("T10_Combo4_Top10_Buf4x_SoftVIX_GD",dict(score=sig_combo,  n_hold=10, rank_exit_mult=4.0, rebal_every=21, let_run_drift=True, use_regime="soft_vix", def_mode="gold_tbill")),
    ("T11_Combo4_Top8_Buf5x_SoftVIX_GD", dict(score=sig_combo,  n_hold=8,  rank_exit_mult=5.0, rebal_every=21, let_run_drift=True, use_regime="soft_vix", def_mode="gold_tbill", pyramid_winners=True)),
    ("T12_Combo4_Top10_U5Cr_SoftVIX_GD", dict(score=sig_combo,  n_hold=10, rank_exit_mult=4.0, rebal_every=21, let_run_drift=True, use_regime="soft_vix", def_mode="gold_tbill", use_u5=True)),
    ("T13_Combo4_Top10_Buf4x_40bps_GD",  dict(score=sig_combo,  n_hold=10, rank_exit_mult=4.0, rebal_every=21, let_run_drift=True, use_regime="soft_vix", def_mode="gold_tbill", rt_bps=40.0)),
]

saved_s = {}
for name, kw in tests:
    fc, fd, fs, fcal, ic, oc, osr, eqp, nt, ucb, lcd, top5, ser = sim_rank_buffer(**kw)
    print(f"{name:34s} | {fc:+7.2f}% {fd:6.2f}% {fs:5.2f} {fcal:5.2f} | {ic:+7.2f}% {oc:+7.2f}% {osr:6.2f} | {eqp:4.1f}% {nt:4d} {ucb:3d}/{lcd:<3d}")
    saved_s[name] = (ser, top5)

print("\n=== TOP 5 PNL WINNERS (T10 & T11) ===")
for k in ("T10_Combo4_Top10_Buf4x_SoftVIX_GD", "T11_Combo4_Top8_Buf5x_SoftVIX_GD"):
    print(f"  {k}: {[(s, round(v/1e5, 1)) for s, v in saved_s[k][1]]}")

print("\n=== 7-REGIME BREAKDOWN (T10 & T11) ===")
for rn, d1, d2 in REGIMES_7:
    bits = []
    for k in ("T0_CompRS_Top12_Mo_EW", "T9_Combo4_Top10_Buf4x_SoftVIX_TB", "T10_Combo4_Top10_Buf4x_SoftVIX_GD", "T11_Combo4_Top8_Buf5x_SoftVIX_GD"):
        sub = saved_s[k][0].loc[d1:d2]
        yrs = (sub.index[-1] - sub.index[0]).days / 365.25
        cg = ((sub.iloc[-1] / sub.iloc[0]) ** (1.0 / max(yrs, 0.1)) - 1.0) * 100.0
        dd = float((sub / sub.cummax() - 1.0).min()) * 100.0
        bits.append(f"{cg:+6.1f}/{dd:5.1f}%")
    print(f"  {rn:26s} | " + " | ".join(bits))
