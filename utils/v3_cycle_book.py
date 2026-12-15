"""
Frozen V3-Cycle Forward Paper-Trading Book (Rule Hash locked 2026-12-04).
=========================================================================

Strictly forward paper-trading ledger combining our two validated research engines:
  1. V3.0 Sub-Industry Cycle Pulse (`START v3` + `STAGE-2 v3 EW4` + `EXIT v3`
     + Continuous Market Throttle with true >=4/6m Chronic Bear Clamp)
  2. V3-Lean Quality-Momentum Stock Selection (`50% Z(Ret_12M_10d) + 50% Z(RawFIP_126)`
     + all 8 entry hygiene filters) INSIDE the Top-5 active sub-industries.

Frozen Rules:
  - Inception Signal Date: 2026-12-04 Close -> Tranche 1 deploys next NSE Open;
    Tranche 2 deploys +10 trading sessions later (zero backfilled equity curve!).
  - Capital: Rs 10,00,000 total (Rs 5,00,000 x 2 staggered tranches, 21-session cadence)
  - Sector Selection (O'Neil Hysteresis):
      * Eligible sub-industries: n_liq >= 4 AND v3_state != HARD_EXIT
      * Enter Top-5 by EW4 (`25% comp_rs + 25% rs_63 + 25% signed_dacc + 25% b50`)
      * Hold existing sector while clean (not HARD_EXIT) AND rank <= 10
  - Stock Selection Inside Active Sectors:
      * Top-3 V3B-ranked liquid stocks per active sector (up to 15 stocks/tranche)
      * Stock held while its sector stays active AND full-universe V3B rank <= 75
      * Immediate next-Open exit if sector hits HARD_EXIT or drops out (rank > 10)
  - Continuous Market Throttle (20%..100%):
      * Scales target equity weight by live V3.0 Market Throttle; idle cash earns 6% T-Bill
      * Chronic Bear Clamp (<=25%) activates ONLY on >=4 of last 6 monthly checkpoints
  - Live Execution Friction:
      * T+1 Open fills, 100 bps RT (50 bps/side), UC entry block + Reserve fill,
        LC exit deferral (+75 bps/day capped 150 bps), 80% EPI T+1 settlement, split adjustments
  - Control Benchmark:
      * `CYCLE_EW` tracks the exact same Top-5 sectors equal-weighted x same throttle + 6% T-Bill,
        isolating Sector Selection alpha vs Stock-Picking alpha alongside `V3-Lean` & `Nifty 50`.

Run standalone: python -m utils.v3_cycle_book
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from utils.atomic_io import atomic_json_dump, atomic_to_csv
from utils import cycle_pulse as cp
from utils import v3_lean as v3
from utils.nifty1000_list import SUB_INDUSTRY_MAP

# ===================================================================== FROZEN CONFIG
INCEPTION_SIGNAL_DATE = "2026-12-04"   # Day-0 signals -> Tranche 1 fills next NSE Open (2026-12-07)
INITIAL_CAPITAL = 1_000_000.0          # Rs 10,00,000 (Rs 5,00,000 x 2 staggered tranches)
N_TRANCHES = 2
TRANCHE_STAGGER_SESSIONS = 10          # Bi-weekly stagger (offsets 0, 10)
REBAL_EVERY_SESSIONS = 21              # ~Monthly per tranche
TOP_K_SECTORS = 5                      # Enter Top-5 clean sub-industries
HOLD_SECTOR_RANK_MAX = 10              # O'Neil hysteresis buffer for held sectors
STOCKS_PER_SECTOR = 3                  # Top-3 V3B stocks per active sector (max 15)
STOCK_EXIT_RANK_MAX = 75               # Low-turnover stock rank buffer inside active sectors
MIN_SECTOR_TURN_CR = 2.0               # 20d median turnover floor matching 10Y V3-Cycle n_liq spec
DRIFT_CAP_WEIGHT = 0.20                # Trim single holding if > 20% MV -> 15%
DRIFT_TRIM_TO = 0.15
RT_COST_BPS = 100.0                    # 50 bps per side
SECTOR_EW_TO_BPS = 30.0                # 30 bps 1-way cost on EW sector control
TBILL_ANNUAL_RATE = 0.06               # 6% LIQUIDBEES / T-Bill cash yield
EPI_IMMEDIATE_FRAC = 0.80

STATE_FILE = "data/v3_cycle_state.json"
SNAPSHOT_FILE = "data/v3_cycle_snapshot.json"
EQUITY_FILE = "data/v3_cycle_equity_curve.csv"
TRADE_LOG_FILE = "data/v3_cycle_trade_log.csv"

FROZEN_SPEC = {
    "version": "v3-Cycle-Frozen-2026-12-04",
    "inception_signal_date": INCEPTION_SIGNAL_DATE,
    "sector_signal": "V3_A Clean56 EW4 (25% comp_rs + 25% rs63 + 25% signed_dacc + 25% b50)",
    "sector_hysteresis": f"Enter Top-{TOP_K_SECTORS}, Hold clean rank <= {HOLD_SECTOR_RANK_MAX}",
    "stock_signal": "Top-3 V3B (50% Z(Ret_12M_10d) + 50% Z(RawFIP_126)) per active sector; hold rank <= 75",
    "portfolio": f"{N_TRANCHES}x{TRANCHE_STAGGER_SESSIONS}d stagger/{REBAL_EVERY_SESSIONS}d, max {TOP_K_SECTORS*STOCKS_PER_SECTOR} stocks, drift>{DRIFT_CAP_WEIGHT}->{DRIFT_TRIM_TO}",
    "throttle": "Continuous [20%..100%]; Chronic Bear Clamp <=25% only on >=4/6m persistence; 6% T-Bill",
    "execution": f"T+1 Open, {RT_COST_BPS}bps RT, UC block+reserve, LC defer, {int(EPI_IMMEDIATE_FRAC*100)}% EPI T+1",
}
RULE_HASH = hashlib.sha256(json.dumps(FROZEN_SPEC, sort_keys=True).encode()).hexdigest()[:12]


def _load_delivery_panel(root: str = ".") -> Optional[pd.DataFrame]:
    p = os.path.join(root, "data", "nse", "delivery_20d.parquet")
    if not os.path.exists(p):
        return None
    try:
        ddf = pd.read_parquet(p)
        if not ddf.empty:
            ddf.index = pd.to_datetime(ddf.index)
            return ddf.sort_index()
    except Exception:
        pass
    return None


def _pit_cycle_pulse_at(
    panel: dict,
    t: int,
    deliv_df: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Strictly causal point-in-time V3_A Clean56 Cycle Pulse computed from OHLCV + Nifty50 + NSE Delivery at session t."""
    C = panel["C"]
    n50 = panel["nifty50"]
    syms = panel["symbols"]
    dates = panel["dates"]
    dt = pd.Timestamp(dates[t])
    dt_str = str(dates[t])[:10]

    # Map valid symbols to canonical sub-industries
    ind_to_js: Dict[str, List[int]] = {}
    for j, s in enumerate(syms):
        ind = SUB_INDUSTRY_MAP.get(s + ".NS")
        if ind and ind != "Unknown":
            ind_to_js.setdefault(ind, []).append(j)

    c_t = C[t]
    TURN = panel.get("TURN")
    if TURN is not None:
        with np.errstate(all="ignore"):
            med_t20 = np.nanmedian(TURN[max(0, t - 19):t + 1], axis=0)
        liq_ok = np.isfinite(med_t20) & (med_t20 >= MIN_SECTOR_TURN_CR)
    else:
        liq_ok = np.ones(C.shape[1], dtype=bool)
    # 50-DMA & 200-DMA strictly up to t
    ma50 = np.nanmean(C[max(0, t - 49):t + 1], axis=0)
    ma200 = np.nanmean(C[max(0, t - 199):t + 1], axis=0) if t >= 150 else np.full(C.shape[1], np.nan)

    def _rs_vs_n50(lb: int) -> np.ndarray:
        if t < lb or n50[t - lb] <= 0 or not np.isfinite(n50[t]):
            return np.full(C.shape[1], np.nan)
        n_ret = (n50[t] / n50[t - lb] - 1.0) * 100.0
        base = C[t - lb]
        with np.errstate(divide="ignore", invalid="ignore"):
            s_ret = np.where((base > 0) & np.isfinite(c_t), (c_t / base - 1.0) * 100.0, np.nan)
        return s_ret - n_ret

    rs5 = _rs_vs_n50(5)
    rs21 = _rs_vs_n50(21)
    rs63 = _rs_vs_n50(63)
    comp_rs = 0.10 * rs5 + 0.50 * rs21 + 0.40 * rs63

    # Signed delivery accumulation strictly up to dt
    deliv_vals = np.full(C.shape[1], np.nan)
    if deliv_df is not None and not deliv_df.empty:
        sub_d = deliv_df.loc[deliv_df.index <= dt].tail(10)
        if not sub_d.empty:
            dmean = sub_d.mean(axis=0, skipna=True)
            for j, s in enumerate(syms):
                tk = s + ".NS"
                if tk in dmean.index and pd.notna(dmean[tk]):
                    deliv_vals[j] = float(dmean[tk])
    rs_sign = np.where(np.nan_to_num(rs63, nan=0.0) >= 0.0, 1.0, -1.0)
    dacc = np.where(np.isfinite(deliv_vals), rs_sign * (deliv_vals - 50.0) / 100.0, 0.0)

    # Aggregate per sub-industry
    rows = []
    for ind, js in ind_to_js.items():
        idx = np.array(js, dtype=int)
        px_v = c_t[idx]
        m50_v = ma50[idx]
        m200_v = ma200[idx]
        ok = np.isfinite(px_v) & (px_v > 0) & np.isfinite(m200_v) & (m200_v > 0) & liq_ok[idx]
        n_ok = int(ok.sum())
        if n_ok == 0:
            continue
        idx_ok = idx[ok]
        a50 = float(np.mean(c_t[idx_ok] > ma50[idx_ok]) * 100.0)
        a200 = float(np.mean(c_t[idx_ok] > ma200[idx_ok]) * 100.0)
        dist200 = float(np.nanmedian((c_t[idx_ok] / ma200[idx_ok] - 1.0) * 100.0))
        r63 = float(np.nanmedian(rs63[idx_ok])) if np.isfinite(rs63[idx_ok]).any() else np.nan
        crs = float(np.nanmedian(comp_rs[idx_ok])) if np.isfinite(comp_rs[idx_ok]).any() else np.nan
        da = float(np.nanmedian(dacc[idx_ok]))
        rows.append({
            "industry": ind,
            "n_liq": n_ok,
            "b50": a50,
            "b200": a200,
            "dist_dma200": dist200,
            "rs_63": r63,
            "comp_rs": crs,
            "signed_dacc": da,
            "b_spread": a50 - a200,
            "_js": idx_ok.tolist(),
        })

    grp = pd.DataFrame(rows)
    if grp.empty:
        return grp, {"as_of": dt_str, "throttle_pct": 50.0, "regime": "UNKNOWN", "rot_6m": 0}

    # True >=4-of-6-month Chronic Bear persistence check strictly causal up to t
    rot_6m = 0
    for k in range(6):
        tk = t - 21 * k
        if tk < 200:
            break
        ck = C[tk]
        m200_k = np.nanmean(C[tk - 199:tk + 1], axis=0)
        if TURN is not None:
            with np.errstate(all="ignore"):
                mt20_k = np.nanmedian(TURN[max(0, tk - 19):tk + 1], axis=0)
            liq_k = np.isfinite(mt20_k) & (mt20_k >= MIN_SECTOR_TURN_CR)
        else:
            liq_k = np.ones(C.shape[1], dtype=bool)
        b200_k, dist_k = [], []
        for ind, js in ind_to_js.items():
            if len(js) < 4:
                continue
            arr = np.array(js, dtype=int)
            ok = np.isfinite(ck[arr]) & (ck[arr] > 0) & np.isfinite(m200_k[arr]) & (m200_k[arr] > 0) & liq_k[arr]
            if ok.sum() >= 4:
                b200_k.append(float(np.mean(ck[arr[ok]] > m200_k[arr[ok]]) * 100.0))
                dist_k.append(float(np.nanmedian((ck[arr[ok]] / m200_k[arr[ok]] - 1.0) * 100.0)))
        if b200_k and (float(np.median(b200_k)) < 50.0) and (float(np.mean([v <= 0.0 for v in dist_k]) * 100.0) >= 45.0):
            rot_6m += 1

    liq_grp = grp[grp["n_liq"] >= 4] if (grp["n_liq"] >= 4).any() else grp
    med_b200 = float(liq_grp["b200"].median())
    med_b50 = float(liq_grp["b50"].median())
    pct_rs63_pos = float((liq_grp["rs_63"] > 0).mean() * 100.0)
    mkt_s4_pct = float((liq_grp["dist_dma200"] <= 0).mean() * 100.0)

    b200_sc = cp._clip((med_b200 - 20.0) / 40.0, 0.0, 1.0)
    s4_sc = cp._clip((75.0 - mkt_s4_pct) / 55.0, 0.0, 1.0)
    rs_sc = cp._clip((pct_rs63_pos - 20.0) / 35.0, 0.0, 1.0)
    exp = cp._clip(0.20 + 0.85 * (0.45 * b200_sc + 0.35 * s4_sc + 0.20 * rs_sc), 0.20, 1.00)
    regime = "NORMAL"
    if (rot_6m >= 4) and (med_b200 < 50.0) and (pct_rs63_pos < 50.0) and (mkt_s4_pct >= 45.0):
        exp = min(exp, 0.25)
        regime = "CHRONIC_BEAR_CLAMP"
    elif (med_b50 >= 70.0) and (pct_rs63_pos >= 65.0) and (mkt_s4_pct < 45.0):
        exp = max(exp, 0.95)
        regime = "BROAD_THRUST"
    elif (med_b200 < 50.0) and (mkt_s4_pct >= 55.0):
        regime = "CAUTIOUS_NARROW"

    v_guard = (grp["b50"] >= 65.0) & (grp["rs_63"] > 0.0)
    hard_exit = grp["dist_dma200"].isna() | (grp["dist_dma200"] <= 0.0) | (
        (grp["dist_dma200"] > 0.0) & (~v_guard) & (
            ((grp["dist_dma200"] < 5.0) & (grp["b200"] < 55.0) & (grp["rs_63"] < 0.0))
            | ((grp["b50"] < 40.0) & (grp["rs_63"] < 0.0))
        )
    )
    soft_trim = (grp["dist_dma200"] > 0.0) & (~hard_exit) & (
        (grp["b_spread"] < -20.0) & (grp["rs_63"] < 0.0)
    )
    start_v3 = (
        (grp["dist_dma200"] >= -8.0) & (grp["dist_dma200"] <= 12.0)
        & (grp["b50"] >= 55.0)
        & (grp["rs_63"] > 0.0)
        & (grp["b_spread"] >= 5.0)
    )
    grp["v3_state"] = np.where(
        hard_exit, "HARD_EXIT",
        np.where(soft_trim, "SOFT_TRIM_50%", np.where(start_v3, "START_v3", "CLEAN_STAGE2"))
    )
    grp["v3_ew4_score"] = (
        grp["comp_rs"].rank(pct=True).fillna(0.5) * 0.25
        + grp["rs_63"].rank(pct=True).fillna(0.5) * 0.25
        + grp["signed_dacc"].rank(pct=True).fillna(0.5) * 0.25
        + grp["b50"].rank(pct=True).fillna(0.5) * 0.25
    ) * 100.0

    # Exclude T4_THIN illiquid micro-buckets from active sector rankings
    grp["v3_tier"] = grp["industry"].map(cp.get_tier)
    elig_mask = (grp["n_liq"] >= 4) & (grp["v3_state"] != "HARD_EXIT") & (grp["v3_tier"] != "T4_THIN")
    grp["v3_rank"] = pd.Series(pd.NA, index=grp.index, dtype="Int64")
    if elig_mask.any():
        elig_sorted = grp[elig_mask].sort_values(["v3_ew4_score", "rs_63", "b50"], ascending=[False, False, False])
        grp.loc[elig_sorted.index, "v3_rank"] = np.arange(1, len(elig_sorted) + 1, dtype=int)

    meta = {
        "as_of": dt_str,
        "throttle_pct": round(exp * 100.0, 1),
        "throttle": float(exp),
        "regime": regime,
        "rot_6m": int(rot_6m),
        "med_b200": round(med_b200, 1),
        "med_b50": round(med_b50, 1),
        "mkt_s4_pct": round(mkt_s4_pct, 1),
        "pct_rs63_pos": round(pct_rs63_pos, 1),
    }
    return grp.sort_values("v3_rank").reset_index(drop=True), meta


def _empty_state(incept_date: str) -> dict:
    cap_per = INITIAL_CAPITAL / N_TRANCHES
    return {
        "rule_hash": RULE_HASH,
        "inception_date": incept_date,
        "last_date": None,
        "session_idx": -1,
        "cycle_ew_nav": INITIAL_CAPITAL,
        "cycle_ew_sectors": [],
        "cycle_ew_throttle": 0.0,
        "tranches": [
            {
                "id": i + 1,
                "offset": i * TRANCHE_STAGGER_SESSIONS,
                "cash": cap_per,
                "unsettled_cash": 0.0,
                "active_sectors": [],
                "positions": {},   # {sym: {sh, cost, avg_px, entry_date, sector}}
                "pending": [],
            }
            for i in range(N_TRANCHES)
        ],
    }


def _select_sectors_with_hysteresis(held_sectors: List[str], pulse_df: pd.DataFrame) -> List[str]:
    """O'Neil hysteresis: keep clean held sectors with rank <= 10, fill up to Top-5 from clean eligible ranks."""
    if pulse_df.empty:
        return []
    elig = pulse_df[(pulse_df["n_liq"] >= 4) & (pulse_df["v3_state"] != "HARD_EXIT") & (pulse_df["v3_rank"].notna())].copy()
    if elig.empty:
        return []
    rank_map = {str(r["industry"]): int(r["v3_rank"]) for _, r in elig.iterrows() if pd.notna(r["v3_rank"])}
    state_map = {str(r["industry"]): str(r["v3_state"]) for _, r in elig.iterrows()}

    # Keep held sectors that remain clean and inside the Hold-10 buffer
    kept = [
        sec for sec in held_sectors
        if sec in rank_map and rank_map[sec] <= HOLD_SECTOR_RANK_MAX and state_map.get(sec) != "HARD_EXIT"
    ]
    kept.sort(key=lambda s: rank_map[s])
    kept = kept[:TOP_K_SECTORS]

    # Fill open slots from highest-ranked eligible sectors
    ordered = elig.sort_values("v3_rank")["industry"].tolist()
    for sec in ordered:
        if len(kept) >= TOP_K_SECTORS:
            break
        if sec not in kept:
            kept.append(sec)
    return kept


def _step_cycle_session(
    state: dict,
    panel: dict,
    sym_to_j: Dict[str, int],
    t: int,
    session_idx: int,
    sig: dict,
    pulse_df: pd.DataFrame,
    meta: dict,
    new_trades: List[dict],
) -> Tuple[float, float, float]:
    dt_str = str(panel["dates"][t])[:10]
    surv_map = panel.get("surveillance", {})
    UC, LC = panel["UC"], panel["LC"]
    split_fac = panel.get("SPLIT_FAC")
    side_cost = (RT_COST_BPS / 2.0) / 10000.0
    tbill_d = (1.0 + TBILL_ANNUAL_RATE) ** (1.0 / 252.0) - 1.0

    ranks = sig["v3b_ranks"]
    order = sig["v3b_order"]

    # Map eligible V3B-ordered stocks by sector
    sec_to_order: Dict[str, List[str]] = {}
    for s in order:
        ind = SUB_INDUSTRY_MAP.get(s + ".NS", "Other")
        sec_to_order.setdefault(ind, []).append(s)

    state_map = {str(r["industry"]): str(r["v3_state"]) for _, r in pulse_df.iterrows()} if not pulse_df.empty else {}
    target_exp = float(meta.get("throttle", 0.5))

    tot_nav = tot_eq = tot_cash = 0.0

    for tr in state["tranches"]:
        # 1. Settle T+1 EPI cash, accrue 6% T-Bill on cash, apply split adjustments
        if session_idx > 0:
            if tr["unsettled_cash"] > 0:
                tr["cash"] += tr["unsettled_cash"]
                tr["unsettled_cash"] = 0.0
            if tr["cash"] > 0:
                tr["cash"] *= (1.0 + tbill_d)
            if split_fac is not None:
                for sym, pos_d in tr["positions"].items():
                    if pos_d.get("entry_date", dt_str) >= dt_str:
                        continue
                    j = sym_to_j.get(sym)
                    if j is None:
                        continue
                    fac = float(split_fac[t, j])
                    if np.isfinite(fac) and 1e-3 < fac < 1e2 and abs(fac - 1.0) > 1e-4:
                        pos_d["sh"] /= fac
                        pos_d["avg_px"] *= fac

        # 2. Execute pending orders at Open[t]
        pending = tr.get("pending", [])
        rem = []
        sells = [x for x in pending if x["kind"] in ("SELL", "TRIM")]
        buys = [x for x in pending if x["kind"] == "BUY"]

        for x in sells:
            sym = x["sym"]
            if sym not in tr["positions"]:
                continue
            j = sym_to_j.get(sym)
            if j is not None and LC[t, j] == 1:
                x["pan"] = x.get("pan", 0.0) + 75.0
                rem.append(x)
                continue
            p, age = v3._px_at(panel, sym_to_j, t, sym, use_open=True)
            if p <= 0:
                del tr["positions"][sym]
                continue
            extra_pen = 200.0 if age >= 5 else 0.0
            pen_bps = min(x.get("pan", 0.0), 150.0) + extra_pen
            fp = p * (1.0 - side_cost - pen_bps / 10000.0)
            frac = float(x.get("frac", 1.0))
            pos_d = tr["positions"][sym]
            sh_s = pos_d["sh"] * frac
            proc = sh_s * fp
            tr["cash"] += proc * EPI_IMMEDIATE_FRAC
            tr["unsettled_cash"] += proc * (1.0 - EPI_IMMEDIATE_FRAC)
            realized_pct = (fp / pos_d["avg_px"] - 1.0) * 100.0
            new_trades.append({
                "Exec_Date": dt_str, "Signal_Date": x.get("signal_date", dt_str),
                "Tranche": f"T{tr['id']}", "Action": x["kind"],
                "Symbol": sym, "Sector": pos_d.get("sector", SUB_INDUSTRY_MAP.get(sym + ".NS", "Other")),
                "Price": round(fp, 2), "Shares": round(sh_s, 4),
                "Amount": round(proc, 2), "Cost_Bps": round(RT_COST_BPS / 2.0 + pen_bps, 1),
                "Realized_Pct": round(realized_pct, 2), "Reason": x.get("reason", ""),
                "Surveillance": surv_map.get(sym, ""),
            })
            if frac >= 0.999:
                del tr["positions"][sym]
            else:
                pos_d["sh"] -= sh_s
                pos_d["cost"] *= (1.0 - frac)

        for x in buys:
            cands_try = [x["sym"]] + list(x.get("reserves", []))
            for cand in cands_try:
                if cand in tr["positions"]:
                    continue
                if v3.is_hard_surveillance(surv_map.get(cand, "")):
                    continue
                j = sym_to_j.get(cand)
                if j is None or UC[t, j] == 1:
                    continue
                p, age = v3._px_at(panel, sym_to_j, t, cand, use_open=True)
                if p <= 0 or age > 0:
                    continue
                fp = p * (1.0 + side_cost)
                amt = min(float(x["val"]), max(0.0, tr["cash"] * 0.995))
                if amt < 5_000.0:
                    break
                tr["cash"] -= amt
                sh = amt / fp
                sec = x.get("sector") or SUB_INDUSTRY_MAP.get(cand + ".NS", "Other")
                tr["positions"][cand] = {"sh": sh, "cost": amt, "avg_px": fp, "entry_date": dt_str, "sector": sec}
                sub_note = "" if cand == x["sym"] else f" (Reserve for {x['sym']})"
                new_trades.append({
                    "Exec_Date": dt_str, "Signal_Date": x.get("signal_date", dt_str),
                    "Tranche": f"T{tr['id']}", "Action": "BUY",
                    "Symbol": cand, "Sector": sec,
                    "Price": round(fp, 2), "Shares": round(sh, 4),
                    "Amount": round(amt, 2), "Cost_Bps": round(RT_COST_BPS / 2.0, 1),
                    "Realized_Pct": "", "Reason": f"{x.get('reason', 'V3-Cycle Entry')}{sub_note}",
                    "Surveillance": surv_map.get(cand, ""),
                })
                break

        tr["pending"] = rem

        # 3. Mark to market at Close[t]
        eq_v = sum(v["sh"] * v3._px_at(panel, sym_to_j, t, s, use_open=False)[0] for s, v in tr["positions"].items())
        nav = tr["cash"] + tr["unsettled_cash"] + eq_v
        tot_nav += nav
        tot_eq += eq_v
        tot_cash += tr["cash"] + tr["unsettled_cash"]

        # 4. Schedule next-Open rebalance if due
        if session_idx < tr["offset"]:
            continue
        is_rebal = ((session_idx - tr["offset"]) % REBAL_EVERY_SESSIONS == 0)
        if not is_rebal:
            continue

        active_secs = _select_sectors_with_hysteresis(tr.get("active_sectors", []), pulse_df)
        tr["active_sectors"] = active_secs
        active_set = set(active_secs)
        pend_s = {o["sym"] for o in tr["pending"] if o["kind"] == "SELL"}

        # Decide which existing stocks to keep vs sell
        keep_by_sec: Dict[str, List[str]] = {sec: [] for sec in active_secs}
        for sym in sorted(tr["positions"].keys(), key=lambda s: ranks.get(s, 999999)):
            if sym in pend_s:
                continue
            sec = tr["positions"][sym].get("sector") or SUB_INDUSTRY_MAP.get(sym + ".NS", "Other")
            rk = ranks.get(sym, 999999)
            if sec not in active_set:
                st_lbl = state_map.get(sec, "OUT")
                tr["pending"].append({
                    "kind": "SELL", "sym": sym, "frac": 1.0, "signal_date": dt_str,
                    "reason": f"Sector Exit ({sec}: {st_lbl})",
                })
            elif rk > STOCK_EXIT_RANK_MAX:
                tr["pending"].append({
                    "kind": "SELL", "sym": sym, "frac": 1.0, "signal_date": dt_str,
                    "reason": f"V3B Rank Decay (#{rk} > #{STOCK_EXIT_RANK_MAX})",
                })
            elif len(keep_by_sec[sec]) < STOCKS_PER_SECTOR:
                keep_by_sec[sec].append(sym)
            else:
                tr["pending"].append({
                    "kind": "SELL", "sym": sym, "frac": 1.0, "signal_date": dt_str,
                    "reason": f"Sector Slot Cap ({sec} > {STOCKS_PER_SECTOR})",
                })

        kept_syms = [s for lst in keep_by_sec.values() for s in lst]
        # Drift cap check on kept holdings
        for s in kept_syms:
            mv = tr["positions"][s]["sh"] * v3._px_at(panel, sym_to_j, t, s, use_open=False)[0]
            w = mv / max(nav, 1.0)
            if w > DRIFT_CAP_WEIGHT:
                tr["pending"].append({
                    "kind": "TRIM", "sym": s, "frac": (w - DRIFT_TRIM_TO) / w,
                    "signal_date": dt_str, "reason": f"Drift Cap ({w*100:.1f}% > 20% -> 15%)",
                })

        # Compute throttle-scaled sector weights (SOFT_TRIM_50% gets half sector weight)
        raw_w = {sec: (0.5 if state_map.get(sec) == "SOFT_TRIM_50%" else 1.0) for sec in active_secs}
        w_sum = sum(raw_w.values()) or 1.0
        target_eq_budget = target_exp * nav
        proj_eq = sum(tr["positions"][s]["sh"] * v3._px_at(panel, sym_to_j, t, s, use_open=False)[0] for s in kept_syms)
        rem_budget = max(0.0, target_eq_budget - proj_eq)

        # Fill open slots inside each active sector (Top-3 V3B stocks)
        buy_reqs = []
        for sec in active_secs:
            need = max(0, STOCKS_PER_SECTOR - len(keep_by_sec[sec]))
            if need <= 0:
                continue
            avail = [s for s in sec_to_order.get(sec, []) if s not in tr["positions"] and s not in kept_syms]
            picks = avail[:need]
            reserves = avail[need:need + 4]
            sec_budget = target_eq_budget * (raw_w[sec] / w_sum)
            held_sec_mv = sum(tr["positions"][s]["sh"] * v3._px_at(panel, sym_to_j, t, s, use_open=False)[0] for s in keep_by_sec[sec])
            sec_need_val = max(0.0, sec_budget - held_sec_mv)
            if picks and sec_need_val >= 5_000.0:
                per_pick = sec_need_val / len(picks)
                for s in picks:
                    buy_reqs.append((s, sec, per_pick, reserves))

        tot_req = sum(x[2] for x in buy_reqs)
        scale = min(1.0, rem_budget / tot_req) if tot_req > 0 else 0.0
        for s, sec, req_val, reserves in buy_reqs:
            val = req_val * scale
            if val >= 5_000.0:
                tr["pending"].append({
                    "kind": "BUY", "sym": s, "sector": sec, "val": val,
                    "signal_date": dt_str, "reserves": reserves,
                    "reason": f"V3-Cycle {sec} (V3B #{ranks.get(s, 0)})",
                })

    return tot_nav, tot_eq, tot_cash


def _step_cycle_ew_control(
    state: dict,
    panel: dict,
    t: int,
    session_idx: int,
    pulse_df: pd.DataFrame,
    meta: dict,
) -> float:
    """Update equal-weight Top-5 V3-Cycle sector-basket control NAV (isolates sector alpha vs stock picking)."""
    C = panel["C"]
    tbill_d = (1.0 + TBILL_ANNUAL_RATE) ** (1.0 / 252.0) - 1.0

    if session_idx > 0 and state.get("cycle_ew_sectors"):
        held = state["cycle_ew_sectors"]
        w_eq = float(state.get("cycle_ew_throttle", 0.0))
        sec_rets = []
        if not pulse_df.empty and "_js" in pulse_df.columns:
            js_map = {str(r["industry"]): r["_js"] for _, r in pulse_df.iterrows()}
            for sec in held:
                js = js_map.get(sec) or []
                if not js:
                    continue
                arr = np.array(js, dtype=int)
                p0, p1 = C[t - 1, arr], C[t, arr]
                ok = (p0 > 0) & np.isfinite(p0) & np.isfinite(p1)
                if ok.any():
                    sec_rets.append(float(np.mean(p1[ok] / p0[ok] - 1.0)))
        eq_ret = float(np.mean(sec_rets)) if sec_rets else 0.0
        port_ret = w_eq * eq_ret + (1.0 - w_eq) * tbill_d
        state["cycle_ew_nav"] = float(state["cycle_ew_nav"]) * (1.0 + port_ret)
    elif session_idx > 0:
        state["cycle_ew_nav"] = float(state["cycle_ew_nav"]) * (1.0 + tbill_d)

    # Rebalance sector-basket control every 21 sessions (charge entry friction on session >= 1 so Day-0 starts at exact 10L)
    if session_idx % REBAL_EVERY_SESSIONS == 0:
        old_secs = set(state.get("cycle_ew_sectors") or [])
        new_secs = _select_sectors_with_hysteresis(list(old_secs), pulse_df)
        if old_secs or new_secs:
            new_th = float(meta.get("throttle", 0.5))
            if session_idx > 0:
                changed = len(set(new_secs) - old_secs) / max(len(new_secs), 1)
                to_cost = changed * new_th * (SECTOR_EW_TO_BPS / 10000.0)
                state["cycle_ew_nav"] = float(state["cycle_ew_nav"]) * (1.0 - to_cost)
            else:
                state["cycle_ew_pending_init_cost"] = new_th * (SECTOR_EW_TO_BPS / 10000.0)
            state["cycle_ew_sectors"] = new_secs
            state["cycle_ew_throttle"] = new_th
    elif session_idx == 1 and state.get("cycle_ew_pending_init_cost"):
        state["cycle_ew_nav"] = float(state["cycle_ew_nav"]) * (1.0 - float(state.pop("cycle_ew_pending_init_cost")))

    return float(state["cycle_ew_nav"])


def _build_snapshot(
    state: dict,
    panel: dict,
    sym_to_j: Dict[str, int],
    t: int,
    sig: dict,
    pulse_df: pd.DataFrame,
    meta: dict,
) -> dict:
    dt_str = str(panel["dates"][t])[:10]
    surv_map = panel.get("surveillance", {})
    ranks_b = sig["v3b_ranks"]
    session_idx = int(state["session_idx"])

    tranches = state["tranches"]
    tot_nav = tot_cash = 0.0
    agg: Dict[str, dict] = {}
    action_queue = []
    tranche_schedule = []
    active_sectors_all: List[str] = []

    for tr in tranches:
        eq_v = sum(v["sh"] * v3._px_at(panel, sym_to_j, t, s, use_open=False)[0] for s, v in tr["positions"].items())
        nav = tr["cash"] + tr["unsettled_cash"] + eq_v
        tot_nav += nav
        tot_cash += tr["cash"] + tr["unsettled_cash"]

        for sec in tr.get("active_sectors", []):
            if sec not in active_sectors_all:
                active_sectors_all.append(sec)

        if session_idx < tr["offset"]:
            rem_s = tr["offset"] - session_idx
        else:
            mod = (session_idx - tr["offset"]) % REBAL_EVERY_SESSIONS
            rem_s = REBAL_EVERY_SESSIONS - mod if mod != 0 else 0
        tranche_schedule.append({
            "tranche": f"T{tr['id']}",
            "sessions_until_rebal": int(rem_s),
            "pending_count": len(tr["pending"]),
            "active_sectors": list(tr.get("active_sectors", [])),
        })

        for o in tr["pending"]:
            action_queue.append({
                "tranche": f"T{tr['id']}",
                "action": o["kind"],
                "symbol": o["sym"],
                "sector": o.get("sector", SUB_INDUSTRY_MAP.get(o["sym"] + ".NS", "Other")),
                "signal_date": o.get("signal_date", dt_str),
                "est_amount": round(float(o.get("val", 0.0)), 0) if o["kind"] == "BUY" else None,
                "trim_frac_pct": round(float(o.get("frac", 1.0)) * 100.0, 1) if o["kind"] != "BUY" else None,
                "reason": o.get("reason", ""),
                "reserves": o.get("reserves", [])[:3],
                "surveillance": surv_map.get(o["sym"], ""),
            })

        for s, v in tr["positions"].items():
            cp_px = v3._px_at(panel, sym_to_j, t, s, use_open=False)[0]
            mv = v["sh"] * cp_px
            if s not in agg:
                agg[s] = {
                    "mv": 0.0, "cost": 0.0, "sh": 0.0, "tranches": [],
                    "first_entry": v["entry_date"], "close": cp_px,
                    "sector": v.get("sector", SUB_INDUSTRY_MAP.get(s + ".NS", "Other")),
                }
            agg[s]["mv"] += mv
            agg[s]["cost"] += v["cost"]
            agg[s]["sh"] += v["sh"]
            agg[s]["tranches"].append(f"T{tr['id']}")
            agg[s]["first_entry"] = min(agg[s]["first_entry"], v["entry_date"])

    holdings = []
    for s, d in sorted(agg.items(), key=lambda kv: -kv[1]["mv"]):
        wt = d["mv"] / max(tot_nav, 1.0) * 100.0
        ret_pct = (d["mv"] / max(d["cost"], 1.0) - 1.0) * 100.0
        rk = ranks_b.get(s, 9999)
        holdings.append({
            "symbol": s,
            "sector": d["sector"],
            "weight_pct": round(wt, 2),
            "tranches": f"{len(d['tranches'])}/{N_TRANCHES}",
            "close": round(d["close"], 2),
            "avg_cost": round(d["cost"] / max(d["sh"], 1e-9), 2),
            "unrealized_pct": round(ret_pct, 2),
            "market_val": round(d["mv"], 2),
            "v3b_rank": rk,
            "first_entry": d["first_entry"],
            "surveillance": surv_map.get(s, ""),
        })

    # Top-10 clean sectors table for UI
    top_sectors = []
    if not pulse_df.empty:
        elig = pulse_df[(pulse_df["n_liq"] >= 4) & (pulse_df["v3_state"] != "HARD_EXIT") & (pulse_df["v3_rank"].notna())].sort_values("v3_rank").head(10)
        for _, r in elig.iterrows():
            top_sectors.append({
                "rank": int(r["v3_rank"]),
                "industry": str(r["industry"]),
                "state": str(r["v3_state"]),
                "tier": str(r["v3_tier"]),
                "ew4": round(float(r["v3_ew4_score"]), 1),
                "b50": round(float(r["b50"]), 1),
                "b200": round(float(r["b200"]), 1),
                "rs_63": round(float(r["rs_63"]), 1) if pd.notna(r["rs_63"]) else None,
                "signed_dacc": round(float(r["signed_dacc"]), 3),
                "in_book": str(r["industry"]) in active_sectors_all,
            })

    ew_nav = float(state.get("cycle_ew_nav", INITIAL_CAPITAL))
    return {
        "rule_hash": RULE_HASH,
        "spec": FROZEN_SPEC,
        "as_of": dt_str,
        "inception_date": INCEPTION_SIGNAL_DATE,
        "sessions_live": session_idx,
        "initial_capital": INITIAL_CAPITAL,
        "cycle_stock_nav": round(tot_nav, 2),
        "cycle_stock_return_pct": round((tot_nav / INITIAL_CAPITAL - 1.0) * 100.0, 2),
        "cycle_ew_nav": round(ew_nav, 2),
        "cycle_ew_return_pct": round((ew_nav / INITIAL_CAPITAL - 1.0) * 100.0, 2),
        "equity_pct": round((1.0 - tot_cash / max(tot_nav, 1.0)) * 100.0, 1),
        "cash_pct": round((tot_cash / max(tot_nav, 1.0)) * 100.0, 1),
        "holdings_count": len(holdings),
        "active_sectors": active_sectors_all,
        "market_state": {
            "nifty50": round(float(panel["nifty50"][t]), 2),
            "nifty500": round(float(panel["nifty500"][t]), 2),
            "india_vix": round(float(panel["vix"][t]), 2),
            "regime": meta.get("regime", "NORMAL"),
            "throttle_pct": meta.get("throttle_pct", 50.0),
            "rot_6m": meta.get("rot_6m", 0),
            "med_b200": meta.get("med_b200", 0.0),
            "mkt_s4_pct": meta.get("mkt_s4_pct", 0.0),
        },
        "tranche_schedule": tranche_schedule,
        "action_queue": action_queue,
        "holdings": holdings,
        "top_sectors": top_sectors,
    }


def update_forward_cycle_book(root: str = ".", *, panel: Optional[dict] = None) -> dict:
    """Idempotent daily EOD forward updater for the Frozen V3-Cycle Mock Book."""
    if panel is None:
        panel = v3.build_recent_panel(root=root)

    cal = panel["dates"]
    syms = panel["symbols"]
    sym_to_j = {s: j for j, s in enumerate(syms)}
    T = len(cal)
    deliv_df = _load_delivery_panel(root=root)

    st_path = os.path.join(root, STATE_FILE)
    snap_path = os.path.join(root, SNAPSHOT_FILE)
    eq_path = os.path.join(root, EQUITY_FILE)
    tr_path = os.path.join(root, TRADE_LOG_FILE)

    t_incept = int(np.searchsorted(cal, pd.Timestamp(INCEPTION_SIGNAL_DATE), side="left"))
    if t_incept >= T:
        raise ValueError(f"Inception date {INCEPTION_SIGNAL_DATE} beyond NSE calendar ({cal[-1]})")

    if os.path.exists(st_path):
        with open(st_path, "r", encoding="utf-8") as fh:
            state = json.load(fh)
        last_dt = pd.Timestamp(state["last_date"])
        start_t = int(np.searchsorted(cal, last_dt, side="right"))
    else:
        state = _empty_state(str(cal[t_incept])[:10])
        start_t = t_incept

    new_eq_rows: List[dict] = []
    new_trades: List[dict] = []
    last_sig = None
    last_pulse = pd.DataFrame()
    last_meta: Dict[str, object] = {}

    for t in range(start_t, T):
        state["session_idx"] = int(state["session_idx"]) + 1
        s_idx = state["session_idx"]
        dt_str = str(cal[t])[:10]

        sig = v3.compute_signals_at_day(panel, t)
        pulse_df, meta = _pit_cycle_pulse_at(panel, t, deliv_df=deliv_df)

        tot_nav, tot_eq, tot_cash = _step_cycle_session(
            state, panel, sym_to_j, t, s_idx, sig, pulse_df, meta, new_trades
        )
        ew_nav = _step_cycle_ew_control(state, panel, t, s_idx, pulse_df, meta)
        state["last_date"] = dt_str

        active_secs = sorted({sec for tr in state["tranches"] for sec in tr.get("active_sectors", [])})
        new_eq_rows.append({
            "Date": dt_str,
            "Cycle_Stock_NAV": round(tot_nav, 2),
            "Cycle_EW_NAV": round(ew_nav, 2),
            "Throttle_Pct": round(float(meta.get("throttle_pct", 50.0)), 1),
            "Regime": str(meta.get("regime", "NORMAL")),
            "Active_Sectors": "|".join(active_secs),
            "Equity_Pct": round((tot_eq / max(tot_nav, 1.0)) * 100.0, 2),
            "Cash_Pct": round((tot_cash / max(tot_nav, 1.0)) * 100.0, 2),
            "Nifty50": round(float(panel["nifty50"][t]), 2),
            "Nifty500": round(float(panel["nifty500"][t]), 2),
        })
        last_sig, last_pulse, last_meta = sig, pulse_df, meta

    t_last = T - 1
    if last_sig is None:
        last_sig = v3.compute_signals_at_day(panel, t_last)
        last_pulse, last_meta = _pit_cycle_pulse_at(panel, t_last, deliv_df=deliv_df)

    snap = _build_snapshot(state, panel, sym_to_j, t_last, last_sig, last_pulse, last_meta)

    os.makedirs(os.path.join(root, "data"), exist_ok=True)
    atomic_json_dump(state, st_path, indent=2)
    atomic_json_dump(snap, snap_path, indent=2)
    # Persist canonical liquid-EQ causal pulse so UI, MCP, and model books share one V3-Cycle authority
    if last_pulse is not None and not last_pulse.empty:
        cp.persist_canonical_pulse(last_pulse, last_meta, root=root)

    if new_eq_rows:
        df_new = pd.DataFrame(new_eq_rows)
        if os.path.exists(eq_path):
            old = pd.read_csv(eq_path)
            old = old[~old["Date"].isin(df_new["Date"])]
            out_eq = pd.concat([old, df_new], ignore_index=True).sort_values("Date")
        else:
            out_eq = df_new
        atomic_to_csv(out_eq, eq_path, index=False)

    if new_trades:
        df_tr = pd.DataFrame(new_trades)
        if os.path.exists(tr_path):
            old_tr = pd.read_csv(tr_path)
            out_tr = pd.concat([old_tr, df_tr], ignore_index=True)
        else:
            out_tr = df_tr
        atomic_to_csv(out_tr, tr_path, index=False)
    elif not os.path.exists(tr_path):
        cols = [
            "Exec_Date", "Signal_Date", "Tranche", "Action", "Symbol", "Sector",
            "Price", "Shares", "Amount", "Cost_Bps", "Realized_Pct", "Reason", "Surveillance",
        ]
        atomic_to_csv(pd.DataFrame(columns=cols), tr_path, index=False)

    return snap


if __name__ == "__main__":
    s = update_forward_cycle_book(root=".")
    print(
        f"[V3-Cycle] as_of={s['as_of']} hash={s['rule_hash']} "
        f"stock_nav=Rs {s['cycle_stock_nav']:,.0f} ({s['cycle_stock_return_pct']:+.2f}%) "
        f"ew_nav=Rs {s['cycle_ew_nav']:,.0f} ({s['cycle_ew_return_pct']:+.2f}%) "
        f"throttle={s['market_state']['throttle_pct']:.0f}% ({s['market_state']['regime']}) "
        f"sectors={len(s['active_sectors'])} pending={len(s['action_queue'])}"
    )
