"""
🧪 Workflow-v3-NextGen Shadow Book (Cand D + Quarterly EI +48d + OPM/CWIP + Bank Native).

Runs strictly in SHADOW / PAPER MODE alongside frozen G4c V3-Cycle Shielded — NEVER modifies
any frozen model book (`G4c`, `TF-MaxAlpha`, `V3-Lean`, `V3-Cycle`, `OptComp-V22 / DNA3`).

Backtest provenance (net of 56 bps RT costs + STCG/LTCG + 30% cash-yield tax):
  - 10.3Y (2016-07..2026-10): +20.81% Net / +18.82% Post-Tax · -25.65% MaxDD · 0.81 Calmar · 2025-26 OOS +1.96% (vs G4c -0.09%)
  - 3.1Y  (2023-09..2026-10): +25.18% Net / +21.67% Post-Tax · -13.45% MaxDD · 1.87 Calmar · 2025-26 OOS +1.04% (vs G4c -0.90%)

Pre-registered 8–12 week Shadow Promotion Gates (Workflow v3):
  1. Zero operational / pipeline errors over 40+ trading sessions.
  2. Live NAV beats or tracks frozen G4c within ≤ 1.5 pp with equal or lower drawdown.
  3. Monthly turnover stays ≤ 1.15× frozen G4c.

Outputs:
  data/wfv3_nextgen_snapshot.json
  data/wfv3_nextgen_equity.csv
  data/wfv3_nextgen_trades.csv
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from utils import tf_max_alpha as tfm
from utils import v3_lean as v3
from utils import winner_radar as wr
from utils.atomic_io import atomic_json_dump, atomic_to_csv

SNAPSHOT_FILE = "data/wfv3_nextgen_snapshot.json"
EQUITY_FILE = "data/wfv3_nextgen_equity.csv"
TRADES_FILE = "data/wfv3_nextgen_trades.csv"

INITIAL_CAPITAL = 1_000_000.0
N_SLOTS = 15
MAX_PER_SECTOR = 3
REBALANCE_EVERY_SESSIONS = 15  # ~3 weeks, keeps turnover low
COST_RT_BPS = 56.0
TBILL_DAILY = (1.06) ** (1.0 / 252.0) - 1.0

SHADOW_SPEC = {
    "name": "Workflow-v3-NextGen (Shadow)",
    "mode": "SHADOW_PAPER_TEST",
    "base_engine": "G4c V3-Cycle Shielded (All-Clean sectors + Continuous Throttle)",
    "upgrades": [
        "Quarterly Earnings Inflection (+48d PIT): +0.15 rank boost",
        "OPM Trough Jump (+2pp) or CWIP Capex (>=20% FA) or Bank/NBFC Native: +0.10 rank boost",
        "Top-5 Clean56 sub-industry: +0.05 rank boost",
        "Exits: untouched rank/sector rotation (no extra DMA churn; 10Y study proved DMA stops hurt ranked books)",
    ],
    "slots": N_SLOTS,
    "max_per_sector": MAX_PER_SECTOR,
    "rebalance_sessions": REBALANCE_EVERY_SESSIONS,
    "promotion_gate_sessions": 45,
}
RULE_HASH = hashlib.sha256(json.dumps(SHADOW_SPEC, sort_keys=True).encode("utf-8")).hexdigest()[:12]


def _pct_rank(arr: np.ndarray) -> np.ndarray:
    s = pd.Series(arr, dtype=float)
    return s.rank(pct=True, method="average").fillna(0.5).values


def score_candidates(
    panel: dict,
    t: int,
    *,
    root: str = ".",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Compute strictly causal Workflow-v3-NextGen candidate table at session t."""
    base_df, meta = tfm.compute_tf_signals_at_day(panel, t, root=root)
    dt = pd.Timestamp(panel["dates"][t]).normalize()
    pit_map = wr._latest_pit_fundamentals_map(dt, root=root)

    # Filter to Clean/Start sectors (G4c shield)
    g4c_mask = base_df["g4c_eligible"].fillna(False).astype(bool) if "g4c_eligible" in base_df.columns else pd.Series(False, index=base_df.index)
    pool = base_df[g4c_mask].copy()
    if pool.empty:
        return pool, meta

    # Attach strictly causal Quarterly EI (+48d), OPM Trough, CWIP Capex, Bank Native
    q_ei, opm_j, cwip_j, bnk_j, fii_j = [], [], [], [], []
    for sym, ind in zip(pool["symbol"].astype(str), pool["industry"].astype(str)):
        pf = pit_map.get(sym.upper(), {})
        is_b = wr._is_bank_sector(ind)
        q_ei.append(bool(pf.get("qtr_ei_48d", False)))
        opm_j.append(False if is_b else bool(pf.get("opm_trough", False)))
        cwip_j.append(False if is_b else bool(pf.get("cwip_inflect", False)))
        bnk_j.append(bool(pf.get("bank_native", False)) if is_b else False)
        fii_j.append(bool(pf.get("fii_dii_accum", False)))

    pool["qtr_ei_48d"] = q_ei
    pool["opm_trough"] = opm_j
    pool["cwip_inflect"] = cwip_j
    pool["bank_native"] = bnk_j
    pool["fii_dii_accum"] = fii_j

    base_score_col = "g4c_score" if "g4c_score" in pool.columns else "tf_score"
    base_rk = _pct_rank(pd.to_numeric(pool[base_score_col], errors="coerce").values)
    bonus = (
        pool["qtr_ei_48d"].astype(float).values * 0.15
        + (pool["opm_trough"] | pool["cwip_inflect"] | pool["bank_native"]).astype(float).values * 0.10
        + pool["top5_sector"].fillna(False).astype(float).values * 0.05
    )
    pool["nextgen_score"] = np.round((base_rk + bonus) * 100.0, 2)
    pool = pool.sort_values(["nextgen_score", base_score_col], ascending=[False, False]).reset_index(drop=True)
    pool["nextgen_rank"] = np.arange(1, len(pool) + 1)

    tags = []
    for r in pool.itertuples(index=False):
        t_list = []
        if r.qtr_ei_48d:
            t_list.append("⚡ Qtr EI")
        if r.opm_trough:
            t_list.append("🧱 OPM Jump")
        if r.cwip_inflect:
            t_list.append("🏭 CWIP")
        if r.bank_native:
            t_list.append("🏦 Bank Native")
        if r.fii_dii_accum:
            t_list.append("💼 FII+DII+")
        tags.append(" · ".join(t_list) if t_list else "Core G4c")
    pool["upgrade_tags"] = tags
    return pool, meta


def _load_state(root: str) -> Optional[dict]:
    p = os.path.join(root, SNAPSHOT_FILE)
    if not os.path.exists(p):
        return None
    try:
        with open(p, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


def update_shadow_book(root: str = ".") -> Dict[str, Any]:
    """Update the forward Workflow-v3-NextGen shadow book by one session (idempotent on same date)."""
    panel = v3.build_recent_panel(root=root)
    dates = panel["dates"]
    if len(dates) < 210:
        raise RuntimeError(f"Need >=210 sessions in panel; got {len(dates)}")

    t = len(dates) - 1
    as_of = str(dates[t])[:10]
    syms = list(panel["symbols"])
    sym_idx = {s: i for i, s in enumerate(syms)}
    c_today = panel["C"][t]

    pool, meta = score_candidates(panel, t, root=root)
    throttle_pct = float(meta.get("throttle_pct", 50.0))
    regime = str(meta.get("regime", "NORMAL"))
    clean_sectors = set(meta.get("clean_sectors") or set())
    sector_states = dict(meta.get("sector_states") or {})

    prev = _load_state(root)
    if prev is None:
        state = {
            "inception_date": as_of,
            "as_of": "",
            "sessions_live": 0,
            "cash": INITIAL_CAPITAL,
            "holdings": [],
            "last_rebalance_session": -999,
        }
    else:
        state = prev

    already_ran = (state.get("as_of") == as_of)
    holdings: List[Dict[str, Any]] = list(state.get("holdings") or [])
    cash = float(state.get("cash", INITIAL_CAPITAL))
    sessions_live = int(state.get("sessions_live", 0))
    last_reb = int(state.get("last_rebalance_session", -999))

    # Accrue 6% T-Bill interest on idle cash when advancing a new session
    if not already_ran:
        sessions_live += 1
        cash *= (1.0 + TBILL_DAILY)

    # Mark holdings to today's close
    eq_val = 0.0
    for h in holdings:
        s = h["symbol"]
        idx = sym_idx.get(s)
        px = float(c_today[idx]) if (idx is not None and np.isfinite(c_today[idx]) and c_today[idx] > 0) else float(h.get("price", h.get("avg_cost", 0.0)))
        h["price"] = round(px, 2)
        h["value"] = round(px * float(h["shares"]), 2)
        h["pnl_pct"] = round((px / float(h["avg_cost"]) - 1.0) * 100.0, 2) if float(h["avg_cost"]) > 0 else 0.0
        h["v3_state"] = sector_states.get(h.get("industry", ""), "Unknown")
        eq_val += h["value"]

    nav = cash + eq_val
    action_queue: List[Dict[str, Any]] = list(state.get("action_queue") or []) if already_ran else []
    trades_new: List[Dict[str, Any]] = []

    # Check exits: HARD_EXIT sector OR dropped out of top-30 on rebalance day
    need_rebalance = (not already_ran) and (len(holdings) == 0 or (sessions_live - last_reb) >= REBALANCE_EVERY_SESSIONS)
    top30_set = set(pool.head(30)["symbol"].astype(str).tolist()) if not pool.empty else set()

    if not already_ran:
        kept = []
        for h in holdings:
            sec_st = sector_states.get(h.get("industry", ""), "Unknown")
            exit_reason = None
            if sec_st == "HARD_EXIT":
                exit_reason = "SECTOR_HARD_EXIT"
            elif need_rebalance and h["symbol"] not in top30_set:
                exit_reason = "RANK_ROTATION"
            if exit_reason:
                proceeds = float(h["value"]) * (1.0 - (COST_RT_BPS / 2.0) / 10000.0)
                cash += proceeds
                trades_new.append({
                    "date": as_of, "action": "SELL", "symbol": h["symbol"], "industry": h.get("industry", ""),
                    "price": h["price"], "shares": h["shares"], "pnl_pct": h["pnl_pct"], "reason": exit_reason,
                })
                action_queue.append({"action": "SELL", "symbol": h["symbol"], "reason": exit_reason, "price": h["price"]})
            else:
                kept.append(h)
        holdings = kept

        # Buy new slots up to throttle-scaled target on rebalance / inception
        if need_rebalance and not pool.empty:
            target_equity = (cash + sum(h["value"] for h in holdings)) * (throttle_pct / 100.0)
            cur_equity = sum(h["value"] for h in holdings)
            budget = max(0.0, target_equity - cur_equity)
            held_syms = {h["symbol"] for h in holdings}
            sec_counts: Dict[str, int] = {}
            for h in holdings:
                sec_counts[h.get("industry", "")] = sec_counts.get(h.get("industry", ""), 0) + 1

            open_slots = max(0, N_SLOTS - len(holdings))
            if open_slots > 0 and budget > 10_000.0:
                per_slot = min(budget / open_slots, (cash + cur_equity) / N_SLOTS)
                for r in pool.itertuples(index=False):
                    if open_slots <= 0 or cash < per_slot * 0.5:
                        break
                    s = str(r.symbol)
                    ind = str(r.industry)
                    if s in held_syms or sec_counts.get(ind, 0) >= MAX_PER_SECTOR:
                        continue
                    px = float(r.close)
                    if not np.isfinite(px) or px <= 0:
                        continue
                    alloc = min(per_slot, cash / (1.0 + (COST_RT_BPS / 2.0) / 10000.0))
                    shares = int(alloc // px)
                    if shares <= 0:
                        continue
                    cost = shares * px * (1.0 + (COST_RT_BPS / 2.0) / 10000.0)
                    cash -= cost
                    held_syms.add(s)
                    sec_counts[ind] = sec_counts.get(ind, 0) + 1
                    open_slots -= 1
                    holdings.append({
                        "symbol": s, "industry": ind, "entry_date": as_of,
                        "avg_cost": round(px, 2), "price": round(px, 2), "shares": shares,
                        "value": round(shares * px, 2), "pnl_pct": 0.0,
                        "v3_state": sector_states.get(ind, "CLEAN_STAGE2"),
                        "upgrade_tags": getattr(r, "upgrade_tags", ""),
                    })
                    trades_new.append({
                        "date": as_of, "action": "BUY", "symbol": s, "industry": ind,
                        "price": round(px, 2), "shares": shares, "pnl_pct": 0.0,
                        "reason": getattr(r, "upgrade_tags", "Core G4c"),
                    })
                    action_queue.append({"action": "BUY", "symbol": s, "reason": getattr(r, "upgrade_tags", "Core G4c"), "price": round(px, 2)})
            last_reb = sessions_live

    # Recompute final weights & NAV
    eq_val = sum(float(h["value"]) for h in holdings)
    nav = cash + eq_val
    for h in holdings:
        h["weight_pct"] = round(float(h["value"]) / nav * 100.0, 2) if nav > 0 else 0.0

    top_cols = [c for c in (
        "nextgen_rank", "symbol", "industry", "v3_state", "top5_sector", "nextgen_score", "upgrade_tags",
        "close", "dist_dma100_pct", "sales_yoy", "pat_yoy", "d_opm", "roce", "ret_12m_10d_pct", "med_turn_cr",
    ) if c in pool.columns]

    snap = {
        "name": SHADOW_SPEC["name"],
        "mode": "SHADOW_PAPER_TEST",
        "rule_hash": RULE_HASH,
        "inception_date": state.get("inception_date", as_of),
        "as_of": as_of,
        "sessions_live": sessions_live,
        "last_rebalance_session": last_reb,
        "initial_capital": INITIAL_CAPITAL,
        "nav": round(nav, 2),
        "cash": round(cash, 2),
        "equity_value": round(eq_val, 2),
        "return_pct": round((nav / INITIAL_CAPITAL - 1.0) * 100.0, 2),
        "equity_pct": round(eq_val / nav * 100.0, 1) if nav > 0 else 0.0,
        "cash_pct": round(cash / nav * 100.0, 1) if nav > 0 else 100.0,
        "throttle_pct": throttle_pct,
        "regime": regime,
        "eligible_count": int(len(pool)),
        "holdings_count": len(holdings),
        "holdings": holdings,
        "action_queue": action_queue,
        "top_ranked": pool[top_cols].head(25).to_dict(orient="records") if not pool.empty else [],
        "spec": SHADOW_SPEC,
        "backtest_provenance": {
            "cagr_10y_net_pct": 20.81,
            "cagr_10y_tax_pct": 18.82,
            "maxdd_10y_pct": -25.65,
            "calmar_10y": 0.81,
            "cagr_3y_qtr_net_pct": 25.18,
            "calmar_3y_qtr": 1.87,
            "oos_25_26_pct": 1.96,
        },
    }

    atomic_json_dump(snap, os.path.join(root, SNAPSHOT_FILE), indent=2)

    # Append equity row (idempotent by date)
    eq_path = os.path.join(root, EQUITY_FILE)
    new_eq = pd.DataFrame([{
        "date": as_of, "nav": snap["nav"], "cash": snap["cash"],
        "holdings": snap["holdings_count"], "throttle_pct": throttle_pct, "regime": regime,
    }])
    if os.path.exists(eq_path) and os.path.getsize(eq_path) > 0:
        old_eq = pd.read_csv(eq_path)
        old_eq = old_eq[old_eq["date"].astype(str) != as_of]
        eq_df = pd.concat([old_eq, new_eq], ignore_index=True)
    else:
        eq_df = new_eq
    atomic_to_csv(eq_df, eq_path, index=False)

    # Append trades
    if trades_new:
        tr_path = os.path.join(root, TRADES_FILE)
        new_tr = pd.DataFrame(trades_new)
        if os.path.exists(tr_path) and os.path.getsize(tr_path) > 0:
            old_tr = pd.read_csv(tr_path)
            tr_df = pd.concat([old_tr, new_tr], ignore_index=True)
        else:
            tr_df = new_tr
        atomic_to_csv(tr_df, tr_path, index=False)

    return snap


if __name__ == "__main__":
    s = update_shadow_book(".")
    print(
        f"[wfv3_nextgen] as_of={s['as_of']} hash={s['rule_hash']} "
        f"nav=Rs {s['nav']:,.0f} ({s['return_pct']:+.2f}%) "
        f"holdings={s['holdings_count']} eligible={s['eligible_count']} thr={s['throttle_pct']:.0f}%"
    )
