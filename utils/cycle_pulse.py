"""Frozen V3_A Clean56 (NO CRASH RULE) Sub-Industry Cycle Pulse Engine & Prospective Paper Logger.

Implements the locked, non-hindsight V3.0 Cycle Engine as an orthogonal, info-only overlay
for the Industry Leadership Board, Stock Dossiers, and Funnel (never mutating V3-Lean):
  - 56 mutually exclusive canonical buckets (with Tier 1-4 operational classification)
  - Continuous Market-Regime Throttle (20%..100%, Chronic Bear Rot Clamp, zero CAPIT_FLUSH override)
  - START v3 early ignition, STAGE-2 v3 ranking + O'Neil Top-5/Hold-10 hysteresis,
    and EXIT v3 (HARD_EXIT / SOFT_TRIM_50% / CLEAN_STAGE2) with v_recovery_guard
  - Crash-Shield Warning strictly for Tier-1 & Tier-2 buckets
  - Precomputed EOD cache (`data/sub_industry_cycle_pulse.csv`) + append-only prospective
    paper-tracking log (`data/cycle_pulse_paper_log.csv`) with frozen config hash.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

PULSE_CSV = os.path.join("data", "sub_industry_cycle_pulse.csv")
PAPER_LOG_CSV = os.path.join("data", "cycle_pulse_paper_log.csv")
MIN_SECTOR_TURN_CR = 2.0  # 20d median turnover floor matching 10Y V3-Cycle n_liq spec
CONFIG_SPEC = {
    "engine": "V3_A_Clean56_NoCrashRule",
    "version": "3.0.1",
    "liq_enter_min": 4,
    "liq_hold_min": 3,
    "top_k": 5,
    "hold_buf": 10,
    "throttle_bounds": [0.20, 1.00],
    "chronic_bear_clamp": 0.25,
    "crash_shield_tiers": ["T1_CYCLE_TIMER", "T2_CRASH_SHIELD"],
    "kill_rule_12m": "retire_v3_unless_beats_plain3m_top5_by_3pp_net_with_daily_dd_le_ew",
}
CONFIG_HASH = hashlib.sha256(json.dumps(CONFIG_SPEC, sort_keys=True).encode()).hexdigest()[:12]

# Operational Tiers from 10Y PIT Audit (32 T1, 9 T2, 10 T3, 11 T4)
TIER_1_TIMERS = {
    "IT - Software", "Ferrous Metals", "Non_Ferrous_Expanded", "Non - Ferrous Metals",
    "Defense_Expanded", "Aerospace & Defense", "Industrial Manufacturing", "Electrical Equipment",
    "Automobiles", "Telecom - Equipment & Accessories", "Power", "Beverages",
    "Other Construction Materials", "IT - Services", "Industrial Products",
    "Agricultural, Commercial & Construction Vehicles", "Pharmaceuticals & Biotechnology",
    "Leisure Services", "Consumer Durables", "Construction", "Transport Infrastructure",
    "Chemicals & Petrochemicals", "Finance", "Oil", "Personal Products", "Textiles & Apparels",
    "Telecom - Services", "Commercial Services & Supplies", "Diversified", "Banks_Core", "Banks",
    "Dairy_Products", "Other Consumer Services", "Insurance",
}
TIER_2_SHIELD = {
    "Realty", "Auto Components", "Petroleum Products", "Gas", "Transport Services",
    "Fertilizers & Agrochemicals", "Paper, Forest & Jute Products", "Media", "Entertainment",
}
TIER_3_SECULAR = {
    "Capital Markets", "Cement & Cement Products", "Healthcare Services", "Diversified Metals",
    "Agricultural Food & other Products", "Diversified FMCG", "Financial Technology (Fintech)",
    "Food Products", "Retailing", "MFI_Microfinance",
}
TIER_4_THIN = {
    "Engineering Services", "Consumable Fuels", "Healthcare Equipment & Supplies",
    "Other Utilities", "Minerals & Mining", "Cigarettes & Tobacco Products",
    "Printing & Publication", "Metals & Minerals Trading", "IT - Hardware", "Household Products",
}

TIER_BADGE = {
    "T1_CYCLE_TIMER": "T1 · Cycle Timer",
    "T2_CRASH_SHIELD": "T2 · Crash Shield",
    "T3_SECULAR_HOLD": "T3 · Secular Hold",
    "T4_THIN": "T4 · Thin",
}


def get_tier(sub_industry: str) -> str:
    if sub_industry in TIER_1_TIMERS:
        return "T1_CYCLE_TIMER"
    if sub_industry in TIER_2_SHIELD:
        return "T2_CRASH_SHIELD"
    if sub_industry in TIER_3_SECULAR:
        return "T3_SECULAR_HOLD"
    return "T4_THIN"


def _clip(v: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, v))) if np.isfinite(v) else lo


def _load_delivery_map(root: str = ".") -> Dict[str, float]:
    """Return {ticker: 10d_mean_delivery_pct} from local NSE `data/nse/delivery_20d.parquet`."""
    p = os.path.join(root, "data", "nse", "delivery_20d.parquet")
    if not os.path.exists(p):
        return {}
    try:
        ddf = pd.read_parquet(p)
        if ddf.empty:
            return {}
        med = ddf.tail(10).mean(axis=0, skipna=True)
        return {str(k): float(v) for k, v in med.items() if pd.notna(v) and np.isfinite(float(v))}
    except Exception:
        return {}


def _chronic_bear_rot_count(root: str = ".", as_of: Optional[str] = None) -> int:
    """Count how many of the last 6 monthly (~21-session) checkpoints had chronic bear rot
    (mkt_s4_pct >= 45% AND med_b200 < 50%) using split/bonus-adjusted NSE daily history
    (fallback: close_panel.parquet). PhD C rule: rot_6m >= 4 triggers CHRONIC_BEAR_CLAMP."""
    try:
        from utils.nifty1000_list import SUB_INDUSTRY_MAP

        cutoff = pd.Timestamp(str(as_of)[:10]) if as_of else None
        P = pd.DataFrame()

        # Primary source: split/bonus/rename-adjusted NSE daily history via utils/nse_prices.py
        if os.path.abspath(root) == os.path.abspath(".") and os.path.isdir(os.path.join(root, "data", "nse", "prices")):
            try:
                from utils import nse_prices
                ind_tks: Dict[str, list] = {}
                for tk, ind in SUB_INDUSTRY_MAP.items():
                    if ind and ind != "Unknown":
                        ind_tks.setdefault(ind, []).append(str(tk))
                want_tks = [tk for tks in ind_tks.values() if len(tks) >= 4 for tk in tks]
                if want_tks:
                    end_dt = cutoff if cutoff is not None else pd.Timestamp.today().normalize()
                    start_dt = end_dt - pd.DateOffset(months=22)
                    # nse_prices.history uses exclusive end (yfinance convention), so add +1 day
                    hist = nse_prices.history(want_tks, start=start_dt, end=end_dt + pd.Timedelta(days=1))
                    series_map = {
                        tk: hdf["Close"].astype(float)
                        for tk, hdf in hist.items()
                        if hdf is not None and not hdf.empty and "Close" in hdf.columns
                    }
                    if series_map:
                        P = pd.DataFrame(series_map).sort_index()
                        if cutoff is not None:
                            P = P.loc[P.index <= cutoff]
            except Exception:
                P = pd.DataFrame()

        # Fallback: close_panel.parquet (e.g. isolated unit tests without NSE parquet store)
        if P.empty or len(P) < 220:
            cp_path = os.path.join(root, "data", "cache", "close_panel.parquet")
            if os.path.exists(cp_path):
                P = pd.read_parquet(cp_path)
                if not P.empty:
                    P.index = pd.to_datetime(P.index)
                    P = P.sort_index()
                    if cutoff is not None:
                        P = P.loc[P.index <= cutoff]

        if P.empty or len(P) < 220:
            return 0
        # Map columns to canonical sub-industries
        ind_cols: Dict[str, list] = {}
        for col in P.columns:
            ind = SUB_INDUSTRY_MAP.get(str(col))
            if ind and ind != "Unknown":
                ind_cols.setdefault(ind, []).append(col)
        valid_inds = {k: v for k, v in ind_cols.items() if len(v) >= 4}
        if not valid_inds:
            return 0
        ma200 = P.rolling(200, min_periods=150).mean()
        valid_px = P.notna() & ma200.notna() & (P > 0) & (ma200 > 0)
        above200 = (P > ma200).where(valid_px).astype(float)
        dist200 = ((P / ma200 - 1.0) * 100.0).where(valid_px)
        # Sample up to 6 monthly checkpoints spaced 21 sessions apart ending at the latest bar
        T = len(P)
        idxs = [T - 1 - 21 * k for k in range(6) if (T - 1 - 21 * k) >= 200]
        rot = 0
        for idx in idxs:
            b200_vals = []
            dist_vals = []
            for cols in valid_inds.values():
                a = above200.iloc[idx][cols].dropna()
                d = dist200.iloc[idx][cols].dropna()
                if len(a) >= 4 and len(d) >= 4:
                    b200_vals.append(float(a.mean() * 100.0))
                    dist_vals.append(float(d.median()))
            if not b200_vals:
                continue
            med_b200 = float(np.median(b200_vals))
            s4_pct = float(np.mean([v <= 0.0 for v in dist_vals]) * 100.0)
            if s4_pct >= 45.0 and med_b200 < 50.0:
                rot += 1
        return rot
    except Exception:
        return 0


def compute_cycle_pulse(df: pd.DataFrame, root: str = ".") -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Compute V3_A Clean56 (NO CRASH RULE) states & Market Throttle directly from the live master df."""
    if df is None or df.empty:
        return pd.DataFrame(), {"throttle_pct": 50.0, "regime": "UNKNOWN", "config_hash": CONFIG_HASH}

    from utils.nifty1000_list import SUB_INDUSTRY_MAP

    work = df.drop_duplicates("ticker").copy()
    if "extended" in work.columns:
        work = work[work["extended"].ne(True)]
    if "med_turn_20d_cr" in work.columns:
        mt = pd.to_numeric(work["med_turn_20d_cr"], errors="coerce")
        if mt.notna().any():
            work = work[mt >= MIN_SECTOR_TURN_CR].copy()
    work["industry"] = work["ticker"].map(SUB_INDUSTRY_MAP)
    work = work[work["industry"].notna() & (work["industry"] != "Unknown")].copy()
    if work.empty:
        return pd.DataFrame(), {"throttle_pct": 50.0, "regime": "UNKNOWN", "config_hash": CONFIG_HASH}

    px = pd.to_numeric(work.get("currentPrice", work.get("price")), errors="coerce")
    d50 = pd.to_numeric(work.get("fiftyDayAverage"), errors="coerce")
    d200 = pd.to_numeric(work.get("twoHundredDayAverage"), errors="coerce")
    rs63 = pd.to_numeric(work.get("rs_3m"), errors="coerce")
    comp_rs = pd.to_numeric(work.get("comp_rs"), errors="coerce")

    work["_px"] = px
    work["_a50"] = np.where(px.notna() & d50.notna() & (d50 > 0), (px > d50).astype(float), np.nan)
    work["_a200"] = np.where(px.notna() & d200.notna() & (d200 > 0), (px > d200).astype(float), np.nan)
    work["_dist200"] = np.where(px.notna() & d200.notna() & (d200 > 0), (px / d200 - 1.0) * 100.0, np.nan)
    work["_rs63"] = rs63
    work["_comp_rs"] = comp_rs

    # Real NSE institutional delivery accumulation from delivery_20d.parquet (fallback to df deliv_pct)
    if "deliv_pct" in work.columns and pd.to_numeric(work["deliv_pct"], errors="coerce").notna().any():
        dp = pd.to_numeric(work["deliv_pct"], errors="coerce")
    else:
        dmap = _load_delivery_map(root=root)
        dp = work["ticker"].map(dmap) if dmap else pd.Series(np.nan, index=work.index)
    # Signed delivery footprint: high delivery (>50%) on positive RS = accumulation (+), on negative RS = distribution (-)
    rs_sign = np.where(work["_rs63"].fillna(0.0) >= 0.0, 1.0, -1.0)
    work["_dacc"] = np.where(dp.notna(), rs_sign * (dp - 50.0) / 100.0, 0.0)

    grp = work.groupby("industry", as_index=False).agg(
        n_liq=("ticker", "count"),
        b50=("_a50", lambda s: float(s.mean() * 100.0)),
        b200=("_a200", lambda s: float(s.mean() * 100.0)),
        dist_dma200=("_dist200", "median"),
        rs_63=("_rs63", "median"),
        comp_rs=("_comp_rs", "median"),
        signed_dacc=("_dacc", "median"),
    )
    grp["b_spread"] = grp["b50"] - grp["b200"]

    bar_date = str(df["bar_date"].iloc[0]) if "bar_date" in df.columns and len(df) else datetime.now().strftime("%Y-%m-%d")

    # Continuous Market Throttle (PhD C, NO CRASH RULE override; true >=4-of-6-month Chronic Bear persistence)
    liq_grp = grp[grp["n_liq"] >= 4] if (grp["n_liq"] >= 4).any() else grp
    med_b200 = float(liq_grp["b200"].median())
    med_b50 = float(liq_grp["b50"].median())
    pct_rs63_pos = float((liq_grp["rs_63"] > 0).mean() * 100.0)
    mkt_s4_pct = float((liq_grp["dist_dma200"] <= 0).mean() * 100.0)
    rot_6m = _chronic_bear_rot_count(root=root, as_of=bar_date)

    b200_sc = _clip((med_b200 - 20.0) / 40.0, 0.0, 1.0)
    s4_sc = _clip((75.0 - mkt_s4_pct) / 55.0, 0.0, 1.0)
    rs_sc = _clip((pct_rs63_pos - 20.0) / 35.0, 0.0, 1.0)
    exp = _clip(0.20 + 0.85 * (0.45 * b200_sc + 0.35 * s4_sc + 0.20 * rs_sc), 0.20, 1.00)
    regime = "NORMAL"
    if (rot_6m >= 4) and (med_b200 < 50.0) and (pct_rs63_pos < 50.0) and (mkt_s4_pct >= 45.0):
        exp = min(exp, 0.25)
        regime = "CHRONIC_BEAR_CLAMP"
    elif (med_b50 >= 70.0) and (pct_rs63_pos >= 65.0) and (mkt_s4_pct < 45.0):
        exp = max(exp, 0.95)
        regime = "BROAD_THRUST"
    elif (med_b200 < 50.0) and (mkt_s4_pct >= 55.0):
        regime = "CAUTIOUS_NARROW"

    # EXIT v3 & START v3 & EW4 Rank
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
    grp["v3_tier"] = grp["industry"].map(get_tier)
    grp["v3_tier_label"] = grp["v3_tier"].map(TIER_BADGE)
    # Rank strictly eligible buckets (n_liq >= 4, not HARD_EXIT, and non-T4_THIN), matching v3_cycle_book.py
    elig_mask = (grp["n_liq"] >= 4) & (grp["v3_state"] != "HARD_EXIT") & (grp["v3_tier"] != "T4_THIN")
    grp["v3_rank"] = pd.Series(pd.NA, index=grp.index, dtype="Int64")
    if elig_mask.any():
        elig_sorted = grp[elig_mask].sort_values(["v3_ew4_score", "rs_63", "b50"], ascending=[False, False, False])
        grp.loc[elig_sorted.index, "v3_rank"] = np.arange(1, len(elig_sorted) + 1, dtype=int)
    grp["v3_crash_shield"] = grp["v3_tier"].isin(["T1_CYCLE_TIMER", "T2_CRASH_SHIELD"]) & (grp["v3_state"] == "HARD_EXIT")
    grp["throttle_pct"] = round(exp * 100.0, 0)
    grp["mkt_regime"] = regime
    grp["config_hash"] = CONFIG_HASH

    grp["as_of"] = bar_date

    meta = {
        "as_of": bar_date,
        "throttle_pct": round(exp * 100.0, 0),
        "regime": regime,
        "rot_6m": int(rot_6m),
        "med_b200": round(med_b200, 1),
        "med_b50": round(med_b50, 1),
        "mkt_s4_pct": round(mkt_s4_pct, 1),
        "pct_rs63_pos": round(pct_rs63_pos, 1),
        "config_hash": CONFIG_HASH,
    }
    return grp.sort_values("v3_rank").reset_index(drop=True), meta


def format_canonical_pulse_df(pulse_df: pd.DataFrame, meta: Dict[str, object]) -> pd.DataFrame:
    """Format canonical liquid-EQ causal pulse (`v3_cycle_book._pit_cycle_pulse_at`) to `sub_industry_cycle_pulse.csv` schema."""
    if pulse_df is None or pulse_df.empty:
        return pd.DataFrame()
    out = pulse_df.drop(columns=["_js"], errors="ignore").copy()
    if "v3_tier" not in out.columns:
        out["v3_tier"] = out["industry"].map(get_tier)
    out["v3_tier_label"] = out["v3_tier"].map(TIER_BADGE)
    out["v3_crash_shield"] = out["v3_tier"].isin(["T1_CYCLE_TIMER", "T2_CRASH_SHIELD"]) & (out["v3_state"] == "HARD_EXIT")
    out["throttle_pct"] = round(float(meta.get("throttle_pct", 50.0)), 1)
    out["mkt_regime"] = str(meta.get("regime", "NORMAL"))
    out["rot_6m"] = int(meta.get("rot_6m", 0))
    out["pulse_source"] = "canonical_liquid_eq_pit"
    out["config_hash"] = CONFIG_HASH
    out["as_of"] = str(meta.get("as_of", ""))
    col_order = [
        "industry", "n_liq", "b50", "b200", "dist_dma200", "rs_63", "comp_rs", "signed_dacc",
        "b_spread", "v3_state", "v3_ew4_score", "v3_tier", "v3_tier_label", "v3_rank",
        "v3_crash_shield", "throttle_pct", "mkt_regime", "rot_6m", "pulse_source", "config_hash", "as_of",
    ]
    keep = [c for c in col_order if c in out.columns] + [c for c in out.columns if c not in col_order]
    return out[keep].sort_values(["v3_rank", "v3_ew4_score"], ascending=[True, False], na_position="last").reset_index(drop=True)


def persist_canonical_pulse(pulse_df: pd.DataFrame, meta: Dict[str, object], root: str = ".") -> Optional[pd.DataFrame]:
    """Persist the canonical liquid-EQ causal V3-Cycle pulse to `data/sub_industry_cycle_pulse.csv`."""
    from utils.atomic_io import atomic_to_csv

    formatted = format_canonical_pulse_df(pulse_df, meta)
    if formatted.empty:
        return None
    out_path = os.path.join(root, PULSE_CSV)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    atomic_to_csv(formatted, out_path, index=False)
    return formatted


def persist_eod_pulse_and_paper_log(df: pd.DataFrame, board_df: Optional[pd.DataFrame] = None) -> Optional[pd.DataFrame]:
    """Persist `data/sub_industry_cycle_pulse.csv` and append `data/cycle_pulse_paper_log.csv` at EOD."""
    pulse, meta = compute_cycle_pulse(df)
    if pulse.empty:
        return None
    os.makedirs("data", exist_ok=True)
    pulse.to_csv(PULSE_CSV, index=False)

    # Append prospective paper-tracking log (deduped by as_of date)
    elig = pulse[(pulse["n_liq"] >= 4) & (pulse["v3_state"] != "HARD_EXIT")].sort_values("v3_rank")
    v3_top5 = ", ".join(elig["industry"].head(5).tolist())
    plain_3m_top5 = ", ".join(pulse[pulse["n_liq"] >= 4].sort_values("rs_63", ascending=False)["industry"].head(5).tolist())

    board_top5, bot20 = "", ""
    if board_df is not None and not board_df.empty:
        board_top5 = ", ".join(board_df["industry"].head(5).tolist())
        n_b20 = max(1, int(len(board_df) * 0.20))
        bot20 = ", ".join(board_df["industry"].tail(n_b20).tolist())

    row = pd.DataFrame([{
        "as_of": meta["as_of"],
        "config_hash": CONFIG_HASH,
        "throttle_pct": meta["throttle_pct"],
        "mkt_regime": meta["regime"],
        "v3_top5": v3_top5,
        "plain_3m_top5": plain_3m_top5,
        "board_top5": board_top5,
        "board_bottom20": bot20,
        "n_hard_exit_t1_t2": int(pulse["v3_crash_shield"].sum()),
    }])
    if os.path.exists(PAPER_LOG_CSV):
        prev = pd.read_csv(PAPER_LOG_CSV)
        prev = prev[prev["as_of"].astype(str) != str(meta["as_of"])]
        out = pd.concat([prev, row], ignore_index=True)
    else:
        out = row
    out.to_csv(PAPER_LOG_CSV, index=False)
    return pulse


def load_pulse_cached(df: Optional[pd.DataFrame] = None) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Fast <30ms loader from `data/sub_industry_cycle_pulse.csv` with live fallback."""
    if os.path.exists(PULSE_CSV):
        try:
            p = pd.read_csv(PULSE_CSV)
            if not p.empty:
                meta = {
                    "as_of": str(p["as_of"].iloc[0]) if "as_of" in p.columns else "?",
                    "throttle_pct": float(p["throttle_pct"].iloc[0]) if "throttle_pct" in p.columns else 68.0,
                    "regime": str(p["mkt_regime"].iloc[0]) if "mkt_regime" in p.columns else "NORMAL",
                    "rot_6m": int(p["rot_6m"].iloc[0]) if "rot_6m" in p.columns and pd.notna(p["rot_6m"].iloc[0]) else 0,
                    "pulse_source": str(p["pulse_source"].iloc[0]) if "pulse_source" in p.columns else "broad_master_legacy",
                    "config_hash": str(p["config_hash"].iloc[0]) if "config_hash" in p.columns else CONFIG_HASH,
                }
                return p, meta
        except Exception:
            pass
    if df is not None and not df.empty:
        return compute_cycle_pulse(df)
    return pd.DataFrame(), {"throttle_pct": 50.0, "regime": "UNKNOWN", "config_hash": CONFIG_HASH}
