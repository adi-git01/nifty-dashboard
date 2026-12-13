"""Techno-Funda Earnings Inflection (CAN SLIM / Minervini Compounder) Screener.

Surfaces high-operating-leverage stocks across Micro, Small, Mid, and Large caps by
chaining Fundamental Earnings Acceleration FIRST -> Stage-2 Trend Floor -> V3-Cycle
Sector Alignment -> Breakout / Squeeze / Pullback Entry Triggers.

Read-only overlay: consumes the cached Funnel table + market_master + Cycle Pulse +
Breakout Log without modifying V3-Lean, V3-Cycle, or OptComp-V22.
"""
from __future__ import annotations

import os
from typing import Optional, Tuple

import numpy as np
import pandas as pd

FINANCIAL_INDUSTRIES = {
    "Banks", "Banks_Core", "Finance", "Insurance",
    "Capital Markets", "Financial Technology (Fintech)", "MFI_Microfinance",
}

PRESET_MODES = [
    ("ALL", "🔥 All Inflections (Core + Early)"),
    ("CORE", "🏆 Core Sectors Only"),
    ("ACTIONABLE", "💥 Actionable Trigger Now"),
]

SIZE_MODES = [
    ("ALL", "All Caps"),
    ("SM_MICRO", "Micro & Small"),
    ("MID_LARGE", "Mid & Large"),
]


def _num_series(df: pd.DataFrame, col: str, default: float = np.nan) -> pd.Series:
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce")
    return pd.Series(default, index=df.index, dtype=float)


def _clip01(s: pd.Series, lo: float, hi: float) -> pd.Series:
    return ((s - lo) / max(hi - lo, 1e-9)).clip(0.0, 1.0).fillna(0.0)


def _load_cycle_pulse_map(root: str = ".") -> dict:
    p = os.path.join(root, "data", "sub_industry_cycle_pulse.csv")
    if not os.path.exists(p):
        return {}
    try:
        df = pd.read_csv(p)
        if df.empty or "industry" not in df.columns:
            return {}
        return df.drop_duplicates("industry").set_index("industry").to_dict("index")
    except Exception:
        return {}


def _load_recent_breakouts(root: str = ".", lookback_days: int = 21) -> dict:
    """Return {ticker: latest kind} for breakouts / squeezes within lookback_days."""
    p = os.path.join(root, "data", "breakout_log.csv")
    if not os.path.exists(p):
        return {}
    try:
        df = pd.read_csv(p, parse_dates=["breakout_date"])
        if df.empty or "ticker" not in df.columns:
            return {}
        cutoff = df["breakout_date"].max() - pd.Timedelta(days=lookback_days)
        recent = df[df["breakout_date"] >= cutoff].sort_values("breakout_date")
        return recent.groupby("ticker")["kind"].last().to_dict()
    except Exception:
        return {}


def screen_earnings_inflection(
    funnel_df: pd.DataFrame,
    master_df: Optional[pd.DataFrame] = None,
    *,
    root: str = ".",
    pulse_map: Optional[dict] = None,
    recent_bo: Optional[dict] = None,
    preset: str = "ALL",
    size_filter: str = "ALL",
) -> Tuple[pd.DataFrame, dict]:
    """
    Filter and rank the Funnel universe for Techno-Funda Earnings Inflection leaders.

    Returns (ranked_df, summary_meta). Preserves all original Funnel columns so the
    result renders natively in funnel_view._show() (Signal Strip / By Sector / Tables).
    """
    if funnel_df is None or funnel_df.empty:
        return pd.DataFrame(), {"universe": 0, "passed": 0, "core": 0, "early": 0, "actionable": 0}

    x = funnel_df.copy()
    if "extended" in x.columns:
        x = x[x["extended"].ne(True)].copy()
    n_univ = len(x)
    if n_univ == 0:
        return x, {"universe": 0, "passed": 0, "core": 0, "early": 0, "actionable": 0}

    # Merge supplemental columns from market_master (return_6m, marketCap, size_tier, sq_days)
    if master_df is not None and not master_df.empty and "ticker" in master_df.columns:
        from utils import breakout_tags as bt
        m = master_df.drop_duplicates("ticker", keep="last").copy()
        if "size_tier" not in m.columns and "marketCap" in m.columns:
            m = bt.add_momentum_tags(m)
        m_idx = m.set_index("ticker")
        for col in ("return_6m", "marketCap", "size_tier", "sq_days", "sq_volx"):
            if col in m_idx.columns and col not in x.columns:
                x[col] = x["ticker"].map(m_idx[col])
    if "size_tier" not in x.columns:
        x["size_tier"] = ""
    if "return_6m" not in x.columns:
        x["return_6m"] = np.nan

    # Numeric fields
    sales_yoy = _num_series(x, "sales_yoy")
    np_yoy = _num_series(x, "np_yoy")
    opm_chg = _num_series(x, "opm_chg")
    roce = _num_series(x, "roce")
    biz_sc = _num_series(x, "biz_score")
    dist_200 = _num_series(x, "dist_200dma")
    dist_50 = _num_series(x, "dist_ma50")
    dist_52w = _num_series(x, "dist_52w")
    ret_6m = _num_series(x, "return_6m")
    comp_rs = _num_series(x, "comp_rs")
    rs_3m = _num_series(x, "rs_3m")
    stage = _num_series(x, "stage")
    inst_q = _num_series(x, "inst_q")
    hi52_d = _num_series(x, "hi52_bo_days")
    ath_d = _num_series(x, "ath_bo_days")
    sq_d = _num_series(x, "sq_days")
    mcap_cr = _num_series(x, "marketCap") / 1e7

    ind_s = x["industry"].fillna("").astype(str) if "industry" in x.columns else pd.Series("", index=x.index)
    is_fin = ind_s.isin(FINANCIAL_INDUSTRIES)
    biz_v = x["biz_verdict"].fillna("").astype(str).str.upper() if "biz_verdict" in x.columns else pd.Series("", index=x.index)
    nse_flags = x["nse_flags"].fillna("").astype(str) if "nse_flags" in x.columns else pd.Series("", index=x.index)
    val_loss = x["val_loss"].fillna(False).astype(bool) if "val_loss" in x.columns else pd.Series(False, index=x.index)
    tech = x["technicals"].fillna("").astype(str).str.upper() if "technicals" in x.columns else pd.Series("", index=x.index)
    ind_grp = x["ind_group"].fillna("").astype(str).str.upper() if "ind_group" in x.columns else pd.Series("", index=x.index)
    inst_lab = x["inst_label"].fillna("").astype(str).str.upper() if "inst_label" in x.columns else pd.Series("", index=x.index)

    # V3-Cycle sector metadata
    pmap = _load_cycle_pulse_map(root) if pulse_map is None else pulse_map
    v3_state = ind_s.map(lambda s: str((pmap.get(s) or {}).get("v3_state", "")))
    v3_rank = pd.to_numeric(ind_s.map(lambda s: (pmap.get(s) or {}).get("v3_rank", np.nan)), errors="coerce")

    # Recent breakout log hits
    rbo = _load_recent_breakouts(root) if recent_bo is None else recent_bo
    bo_kind = x["ticker"].map(rbo).astype(object).fillna("").astype(str)

    # ── Gate 1: Earnings & Margin Inflection ──────────────────────────────
    biz_ok = biz_v.isin(["STRONG", "HEALTHY"]) | (biz_sc >= 55.0)
    rev_ok = sales_yoy >= 12.0
    pat_ok = np.where(is_fin, np_yoy >= 18.0, np_yoy >= 25.0)
    # Non-financial margin & ROCE hygiene (exempt financials where OPM/ROCE are N/A)
    opm_ok = is_fin | opm_chg.isna() | (opm_chg >= -1.0)
    roce_ok = is_fin | roce.isna() | (roce >= 12.0)
    # Hard-block only severe surveillance (GSM/ESM/Stage IV/T2T); keep ASM Stage I/II visible in NSE Flags
    hard_surv = nse_flags.str.contains(r"GSM|ESM|Stage\s*(?:IV|4)|T2T|Suspended", case=False, regex=True, na=False)
    hygiene_ok = (~hard_surv) & (~val_loss)
    gate_funda = biz_ok & rev_ok & pat_ok & opm_ok & roce_ok & hygiene_ok

    # ── Gate 2: Stage-2 Floor (Never Catch Falling Knives) ────────────────
    above_200 = dist_200 > 0.0
    not_s4 = stage.isna() | (~stage.isin([4.0]))
    mom_floor = (
        (ret_6m >= 10.0)
        | ((dist_200 >= 15.0) & (comp_rs >= 0.0) & (ret_6m >= 5.0))
        | (ret_6m.isna() & ((comp_rs >= 0.0) | (rs_3m >= 0.0)))
    )
    gate_trend = above_200 & not_s4 & mom_floor

    # ── Gate 3: V3-Cycle Sector Bucket (Core Leader vs Early Turnaround) ──
    in_clean_sector = v3_state.isin(["CLEAN_STAGE2", "START_v3"]) | ((v3_state == "") & (ind_grp == "LEADING"))
    early_exception = (~in_clean_sector) & (np_yoy >= 50.0) & (is_fin | (opm_chg > 0.0))
    gate_sector = in_clean_sector | early_exception

    passed_all = gate_funda & gate_trend & gate_sector

    # ── Gate 4: Actionable Entry Trigger Tag ──────────────────────────────
    fresh_bo = (ath_d.notna() & (ath_d >= 0) & (ath_d <= 10)) | (hi52_d.notna() & (hi52_d >= 0) & (hi52_d <= 10)) | bo_kind.str.contains("breakout", case=False, na=False)
    fresh_sq = (sq_d.notna() & (sq_d >= 0) & (sq_d <= 10)) | bo_kind.str.contains("squeeze", case=False, na=False)
    buy_setup = tech.isin(["BUY NOW", "BUY ON TRIGGER"])
    pullback_50 = dist_50.notna() & (dist_50 >= -6.0) & (dist_50 <= 4.0) & (dist_200 >= 5.0)

    below_50_deep = dist_50.notna() & (dist_50 < -6.0)
    trigger_lbl = np.select(
        [fresh_bo, fresh_sq, buy_setup, pullback_50, below_50_deep],
        ["💥 Breakout", "🌀 Squeeze Release", "🎯 Setup BUY", "📐 50-DMA Pullback", "⚠️ Below 50-DMA"],
        default="🚀 Extended Trend",
    )
    is_actionable = fresh_bo | fresh_sq | buy_setup | pullback_50

    bucket_lbl = np.where(
        v3_rank.notna() & (v3_rank <= 5),
        "🏆 Top-5 Sector",
        np.where(in_clean_sector, "🟢 Stage-2 Sector", "🌱 Early Turnaround"),
    )

    # ── Composite Inflection Score (0..100) ───────────────────────────────
    op_lev = np.where(np_yoy > sales_yoy, 5.0, 0.0)
    sc_earn = _clip01(np_yoy, 20.0, 120.0) * 20.0 + _clip01(sales_yoy, 12.0, 60.0) * 10.0 + op_lev
    sc_opm = np.where(is_fin, _clip01(biz_sc, 55.0, 85.0) * 10.0, _clip01(opm_chg, 0.0, 5.0) * 10.0)
    sc_roce = np.where(is_fin, _clip01(biz_sc, 55.0, 85.0) * 8.0, _clip01(roce, 12.0, 30.0) * 8.0)
    sc_qual = sc_opm + sc_roce + _clip01(biz_sc, 55.0, 90.0) * 7.0
    sc_sec = np.where(v3_rank.notna() & (v3_rank <= 5), 12.0, np.where(in_clean_sector, 8.0, 3.0))
    sc_mom = _clip01(ret_6m.fillna(comp_rs), 10.0, 80.0) * 8.0 + np.where(dist_50 > 0.0, 5.0, 0.0)
    sc_inst = np.where(inst_lab == "ACCUMULATING", 8.0, np.where(inst_q > 0.0, 5.0, 0.0))
    sc_trig = np.where(fresh_bo | fresh_sq, 7.0, np.where(buy_setup, 6.0, np.where(pullback_50, 4.0, 0.0)))
    inflection_score = (sc_earn + sc_qual + sc_sec + sc_mom + sc_inst + sc_trig).round(1)

    x["Inflection Score"] = inflection_score
    x["Cycle Bucket"] = bucket_lbl
    x["Entry Trigger"] = trigger_lbl
    x["Size Tier"] = x["size_tier"].fillna("").replace("", "—")
    x["MCap ₹Cr"] = mcap_cr.round(0)
    x["6M Ret %"] = ret_6m.round(1)
    x["_is_core"] = in_clean_sector
    x["_is_actionable"] = is_actionable

    out = x[passed_all].copy()
    meta = {
        "universe": n_univ,
        "passed": int(len(out)),
        "core": int(out["_is_core"].sum()),
        "early": int((~out["_is_core"]).sum()),
        "actionable": int(out["_is_actionable"].sum()),
    }

    # Apply 1-click preset & size filters
    if preset == "CORE":
        out = out[out["_is_core"]].copy()
    elif preset == "ACTIONABLE":
        out = out[out["_is_actionable"]].copy()

    if size_filter == "SM_MICRO":
        out = out[out["Size Tier"].isin(["Micro", "Small"])].copy()
    elif size_filter == "MID_LARGE":
        out = out[out["Size Tier"].isin(["Mid", "Large"])].copy()

    out = out.sort_values(["Inflection Score", "np_yoy", "sales_yoy"], ascending=[False, False, False]).reset_index(drop=True)
    return out, meta
