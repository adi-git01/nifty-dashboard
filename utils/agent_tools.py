"""
Shared Deterministic Dashboard Tool Layer (`utils/agent_tools.py`)
==================================================================
Single source of truth for strictly read-only, deterministic market & portfolio
tools consumed by BOTH:
  1. Remote / Local MCP Server (`mcp_server.py` via FastMCP)
  2. Built-in Streamlit Desk AI Chat (`views/ask_ai.py` via OpenAI tool-calling)

All loaders use (path, mtime)-keyed caching so the VM MCP server picks up fresh
EOD data immediately after `git pull --ff-only` with zero restart.
"""
from __future__ import annotations

import glob
import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from utils.nifty1000_list import SUB_INDUSTRY_MAP

FINANCIAL_INDS = {
    "Banks", "Banks_Core", "Finance", "Insurance",
    "Capital Markets", "Financial Technology (Fintech)", "MFI_Microfinance",
}

_CACHE: Dict[str, Tuple[Any, Any]] = {}


def _sanitize(obj: Any) -> Any:
    """Recursively convert numpy/pandas/NaN/Inf into strict RFC-8259 JSON types."""
    if obj is None:
        return None
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        return None if (math.isnan(f) or math.isinf(f)) else round(f, 4)
    if isinstance(obj, (pd.Timestamp,)):
        return str(obj)[:10]
    if isinstance(obj, dict):
        return {str(k): _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, str):
        return obj
    try:
        if pd.isna(obj):
            return None
    except Exception:
        pass
    return str(obj)


def _norm_sym(sym: str) -> str:
    return str(sym or "").strip().upper().replace(".NS", "").replace(".BO", "")


def _mtime(path: str) -> float:
    try:
        return os.path.getmtime(path)
    except OSError:
        return -1.0


def _load_json_cached(path: str) -> Optional[dict]:
    mt = _mtime(path)
    if mt < 0:
        return None
    key = f"json:{os.path.abspath(path)}"
    hit = _CACHE.get(key)
    if hit and hit[0] == mt:
        return hit[1]
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        _CACHE[key] = (mt, data)
        return data
    except Exception:
        return None


def _load_csv_cached(path: str) -> pd.DataFrame:
    mt = _mtime(path)
    if mt < 0:
        return pd.DataFrame()
    key = f"csv:{os.path.abspath(path)}"
    hit = _CACHE.get(key)
    if hit and hit[0] == mt:
        return hit[1]
    try:
        df = pd.read_csv(path)
        _CACHE[key] = (mt, df)
        return df
    except Exception:
        return pd.DataFrame()


def _latest_master_path(root: str = ".") -> Optional[str]:
    paths = sorted(glob.glob(os.path.join(root, "data", "cache", "market_master_*.parquet")))
    return paths[-1] if paths else None


def _load_master_cached(root: str = ".") -> Tuple[pd.DataFrame, str]:
    p = _latest_master_path(root)
    if not p:
        return pd.DataFrame(), ""
    mt = _mtime(p)
    key = f"master:{os.path.abspath(p)}"
    hit = _CACHE.get(key)
    if hit and hit[0] == mt:
        return hit[1]
    try:
        df = pd.read_parquet(p)
        if "extended" in df.columns:
            df = df[df["extended"].ne(True)].copy()
        df = df.drop_duplicates("ticker", keep="last").copy()
        df["_sym"] = df["ticker"].astype(str).str.replace(".NS", "", regex=False).str.replace(".BO", "", regex=False).str.upper()
        df["_industry"] = df["ticker"].map(SUB_INDUSTRY_MAP).fillna(df.get("sector_granular", "Unknown")).fillna("Unknown")

        px = pd.to_numeric(df.get("currentPrice", df.get("price")), errors="coerce")
        d50 = pd.to_numeric(df.get("fiftyDayAverage"), errors="coerce")
        d200 = pd.to_numeric(df.get("twoHundredDayAverage"), errors="coerce")
        hi52 = pd.to_numeric(df.get("fiftyTwoWeekHigh"), errors="coerce")

        df["_px"] = px
        df["_d50"] = d50
        df["_d200"] = d200
        df["_dist_50dma"] = np.where((d50 > 0) & px.notna(), (px / d50 - 1.0) * 100.0, np.nan)
        df["_dist_200dma"] = np.where((d200 > 0) & px.notna(), (px / d200 - 1.0) * 100.0, np.nan)
        df["_dist_52wh"] = np.where((hi52 > 0) & px.notna(), (px / hi52 - 1.0) * 100.0, np.nan)

        # Infer Weinstein Stage 1-4 from simba_stage or DMA stack fallback
        st_raw = pd.to_numeric(df.get("simba_stage"), errors="coerce") if "simba_stage" in df.columns else pd.Series(np.nan, index=df.index)
        inferred = np.where(
            (px > d200) & (d50 > d200), 2,
            np.where((px < d200) & (d50 < d200), 4,
                     np.where((px >= d200) & (d50 <= d200), 1, 3))
        )
        df["_stage"] = np.where(st_raw.isin([1, 2, 3, 4]), st_raw, inferred).astype(int)

        bar_dt = str(df["bar_date"].dropna().iloc[0])[:10] if ("bar_date" in df.columns and df["bar_date"].notna().any()) else os.path.basename(p)[14:24].replace("_", "-")
        val = (df, bar_dt)
        _CACHE[key] = (mt, val)
        return val
    except Exception:
        return pd.DataFrame(), ""


def _load_pit_funda_cached(root: str = ".", as_of: Optional[str] = None) -> pd.DataFrame:
    p1 = os.path.join(root, "data", "fundamentals_annual.csv")
    p2 = os.path.join(root, "data", "fundamentals_annual_extra.csv")
    sig = (_mtime(p1), _mtime(p2), as_of or "")
    key = f"pit_funda:{os.path.abspath(root)}"
    hit = _CACHE.get(key)
    if hit and hit[0] == sig:
        return hit[1]
    try:
        from utils import tf_max_alpha as tfm
        dt = pd.Timestamp(as_of) if as_of else pd.Timestamp.today().normalize()
        fdf = tfm.load_pit_annual_fundamentals(root=root, as_of=dt)
        _CACHE[key] = (sig, fdf)
        return fdf
    except Exception:
        return pd.DataFrame()


def _enriched_universe(root: str = ".") -> Tuple[pd.DataFrame, str]:
    """Return master DataFrame merged with PIT annual fundamentals, V3-Cycle pulse, valuation, and live book ranks."""
    master, as_of = _load_master_cached(root)
    if master.empty:
        return pd.DataFrame(), ""

    # Check composite cache signature
    tf_p = os.path.join(root, "data", "tf_max_alpha_snapshot.json")
    v3l_p = os.path.join(root, "data", "v3_lean_snapshot.json")
    cp_p = os.path.join(root, "data", "sub_industry_cycle_pulse.csv")
    val_p = os.path.join(root, "data", "valuation_snapshot.csv")
    fa_p = os.path.join(root, "data", "fundamentals_annual.csv")
    sig = (as_of, _mtime(tf_p), _mtime(v3l_p), _mtime(cp_p), _mtime(val_p), _mtime(fa_p))
    ckey = f"enriched:{os.path.abspath(root)}"
    hit = _CACHE.get(ckey)
    if hit and hit[0] == sig:
        return hit[1]

    df = master.copy()

    # 1. Merge V3-Cycle sub-industry pulse
    cp_df = _load_csv_cached(cp_p)
    if not cp_df.empty and "industry" in cp_df.columns:
        cp_map = cp_df.drop_duplicates("industry").set_index("industry")
        df["_v3_state"] = df["_industry"].map(cp_map["v3_state"]).fillna("UNMAPPED") if "v3_state" in cp_map.columns else "UNMAPPED"
        df["_v3_rank"] = df["_industry"].map(cp_map["v3_rank"]) if "v3_rank" in cp_map.columns else np.nan
        df["_v3_tier"] = df["_industry"].map(cp_map["v3_tier"]).fillna("") if "v3_tier" in cp_map.columns else ""
    else:
        df["_v3_state"] = "UNMAPPED"
        df["_v3_rank"] = np.nan
        df["_v3_tier"] = ""

    # 2. Merge strictly PIT annual fundamentals (+92d SEBI lag)
    fdf = _load_pit_funda_cached(root=root, as_of=as_of)
    for c in ("sales_yoy", "pat_yoy", "d_opm", "roce_eff", "d_roce", "bad_cash_3y", "inv_trap"):
        if not fdf.empty and c in fdf.columns:
            df[f"_pit_{c}"] = df["_sym"].map(fdf[c])
        else:
            df[f"_pit_{c}"] = np.nan

    # Fallback quarterly / master growth where annual missing
    rev_g = pd.to_numeric(df.get("revenueGrowth"), errors="coerce") * 100.0
    earn_g = pd.to_numeric(df.get("earningsQuarterlyGrowth", df.get("earningsGrowth")), errors="coerce") * 100.0
    df["_sales_yoy"] = df["_pit_sales_yoy"].fillna(rev_g)
    df["_pat_yoy"] = df["_pit_pat_yoy"].fillna(earn_g)
    df["_roce"] = df["_pit_roce_eff"].fillna(pd.to_numeric(df.get("roe"), errors="coerce") * 100.0)
    df["_d_opm"] = df["_pit_d_opm"]

    is_fin = df["_industry"].isin(FINANCIAL_INDS)
    bad_cash = df["_pit_bad_cash_3y"].fillna(0.0) == 1.0
    inv_trap = df["_pit_inv_trap"].fillna(0.0) == 1.0

    # Strictly mirror TF-MaxAlpha PIT Earnings Inflection Gate (S10/P16/R12 + PAT>=Sales + Forensics)
    ei_pit = (
        df["_pit_sales_yoy"].notna() & (df["_pit_sales_yoy"] >= 10.0)
        & df["_pit_pat_yoy"].notna() & (df["_pit_pat_yoy"] >= 16.0)
        & (df["_pit_pat_yoy"] >= df["_pit_sales_yoy"])
        & (is_fin | (df["_pit_roce_eff"].notna() & (df["_pit_roce_eff"] >= 12.0)))
        & (is_fin | (df["_pit_d_opm"].notna() & (df["_pit_d_opm"] >= -0.5)))
        & (~bad_cash) & (~inv_trap)
    )
    # Quarterly acceleration bonus (from master earningsQuarterlyGrowth)
    q_accel = (earn_g >= 20.0) & (rev_g >= 10.0)
    df["_ei_pass"] = ei_pit | (q_accel & (df["_stage"] == 2) & (is_fin | (df["_roce"] >= 12.0)) & (~bad_cash) & (~inv_trap))
    df["_ei_grade"] = np.where(
        ei_pit & (df["_pit_pat_yoy"] >= 35.0) & (df["_pit_sales_yoy"] >= 18.0), "A+",
        np.where(ei_pit, "A", np.where(df["_ei_pass"], "B", ""))
    )

    # 3. Merge live Model Book ranks (TF-MaxAlpha, G4c Shielded, V3-Lean)
    tf_snap = _load_json_cached(tf_p) or {}
    tf_rank_map = {r["symbol"]: r.get("rank") for r in (tf_snap.get("top_ranked") or [])}
    g4c_rank_map = {r["symbol"]: r.get("g4c_rank") for r in (tf_snap.get("g4c_top_ranked") or [])}
    tf_hold_set = {h["symbol"] for h in (tf_snap.get("holdings") or [])}
    g4c_hold_set = {h["symbol"] for h in (tf_snap.get("g4c_holdings") or [])}

    v3l_snap = _load_json_cached(v3l_p) or {}
    v3l_rank_map = {}
    for idx, r in enumerate(v3l_snap.get("top_ranked") or v3l_snap.get("top_picks") or [], start=1):
        s = _norm_sym(r.get("symbol") or r.get("ticker", ""))
        if s:
            v3l_rank_map[s] = r.get("rank", idx)
    v3l_hold_set = {_norm_sym(h.get("symbol") or h.get("ticker", "")) for h in (v3l_snap.get("holdings") or [])}

    df["_tf_rank"] = df["_sym"].map(tf_rank_map)
    df["_g4c_rank"] = df["_sym"].map(g4c_rank_map)
    df["_v3_lean_rank"] = df["_sym"].map(v3l_rank_map)
    df["_in_tf_book"] = df["_sym"].isin(tf_hold_set)
    df["_in_g4c_book"] = df["_sym"].isin(g4c_hold_set)
    df["_in_v3l_book"] = df["_sym"].isin(v3l_hold_set)

    # G4c full eligibility check directly on the universe (even outside Top-25)
    med_turn = pd.to_numeric(df.get("med_turn_20d_cr"), errors="coerce")
    df["_med_turn_cr"] = med_turn
    df["_tf_elig_now"] = (
        (df["_px"] >= 20.0) & (med_turn >= 5.0)
        & (df["_stage"] == 2) & (df["_dist_52wh"] >= -18.0)
        & ei_pit
    )
    df["_g4c_elig_now"] = df["_tf_elig_now"] & df["_v3_state"].isin(["CLEAN_STAGE2", "START_v3"])

    # 4. Merge valuation rating
    val_df = _load_csv_cached(val_p)
    if not val_df.empty and "ticker" in val_df.columns:
        vmap = val_df.drop_duplicates("ticker").set_index("ticker")
        df["_val_rating"] = df["ticker"].map(vmap["rating"]).fillna("") if "rating" in vmap.columns else ""
        df["_val_p50"] = df["ticker"].map(vmap["p50"]) if "p50" in vmap.columns else np.nan
    else:
        df["_val_rating"] = ""
        df["_val_p50"] = np.nan

    # 5. Setup tags for natural-language screening
    hi52_bo = pd.to_numeric(df.get("hi52_bo_days"), errors="coerce")
    ath_bo = pd.to_numeric(df.get("ath_bo_days"), errors="coerce")
    sq_bo = pd.to_numeric(df.get("sq_days"), errors="coerce")
    vcp = df["simba_vcp"].eq(True) if "simba_vcp" in df.columns else pd.Series(False, index=df.index)
    dryup = df["simba_dryup"].eq(True) if "simba_dryup" in df.columns else pd.Series(False, index=df.index)
    base_rng = pd.to_numeric(df.get("simba_base_range"), errors="coerce") if "simba_base_range" in df.columns else pd.Series(np.nan, index=df.index)
    m_piv = pd.to_numeric(df.get("simba_m_pivot"), errors="coerce").gt(0) if "simba_m_pivot" in df.columns else pd.Series(False, index=df.index)
    chg_p = pd.to_numeric(df.get("change_p"), errors="coerce").fillna(0.0)
    ret_1w = pd.to_numeric(df.get("return_1w"), errors="coerce").fillna(0.0)

    df["_is_50dma_bounce"] = (
        (df["_stage"] == 2)
        & (df["_dist_50dma"] >= -3.0) & (df["_dist_50dma"] <= 4.5)
        & ((chg_p >= -1.0) | (ret_1w >= 0.0) | dryup | vcp)
    )
    df["_is_near_breakout"] = (
        (df["_stage"] == 2)
        & (
            ((df["_dist_52wh"] >= -8.0) & (df["_dist_52wh"] <= 0.5))
            | vcp | dryup | m_piv
            | (base_rng.notna() & (base_rng <= 15.0) & (df["_dist_52wh"] >= -12.0))
        )
    )
    df["_is_fresh_breakout"] = (
        (hi52_bo.notna() & (hi52_bo <= 5))
        | (ath_bo.notna() & (ath_bo <= 5))
        | (sq_bo.notna() & (sq_bo <= 5))
        | m_piv
    )
    df["_is_vcp_dryup"] = vcp | dryup

    res = (df, as_of)
    _CACHE[ckey] = (sig, res)
    return res


def _row_summary(r: pd.Series) -> dict:
    tags = []
    if bool(r.get("_is_fresh_breakout")):
        tags.append("FRESH_BREAKOUT")
    if bool(r.get("_is_near_breakout")):
        tags.append("NEAR_BREAKOUT")
    if bool(r.get("_is_50dma_bounce")):
        tags.append("50DMA_BOUNCE")
    if bool(r.get("_is_vcp_dryup")):
        tags.append("VCP/DRYUP")
    if bool(r.get("_in_g4c_book")):
        tags.append("HELD_G4C")
    if bool(r.get("_in_tf_book")):
        tags.append("HELD_TF")
    if bool(r.get("_in_v3l_book")):
        tags.append("HELD_V3LEAN")
    return {
        "symbol": r["_sym"],
        "name": r.get("name", ""),
        "industry": r["_industry"],
        "v3_sector_state": r["_v3_state"],
        "v3_sector_rank": r["_v3_rank"],
        "close": r["_px"],
        "change_pct": r.get("change_p"),
        "stage": int(r["_stage"]),
        "dist_50dma_pct": r["_dist_50dma"],
        "dist_200dma_pct": r["_dist_200dma"],
        "dist_52wh_pct": r["_dist_52wh"],
        "rs_3m": r.get("rs_3m"),
        "med_turn_cr": r["_med_turn_cr"],
        "ei_grade": r["_ei_grade"],
        "sales_yoy_pct": r["_sales_yoy"],
        "pat_yoy_pct": r["_pat_yoy"],
        "d_opm_pp": r["_d_opm"],
        "roce_pct": r["_roce"],
        "tf_eligible": bool(r["_tf_elig_now"]),
        "g4c_eligible": bool(r["_g4c_elig_now"]),
        "g4c_rank": r["_g4c_rank"],
        "tf_rank": r["_tf_rank"],
        "v3_lean_rank": r["_v3_lean_rank"],
        "fx_state": r.get("fx_state", ""),
        "fx_action": r.get("fx_action", ""),
        "fx_stop": r.get("fx_stop"),
        "val_rating": r["_val_rating"],
        "setup_tags": tags,
    }


# ===================================================================== TOOL 1
def screen_stocks(
    *,
    stage: Optional[int] = None,
    earnings_inflection: bool = False,
    min_ei_grade: Optional[str] = None,
    book_eligible: Optional[str] = None,
    setup: Optional[str] = None,
    dist_50dma_min: Optional[float] = None,
    dist_50dma_max: Optional[float] = None,
    dist_200dma_min: Optional[float] = None,
    dist_200dma_max: Optional[float] = None,
    max_dist_52wh_pct: Optional[float] = None,
    sector_state: Optional[str] = None,
    industry: Optional[str] = None,
    min_turn_cr: float = 5.0,
    min_rs_3m: Optional[float] = None,
    min_sales_yoy: Optional[float] = None,
    min_pat_yoy: Optional[float] = None,
    min_roce: Optional[float] = None,
    sort_by: str = "composite",
    limit: int = 15,
    root: str = ".",
) -> dict:
    """Deterministic multi-factor screener across all dashboard engines (Stage, EI, 50-DMA bounce, breakout, V3-Cycle)."""
    df, as_of = _enriched_universe(root=root)
    if df.empty:
        return {"error": "Market master cache not available."}

    m = pd.Series(True, index=df.index)
    filters: Dict[str, Any] = {}

    if min_turn_cr is not None and float(min_turn_cr) > 0:
        m &= df["_med_turn_cr"].fillna(0.0) >= float(min_turn_cr)
        filters["min_turn_cr"] = float(min_turn_cr)

    if stage is not None:
        m &= df["_stage"] == int(stage)
        filters["stage"] = int(stage)

    if earnings_inflection:
        m &= df["_ei_pass"]
        filters["earnings_inflection"] = True

    if min_ei_grade:
        g = str(min_ei_grade).strip().upper()
        allowed = {"A+": {"A+"}, "A": {"A+", "A"}, "B": {"A+", "A", "B"}}.get(g, {"A+", "A", "B"})
        m &= df["_ei_grade"].isin(allowed)
        filters["min_ei_grade"] = g

    if book_eligible:
        bk = str(book_eligible).strip().upper()
        if bk == "G4C":
            m &= df["_g4c_elig_now"]
        elif bk in ("TF", "TF_MAX_ALPHA"):
            m &= df["_tf_elig_now"]
        elif bk in ("V3_LEAN", "V3L"):
            m &= df["_v3_lean_rank"].notna()
        elif bk == "ANY":
            m &= df["_g4c_elig_now"] | df["_tf_elig_now"] | df["_v3_lean_rank"].notna()
        filters["book_eligible"] = bk

    if setup:
        su = str(setup).strip().lower().replace("-", "_").replace(" ", "_")
        if su in ("50dma_bounce", "50_dma_bounce", "bounce_50dma", "pullback_50dma"):
            m &= df["_is_50dma_bounce"]
        elif su in ("near_breakout", "about_to_breakout", "breakout_watch", "coil"):
            m &= df["_is_near_breakout"]
        elif su in ("fresh_breakout", "breakout", "breakout_now"):
            m &= df["_is_fresh_breakout"]
        elif su in ("vcp", "vcp_dryup", "dryup", "tight_base"):
            m &= df["_is_vcp_dryup"]
        elif su in ("breakout_or_50dma_bounce", "actionable"):
            m &= df["_is_near_breakout"] | df["_is_50dma_bounce"] | df["_is_fresh_breakout"]
        filters["setup"] = su

    if dist_50dma_min is not None:
        m &= df["_dist_50dma"].notna() & (df["_dist_50dma"] >= float(dist_50dma_min))
        filters["dist_50dma_min"] = float(dist_50dma_min)
    if dist_50dma_max is not None:
        m &= df["_dist_50dma"].notna() & (df["_dist_50dma"] <= float(dist_50dma_max))
        filters["dist_50dma_max"] = float(dist_50dma_max)
    if dist_200dma_min is not None:
        m &= df["_dist_200dma"].notna() & (df["_dist_200dma"] >= float(dist_200dma_min))
        filters["dist_200dma_min"] = float(dist_200dma_min)
    if dist_200dma_max is not None:
        m &= df["_dist_200dma"].notna() & (df["_dist_200dma"] <= float(dist_200dma_max))
        filters["dist_200dma_max"] = float(dist_200dma_max)
    if max_dist_52wh_pct is not None:
        # Within X% of 52W high means dist_52wh >= -abs(X)
        bound = -abs(float(max_dist_52wh_pct))
        m &= df["_dist_52wh"].notna() & (df["_dist_52wh"] >= bound)
        filters["max_dist_52wh_pct"] = abs(float(max_dist_52wh_pct))

    if sector_state:
        ss = str(sector_state).strip().upper()
        if ss in ("CLEAN", "CLEAN_STAGE2", "CLEAN_OR_START"):
            m &= df["_v3_state"].isin(["CLEAN_STAGE2", "START_v3"])
        elif ss == "TOP5":
            m &= df["_v3_rank"].notna() & (df["_v3_rank"] <= 5)
        elif ss == "START_V3":
            m &= df["_v3_state"] == "START_v3"
        elif ss == "HARD_EXIT":
            m &= df["_v3_state"] == "HARD_EXIT"
        filters["sector_state"] = ss

    if industry:
        q_ind = str(industry).strip().lower()
        m &= df["_industry"].astype(str).str.lower().str.contains(q_ind, regex=False)
        filters["industry"] = industry

    if min_rs_3m is not None:
        m &= pd.to_numeric(df.get("rs_3m"), errors="coerce") >= float(min_rs_3m)
        filters["min_rs_3m"] = float(min_rs_3m)
    if min_sales_yoy is not None:
        m &= df["_sales_yoy"] >= float(min_sales_yoy)
        filters["min_sales_yoy"] = float(min_sales_yoy)
    if min_pat_yoy is not None:
        m &= df["_pat_yoy"] >= float(min_pat_yoy)
        filters["min_pat_yoy"] = float(min_pat_yoy)
    if min_roce is not None:
        m &= df["_roce"] >= float(min_roce)
        filters["min_roce"] = float(min_roce)

    sub = df[m].copy()
    matched = int(len(sub))
    if sub.empty:
        return _sanitize({
            "as_of": as_of,
            "matched_count": 0,
            "returned_count": 0,
            "filters_applied": filters,
            "results": [],
        })

    # Composite quality-momentum ranking for sorting
    rs3 = pd.to_numeric(sub.get("rs_3m"), errors="coerce").fillna(0.0)
    ov = pd.to_numeric(sub.get("overall"), errors="coerce").fillna(50.0)
    sub["_comp_sort"] = (
        sub["_g4c_elig_now"].astype(float) * 35.0
        + (sub["_ei_grade"] == "A+").astype(float) * 20.0
        + (sub["_ei_grade"] == "A").astype(float) * 12.0
        + (sub["_v3_state"].isin(["CLEAN_STAGE2", "START_v3"])).astype(float) * 15.0
        + (sub["_v3_rank"].fillna(99) <= 5).astype(float) * 10.0
        + rs3.clip(-30, 80) * 0.4
        + sub["_pat_yoy"].fillna(0).clip(-50, 150) * 0.15
        + ov * 0.15
    )

    sb = str(sort_by or "composite").strip().lower()
    if sb == "dist_50dma":
        sub["_abs_d50"] = sub["_dist_50dma"].abs()
        sub = sub.sort_values(["_abs_d50", "_comp_sort"], ascending=[True, False])
    elif sb == "dist_52wh":
        sub = sub.sort_values(["_dist_52wh", "_comp_sort"], ascending=[False, False])
    elif sb == "rs_3m":
        sub = sub.sort_values("rs_3m", ascending=False, na_position="last")
    elif sb == "pat_yoy":
        sub = sub.sort_values("_pat_yoy", ascending=False, na_position="last")
    elif sb == "overall":
        sub = sub.sort_values("overall", ascending=False, na_position="last")
    elif sb == "turn_cr":
        sub = sub.sort_values("_med_turn_cr", ascending=False, na_position="last")
    else:
        sub = sub.sort_values("_comp_sort", ascending=False)

    lim = max(1, min(int(limit or 15), 40))
    rows = [_row_summary(sub.iloc[i]) for i in range(min(len(sub), lim))]
    return _sanitize({
        "as_of": as_of,
        "matched_count": matched,
        "returned_count": len(rows),
        "filters_applied": filters,
        "results": rows,
    })


# ===================================================================== TOOL 2
def get_stock_dossier(symbol: str, *, root: str = ".") -> dict:
    """Return full cross-engine telemetry for a single NSE stock."""
    sym = _norm_sym(symbol)
    if not sym:
        return {"error": "Please provide a valid NSE symbol (e.g. ACUTAAS, LAURUSLABS, MCX)."}

    df, as_of = _enriched_universe(root=root)
    if df.empty:
        return {"error": "Market master cache not available."}

    hit = df[df["_sym"] == sym]
    if hit.empty:
        # Try name substring match as helpful fallback
        hit = df[df["name"].astype(str).str.upper().str.contains(sym, regex=False)]
        if hit.empty:
            return {"error": f"Symbol '{sym}' not found in latest market master ({as_of})."}
    r = hit.iloc[0]
    tk = str(r["ticker"])

    # Sub-industry pulse detail
    cp_df = _load_csv_cached(os.path.join(root, "data", "sub_industry_cycle_pulse.csv"))
    sec_detail = {}
    if not cp_df.empty and "industry" in cp_df.columns:
        sh = cp_df[cp_df["industry"] == r["_industry"]]
        if not sh.empty:
            s0 = sh.iloc[0]
            sec_detail = {
                "industry": r["_industry"],
                "v3_state": s0.get("v3_state"),
                "v3_rank": s0.get("v3_rank"),
                "v3_tier": s0.get("v3_tier_label", s0.get("v3_tier")),
                "v3_ew4_score": s0.get("v3_ew4_score"),
                "b50_pct": s0.get("b50"),
                "b200_pct": s0.get("b200"),
                "dist_dma200_pct": s0.get("dist_dma200"),
                "rs_63": s0.get("rs_63"),
                "signed_dacc": s0.get("signed_dacc"),
            }

    # Valuation detail
    val_df = _load_csv_cached(os.path.join(root, "data", "valuation_snapshot.csv"))
    val_detail = {}
    if not val_df.empty and "ticker" in val_df.columns:
        vh = val_df[val_df["ticker"] == tk]
        if not vh.empty:
            v0 = vh.iloc[0]
            val_detail = {
                "rating": v0.get("rating"),
                "label": v0.get("label"),
                "p10": v0.get("p10"),
                "p50": v0.get("p50"),
                "p90": v0.get("p90"),
                "spot_mult": v0.get("spot_mult"),
                "base_mult": v0.get("base_mult"),
                "mult_kind": v0.get("mult_kind"),
                "quality_grade": v0.get("q_grade"),
                "quality_note": v0.get("q_note"),
            }

    # Recent breakout & consensus hits
    bo_df = _load_csv_cached(os.path.join(root, "data", "breakout_log.csv"))
    bo_hits = []
    if not bo_df.empty and "ticker" in bo_df.columns:
        bh = bo_df[bo_df["ticker"] == tk].tail(3)
        for _, b0 in bh.iterrows():
            bo_hits.append({
                "date": b0.get("breakout_date"),
                "kind": b0.get("kind"),
                "vol_x": b0.get("vol_x"),
                "held": b0.get("held"),
                "return_pct": b0.get("return_pct"),
            })

    out = {
        "as_of": as_of,
        "summary": _row_summary(r),
        "price_and_trend": {
            "close": r["_px"],
            "previous_close": r.get("previousClose"),
            "change_pct": r.get("change_p"),
            "dma50": r["_d50"],
            "dma200": r["_d200"],
            "high_52w": r.get("fiftyTwoWeekHigh"),
            "low_52w": r.get("fiftyTwoWeekLow"),
            "dist_50dma_pct": r["_dist_50dma"],
            "dist_200dma_pct": r["_dist_200dma"],
            "dist_52wh_pct": r["_dist_52wh"],
            "return_1w": r.get("return_1w"),
            "return_1m": r.get("return_1m"),
            "return_3m": r.get("return_3m"),
            "return_6m": r.get("return_6m"),
            "return_1y": r.get("return_1y"),
            "rs_3m": r.get("rs_3m"),
            "comp_rs": r.get("comp_rs"),
            "med_turn_20d_cr": r["_med_turn_cr"],
            "vol_badge": r.get("vol_badge"),
            "ud_ratio": r.get("ud_ratio"),
        },
        "simba_and_technicals": {
            "stage": int(r["_stage"]),
            "simba_vcp": r.get("simba_vcp"),
            "simba_dryup": r.get("simba_dryup"),
            "simba_base_range": r.get("simba_base_range"),
            "simba_m_pivot": r.get("simba_m_pivot"),
            "simba_rsi_d": r.get("simba_rsi_d"),
            "simba_rsi_w": r.get("simba_rsi_w"),
            "simba_caution": r.get("simba_caution"),
            "fx_gate1": r.get("fx_gate1"),
            "fx_state": r.get("fx_state"),
            "fx_action": r.get("fx_action"),
            "fx_stop": r.get("fx_stop"),
            "fx_stop_pct": r.get("fx_stop_pct"),
            "fx_t1": r.get("fx_t1"),
            "fx_t2": r.get("fx_t2"),
            "fx_adx": r.get("fx_adx"),
            "fx_supply": r.get("fx_supply"),
        },
        "fundamentals_pit": {
            "ei_grade": r["_ei_grade"],
            "ei_pass": bool(r["_ei_pass"]),
            "pit_sales_yoy_pct": r["_pit_sales_yoy"],
            "pit_pat_yoy_pct": r["_pit_pat_yoy"],
            "pit_d_opm_pp": r["_pit_d_opm"],
            "pit_roce_pct": r["_pit_roce_eff"],
            "pit_d_roce_pp": r["_pit_d_roce"],
            "bad_cash_3y": bool(r["_pit_bad_cash_3y"] == 1.0),
            "inv_trap": bool(r["_pit_inv_trap"] == 1.0),
            "pe": r.get("pe"),
            "pb": r.get("pb"),
            "debt_to_equity": r.get("debtToEquity"),
            "market_cap_cr": (float(r["marketCap"]) / 1e7) if pd.notna(r.get("marketCap")) else None,
        },
        "sector_cycle": sec_detail,
        "valuation": val_detail,
        "model_books": {
            "tf_max_alpha_eligible": bool(r["_tf_elig_now"]),
            "g4c_shielded_eligible": bool(r["_g4c_elig_now"]),
            "tf_rank": r["_tf_rank"],
            "g4c_rank": r["_g4c_rank"],
            "v3_lean_rank": r["_v3_lean_rank"],
            "held_in_g4c": bool(r["_in_g4c_book"]),
            "held_in_tf": bool(r["_in_tf_book"]),
            "held_in_v3_lean": bool(r["_in_v3l_book"]),
        },
        "recent_breakouts": bo_hits,
    }
    return _sanitize(out)


# ===================================================================== TOOL 3
def get_market_regime(*, root: str = ".") -> dict:
    """Unified macro read: Dual-MaxAlpha breadth, V3-Cycle throttle, V3-Lean VIX, and sector leadership."""
    tf_snap = _load_json_cached(os.path.join(root, "data", "tf_max_alpha_snapshot.json")) or {}
    v3l_snap = _load_json_cached(os.path.join(root, "data", "v3_lean_snapshot.json")) or {}
    v3c_snap = _load_json_cached(os.path.join(root, "data", "v3_cycle_snapshot.json")) or {}
    cp_df = _load_csv_cached(os.path.join(root, "data", "sub_industry_cycle_pulse.csv"))
    mood_df = _load_csv_cached(os.path.join(root, "data", "market_mood_history.csv"))

    top5_list, hard_exit_list, start_list = [], [], []
    if not cp_df.empty and "industry" in cp_df.columns:
        rk = pd.to_numeric(cp_df.get("v3_rank"), errors="coerce")
        top5_list = cp_df.loc[rk.notna() & (rk <= 5)].sort_values("v3_rank")["industry"].tolist()
        hard_exit_list = cp_df.loc[cp_df.get("v3_state") == "HARD_EXIT", "industry"].tolist()
        start_list = cp_df.loc[cp_df.get("v3_state") == "START_v3", "industry"].tolist()

    mood_latest = {}
    if not mood_df.empty:
        m0 = mood_df.iloc[-1]
        mood_latest = {k: m0.get(k) for k in ("date", "avg_trend_score", "pct_bullish", "regime") if k in mood_df.columns}

    return _sanitize({
        "as_of": tf_snap.get("as_of") or v3l_snap.get("as_of") or "",
        "dual_max_alpha": tf_snap.get("dual_allocation") or {},
        "g4c_v3_cycle_shield": {
            "regime": tf_snap.get("g4c_regime"),
            "throttle_pct": tf_snap.get("g4c_throttle_pct"),
            "rot_6m": tf_snap.get("g4c_rot_6m"),
            "clean_sectors_count": tf_snap.get("clean_sectors_count"),
            "g4c_eligible_count": tf_snap.get("g4c_eligible_count"),
            "tf_eligible_count": tf_snap.get("eligible_count"),
        },
        "v3_lean_market_state": v3l_snap.get("market_state") or {},
        "v3_cycle_book_throttle": {
            "regime": (v3c_snap.get("market_state") or {}).get("regime"),
            "throttle_pct": (v3c_snap.get("market_state") or {}).get("throttle_pct"),
            "active_sectors": v3c_snap.get("active_sectors") or [],
        },
        "market_mood": mood_latest,
        "sector_pulse_summary": {
            "top5_sectors": top5_list or tf_snap.get("top5_sectors") or [],
            "start_v3_sectors": start_list,
            "hard_exit_count": len(hard_exit_list),
            "hard_exit_sectors": hard_exit_list[:20],
        },
    })


# ===================================================================== TOOL 4
def get_model_books(book: str = "all", *, root: str = ".") -> dict:
    """Return live NAV, holdings, queues, and top-ranked candidates for frozen forward model books."""
    b = str(book or "all").strip().lower()
    tf_snap = _load_json_cached(os.path.join(root, "data", "tf_max_alpha_snapshot.json")) or {}
    v3l_snap = _load_json_cached(os.path.join(root, "data", "v3_lean_snapshot.json")) or {}
    v3c_snap = _load_json_cached(os.path.join(root, "data", "v3_cycle_snapshot.json")) or {}
    dna_snap = _load_json_cached(os.path.join(root, "data", "dna3_portfolio_snapshot.json")) or {}

    out: Dict[str, Any] = {}
    if b in ("all", "g4c", "g4c_shielded"):
        out["g4c_shielded"] = {
            "as_of": tf_snap.get("as_of"),
            "rule_hash": tf_snap.get("g4c_rule_hash"),
            "nav": tf_snap.get("g4c_nav"),
            "return_pct": tf_snap.get("g4c_return_pct"),
            "equity_pct": tf_snap.get("g4c_equity_pct"),
            "cash_pct": tf_snap.get("g4c_cash_pct"),
            "throttle_pct": tf_snap.get("g4c_throttle_pct"),
            "regime": tf_snap.get("g4c_regime"),
            "eligible_count": tf_snap.get("g4c_eligible_count"),
            "holdings": tf_snap.get("g4c_holdings") or [],
            "action_queue": tf_snap.get("g4c_action_queue") or [],
            "top_15": (tf_snap.get("g4c_top_ranked") or [])[:15],
        }
    if b in ("all", "tf", "tf_max_alpha"):
        out["tf_max_alpha"] = {
            "as_of": tf_snap.get("as_of"),
            "rule_hash": tf_snap.get("rule_hash"),
            "nav": tf_snap.get("tf_nav"),
            "return_pct": tf_snap.get("tf_return_pct"),
            "equity_pct": tf_snap.get("equity_pct"),
            "cash_pct": tf_snap.get("cash_pct"),
            "eligible_count": tf_snap.get("eligible_count"),
            "dual_allocation": tf_snap.get("dual_allocation"),
            "holdings": tf_snap.get("holdings") or [],
            "action_queue": tf_snap.get("action_queue") or [],
            "top_15": (tf_snap.get("top_ranked") or [])[:15],
        }
    if b in ("all", "v3_lean", "v3l"):
        out["v3_lean"] = {
            "as_of": v3l_snap.get("as_of"),
            "rule_hash": v3l_snap.get("rule_hash"),
            "nav": v3l_snap.get("v3b_nav"),
            "return_pct": v3l_snap.get("v3b_return_pct"),
            "equity_pct": v3l_snap.get("equity_pct"),
            "cash_pct": v3l_snap.get("cash_pct"),
            "holdings_count": v3l_snap.get("holdings_count"),
            "holdings": (v3l_snap.get("holdings") or [])[:20],
            "action_queue": v3l_snap.get("action_queue") or [],
        }
    if b in ("all", "v3_cycle", "v3c"):
        out["v3_cycle"] = {
            "as_of": v3c_snap.get("as_of"),
            "rule_hash": v3c_snap.get("rule_hash"),
            "nav": v3c_snap.get("nav"),
            "return_pct": v3c_snap.get("return_pct"),
            "equity_pct": v3c_snap.get("equity_pct"),
            "cash_pct": v3c_snap.get("cash_pct"),
            "active_sectors": v3c_snap.get("active_sectors") or [],
            "holdings": (v3c_snap.get("holdings") or [])[:20],
        }
    if b in ("all", "optcomp", "optcomp_v22", "dna3"):
        raw_h = dna_snap.get("holdings") or []
        if isinstance(raw_h, dict):
            dna_holds = [{"symbol": _norm_sym(k), **(v if isinstance(v, dict) else {"value": v})} for k, v in raw_h.items()]
        else:
            dna_holds = list(raw_h)
        out["optcomp_v22"] = {
            "as_of": dna_snap.get("date") or dna_snap.get("as_of"),
            "nav": dna_snap.get("equity") or dna_snap.get("portfolio_value"),
            "return_pct": dna_snap.get("return_pct"),
            "regime": dna_snap.get("regime"),
            "holdings_count": len(dna_holds),
            "holdings": dna_holds[:20],
        }
    return _sanitize(out)


# ===================================================================== TOOL 5
def get_sub_industry_cycle(
    industry: Optional[str] = None,
    state: Optional[str] = None,
    top_n: int = 20,
    *,
    root: str = ".",
) -> dict:
    """Query V3_A Clean56 sub-industry cycle states, EW4 leadership ranks, and leading stocks in a sector."""
    cp_df = _load_csv_cached(os.path.join(root, "data", "sub_industry_cycle_pulse.csv"))
    if cp_df.empty:
        return {"error": "Sub-industry cycle pulse CSV not available."}

    work = cp_df.copy()
    if state:
        st_u = str(state).strip().upper()
        if st_u == "CLEAN":
            work = work[work["v3_state"].isin(["CLEAN_STAGE2", "START_v3"])]
        else:
            work = work[work["v3_state"].astype(str).str.upper() == st_u]
    if industry:
        q = str(industry).strip().lower()
        work = work[work["industry"].astype(str).str.lower().str.contains(q, regex=False)]

    work = work.sort_values(["v3_rank", "v3_ew4_score"], ascending=[True, False], na_position="last")
    lim = max(1, min(int(top_n or 20), 60))
    cols = [c for c in ("v3_rank", "industry", "v3_state", "v3_tier_label", "n_liq", "b50", "b200", "dist_dma200", "rs_63", "comp_rs", "signed_dacc", "v3_ew4_score", "v3_crash_shield") if c in work.columns]
    sectors = work[cols].head(lim).to_dict("records")

    leaders = []
    if industry and sectors:
        df, _ = _enriched_universe(root=root)
        if not df.empty:
            matched_inds = {s["industry"] for s in sectors}
            sub = df[df["_industry"].isin(matched_inds) & (df["_med_turn_cr"].fillna(0) >= 2.0)].copy()
            sub = sub.sort_values(["_g4c_elig_now", "rs_3m"], ascending=[False, False], na_position="last")
            leaders = [_row_summary(sub.iloc[i]) for i in range(min(len(sub), 12))]

    return _sanitize({
        "as_of": cp_df["as_of"].dropna().iloc[0] if "as_of" in cp_df.columns and cp_df["as_of"].notna().any() else "",
        "matched_sectors": len(work),
        "sectors": sectors,
        "sector_leaders": leaders,
    })


# ===================================================================== TOOL 6
def get_scans_and_breakouts(
    scan_type: str = "all",
    max_sessions_ago: int = 10,
    limit: int = 15,
    *,
    root: str = ".",
) -> dict:
    """Return latest Breakout Log hits, Multi-Engine Consensus (Agreement), Earnings Inflection, and SIMBA VCP setups."""
    st_q = str(scan_type or "all").strip().lower()
    lim = max(1, min(int(limit or 15), 35))
    out: Dict[str, Any] = {}

    if st_q in ("all", "breakouts", "breakout"):
        bo = _load_csv_cached(os.path.join(root, "data", "breakout_log.csv"))
        if not bo.empty:
            if "sessions_since" in bo.columns:
                bo = bo[pd.to_numeric(bo["sessions_since"], errors="coerce").fillna(999) <= int(max_sessions_ago)]
            bo = bo.sort_values(["breakout_date", "vol_x"], ascending=[False, False], na_position="last")
            cols = [c for c in ("breakout_date", "ticker", "name", "kind", "vol_x", "gate1", "held", "size_tier", "signal_price", "current_price", "return_pct", "sessions_since") if c in bo.columns]
            out["breakouts"] = bo[cols].head(lim).to_dict("records")

    if st_q in ("all", "consensus", "agreement"):
        cs = _load_csv_cached(os.path.join(root, "data", "consensus_log.csv"))
        if not cs.empty:
            if "active" in cs.columns:
                cs = cs[cs["active"].astype(str).str.lower().isin(["true", "1"])]
            cs = cs.sort_values(["votes", "simba_score"], ascending=[False, False], na_position="last")
            cols = [c for c in ("ticker", "name", "votes", "max_votes", "simba_grade", "simba_score", "signal_price", "current_price", "return_pct", "excess_pct") if c in cs.columns]
            out["consensus_agreement"] = cs[cols].head(lim).to_dict("records")

    if st_q in ("all", "earnings_inflection", "ei"):
        ei_res = screen_stocks(stage=2, earnings_inflection=True, min_turn_cr=5.0, limit=lim, root=root)
        out["earnings_inflection"] = ei_res.get("results", [])

    if st_q in ("all", "simba", "vcp"):
        vcp_res = screen_stocks(stage=2, setup="vcp_dryup", min_turn_cr=5.0, limit=lim, root=root)
        out["simba_vcp_dryup"] = vcp_res.get("results", [])

    return _sanitize(out)


# ===================================================================== TOOL 7
def audit_portfolio(symbols: Any, *, root: str = ".") -> dict:
    """Audit any list of NSE stock symbols (e.g. from Kite MCP or Dhan) against Stage-2, 50/200-DMA, EI, V3-Cycle, and G4c."""
    if isinstance(symbols, str):
        raw_list = [s.strip() for s in symbols.replace("\n", ",").split(",") if s.strip()]
    elif isinstance(symbols, (list, tuple)):
        raw_list = [str(s).strip() for s in symbols if str(s).strip()]
    else:
        return {"error": "Pass symbols as a list of NSE tickers or comma-separated string."}

    clean_syms = list(dict.fromkeys(_norm_sym(s) for s in raw_list if _norm_sym(s)))
    if not clean_syms:
        return {"error": "No valid stock symbols provided."}

    df, as_of = _enriched_universe(root=root)
    if df.empty:
        return {"error": "Market master cache not available."}

    idx = df.set_index("_sym", drop=False)
    rows = []
    missing = []
    counts = {"stage2": 0, "hard_exit_sector": 0, "ei_pass": 0, "g4c_eligible": 0, "below_200dma": 0}

    for sym in clean_syms:
        if sym not in idx.index:
            missing.append(sym)
            continue
        r = idx.loc[sym]
        if isinstance(r, pd.DataFrame):
            r = r.iloc[0]
        st = int(r["_stage"])
        v3s = str(r["_v3_state"])
        d200 = float(r["_dist_200dma"]) if pd.notna(r["_dist_200dma"]) else np.nan
        ei_ok = bool(r["_ei_pass"])
        g4_ok = bool(r["_g4c_elig_now"])

        if st == 2:
            counts["stage2"] += 1
        if v3s == "HARD_EXIT":
            counts["hard_exit_sector"] += 1
        if ei_ok:
            counts["ei_pass"] += 1
        if g4_ok:
            counts["g4c_eligible"] += 1
        if np.isfinite(d200) and d200 < 0:
            counts["below_200dma"] += 1

        if g4_ok:
            grade = "STRONG_HOLD (G4c Clean)"
        elif st == 2 and v3s in ("CLEAN_STAGE2", "START_v3"):
            grade = "HOLD_CLEAN_STAGE2"
        elif st == 2 and v3s == "HARD_EXIT":
            grade = "SECTOR_WARN (HARD_EXIT)"
        elif st in (1, 3):
            grade = "WATCH_CHOPPY"
        else:
            grade = "BREAKDOWN_RISK (Stage 4)"

        item = _row_summary(r)
        item["audit_grade"] = grade
        rows.append(item)

    return _sanitize({
        "as_of": as_of,
        "audited_count": len(rows),
        "not_in_equity_master": missing,
        "portfolio_health_summary": counts,
        "holdings_audit": rows,
    })


# ===================================================================== TOOL 8
def get_journal_insights(*, root: str = ".") -> dict:
    """Summarize closed-trade journal metrics (win rate, avg win/loss, expectancy) if journal files exist."""
    candidates = [
        os.path.join(root, "data", "trade_journal.csv"),
        os.path.join(root, "data", "journal_trades.csv"),
        os.path.join(root, "data", "user_trades.csv"),
    ]
    for p in candidates:
        df = _load_csv_cached(p)
        if not df.empty:
            pnl_col = next((c for c in ("pnl_pct", "return_pct", "ret_pct") if c in df.columns), None)
            if pnl_col:
                vals = pd.to_numeric(df[pnl_col], errors="coerce").dropna()
                if len(vals):
                    wins = vals[vals > 0]
                    losses = vals[vals <= 0]
                    return _sanitize({
                        "source": os.path.basename(p),
                        "closed_trades": int(len(vals)),
                        "win_rate_pct": float((vals > 0).mean() * 100.0),
                        "avg_win_pct": float(wins.mean()) if len(wins) else 0.0,
                        "avg_loss_pct": float(losses.mean()) if len(losses) else 0.0,
                        "expectancy_pct": float(vals.mean()),
                        "median_pct": float(vals.median()),
                    })
    return {
        "status": "no_local_closed_journal_csv",
        "note": "No closed trade journal CSV found in data/. Import or close trades in Portfolio Manager -> Journal first.",
    }


# ===================================================================== OPENAI TOOL SCHEMA & DISPATCHER
OPENAI_TOOLS_SCHEMA: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "screen_stocks",
            "description": (
                "Screen the full NSE dashboard universe using exact deterministic filters: Weinstein Stage (1-4), "
                "Earnings Inflection (PIT annual S10/P16/R12 + PAT>=Sales + Forensics), model book eligibility "
                "(G4C / TF / V3_LEAN), chart setups ('50dma_bounce', 'near_breakout', 'fresh_breakout', 'vcp_dryup', "
                "'breakout_or_50dma_bounce'), exact % distance to 50-DMA / 200-DMA / 52W high, V3-Cycle sector state "
                "('CLEAN', 'TOP5', 'START_v3', 'HARD_EXIT'), sub-industry, liquidity, RS, and growth floors."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "stage": {"type": "integer", "enum": [1, 2, 3, 4], "description": "Weinstein stage (2 = uptrend above 200-DMA with 50>200)."},
                    "earnings_inflection": {"type": "boolean", "description": "Require passing PIT Earnings Inflection + Forensics gate."},
                    "min_ei_grade": {"type": "string", "enum": ["A+", "A", "B"], "description": "Minimum Earnings Inflection grade."},
                    "book_eligible": {"type": "string", "enum": ["G4C", "TF", "V3_LEAN", "ANY"], "description": "Require passing frozen model book gate."},
                    "setup": {
                        "type": "string",
                        "enum": ["50dma_bounce", "near_breakout", "fresh_breakout", "vcp_dryup", "breakout_or_50dma_bounce"],
                        "description": "High-signal chart entry trigger.",
                    },
                    "dist_50dma_min": {"type": "number", "description": "Minimum % distance from 50-DMA (e.g. -2.5)."},
                    "dist_50dma_max": {"type": "number", "description": "Maximum % distance from 50-DMA (e.g. 4.0 for bouncing near 50-DMA)."},
                    "dist_200dma_min": {"type": "number", "description": "Minimum % distance above 200-DMA."},
                    "dist_200dma_max": {"type": "number", "description": "Maximum % distance from 200-DMA."},
                    "max_dist_52wh_pct": {"type": "number", "description": "Maximum % below 52-week high (e.g. 8.0 means within 8% of 52W high)."},
                    "sector_state": {"type": "string", "enum": ["CLEAN", "TOP5", "START_v3", "HARD_EXIT"], "description": "V3-Cycle sub-industry state filter."},
                    "industry": {"type": "string", "description": "Sub-industry name substring (e.g. 'Pharma', 'Auto', 'Capital Markets')."},
                    "min_turn_cr": {"type": "number", "description": "Minimum 20d median daily turnover in Rs Crores (default 5.0)."},
                    "min_rs_3m": {"type": "number", "description": "Minimum 3-month relative strength vs Nifty."},
                    "min_sales_yoy": {"type": "number", "description": "Minimum Sales YoY %."},
                    "min_pat_yoy": {"type": "number", "description": "Minimum PAT YoY %."},
                    "min_roce": {"type": "number", "description": "Minimum ROCE %."},
                    "sort_by": {"type": "string", "enum": ["composite", "dist_50dma", "dist_52wh", "rs_3m", "pat_yoy", "overall", "turn_cr"]},
                    "limit": {"type": "integer", "description": "Max rows to return (1-40, default 15)."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_stock_dossier",
            "description": "Get complete cross-engine telemetry for one NSE stock (technicals/MAs/stage/SIMBA, PIT fundamentals, valuation, V3-Cycle sector, model book ranks, recent breakouts).",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "NSE trading symbol, e.g. LAURUSLABS, MCX, ACUTAAS, MANORAMA."},
                },
                "required": ["symbol"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_market_regime",
            "description": "Get unified live macro regime: Dual-MaxAlpha breadth (b200 & V3-Lean/TF split), G4c V3-Cycle Continuous Throttle & rot_6m, V3-Lean India VIX, Market Mood, Top-5 & HARD_EXIT sectors.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_model_books",
            "description": "Inspect live NAV, holdings, action queues, and top-15 candidates for frozen model portfolios (g4c, tf_max_alpha, v3_lean, v3_cycle, optcomp_v22, or all).",
            "parameters": {
                "type": "object",
                "properties": {
                    "book": {"type": "string", "enum": ["all", "g4c", "tf_max_alpha", "v3_lean", "v3_cycle", "optcomp_v22"]},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_sub_industry_cycle",
            "description": "Inspect V3_A Clean56 sub-industry cycle states (CLEAN_STAGE2, START_v3, SOFT_TRIM_50%, HARD_EXIT), breadth, RS, EW4 rank, and top stocks in a chosen industry.",
            "parameters": {
                "type": "object",
                "properties": {
                    "industry": {"type": "string", "description": "Optional sub-industry filter substring."},
                    "state": {"type": "string", "enum": ["CLEAN", "CLEAN_STAGE2", "START_v3", "SOFT_TRIM_50%", "HARD_EXIT"]},
                    "top_n": {"type": "integer", "description": "Max sectors to return (default 20)."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_scans_and_breakouts",
            "description": "Fetch latest Breakout Log hits (52W high / ATH / Squeeze), Consensus Agreement hits, Earnings Inflection leaders, and SIMBA VCP/Dryup setups.",
            "parameters": {
                "type": "object",
                "properties": {
                    "scan_type": {"type": "string", "enum": ["all", "breakouts", "consensus", "earnings_inflection", "simba"]},
                    "max_sessions_ago": {"type": "integer", "description": "Max trading sessions since breakout (default 10)."},
                    "limit": {"type": "integer", "description": "Max rows per scan (default 15)."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "audit_portfolio",
            "description": "Audit a list of stock symbols (e.g. user holdings from Kite/Dhan) against Stage-2, 50/200-DMA, Earnings Inflection, V3-Cycle sector state (HARD_EXIT warnings), and G4c eligibility.",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbols": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of NSE stock symbols to audit.",
                    },
                },
                "required": ["symbols"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_journal_insights",
            "description": "Summarize closed trade journal performance (win rate, avg win/loss, expectancy) if local journal data exists.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]

_DISPATCH_MAP = {
    "screen_stocks": screen_stocks,
    "get_stock_dossier": get_stock_dossier,
    "get_market_regime": get_market_regime,
    "get_model_books": get_model_books,
    "get_sub_industry_cycle": get_sub_industry_cycle,
    "get_scans_and_breakouts": get_scans_and_breakouts,
    "audit_portfolio": audit_portfolio,
    "get_journal_insights": get_journal_insights,
}


def dispatch_tool(name: str, arguments: Optional[Dict[str, Any]] = None, *, root: str = ".") -> dict:
    """Execute a registered read-only dashboard tool by name with strict argument filtering."""
    fn = _DISPATCH_MAP.get(str(name or "").strip())
    if fn is None:
        return {"error": f"Unknown tool '{name}'. Available: {sorted(_DISPATCH_MAP.keys())}"}
    args = dict(arguments or {})
    import inspect
    valid_params = set(inspect.signature(fn).parameters.keys()) - {"root"}
    filtered = {k: v for k, v in args.items() if k in valid_params and v is not None}
    try:
        return fn(**filtered, root=root)
    except Exception as exc:
        return {"error": f"Tool '{name}' failed: {type(exc).__name__}: {exc}"}
