"""
Valuation v5.0 Radar & Techno-Funda Sweet Spot Screener Engine (`utils/valuation_radar.py`).
=============================================================================================
Pure-Python engine (zero Streamlit) powering:
  - Tab 2: `🤝 Techno-Funda Sweet Spot` (Interactive Technical x Valuation v5 Marriage Screener)
  - Tab 5: `💎 Valuation Radar` (1,288-Stock Damodaran + Capital-Cycle Valuation Screener)
"""
from __future__ import annotations

import os
from typing import Iterable, Optional

import numpy as np
import pandas as pd


VAL_PRESETS = [
    ("clean_buys", "🟢 Clean BUYs & Strong BUYs (Zero Traps)",
     "Valuation v5 BUY / STRONG BUY / ACCUMULATE passing all sanity gates with ZERO Value-Trap Guardrails."),
    ("early_turnarounds", "🌅 Early Turnarounds (Wait Stage-2)",
     "Cheap businesses in depressed sectors where PIT sales/PAT are accelerating AND FII+DII are actively accumulating."),
    ("expectations_gap", "🎯 Biggest Expectations Gap (Low Priced-In Growth)",
     "Market is pricing in far lower 5Y growth/ROE than the business is actually delivering (Gap ≥ +8pp, Zero Traps)."),
    ("blocked_traps", "🚨 Value Traps Blocked by Guardrails",
     "Stocks that look optically cheap on old multiples but tripped HARD_EXIT, Capital Glut, Earnings Crack, or Retail Crowding."),
    ("all_valued", "📊 All Valued NSE Stocks",
     "Full Valuation v5.0 universe across all 4 native tracks (BFSI P/B, EV/EBITDA+CWIP, Compounder, Cyclical)."),
]

TF_PRESETS = [
    ("double_green", "💎 Double-Green Compounders (Chart + Value + Healthy Sector)",
     "Stage-2 Breakout / Tight Coil / Bull-Dip Pullback + Valuation v5 BUY/ACCUMULATE (or Exp Gap ≥ +5pp) + Zero Traps + Healthy Sector."),
    ("momentum_rich", "🚀 High-Growth Momentum (Rich Valuation — Trail Strictly)",
     "Strong Stage-2 Breakout / Tight Coil + PIT Earnings/Growth leader, trading at Rich Valuation (REDUCE/SELL) — ride trend, honor Swing Stop."),
    ("cheap_turnaround", "🌅 Cheap Turnarounds Waiting for Chart",
     "Valuation v5 BUY / Early Turnaround with FII+DII adding, currently in Stage-1 or Sleeping Sector — set 50D/200D reclaim alert."),
    ("danger_zone", "🚨 Danger Zone (Broken Chart OR Value Trap)",
     "Stocks with active Exit Watch / VETO / Climax OR Value-Trap Guardrail — review holdings & tighten risk."),
    ("full_matrix", "🌐 Full Technical × Valuation Matrix (All Stocks)",
     "Complete filterable Technicals × Valuation v5 table (upgraded classic view with Tracks, Expectations Gap & Traps)."),
]

TRACK_LABELS = {
    "BFSI_EXCESS_RETURN": "🏦 BFSI P/B",
    "CAPEX_EV_EBITDA": "🏭 EV/EBITDA + CWIP",
    "COMPOUNDER_2STAGE": "💎 Compounder",
    "CYCLICAL_MIDCYCLE": "⚙️ Mid-Cycle",
}


def _clean_rating_disp(r: pd.Series) -> str:
    rat = str(r.get("rating") or "").strip()
    if not rat or rat == "nan":
        return "—"
    if rat.startswith("UNRATED"):
        return "⚪ UNRATED"
    if rat.startswith("EARLY TURNAROUND"):
        return "🌅 TURNAROUND"
    if rat.startswith("HOLD (Trap:"):
        return "⚠️ HOLD (Trap)"
    if rat.startswith("STRONG BUY"):
        return "🟢🟢 STRONG BUY"
    if rat.startswith("BUY"):
        return "🟢 BUY"
    if rat.startswith("ACCUMULATE"):
        return "🟩 ACCUMULATE"
    if rat.startswith("HOLD"):
        return "⚪ HOLD"
    if rat.startswith("REDUCE"):
        return "🟧 REDUCE"
    if rat.startswith("STRONG SELL"):
        return "🔴🔴 STRONG SELL"
    if rat.startswith("SELL"):
        return "🔴 SELL"
    return rat


def load_valuation_universe(
    df_screen: Optional[pd.DataFrame] = None,
    *,
    root: str = ".",
    my_tickers: Optional[Iterable[str]] = None,
) -> pd.DataFrame:
    """Load enriched Valuation v5 snapshot joined with live CMP, sector, technical posture, and My Book flag."""
    snap_path = os.path.join(root, "data", "valuation_snapshot.csv")
    if not os.path.exists(snap_path):
        return pd.DataFrame()
    val = pd.read_csv(snap_path)
    ok = val[val["status"] == "OK"].copy()
    if ok.empty:
        return pd.DataFrame()

    ok["sym"] = ok["ticker"].astype(str).str.replace(".NS", "", regex=False).str.upper().str.strip()
    ok = ok.drop_duplicates(subset=["sym"], keep="last")

    # Join name / sector / live technical posture from df_screen (optional)
    if df_screen is not None and not df_screen.empty and "ticker" in df_screen.columns:
        sc = df_screen.copy()
        sc["sym"] = sc["ticker"].astype(str).str.replace(".NS", "", regex=False).str.upper().str.strip()
        sc = sc.drop_duplicates(subset=["sym"], keep="last").set_index("sym")
        join_cols = [c for c in ("name", "sector", "sector_granular", "price", "fx_action", "fx_state",
                                 "fx_rsi", "dist_50dma", "dist_200dma", "rs_3m") if c in sc.columns]
        ok = ok.set_index("sym").join(sc[join_cols], how="left", rsuffix="_live").reset_index()

    # Fallback name/sector from fundamentals_cache.csv
    fc_path = os.path.join(root, "data", "fundamentals_cache.csv")
    if os.path.exists(fc_path):
        try:
            fc = pd.read_csv(fc_path)
            fc["sym"] = fc["ticker"].astype(str).str.replace(".NS", "", regex=False).str.upper().str.strip()
            fc = fc.drop_duplicates(subset=["sym"], keep="last").set_index("sym")
            for col in ("name", "sector", "sector_granular"):
                if col in fc.columns:
                    if col not in ok.columns:
                        ok[col] = ok["sym"].map(fc[col])
                    else:
                        ok[col] = ok[col].fillna(ok["sym"].map(fc[col]))
        except Exception:
            pass

    my_set = {str(x).replace(".NS", "").replace(".BO", "").upper().strip() for x in (my_tickers or []) if x}
    ok["is_mine"] = ok["sym"].isin(my_set)
    ok["Symbol"] = np.where(ok["is_mine"], "⭐ " + ok["sym"], ok["sym"])
    ok["Company"] = ok.get("name", pd.Series("", index=ok.index)).fillna(ok["sym"]).astype(str).str.slice(0, 28)
    ok["Sub-Industry"] = ok.get("sector_granular", pd.Series("", index=ok.index)).fillna("—").astype(str)
    ok["Track"] = ok.get("track", pd.Series("", index=ok.index)).map(TRACK_LABELS).fillna(ok.get("identity", ""))
    ok["Verdict"] = ok.apply(_clean_rating_disp, axis=1)
    ok["CMP ₹"] = pd.to_numeric(ok.get("price_live", ok.get("price")), errors="coerce").fillna(pd.to_numeric(ok.get("price"), errors="coerce"))
    ok["Bear ₹"] = pd.to_numeric(ok.get("p10"), errors="coerce")
    ok["Fair (P50) ₹"] = pd.to_numeric(ok.get("p50"), errors="coerce")
    ok["Bull ₹"] = pd.to_numeric(ok.get("p90"), errors="coerce")
    ok["Upside to P50 %"] = np.where(ok["CMP ₹"] > 0, (ok["Fair (P50) ₹"] / ok["CMP ₹"] - 1.0) * 100.0, np.nan)
    ok["Implied g/ROE %"] = pd.to_numeric(ok.get("implied_metric"), errors="coerce")
    ok["Delivered %"] = pd.to_numeric(ok.get("delivered_metric"), errors="coerce")
    ok["Exp Gap (pp)"] = pd.to_numeric(ok.get("expectations_gap_pp"), errors="coerce")
    ok["Zero-Rerate %"] = pd.to_numeric(ok.get("cf_upside_pct"), errors="coerce")
    ok["ROIC %"] = pd.to_numeric(ok.get("roic_op"), errors="coerce")
    ok["WACC %"] = pd.to_numeric(ok.get("wacc"), errors="coerce")
    ok["CMP Pct"] = pd.to_numeric(ok.get("cmp_pct"), errors="coerce")
    ok["Sector Weather"] = ok.get("v3_state", pd.Series("", index=ok.index)).fillna("—").astype(str)
    ok["Cap Cycle"] = ok.get("cap_cycle_state", pd.Series("NEUTRAL", index=ok.index)).fillna("NEUTRAL").astype(str)
    ok["Traps"] = ok.get("trap_flags", pd.Series("", index=ok.index)).fillna("").astype(str)
    ok["Tailwinds"] = ok.get("rerate_flags", pd.Series("", index=ok.index)).fillna("").astype(str)
    ok["Chart Action"] = ok.get("fx_action", pd.Series("—", index=ok.index)).fillna("—").astype(str)
    ok["has_trap"] = ok["Traps"].str.len() > 0
    ok["is_early_turn"] = ok["early_turnaround"].map(lambda x: str(x).strip().lower() == "true") if "early_turnaround" in ok.columns else False
    ok["gates_ok_b"] = ok["gates_ok"].map(lambda x: str(x).strip().lower() == "true") if "gates_ok" in ok.columns else False
    return ok


def filter_valuation_preset(df_val: pd.DataFrame, preset_id: str, *, only_mine: bool = False) -> pd.DataFrame:
    """Apply one of the 5 Valuation Radar presets with clean ranking."""
    if df_val.empty:
        return df_val
    v = df_val.copy()
    if only_mine:
        v = v[v["is_mine"]]
    if preset_id == "clean_buys":
        v = v[
            v["gates_ok_b"]
            & (~v["has_trap"])
            & (~v["is_early_turn"])
            & v["Verdict"].isin(["🟢🟢 STRONG BUY", "🟢 BUY", "🟩 ACCUMULATE"])
        ].sort_values(["CMP Pct", "Exp Gap (pp)"], ascending=[True, False])
    elif preset_id == "early_turnarounds":
        v = v[v["is_early_turn"] | (v["Tailwinds"].str.contains("EARLY_TURNAROUND", na=False))].sort_values(
            ["Exp Gap (pp)", "CMP Pct"], ascending=[False, True]
        )
    elif preset_id == "expectations_gap":
        v = v[
            v["gates_ok_b"]
            & (~v["has_trap"])
            & (v["Exp Gap (pp)"] >= 8.0)
            & (v["Sector Weather"] != "HARD_EXIT")
        ].sort_values("Exp Gap (pp)", ascending=False)
    elif preset_id == "blocked_traps":
        v = v[v["has_trap"]].sort_values(["is_mine", "CMP Pct"], ascending=[False, True])
    else:
        v = v.sort_values(["gates_ok_b", "CMP Pct"], ascending=[False, True])
    return v.reset_index(drop=True)
