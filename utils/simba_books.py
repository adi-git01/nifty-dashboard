"""
SIMBA Side-by-Side 15-Stock Shadow Model Portfolios (`utils/simba_books.py`)
============================================================================
Tracks two equal-weight 15-stock shadow portfolios side by side vs Nifty 50:
  - `v1_classic`     : Classic SIMBA (G1-G7 Ghoomega, G7 <=25% ext cap, stop <=15%,
                       dist_days >=4 caution, classic technical score)
  - `v2_backtested`  : Empirically Backtested SIMBA v2 (G-Core G2-G6, NO G1/G7,
                       MTF RSI 3/3 weighted, VCP+Stage-2+MTF3 bonus, VCP+Stage-4 trap
                       blocked, Caution v2 ignoring dist_days>=4)

Identical execution assumptions across BOTH books (apples-to-apples):
  - Initial capital  : Rs 10,00,000 each
  - Max slots        : 15 equal-weight slots (6.67% target per slot; unused slots = 0% cash)
  - Transaction cost : 20 bps per side (0.40% round-trip)
  - Rebalance cadence: Every 10 trading sessions (bi-weekly)
  - Hold rank buffer : Keep existing holdings while eligible & ranked <= 25

Persisted state (tracked in git, refreshed daily by `scripts/eod_pipeline.py`):
  - `data/simba_books_snapshot.json`
  - `data/simba_books_equity_curve.csv`
  - `data/simba_books_trade_log.csv`
"""
from __future__ import annotations

import glob
import json
import math
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from utils import simba

MAX_SLOTS = 15
HOLD_RANK_BUF = 25
INIT_CAP = 1_000_000.0
COST_SIDE = 0.0020          # 20 bps each side = 0.40% round-trip
REBALANCE_SESSIONS = 10     # bi-weekly

SNAP_REL = os.path.join("data", "simba_books_snapshot.json")
CURVE_REL = os.path.join("data", "simba_books_equity_curve.csv")
TRADES_REL = os.path.join("data", "simba_books_trade_log.csv")


def _clean_sym(s: Any) -> str:
    return str(s or "").strip().upper().replace(".NS", "").replace(".BO", "")


def _f(v: Any) -> float:
    try:
        x = float(v)
        return x if math.isfinite(x) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def _b(v: Any) -> bool:
    if v is None:
        return False
    try:
        return False if pd.isna(v) else bool(v)
    except Exception:
        return bool(v)


def _compute_metrics(nav_s: pd.Series, dates: pd.Series, bench_s: Optional[pd.Series] = None) -> Dict[str, Any]:
    s = pd.to_numeric(nav_s, errors="coerce").dropna()
    if len(s) < 2:
        return {
            "nav": float(s.iloc[-1]) if len(s) else INIT_CAP,
            "return_pct": 0.0, "cagr_pct": 0.0, "max_dd_pct": 0.0,
            "sharpe": 0.0, "win_rate_pct": 0.0, "alpha_vs_nifty_pp": 0.0,
        }
    dt = pd.to_datetime(dates.loc[s.index])
    years = max((dt.iloc[-1] - dt.iloc[0]).days / 365.25, 1.0 / 252.0)
    ret_pct = (float(s.iloc[-1]) / float(s.iloc[0]) - 1.0) * 100.0
    cagr = ((float(s.iloc[-1]) / float(s.iloc[0])) ** (1.0 / years) - 1.0) * 100.0
    dd = (s / s.cummax() - 1.0) * 100.0
    max_dd = float(dd.min())
    rets = s.pct_change().dropna()
    # Infer periods per year dynamically from median calendar spacing
    med_days = max(float(dt.diff().dt.days.dropna().median() or 14.0), 1.0)
    ann_fac = 365.25 / med_days
    sharpe = (float(rets.mean()) / float(rets.std()) * math.sqrt(ann_fac)) if (len(rets) >= 3 and rets.std() > 0) else 0.0
    win_rate = float((rets > 0).mean() * 100.0) if len(rets) else 0.0
    alpha = 0.0
    if bench_s is not None:
        b = pd.to_numeric(bench_s.loc[s.index], errors="coerce").dropna()
        if len(b) >= 2 and float(b.iloc[0]) > 0:
            b_ret = (float(b.iloc[-1]) / float(b.iloc[0]) - 1.0) * 100.0
            alpha = ret_pct - b_ret
    return {
        "nav": round(float(s.iloc[-1]), 2),
        "return_pct": round(ret_pct, 2),
        "cagr_pct": round(cagr, 2),
        "max_dd_pct": round(max_dd, 2),
        "sharpe": round(sharpe, 2),
        "win_rate_pct": round(win_rate, 1),
        "alpha_vs_nifty_pp": round(alpha, 2),
    }


def _annual_returns(curve: pd.DataFrame) -> List[Dict[str, Any]]:
    if curve is None or curve.empty:
        return []
    c = curve.copy()
    c["date"] = pd.to_datetime(c["date"])
    c["year"] = c["date"].dt.year
    c = c.sort_values("date")
    rows = []
    prev_v1 = prev_v2 = prev_nf = None
    for yr, grp in c.groupby("year"):
        e1 = float(grp["v1_nav"].iloc[-1])
        e2 = float(grp["v2_nav"].iloc[-1])
        en = float(grp["nifty_nav"].iloc[-1])
        b1 = prev_v1 if prev_v1 is not None else float(grp["v1_nav"].iloc[0])
        b2 = prev_v2 if prev_v2 is not None else float(grp["v2_nav"].iloc[0])
        bn = prev_nf if prev_nf is not None else float(grp["nifty_nav"].iloc[0])
        r1 = (e1 / b1 - 1.0) * 100.0 if b1 > 0 else 0.0
        r2 = (e2 / b2 - 1.0) * 100.0 if b2 > 0 else 0.0
        rn = (en / bn - 1.0) * 100.0 if bn > 0 else 0.0
        rows.append({
            "year": int(yr),
            "v1_pct": round(r1, 2),
            "v2_pct": round(r2, 2),
            "nifty_pct": round(rn, 2),
            "v2_minus_v1_pp": round(r2 - r1, 2),
            "v2_minus_nifty_pp": round(r2 - rn, 2),
        })
        prev_v1, prev_v2, prev_nf = e1, e2, en
    return rows


# ------------------------------------------------------------------ Candidate Scorers
def score_candidates_from_panel_day(day: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return (v1_ranked, v2_ranked) eligible candidate DataFrames for one panel date."""
    d = day.copy()
    d["sym"] = d["sym"].astype(str).str.upper()
    px = pd.to_numeric(d["px"], errors="coerce")
    d = d[px.notna() & (px >= 20.0)].copy()
    if d.empty:
        return pd.DataFrame(), pd.DataFrame()

    # Shared arrays
    ghoo = d["ghoo"].fillna(0).astype(int) == 1
    g_since = pd.to_numeric(d["g_since"], errors="coerce")
    g_core = d["g_core"].fillna(0).astype(int) == 1
    stage = pd.to_numeric(d["sb_stage"], errors="coerce").fillna(0).astype(int)
    mtf = pd.to_numeric(d["mtf"], errors="coerce").fillna(0).astype(int)
    vcp = d["vcp"].fillna(0).astype(int) == 1
    dry_up = d["dry_up"].fillna(0).astype(int) == 1
    mrs = pd.to_numeric(d["mrs"], errors="coerce")
    mrs_cross = d["mrs_cross"].fillna(0).astype(int) == 1
    m_since = pd.to_numeric(d["m_since"], errors="coerce")
    ext150 = pd.to_numeric(d["ext150"], errors="coerce")
    ext_rsi = d["ext_rsi"].fillna(0).astype(int) == 1
    stop_pct = pd.to_numeric(d["stop_pct"], errors="coerce")
    cau_v1 = pd.to_numeric(d["sb_cau"], errors="coerce").fillna(0).astype(int)
    rsi_w = pd.to_numeric(d["rsi_w"], errors="coerce")
    rs63 = pd.to_numeric(d.get("rs63_pp", pd.Series(0.0, index=d.index)), errors="coerce").fillna(0.0)

    # Classic v1 eligibility & technical score
    g_rec = ghoo | (g_since.notna() & (g_since <= simba.CONF_BARS))
    m_rec = m_since.notna() & (m_since <= 10)
    mtf_v1 = np.where(mtf == 3, 5, np.where(mtf == 2, 3, 0))
    sc_v1 = (
        np.where(g_rec, 14, 0)
        + np.where(vcp, 3, 0)
        + np.where(mrs_cross, 3, 0)
        + np.where(m_rec, 12 + np.where(dry_up, 2, 0), 0)
        + mtf_v1
    )
    elig_v1 = (
        g_rec
        & (~ext_rsi)
        & (ext150.isna() | (ext150 <= simba.MAX_EXT))
        & (cau_v1 < 3)
        & (stop_pct.isna() | ((stop_pct > 0) & (stop_pct <= simba.SL_INIT)))
    )
    v1 = d[elig_v1].copy()
    v1["score"] = sc_v1[elig_v1]
    v1["tie"] = rs63[elig_v1]
    v1["reason_tag"] = np.where(m_rec[elig_v1], "GHOO+MACH", "GHOO_V1")
    v1 = v1.sort_values(["score", "tie"], ascending=[False, False]).drop_duplicates("sym", keep="first")
    v1["rank"] = np.arange(1, len(v1) + 1)

    # Backtested v2 eligibility & technical score (drops G1 dormancy & G7 ext cap & stop>15% & dist_days>=4)
    cau_v2 = np.where(cau_v1 >= 3, 3, np.where((cau_v1 == 2) | (rsi_w < 50.0) | (mrs < 0.0), 2, 0))
    vcp_s2_mtf3 = vcp & (stage == 2) & (mtf == 3)
    vcp_s4_trap = vcp & (stage == 4)
    m_rec_v2 = m_rec & (stage != 4)
    mtf_v2 = np.where(mtf == 3, 18, np.where(mtf == 2, 10, np.where(mtf == 1, 3, 0)))
    trend_v2 = (
        np.where(g_core, 16, np.where(stage == 2, 8, 0))
        + np.where(vcp_s2_mtf3, 6, 0)
        + np.where(mrs > 0, 2, 0)
        - np.where(vcp_s4_trap, 10, 0)
    )
    trend_v2 = np.clip(trend_v2, 0, 24)
    ma_v2 = np.where(m_rec_v2, 10 + np.where(dry_up, 3, 0), 0)
    sc_v2 = trend_v2 + mtf_v2 + ma_v2

    elig_v2 = (
        (g_core | ((stage == 2) & (mtf == 3)))
        & (stage != 4)
        & (cau_v2 < 3)
        & (~vcp_s4_trap)
    )
    v2 = d[elig_v2].copy()
    v2["score"] = sc_v2[elig_v2]
    v2["tie"] = rs63[elig_v2]
    v2["reason_tag"] = np.where(
        vcp_s2_mtf3[elig_v2], "VCP+S2+MTF3",
        np.where(g_core[elig_v2] & m_rec_v2[elig_v2], "G-CORE+MACH",
                 np.where(g_core[elig_v2], "G-CORE", "S2+MTF3")),
    )
    v2 = v2.sort_values(["score", "tie"], ascending=[False, False]).drop_duplicates("sym", keep="first")
    v2["rank"] = np.arange(1, len(v2) + 1)

    return v1[["sym", "px", "score", "rank", "reason_tag"]], v2[["sym", "px", "score", "rank", "reason_tag"]]


def score_candidates_from_master(df: pd.DataFrame, regime: Optional[Dict[str, Any]] = None,
                                 fund: Optional[pd.DataFrame] = None,
                                 ind: Optional[Dict[str, str]] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return (v1_ranked, v2_ranked) eligible candidates from live `market_master_*.parquet`."""
    if df is None or df.empty or "simba_stage" not in df.columns:
        return pd.DataFrame(), pd.DataFrame()
    d = df[df["simba_stage"].notna()].drop_duplicates("ticker", keep="last").copy()
    if "extended" in d.columns:
        d = d[d["extended"] != True].copy()
    if d.empty:
        return pd.DataFrame(), pd.DataFrame()

    # Use live regime if not passed
    if regime is None:
        regime = {"regime": "NORMAL BULL"}
    s1 = simba.score_table(d, regime, fund, ind)
    s2 = simba.score_table_v2(d, regime, fund, ind)

    def _pack(sd: pd.DataFrame, is_v2: bool) -> pd.DataFrame:
        if sd.empty:
            return pd.DataFrame()
        sd = sd.copy()
        sd["sym"] = sd["ticker"].map(_clean_sym)
        px = pd.to_numeric(sd.get("currentPrice", sd.get("price")), errors="coerce")
        sd["px"] = px
        adv = pd.to_numeric(sd.get("averageVolume"), errors="coerce") * px
        liq_ok = (px >= 20.0) & (adv >= 5e7)
        if not is_v2:
            g_rec = sd["simba_g"].astype("boolean").fillna(False).astype(bool) | (pd.to_numeric(sd["simba_g_since"], errors="coerce") <= simba.CONF_BARS)
            ext_ma = pd.to_numeric(sd["simba_ext_ma150"], errors="coerce")
            stop_p = pd.to_numeric(sd["stop_pct"], errors="coerce")
            cau1 = pd.to_numeric(sd["simba_caution"], errors="coerce").fillna(0)
            not_ext = ~sd["simba_ext"].astype("boolean").fillna(False).astype(bool)
            ok = liq_ok & g_rec & not_ext & (ext_ma.isna() | (ext_ma <= simba.MAX_EXT)) \
                 & (cau1 < 3) & (stop_p.isna() | ((stop_p > 0) & (stop_p <= simba.SL_INIT)))
            sub = sd[ok].copy()
            sub["reason_tag"] = np.where(pd.to_numeric(sub["simba_m_since"], errors="coerce") <= 10, "GHOO+MACH", "GHOO_V1")
            sort_cols = ["score", "rs_rating"]
        else:
            stage = pd.to_numeric(sd["simba_stage"], errors="coerce").fillna(0).astype(int)
            mtf = pd.to_numeric(sd["simba_mtf"], errors="coerce").fillna(0).astype(int)
            g_core = sd["g_core"].fillna(False)
            cau2 = pd.to_numeric(sd["caution_v2"], errors="coerce").fillna(0).astype(int)
            trap = sd["vcp_s4_trap"].fillna(False)
            ok = liq_ok & (g_core | ((stage == 2) & (mtf == 3))) & (stage != 4) & (cau2 < 3) & (~trap)
            sub = sd[ok].copy()
            sub["reason_tag"] = np.where(
                sub["vcp_s2_mtf3"].fillna(False), "VCP+S2+MTF3",
                np.where(sub["g_core"].fillna(False) & sub["mach_10d"].fillna(False), "G-CORE+MACH",
                         np.where(sub["g_core"].fillna(False), "G-CORE", "S2+MTF3")),
            )
            sort_cols = ["score", "tech_score", "rs_rating"]
        sub = sub.sort_values(sort_cols, ascending=[False] * len(sort_cols)).drop_duplicates("sym", keep="first")
        sub["rank"] = np.arange(1, len(sub) + 1)
        out_cols = ["sym", "px", "score", "rank", "reason_tag"]
        for extra in ("name", "grade", "gates", "simba_stage", "simba_mtf", "simba_g_bits", "simba_tags_str", "industry_stage"):
            if extra in sub.columns:
                out_cols.append(extra)
        return sub[out_cols]

    return _pack(s1, is_v2=False), _pack(s2, is_v2=True)


# ------------------------------------------------------------------ Portfolio Simulator Step
def _rebalance_book(
    book_name: str,
    dt_str: str,
    holdings: Dict[str, Dict[str, Any]],
    cash: float,
    price_map: Dict[str, float],
    cands: pd.DataFrame,
    trades: List[Dict[str, Any]],
    *,
    force_liquidate_missing: bool = False,
) -> Tuple[Dict[str, Dict[str, Any]], float]:
    """Mark holdings to `price_map`, exit disqualified/rank>25, and fill open slots equal-weight."""
    # Update mark prices
    for sym, h in holdings.items():
        p = price_map.get(sym)
        if p is not None and math.isfinite(p) and p > 0:
            h["last_px"] = float(p)

    # Candidate lookup
    cand_map: Dict[str, Dict[str, Any]] = {}
    if cands is not None and not cands.empty:
        for _, r in cands.iterrows():
            cand_map[str(r["sym"])] = {
                "rank": int(r["rank"]),
                "score": float(r["score"]),
                "px": float(r["px"]) if math.isfinite(_f(r["px"])) else 0.0,
                "reason_tag": str(r.get("reason_tag") or ""),
                "name": str(r.get("name") or r["sym"]),
                "grade": str(r.get("grade") or ""),
                "tags": str(r.get("simba_tags_str") or ""),
            }

    # 1. Exits
    to_sell = []
    for sym, h in holdings.items():
        c = cand_map.get(sym)
        if force_liquidate_missing and sym not in price_map:
            to_sell.append((sym, "MISSING_BAR"))
        elif c is None:
            to_sell.append((sym, "GATE_EXIT"))
        elif c["rank"] > HOLD_RANK_BUF:
            to_sell.append((sym, f"RANK>{HOLD_RANK_BUF}"))

    for sym, reason in to_sell:
        h = holdings.pop(sym)
        px = float(h["last_px"])
        gross = h["shares"] * px
        cost = gross * COST_SIDE
        cash += gross - cost
        pnl_pct = (px / h["entry_px"] - 1.0) * 100.0 if h["entry_px"] > 0 else 0.0
        trades.append({
            "date": dt_str, "book": book_name, "symbol": sym, "action": "SELL",
            "price": round(px, 2), "shares": round(h["shares"], 4),
            "value": round(gross, 2), "cost": round(cost, 2),
            "pnl_pct": round(pnl_pct, 2), "reason": reason,
        })

    # Refresh kept holdings metadata
    for sym, h in holdings.items():
        c = cand_map.get(sym)
        if c:
            h["rank"] = c["rank"]
            h["score"] = c["score"]
            h["reason_tag"] = c["reason_tag"]
            if c["name"]:
                h["name"] = c["name"]
            if c["grade"]:
                h["grade"] = c["grade"]
            if c["tags"]:
                h["tags"] = c["tags"]

    # 2. Entries into open slots (equal target = total_nav / MAX_SLOTS)
    open_slots = MAX_SLOTS - len(holdings)
    if open_slots > 0 and cands is not None and not cands.empty:
        eq_val = sum(h["shares"] * h["last_px"] for h in holdings.values())
        nav = cash + eq_val
        target_slot = nav / MAX_SLOTS
        picks = [r for _, r in cands.iterrows() if str(r["sym"]) not in holdings][:open_slots]
        for r in picks:
            sym = str(r["sym"])
            px = price_map.get(sym)
            if px is None or not math.isfinite(px) or px <= 0:
                px = _f(r["px"])
            if not math.isfinite(px) or px <= 0:
                continue
            budget = min(target_slot, cash / (1.0 + COST_SIDE))
            if budget < 5_000.0:
                break
            cost = budget * COST_SIDE
            shares = budget / px
            cash -= (budget + cost)
            holdings[sym] = {
                "symbol": sym,
                "name": str(r.get("name") or sym),
                "entry_date": dt_str,
                "entry_px": round(px, 4),
                "last_px": round(px, 4),
                "shares": round(shares, 6),
                "rank": int(r["rank"]),
                "score": float(r["score"]),
                "grade": str(r.get("grade") or ""),
                "reason_tag": str(r.get("reason_tag") or ""),
                "tags": str(r.get("simba_tags_str") or ""),
            }
            trades.append({
                "date": dt_str, "book": book_name, "symbol": sym, "action": "BUY",
                "price": round(px, 2), "shares": round(shares, 4),
                "value": round(budget, 2), "cost": round(cost, 2),
                "pnl_pct": 0.0, "reason": str(r.get("reason_tag") or "ENTRY"),
            })

    return holdings, max(0.0, cash)


def _book_nav(holdings: Dict[str, Dict[str, Any]], cash: float) -> Tuple[float, float]:
    eq = sum(h["shares"] * h["last_px"] for h in holdings.values())
    return cash + eq, eq


def _holdings_list(holdings: Dict[str, Dict[str, Any]], nav: float) -> List[Dict[str, Any]]:
    rows = []
    for sym, h in holdings.items():
        val = h["shares"] * h["last_px"]
        pnl_pct = (h["last_px"] / h["entry_px"] - 1.0) * 100.0 if h["entry_px"] > 0 else 0.0
        rows.append({
            "symbol": sym,
            "name": h.get("name") or sym,
            "entry_date": h.get("entry_date", ""),
            "entry_px": round(float(h["entry_px"]), 2),
            "last_px": round(float(h["last_px"]), 2),
            "shares": round(float(h["shares"]), 4),
            "value": round(val, 2),
            "weight_pct": round((val / nav * 100.0) if nav > 0 else 0.0, 2),
            "pnl_pct": round(pnl_pct, 2),
            "rank": int(h.get("rank") or 0),
            "score": round(float(h.get("score") or 0.0), 1),
            "grade": h.get("grade") or "",
            "reason_tag": h.get("reason_tag") or "",
            "tags": h.get("tags") or "",
        })
    return sorted(rows, key=lambda x: (x["rank"] or 999, -x["weight_pct"]))


def _load_nifty_series(root: str = ".") -> pd.Series:
    try:
        from utils import pattern_engine as PE
        raw = PE.fetch_nifty("max", root=root)
        if isinstance(raw, pd.Series) and not raw.empty:
            s = pd.to_numeric(raw, errors="coerce").dropna()
            s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
            return s[~s.index.duplicated(keep="last")].sort_index()
        if isinstance(raw, pd.DataFrame) and not raw.empty:
            col = "close" if "close" in raw.columns else "Close"
            s = pd.to_numeric(raw[col], errors="coerce").dropna()
            s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
            return s[~s.index.duplicated(keep="last")].sort_index()
    except Exception:
        pass
    # Fallback: read latest NSE index parquet files
    ix_dir = os.path.join(root, "data", "nse", "indices")
    files = sorted(glob.glob(os.path.join(ix_dir, "*.parquet"))) + sorted(glob.glob(os.path.join(ix_dir, "d", "*.parquet")))
    parts = []
    for f in files:
        try:
            d = pd.read_parquet(f, columns=["date", "index", "close"])
            d = d[d["index"].astype(str).str.strip().str.lower() == "nifty 50"]
            if not d.empty:
                parts.append(d[["date", "close"]])
        except Exception:
            continue
    if not parts:
        return pd.Series(dtype=float)
    all_ix = pd.concat(parts, ignore_index=True)
    all_ix["date"] = pd.to_datetime(all_ix["date"], errors="coerce").dt.normalize()
    all_ix = all_ix.dropna().drop_duplicates("date", keep="last").sort_values("date")
    return pd.Series(all_ix["close"].astype(float).values, index=all_ix["date"])


def _nifty_on(nifty: pd.Series, dt: pd.Timestamp) -> float:
    if nifty.empty:
        return float("nan")
    sub = nifty.loc[nifty.index <= dt]
    return float(sub.iloc[-1]) if len(sub) else float("nan")


def _write_state(
    root: str,
    curve_rows: List[Dict[str, Any]],
    trades: List[Dict[str, Any]],
    h1: Dict[str, Dict[str, Any]],
    c1: float,
    h2: Dict[str, Dict[str, Any]],
    c2: float,
    *,
    as_of: str,
    last_rebalance_date: str,
    sessions_since_rebal: int,
    nifty_base: float,
    nifty_last: float,
    backtest_provenance: str,
) -> Dict[str, Any]:
    os.makedirs(os.path.join(root, "data"), exist_ok=True)
    curve_df = pd.DataFrame(curve_rows)
    if not curve_df.empty:
        curve_df = curve_df.drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
        curve_df.to_csv(os.path.join(root, CURVE_REL), index=False)

    trades_df = pd.DataFrame(trades, columns=["date", "book", "symbol", "action", "price", "shares", "value", "cost", "pnl_pct", "reason"])
    if not trades_df.empty:
        trades_df.to_csv(os.path.join(root, TRADES_REL), index=False)

    nav1, eq1 = _book_nav(h1, c1)
    nav2, eq2 = _book_nav(h2, c2)
    m1 = _compute_metrics(curve_df["v1_nav"], curve_df["date"], curve_df["nifty_nav"]) if not curve_df.empty else {}
    m2 = _compute_metrics(curve_df["v2_nav"], curve_df["date"], curve_df["nifty_nav"]) if not curve_df.empty else {}
    mn = _compute_metrics(curve_df["nifty_nav"], curve_df["date"]) if not curve_df.empty else {}

    hl1 = _holdings_list(h1, nav1)
    hl2 = _holdings_list(h2, nav2)
    s1_set, s2_set = {x["symbol"] for x in hl1}, {x["symbol"] for x in hl2}
    overlap = sorted(s1_set & s2_set)

    # Closed trade win rate per book
    def _trade_stats(bk: str) -> Dict[str, Any]:
        if trades_df.empty:
            return {"closed_trades": 0, "win_rate_pct": 0.0, "avg_pnl_pct": 0.0}
        sub = trades_df[(trades_df["book"] == bk) & (trades_df["action"] == "SELL")]
        if sub.empty:
            return {"closed_trades": 0, "win_rate_pct": 0.0, "avg_pnl_pct": 0.0}
        p = pd.to_numeric(sub["pnl_pct"], errors="coerce").dropna()
        return {
            "closed_trades": int(len(p)),
            "win_rate_pct": round(float((p > 0).mean() * 100.0), 1) if len(p) else 0.0,
            "avg_pnl_pct": round(float(p.mean()), 2) if len(p) else 0.0,
        }

    snap = {
        "name": "SIMBA 15-Stock Shadow Books (v1 Classic vs v2 Backtested)",
        "inception_date": str(curve_df["date"].iloc[0]) if not curve_df.empty else as_of,
        "as_of": as_of,
        "last_rebalance_date": last_rebalance_date,
        "sessions_since_rebal": int(sessions_since_rebal),
        "initial_capital": INIT_CAP,
        "max_slots": MAX_SLOTS,
        "hold_rank_buf": HOLD_RANK_BUF,
        "cost_bps_per_side": round(COST_SIDE * 10000, 1),
        "rebalance_sessions": REBALANCE_SESSIONS,
        "nifty_base": round(float(nifty_base), 2) if math.isfinite(nifty_base) else None,
        "nifty_last": round(float(nifty_last), 2) if math.isfinite(nifty_last) else None,
        "backtest_provenance": backtest_provenance,
        "v1_classic": {
            **m1,
            "cash": round(c1, 2),
            "equity_value": round(eq1, 2),
            "cash_pct": round((c1 / nav1 * 100.0) if nav1 > 0 else 100.0, 1),
            "holdings_count": len(hl1),
            "avg_cash_pct": round(float(curve_df["v1_cash_pct"].mean()), 1) if "v1_cash_pct" in curve_df and not curve_df.empty else 0.0,
            "avg_holdings": round(float(curve_df["v1_holdings"].mean()), 1) if "v1_holdings" in curve_df and not curve_df.empty else 0.0,
            "trades": _trade_stats("v1_classic"),
            "holdings": hl1,
        },
        "v2_backtested": {
            **m2,
            "cash": round(c2, 2),
            "equity_value": round(eq2, 2),
            "cash_pct": round((c2 / nav2 * 100.0) if nav2 > 0 else 100.0, 1),
            "holdings_count": len(hl2),
            "avg_cash_pct": round(float(curve_df["v2_cash_pct"].mean()), 1) if "v2_cash_pct" in curve_df and not curve_df.empty else 0.0,
            "avg_holdings": round(float(curve_df["v2_holdings"].mean()), 1) if "v2_holdings" in curve_df and not curve_df.empty else 0.0,
            "trades": _trade_stats("v2_backtested"),
            "holdings": hl2,
        },
        "nifty_50": mn,
        "overlap_symbols": overlap,
        "overlap_count": len(overlap),
        "annual_returns": _annual_returns(curve_df),
    }
    with open(os.path.join(root, SNAP_REL), "w", encoding="utf-8") as fh:
        json.dump(snap, fh, indent=2)
    return snap


# ------------------------------------------------------------------ 1. Historical Seed Backtest (2019-2026)
def backtest_side_by_side(panel_path: str, root: str = ".") -> Dict[str, Any]:
    """Run causal 2019-2026 bi-weekly side-by-side 15-stock portfolio replay & persist seed state."""
    panel = pd.read_parquet(panel_path)
    panel["date"] = pd.to_datetime(panel["date"]).dt.tz_localize(None).dt.normalize()
    panel["sym"] = panel["sym"].astype(str).str.upper()
    dates = sorted(panel["date"].unique())

    nifty = _load_nifty_series(root=root)
    n0 = _nifty_on(nifty, pd.Timestamp(dates[0]))
    if not math.isfinite(n0) or n0 <= 0:
        n0 = 10000.0

    # Pre-group panel by date for speed
    by_date = {pd.Timestamp(dt): g for dt, g in panel.groupby("date")}

    h1: Dict[str, Dict[str, Any]] = {}
    h2: Dict[str, Dict[str, Any]] = {}
    c1 = c2 = INIT_CAP
    curve_rows: List[Dict[str, Any]] = []
    trades: List[Dict[str, Any]] = []

    for dt in dates:
        ts = pd.Timestamp(dt)
        dt_str = ts.strftime("%Y-%m-%d")
        day = by_date[ts]
        pmap = dict(zip(day["sym"], pd.to_numeric(day["px"], errors="coerce")))
        pmap = {k: float(v) for k, v in pmap.items() if math.isfinite(_f(v)) and _f(v) > 0}

        cand1, cand2 = score_candidates_from_panel_day(day)
        h1, c1 = _rebalance_book("v1_classic", dt_str, h1, c1, pmap, cand1, trades)
        h2, c2 = _rebalance_book("v2_backtested", dt_str, h2, c2, pmap, cand2, trades)

        nav1, _ = _book_nav(h1, c1)
        nav2, _ = _book_nav(h2, c2)
        n_cur = _nifty_on(nifty, ts)
        nf_nav = INIT_CAP * (n_cur / n0) if (math.isfinite(n_cur) and n0 > 0) else INIT_CAP
        curve_rows.append({
            "date": dt_str,
            "v1_nav": round(nav1, 2),
            "v2_nav": round(nav2, 2),
            "nifty_nav": round(nf_nav, 2),
            "v1_return_pct": round((nav1 / INIT_CAP - 1.0) * 100.0, 2),
            "v2_return_pct": round((nav2 / INIT_CAP - 1.0) * 100.0, 2),
            "nifty_return_pct": round((nf_nav / INIT_CAP - 1.0) * 100.0, 2),
            "v1_cash_pct": round(c1 / nav1 * 100.0 if nav1 > 0 else 100.0, 1),
            "v2_cash_pct": round(c2 / nav2 * 100.0 if nav2 > 0 else 100.0, 1),
            "v1_holdings": len(h1),
            "v2_holdings": len(h2),
            "source": "BACKTEST_SEED",
        })

    last_dt_str = pd.Timestamp(dates[-1]).strftime("%Y-%m-%d")
    last_n = _nifty_on(nifty, pd.Timestamp(dates[-1]))
    return _write_state(
        root=root,
        curve_rows=curve_rows,
        trades=trades,
        h1=h1, c1=c1, h2=h2, c2=c2,
        as_of=last_dt_str,
        last_rebalance_date=last_dt_str,
        sessions_since_rebal=0,
        nifty_base=n0,
        nifty_last=last_n if math.isfinite(last_n) else n0,
        backtest_provenance="2019-2026 causal bi-weekly replay (188 dates, 1,690 syms, 20 bps/side, technical-only fair comparison)",
    )


# ------------------------------------------------------------------ 2. Daily EOD Forward Updater
def _load_latest_master(root: str = ".") -> Tuple[pd.DataFrame, str]:
    files = sorted(glob.glob(os.path.join(root, "data", "cache", "market_master_*.parquet")))
    if not files:
        return pd.DataFrame(), ""
    p = files[-1]
    df = pd.read_parquet(p)
    bar_dt = (
        str(df["bar_date"].dropna().iloc[0])[:10]
        if ("bar_date" in df.columns and df["bar_date"].notna().any())
        else os.path.basename(p)[14:24].replace("_", "-")
    )
    return df, bar_dt


def _load_state(root: str = ".") -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    sp = os.path.join(root, SNAP_REL)
    cp = os.path.join(root, CURVE_REL)
    tp = os.path.join(root, TRADES_REL)
    snap: Dict[str, Any] = {}
    if os.path.exists(sp):
        try:
            with open(sp, "r", encoding="utf-8") as fh:
                snap = json.load(fh) or {}
        except Exception:
            snap = {}
    curve_rows = pd.read_csv(cp).to_dict("records") if os.path.exists(cp) else []
    trades = pd.read_csv(tp).to_dict("records") if os.path.exists(tp) else []
    return snap, curve_rows, trades


def update_simba_books(root: str = ".", force_rebalance: bool = False) -> Dict[str, Any]:
    """
    Idempotent daily EOD forward update of both 15-stock SIMBA shadow books.
    Called by `scripts/eod_pipeline.py` right after `wfv3_nextgen_shadow`.
    """
    df, bar_dt = _load_latest_master(root=root)
    if df.empty or not bar_dt:
        snap, _, _ = _load_state(root=root)
        return snap

    snap, curve_rows, trades = _load_state(root=root)
    nifty = _load_nifty_series(root=root)
    n_cur = _nifty_on(nifty, pd.Timestamp(bar_dt))

    # Build live price map
    d_live = df.drop_duplicates("ticker", keep="last").copy()
    d_live["_sym"] = d_live["ticker"].map(_clean_sym)
    px_col = "currentPrice" if "currentPrice" in d_live.columns else "price"
    pmap = {
        s: float(p)
        for s, p in zip(d_live["_sym"], pd.to_numeric(d_live[px_col], errors="coerce"))
        if math.isfinite(_f(p)) and _f(p) > 0
    }

    # First-time initialization (if no seeded snapshot exists yet)
    if not snap:
        h1: Dict[str, Dict[str, Any]] = {}
        h2: Dict[str, Dict[str, Any]] = {}
        c1 = c2 = INIT_CAP
        n0 = n_cur if (math.isfinite(n_cur) and n_cur > 0) else 10000.0
        last_rebal = ""
        sess_since = REBALANCE_SESSIONS
        provenance = "LIVE_ONLY"
    else:
        if str(snap.get("as_of") or "") == bar_dt and not force_rebalance:
            return snap
        h1 = {x["symbol"]: dict(x) for x in (snap.get("v1_classic", {}).get("holdings") or [])}
        h2 = {x["symbol"]: dict(x) for x in (snap.get("v2_backtested", {}).get("holdings") or [])}
        c1 = float(snap.get("v1_classic", {}).get("cash", INIT_CAP))
        c2 = float(snap.get("v2_backtested", {}).get("cash", INIT_CAP))
        n0 = float(snap.get("nifty_base") or (n_cur if math.isfinite(n_cur) else 10000.0))
        last_rebal = str(snap.get("last_rebalance_date") or "")
        sess_since = int(snap.get("sessions_since_rebal") or 0) + 1
        provenance = str(snap.get("backtest_provenance") or "LIVE")

    # Mark existing holdings to market
    for hmap in (h1, h2):
        for sym, h in hmap.items():
            if sym in pmap:
                h["last_px"] = round(pmap[sym], 4)

    # Rebalance when cadence reached (or initial boot / >15 calendar days gap / forced)
    gap_days = 999
    if last_rebal:
        try:
            gap_days = (pd.Timestamp(bar_dt) - pd.Timestamp(last_rebal)).days
        except Exception:
            gap_days = 999
    do_rebal = force_rebalance or (not last_rebal) or (sess_since >= REBALANCE_SESSIONS) or (gap_days >= 14)

    if do_rebal:
        px_s = pd.to_numeric(d_live[px_col], errors="coerce")
        m200 = pd.to_numeric(d_live.get("twoHundredDayAverage"), errors="coerce")
        ok = px_s.notna() & m200.notna()
        breadth = float((px_s[ok] > m200[ok]).mean() * 100) if ok.sum() >= 50 else None
        nifty_df = pd.DataFrame({"Close": nifty}) if not nifty.empty else None
        reg = simba.market_regime(nifty_df, breadth)
        try:
            fund = simba.fundamentals(root=root)
        except Exception:
            fund = None
        try:
            ind = simba.industry_stages(d_live)
        except Exception:
            ind = {}
        cand1, cand2 = score_candidates_from_master(d_live, reg, fund, ind)
        h1, c1 = _rebalance_book("v1_classic", bar_dt, h1, c1, pmap, cand1, trades)
        h2, c2 = _rebalance_book("v2_backtested", bar_dt, h2, c2, pmap, cand2, trades)
        last_rebal = bar_dt
        sess_since = 0

    nav1, _ = _book_nav(h1, c1)
    nav2, _ = _book_nav(h2, c2)
    nf_nav = INIT_CAP * (n_cur / n0) if (math.isfinite(n_cur) and n0 > 0) else (
        float(curve_rows[-1]["nifty_nav"]) if curve_rows else INIT_CAP
    )
    curve_rows.append({
        "date": bar_dt,
        "v1_nav": round(nav1, 2),
        "v2_nav": round(nav2, 2),
        "nifty_nav": round(nf_nav, 2),
        "v1_return_pct": round((nav1 / INIT_CAP - 1.0) * 100.0, 2),
        "v2_return_pct": round((nav2 / INIT_CAP - 1.0) * 100.0, 2),
        "nifty_return_pct": round((nf_nav / INIT_CAP - 1.0) * 100.0, 2),
        "v1_cash_pct": round(c1 / nav1 * 100.0 if nav1 > 0 else 100.0, 1),
        "v2_cash_pct": round(c2 / nav2 * 100.0 if nav2 > 0 else 100.0, 1),
        "v1_holdings": len(h1),
        "v2_holdings": len(h2),
        "source": "LIVE_EOD",
    })
    return _write_state(
        root=root,
        curve_rows=curve_rows,
        trades=trades,
        h1=h1, c1=c1, h2=h2, c2=c2,
        as_of=bar_dt,
        last_rebalance_date=last_rebal,
        sessions_since_rebal=sess_since,
        nifty_base=n0,
        nifty_last=n_cur if math.isfinite(n_cur) else n0,
        backtest_provenance=provenance,
    )


def load_books_for_ui(root: str = ".") -> Tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Load snapshot dict, equity curve DataFrame, and trade log DataFrame for Streamlit / MCP."""
    snap, curve_rows, trades = _load_state(root=root)
    curve_df = pd.DataFrame(curve_rows)
    trades_df = pd.DataFrame(trades)
    return snap, curve_df, trades_df
