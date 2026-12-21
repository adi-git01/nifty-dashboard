"""
Institutional Compare Stocks v2 Engine (`utils/stock_compare_v2.py`).
======================================================================
Pure-Python engine (zero Streamlit) powering the upgraded `⚖️ Compare Stocks` Workbench:
  - Smart Quick-Compare Presets:
      * Auto-Compare Sector Peers (pick any stock -> stock + top 3 same sub-industry peers)
      * Top 3 G4c / Funnel Leaders
      * My Book / Watchlist Holdings
      * Top Double-Green Compounders (Stage-2 + Valuation v5 BUY/ACC + Zero Traps)
  - Empirically backtested `/100` Composite Rating + Hard-Veto Ceilings (`utils/stock_rating.py`)
  - Full Valuation v5.0 (`utils/stock_report_xray.load_valuation_v5_card`)
  - Complete Scanner & Model-Book X-Ray (`utils/stock_report_xray.build_scanner_xray`)
  - Portfolio-Aware "Next ₹1L Allocation Winner" with Hard CASH Override (<60 or all vetoed)
  - 5 Grouped Winner-Highlighted Comparison Matrices
  - Fast local-first batch price loader (`nse_prices.history` + Nifty 50 benchmark + Drawdown + 60d Correlation)
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

from utils import stock_compare as sc_legacy
from utils import stock_rating as SR
from utils import stock_report_xray as XRAY

_PW = SR.PILLAR_WEIGHTS


def _bare(t: str) -> str:
    return str(t or "").replace(".NS", "").replace(".BO", "").upper().strip()


def _sf(v: Any) -> Optional[float]:
    try:
        x = float(v)
        return x if np.isfinite(x) else None
    except Exception:
        return None


def _load_v3_pulse_map(root: str = ".") -> Dict[str, dict]:
    p = os.path.join(root, "data", "sub_industry_cycle_pulse.csv")
    if not os.path.exists(p):
        return {}
    try:
        d = pd.read_csv(p)
        col = "industry" if "industry" in d.columns else ("sub_industry" if "sub_industry" in d.columns else d.columns[0])
        out = {}
        for _, r in d.iterrows():
            k = str(r.get(col) or "").strip()
            if k:
                out[k] = {
                    "v3_state": str(r.get("v3_state") or "Unknown"),
                    "b50": _sf(r.get("b50")),
                    "b200": _sf(r.get("b200")),
                    "v3_rank": _sf(r.get("v3_rank")),
                }
        return out
    except Exception:
        return {}


# ------------------------------------------------------------------ Smart Presets
def preset_sector_peers(anchor_ticker: str, df: pd.DataFrame, max_items: int = 4) -> List[str]:
    """Return [anchor] + top (max_items-1) peers in the same sub-industry ranked by Comp RS."""
    from utils.nifty1000_list import SUB_INDUSTRY_MAP
    if df is None or df.empty:
        return []
    t0 = anchor_ticker.upper() if anchor_ticker.upper().endswith((".NS", ".BO")) else f"{anchor_ticker.upper()}.NS"
    d = df.copy()
    d["_sub"] = d["ticker"].map(SUB_INDUSTRY_MAP)
    if "sector_granular" in d.columns:
        d["_sub"] = d["_sub"].fillna(d["sector_granular"])
    m0 = d[d["ticker"].astype(str).str.upper() == t0]
    ind = str(m0["_sub"].iloc[0]) if (not m0.empty and pd.notna(m0["_sub"].iloc[0])) else str(SUB_INDUSTRY_MAP.get(t0) or "")
    if not ind or ind == "nan":
        return [t0]
    peers = d[(d["_sub"] == ind) & (d["ticker"].astype(str).str.upper() != t0)].copy()
    if peers.empty:
        return [t0]
    peers["_rs"] = pd.to_numeric(peers.get("comp_rs", peers.get("rs_3m", 0)), errors="coerce").fillna(-999.0)
    peers = peers.sort_values("_rs", ascending=False)
    out = [t0] + peers["ticker"].dropna().astype(str).tolist()[: max_items - 1]
    return out


def preset_top_g4c(df: pd.DataFrame, *, root: str = ".", max_items: int = 3) -> List[str]:
    avail = set(df["ticker"].dropna().astype(str)) if (df is not None and not df.empty) else set()
    p = os.path.join(root, "data", "tf_max_alpha_snapshot.json")
    if os.path.exists(p):
        try:
            snap = json.load(open(p, "r", encoding="utf-8"))
            hs = snap.get("g4c_holdings") or snap.get("holdings") or []
            hs_sorted = sorted(hs, key=lambda x: float(x.get("pnl_pct") or 0), reverse=True)
            tks = [f"{_bare(x.get('symbol', ''))}.NS" for x in hs_sorted if x.get("symbol")]
            tks = [t for t in tks if not avail or t in avail]
            if len(tks) >= 2:
                return tks[:max_items]
        except Exception:
            pass
    # Fallback: top Comp RS in df
    if df is not None and not df.empty:
        d = df.copy()
        d["_rs"] = pd.to_numeric(d.get("comp_rs", 0), errors="coerce").fillna(-999)
        return d.sort_values("_rs", ascending=False)["ticker"].head(max_items).tolist()
    return []


def preset_my_book(df: pd.DataFrame, max_items: int = 4) -> List[str]:
    avail = set(df["ticker"].dropna().astype(str)) if (df is not None and not df.empty) else set()
    try:
        from utils import positions as pos
        all_p = pos.get_all_positions()
        active = [p for p in all_p if p.get("status") == "active" and p.get("ticker")]
        watch = [p for p in all_p if p.get("status") == "watching" and p.get("ticker")]
        ordered = sorted(active, key=lambda p: float(p.get("quantity") or 0) * float(p.get("entry_price") or 0), reverse=True) + watch
        out = []
        for p in ordered:
            t = str(p["ticker"]).upper()
            t = t if t.endswith((".NS", ".BO")) else f"{t}.NS"
            if (not avail or t in avail) and t not in out:
                out.append(t)
            if len(out) >= max_items:
                break
        return out
    except Exception:
        return []


def preset_double_green(df: pd.DataFrame, *, root: str = ".", max_items: int = 4) -> List[str]:
    from utils import valuation_radar as VR
    avail = set(df["ticker"].dropna().astype(str)) if (df is not None and not df.empty) else set()
    dfv = VR.load_valuation_universe(df_screen=df, root=root)
    if dfv.empty:
        return []
    dg = dfv[
        dfv["gates_ok_b"]
        & (~dfv["has_trap"])
        & (dfv["Sector Weather"] == "CLEAN_STAGE2")
        & (dfv["Chart Action"].isin(["BUY NOW", "BUY ON TRIGGER"]))
        & (dfv["Verdict"].isin(["🟢🟢 STRONG BUY", "🟢 BUY", "🟩 ACCUMULATE"]) | (dfv["Exp Gap (pp)"] >= 5.0))
    ].sort_values(["Exp Gap (pp)", "Upside to P50 %"], ascending=[False, False])
    tks = [f"{s}.NS" for s in dg["sym"].tolist() if not avail or f"{s}.NS" in avail]
    return tks[:max_items]


# ------------------------------------------------------------------ Fast Local Batch Prices & Correlation
def fetch_comparison_prices(
    tickers: List[str],
    *,
    days: int = 185,
    root: str = ".",
) -> Tuple[pd.DataFrame, Optional[pd.Series], str]:
    """
    Fast local-first batch daily close panel (`<150ms`) for compared tickers + Nifty 50 benchmark.
    Returns (close_df[columns=bare_syms], nifty_series_or_None, data_source_note).
    """
    from utils import nse_prices as NP
    from utils import pattern_engine as PE

    bares = [_bare(t) for t in tickers]
    start_dt = (pd.Timestamp.today().normalize() - pd.Timedelta(days=int(days * 1.15))).strftime("%Y-%m-%d")

    close_map: Dict[str, pd.Series] = {}
    missing: List[Tuple[str, str]] = []
    try:
        hist_d = NP.history(tickers, start=start_dt)
        for t, b in zip(tickers, bares):
            h = hist_d.get(t) if isinstance(hist_d, dict) else None
            if h is not None and not h.empty and "Close" in h.columns:
                s = pd.to_numeric(h["Close"], errors="coerce").dropna()
                if len(s) >= 10:
                    s.index = pd.to_datetime(s.index).tz_localize(None)
                    close_map[b] = s
                    continue
            missing.append((t, b))
    except Exception:
        missing = list(zip(tickers, bares))

    # Fallback only for tickers absent from local NSE Bhavcopy
    for t, b in missing:
        try:
            h = PE.fetch_history(b, root=root)
            if h is not None and not h.empty:
                col = "close" if "close" in h.columns else "Close"
                s = pd.to_numeric(h[col], errors="coerce").dropna()
                s.index = pd.to_datetime(s.index).tz_localize(None)
                s = s[s.index >= pd.Timestamp(start_dt)]
                if len(s) >= 5:
                    close_map[b] = s
        except Exception:
            pass

    close_df = pd.DataFrame(close_map).sort_index().ffill() if close_map else pd.DataFrame()
    if not close_df.empty:
        cutoff = close_df.index.max() - pd.Timedelta(days=days)
        close_df = close_df[close_df.index >= cutoff]

    # Nifty 50 benchmark
    nifty_s = None
    try:
        nf = PE.fetch_nifty("2y", root=root)
        if nf is not None and not nf.empty:
            col = "close" if "close" in nf.columns else "Close"
            ns = pd.to_numeric(nf[col], errors="coerce").dropna()
            ns.index = pd.to_datetime(ns.index).tz_localize(None)
            if not close_df.empty:
                ns = ns[(ns.index >= close_df.index.min()) & (ns.index <= close_df.index.max())]
            if len(ns) >= 5:
                nifty_s = ns
    except Exception:
        pass

    note = (
        f"Local NSE Bhavcopy through {close_df.index.max():%d %b %Y}"
        if not close_df.empty else "No local price series available"
    )
    return close_df, nifty_s, note


def pairwise_correlation(close_df: pd.DataFrame, window: int = 60) -> Tuple[pd.DataFrame, List[str]]:
    """Compute trailing 60-day daily-return correlation matrix + high-correlation (>0.70) warnings."""
    if close_df.empty or close_df.shape[1] < 2:
        return pd.DataFrame(), []
    rets = close_df.pct_change().dropna(how="all").tail(window)
    if len(rets) < 15:
        return pd.DataFrame(), []
    corr = rets.corr().round(2)
    warns = []
    cols = list(corr.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            v = corr.iloc[i, j]
            if pd.notna(v) and float(v) >= 0.70:
                warns.append(f"⚠️ **{cols[i]} ↔ {cols[j]}** 60D correlation = **{v:.2f}** (same factor bet — pick only ONE)")
    return corr, warns


# ------------------------------------------------------------------ Unified Head-to-Head Comparison
def _pick_edge(bares: List[str], vals: List[float], *, higher_better: bool = True, tol: float = 1e-6) -> str:
    valid = [(b, v) for b, v in zip(bares, vals) if v is not None and np.isfinite(v)]
    if not valid:
        return "—"
    valid.sort(key=lambda x: x[1], reverse=higher_better)
    best_v = valid[0][1]
    ties = [b for b, v in valid if abs(v - best_v) <= tol]
    if len(ties) == len(bares) and len(bares) > 1:
        return "Tie"
    return " / ".join(ties)


def build_workbench(
    tickers: Iterable[str],
    df: pd.DataFrame,
    *,
    board: Optional[pd.DataFrame] = None,
    val: Optional[pd.DataFrame] = None,
    root: str = ".",
) -> Dict[str, Any]:
    """Build complete institutional comparison payload for 2-4 stocks with 100% Stock Report parity."""
    from utils import fund_trends as FT
    from utils import funnel
    from utils import nse_data as ND
    from utils import positions as POS
    from utils.nifty1000_list import SUB_INDUSTRY_MAP

    avail = df["ticker"].dropna().astype(str).tolist() if (df is not None and not df.empty) else []
    norm_tks = sc_legacy.normalize_tickers(tickers, available=avail, max_items=4)
    if len(norm_tks) < 2:
        return {"ok": False, "error": "Select at least 2 valid NSE tickers."}

    bares = [_bare(t) for t in norm_tks]
    df_sub = df[df["ticker"].isin(norm_tks)].drop_duplicates("ticker", keep="last").set_index("ticker")

    # Market breadth for Systemic Washout exemption
    univ_b200 = None
    if "dist_200dma" in df.columns:
        d2 = pd.to_numeric(df["dist_200dma"], errors="coerce").dropna()
        if len(d2) >= 50:
            univ_b200 = float((d2 > 0).mean() * 100.0)

    # Funnel enrichment (exact same table as funnel_view)
    try:
        T_sub = funnel.table(df_sub.reset_index(), board=board, val=val).set_index("ticker")
    except Exception:
        T_sub = pd.DataFrame()

    v3_map = _load_v3_pulse_map(root)
    try:
        inst_all = FT.inst_map()
    except Exception:
        inst_all = {}
    try:
        deals_90 = ND.deal_tally(90)
    except Exception:
        deals_90 = {}
    try:
        all_pos = POS.get_all_positions()
        pos_by_sym = {_bare(p.get("ticker", "")): p for p in all_pos if p.get("status") in ("active", "watching")}
        active_sec_counts: Dict[str, int] = {}
        for p in all_pos:
            if p.get("status") == "active" and p.get("ticker"):
                t_p = str(p["ticker"]).strip().upper()
                t_p = t_p if t_p.endswith((".NS", ".BO")) else f"{t_p}.NS"
                s_p = SUB_INDUSTRY_MAP.get(t_p, "")
                if s_p:
                    active_sec_counts[s_p] = active_sec_counts.get(s_p, 0) + 1
    except Exception:
        pos_by_sym, active_sec_counts = {}, {}

    board_idx = board.set_index("industry") if (board is not None and not board.empty and "industry" in board.columns) else pd.DataFrame()

    cards: List[Dict[str, Any]] = []
    for t, b in zip(norm_tks, bares):
        row = df_sub.loc[t] if t in df_sub.index else pd.Series(dtype=object)
        frow = T_sub.loc[t] if (not T_sub.empty and t in T_sub.index) else pd.Series(dtype=object)

        px = _sf(row.get("price")) or _sf(row.get("currentPrice")) or _sf(frow.get("price"))
        name = str(row.get("name") or frow.get("name") or b)
        sub_ind = str(SUB_INDUSTRY_MAP.get(t) or row.get("sector_granular") or frow.get("industry") or "Unclassified")
        v3_i = v3_map.get(sub_ind) or {}
        ind_i = {}
        if not board_idx.empty and sub_ind in board_idx.index:
            br = board_idx.loc[sub_ind]
            if isinstance(br, pd.DataFrame):
                br = br.iloc[0]
            ind_i = {
                "score": _sf(br.get("score")),
                "rank": int(br["rank"]) if pd.notna(br.get("rank")) else None,
                "of": len(board_idx),
                "group": str(br.get("group") or ""),
                "status": str(br.get("status") or ""),
                "above_50": _sf(br.get("above_50")),
                "above_200": _sf(br.get("above_200")),
            }

        vc = XRAY.load_valuation_v5_card(b, px, root=root)

        # Business quality from fund_trends (fast per-stock PIT read)
        biz_i = {}
        try:
            tr = FT.read(t)
            lq = tr.get("latest") or {}
            biz_i = {
                "score": _sf(tr.get("score")),
                "verdict": str(tr.get("verdict") or "—"),
                "direction": str(tr.get("direction") or ""),
                "quarter": str(lq.get("quarter") or "—"),
                "sales_yoy": _sf(lq.get("sales_yoy")),
                "np_yoy": _sf(lq.get("np_yoy")),
                "opm": _sf(lq.get("opm")),
            }
        except Exception:
            pass

        inst_i = inst_all.get(t) or inst_all.get(b) or {}
        deal_i = deals_90.get(t) or {}
        deal_inst_cr = sum(float(deal_i.get(k) or 0) for k in ("FII", "MF", "Insurance")) if deal_i else 0.0

        # Scanner & Model-Book X-Ray
        R_min = {
            "price": px,
            "industry": sub_ind,
            "tech": {
                "scanner": str(row.get("trend_signal") or frow.get("scanner") or ""),
                "rs_3m": _sf(row.get("rs_3m")) or 0.0,
                "dist_200dma": _sf(row.get("dist_200dma")),
            },
            "plan": {
                "action": str(row.get("fx_action") or frow.get("technicals") or ""),
                "state": str(row.get("fx_state") or ""),
                "supply": str(row.get("fx_supply") or ""),
            },
            "simba": {"grade": str(row.get("simba_grade") or ""), "score": _sf(row.get("simba_score"))},
        }
        ck_min = {"sec_state": v3_i.get("v3_state") or vc.get("v3_state"), "sec_b50": v3_i.get("b50"), "sector": sub_ind}
        xr = XRAY.build_scanner_xray(b, df, R_min, {}, ck=ck_min, val_card=vc, root=root)

        sc = SR.score_from_snapshot_row(
            b, row, vc, ind_info=ind_i, v3_info=v3_i, biz_info=biz_i, inst_info=inst_i, xr=xr, univ_b200=univ_b200,
        )

        # Stops & Risk
        fx_stop = _sf(row.get("fx_stop")) or _sf(frow.get("stop"))
        ma200 = _sf(row.get("twoHundredDayAverage"))
        dis_gtt = min(px * 0.88, ma200 * 0.99) if (px and ma200 and ma200 < px) else (px * 0.88 if px else None)
        risk_pct = ((px - fx_stop) / px * 100.0) if (px and fx_stop and 0 < fx_stop < px) else None
        half_sz = bool(row.get("fx_half_size")) if pd.notna(row.get("fx_half_size")) else bool(risk_pct and risk_pct > 10.0)
        stop_brief = (
            f"Stop ₹{fx_stop:,.0f} (-{risk_pct:.1f}% {'½' if half_sz else 'FULL'})"
            if (fx_stop and risk_pct is not None) else
            (f"Disaster GTT ₹{dis_gtt:,.0f}" if dis_gtt else "No valid stop")
        )

        # Held / Watch status
        p_rec = pos_by_sym.get(b)
        book_status = p_rec.get("status") if p_rec else ""
        sec_held_n = active_sec_counts.get(sub_ind, 0)

        # Model books list from X-Ray
        books_held = [h["Engine / Scanner"] for h in xr["bullish"] if h["Category"] == "Model Book" and "HELD" in h["Signal"]]
        setup_hits = [h["Engine / Scanner"] for h in xr["bullish"] if h["Category"] == "Technical Setup Radar"]

        cards.append({
            "ticker": t,
            "bare": b,
            "name": name,
            "industry": sub_ind,
            "price": px,
            "ret_1m": _sf(row.get("ret_1m")) or _sf(row.get("return_1m")),
            "ret_3m": _sf(row.get("ret_3m")) or _sf(row.get("return_3m")),
            "comp_rs": _sf(row.get("comp_rs")),
            "rs_3m": _sf(row.get("rs_3m")),
            "d50": _sf(row.get("dist_50dma")) or _sf(row.get("dist_ma50")) or _sf(frow.get("dist_ma50")),
            "d200": _sf(row.get("dist_200dma")),
            "d52w": _sf(row.get("dist_52w")) or _sf(row.get("fx_dist_hi")),
            "rsi": _sf(row.get("fx_rsi")) or _sf(row.get("rsi")),
            "adx": _sf(row.get("fx_adx")),
            "fx_action": str(row.get("fx_action") or frow.get("technicals") or "—"),
            "fx_state": str(row.get("fx_state") or "—"),
            "fx_supply": str(row.get("fx_supply") or "—"),
            "fx_stop": fx_stop,
            "disaster_gtt": dis_gtt,
            "risk_pct": risk_pct,
            "half_sz": half_sz,
            "stop_brief": stop_brief,
            "entry": _sf(frow.get("entry")) or px,
            "deliv_pct": _sf(row.get("deliv_pct")) or _sf(frow.get("deliv_pct")),
            "liq_cr": _sf(frow.get("liq_cr")),
            "nse_flags": str(frow.get("nse_flags") or ""),
            "v3_state": str(v3_i.get("v3_state") or vc.get("v3_state") or "—"),
            "sec_b50": v3_i.get("b50") or ind_i.get("above_50"),
            "ind_info": ind_i,
            "biz_info": biz_i,
            "inst_info": inst_i,
            "deal_inst_cr": deal_inst_cr,
            "val_card": vc,
            "xray": xr,
            "n_hits": xr["n_hits"],
            "n_warnings": xr["n_warnings"],
            "books_held": books_held,
            "setup_hits": setup_hits,
            "score_card": sc,
            "book_status": book_status,
            "sec_held_n": sec_held_n,
        })

    # Pillar Crowns (which stock leads each of the 5 pillars)
    pillar_crowns: Dict[str, set] = {b: set() for b in bares}
    for pk in ("cycle", "trend", "business", "setup", "valuation"):
        p_vals = [c["score_card"]["pillar_map"][pk]["pct"] for c in cards]
        mx = max(p_vals)
        if mx > 50.0:
            for c, pv in zip(cards, p_vals):
                if abs(pv - mx) <= 0.5:
                    pillar_crowns[c["bare"]].add(pk)

    # Best-For Badges (Honest — zero fake praise for vetoed/broken stocks!)
    card_badges: Dict[str, List[str]] = {b: [] for b in bares}
    eligible_overall = [c for c in cards if c["score_card"]["total"] >= 60 and not c["score_card"]["veto_cap"]]
    if not eligible_overall:
        eligible_overall = [c for c in cards if c["score_card"]["total"] >= 65]
    winner_card = None
    if eligible_overall:
        max_tot = max(x["score_card"]["total"] for x in eligible_overall)
        # Tie-break within 3 pts of the top score: fewer warnings -> not overweight sector -> FULL size -> higher score
        eligible_overall.sort(
            key=lambda c: (
                1 if (len(eligible_overall) > 1 and (max_tot - c["score_card"]["total"]) <= 3) else 0,
                -c["n_warnings"] if (len(eligible_overall) > 1 and (max_tot - c["score_card"]["total"]) <= 3) else c["score_card"]["total"],
                -(1 if c["sec_held_n"] >= 2 else 0),
                -(1 if c["half_sz"] else 0),
                c["score_card"]["total"],
            ),
            reverse=True,
        )
        winner_card = eligible_overall[0]
        card_badges[winner_card["bare"]].append("🏆 Overall Winner")

    mom_cands = [c for c in cards if (c["d200"] or -1) > 0 and c["fx_state"] != "VETO"]
    if mom_cands:
        best_m = max(mom_cands, key=lambda c: c["score_card"]["swing_sub"])
        card_badges[best_m["bare"]].append("⚡ Best Momentum")

    val_cands = [c for c in cards if c["val_card"].get("ok") and c["val_card"].get("gates_ok") and not c["val_card"].get("trap_flags")]
    if val_cands:
        best_v = max(val_cands, key=lambda c: c["score_card"]["pillar_map"]["valuation"]["pct"])
        if best_v["score_card"]["pillar_map"]["valuation"]["pct"] >= 55:
            card_badges[best_v["bare"]].append("💎 Best Value")

    risk_cands = [c for c in cards if c["risk_pct"] is not None and c["risk_pct"] <= 10.5 and c["v3_state"] != "HARD_EXIT"]
    if risk_cands:
        best_r = min(risk_cands, key=lambda c: (c["n_warnings"], c["risk_pct"]))
        card_badges[best_r["bare"]].append("🛡️ Lowest Risk")

    # Next ₹1L Capital Allocation Verdict (with Hard CASH Override!)
    if winner_card is None:
        top_c = max(cards, key=lambda c: c["score_card"]["total"])
        veto_r = (top_c["score_card"].get("veto_cap") or {}).get("reason") or "score below 60/100"
        alloc = {
            "cash_override": True,
            "winner": None,
            "headline": "🚫 NO CLEAR WINNER — STAY IN CASH",
            "detail": (
                f"Every compared stock is either below 60/100 or tripped a Hard-Veto Cap. "
                f"Highest is **{top_c['bare']}** (`{top_c['score_card']['total']}/100` — {veto_r}). "
                f"Wait for Stage-2 / sector confirmation before deploying fresh capital."
            ),
        }
    else:
        w = winner_card
        runners = [c for c in cards if c["bare"] != w["bare"]]
        r2 = max(runners, key=lambda c: c["score_card"]["total"])
        delta_pts = w["score_card"]["total"] - r2["score_card"]["total"]
        # Identify top 2 pillars where winner beats runner-up
        diffs = sorted(
            [(pk, w["score_card"]["pillar_map"][pk]["pts"] - r2["score_card"]["pillar_map"][pk]["pts"], w["score_card"]["pillar_map"][pk]["label"])
             for pk in ("cycle", "trend", "business", "setup", "valuation")],
            key=lambda x: x[1], reverse=True,
        )
        edge_bits = [f"{lbl} ({d:+.1f} pts)" for _, d, lbl in diffs[:2] if d > 0.3]
        starter_rs = 50_000 if w["half_sz"] else 100_000
        qty_1l = int(starter_rs / w["price"]) if (w["price"] and w["price"] > 0) else 0
        div_warn = f" ⚠️ Note: you already hold {w['sec_held_n']} active stock(s) in {w['industry']}." if w["sec_held_n"] >= 2 else ""
        w_px_str = f"₹{w['price']:,.1f}" if w.get("price") is not None else "—"
        alloc = {
            "cash_override": False,
            "winner": w["bare"],
            "winner_ticker": w["ticker"],
            "headline": f"🏆 Next ₹1L Allocation Winner: `{w['bare']}` ({w['score_card']['total']}/100 · Grade {w['score_card']['grade']} · {w['score_card']['sleeve']})",
            "detail": (
                f"**Beats `{r2['bare']}` ({delta_pts:+d} pts)** via {', '.join(edge_bits) or 'cleaner risk & zero warnings'}. "
                f"**₹1L Ticket:** {'½-size ₹50k' if w['half_sz'] else '₹1.0L'} (~{qty_1l} sh @ {w_px_str}) · "
                f"{w['stop_brief']} · Val v5 `{w['val_card'].get('verdict', '—')}`.{div_warn}"
            ),
        }

    # Build 5 Clean Grouped Matrices (each with Metric | Stock 1..N | 🏆 Edge)
    def _make_df(rows_spec: list[tuple[str, list[str], str]]) -> pd.DataFrame:
        out_rows = []
        for label, cell_vals, edge in rows_spec:
            d = {"Metric": label}
            for b, cv in zip(bares, cell_vals):
                d[b] = cv
            d["🏆 Edge"] = edge
            out_rows.append(d)
        return pd.DataFrame(out_rows)

    # Group 1: Score & Verdict
    g1_rows = [
        ("Composite Rating (/100)",
         [f"{c['score_card']['total']}/100 (Grade {c['score_card']['grade']})" + (f" · 🛑 Cap≤{c['score_card']['veto_cap']['cap']}" if c['score_card']['veto_cap'] else "") for c in cards],
         _pick_edge(bares, [c["score_card"]["total"] for c in cards])),
        ("Mandate Sleeve", [c["score_card"]["sleeve"] for c in cards], "—"),
        (f"P1 · Sector & Cycle (/{_PW['cycle']})", [f"{c['score_card']['pillar_map']['cycle']['pts']:.1f}/{_PW['cycle']} ({c['score_card']['pillar_map']['cycle']['note']})" for c in cards],
         _pick_edge(bares, [c["score_card"]["pillar_map"]["cycle"]["pts"] for c in cards])),
        (f"P2 · Trend & RS (/{_PW['trend']})", [f"{c['score_card']['pillar_map']['trend']['pts']:.1f}/{_PW['trend']} ({c['score_card']['pillar_map']['trend']['note']})" for c in cards],
         _pick_edge(bares, [c["score_card"]["pillar_map"]["trend"]["pts"] for c in cards])),
        (f"P3 · Quality & PIT (/{_PW['business']})", [f"{c['score_card']['pillar_map']['business']['pts']:.1f}/{_PW['business']} ({c['score_card']['pillar_map']['business']['note']})" for c in cards],
         _pick_edge(bares, [c["score_card"]["pillar_map"]["business"]["pts"] for c in cards])),
        (f"P4 · Tactical Setup (/{_PW['setup']})", [f"{c['score_card']['pillar_map']['setup']['pts']:.1f}/{_PW['setup']} ({c['score_card']['pillar_map']['setup']['note']})" for c in cards],
         _pick_edge(bares, [c["score_card"]["pillar_map"]["setup"]["pts"] for c in cards])),
        (f"P5 · Valuation v5 (/{_PW['valuation']})", [f"{c['score_card']['pillar_map']['valuation']['pts']:.1f}/{_PW['valuation']} ({c['score_card']['pillar_map']['valuation']['note']})" for c in cards],
         _pick_edge(bares, [c["score_card"]["pillar_map"]["valuation"]["pts"] for c in cards])),
    ]

    # Group 2: Sector & Technical Cockpit
    g2_rows = [
        ("Sub-Industry & Weather",
         [f"{c['industry']} · {'🟢' if c['v3_state']=='CLEAN_STAGE2' else '🟡' if c['v3_state']=='SOFT_TRIM_50%' else '🔴' if c['v3_state']=='HARD_EXIT' else '⚪'} {c['v3_state']}" for c in cards],
         _pick_edge(bares, [2 if c["v3_state"] == "CLEAN_STAGE2" else (1 if c["v3_state"] == "SOFT_TRIM_50%" else 0) for c in cards])),
        ("Comp RS / 3M RS",
         [f"Comp {c['comp_rs']:+.1f} · 3M {c['rs_3m']:+.1f}" if (c["comp_rs"] is not None and c["rs_3m"] is not None) else "—" for c in cards],
         _pick_edge(bares, [c["comp_rs"] for c in cards])),
        ("vs 50D / 200D / 52W High",
         [f"{c['d50']:+.1f}% / {c['d200']:+.1f}% / {c['d52w']:+.1f}%" if (c["d50"] is not None and c["d200"] is not None and c["d52w"] is not None) else "—" for c in cards],
         _pick_edge(bares, [c["d52w"] for c in cards])),
        ("Forensics Action & Supply",
         [f"{c['fx_action']} · {c['fx_state']} · {c['fx_supply']}" for c in cards],
         _pick_edge(bares, [c["score_card"]["pillar_map"]["setup"]["pct"] for c in cards])),
        ("Swing Stop & Risk %",
         [c["stop_brief"] for c in cards],
         _pick_edge(bares, [c["risk_pct"] for c in cards], higher_better=False)),
        ("Disaster-Only GTT (-12%/200D)",
         [f"₹{c['disaster_gtt']:,.1f}" if c["disaster_gtt"] else "—" for c in cards], "—"),
        ("RSI / ADX / Delivery %",
         [f"RSI {c['rsi']:.0f}" + (f" · ADX {c['adx']:.0f}" if c["adx"] is not None else "") + (f" · Deliv {c['deliv_pct']:.0f}%" if c["deliv_pct"] is not None else "") if c["rsi"] is not None else "—" for c in cards],
         _pick_edge(bares, [c["deliv_pct"] for c in cards])),
    ]

    # Group 3: PIT Earnings & Smart Money
    g3_rows = [
        ("Business Health (/100)",
         [f"{c['biz_info'].get('verdict', '—').title()} {c['biz_info']['score']:.0f}" if c["biz_info"].get("score") is not None else "—" for c in cards],
         _pick_edge(bares, [c["biz_info"].get("score") for c in cards])),
        ("Latest Quarter (Sales / PAT YoY)",
         [f"{c['biz_info'].get('quarter', '')}: Sales {c['biz_info']['sales_yoy']:+.0f}% · PAT {c['biz_info']['np_yoy']:+.0f}%"
          if (c["biz_info"].get("sales_yoy") is not None and c["biz_info"].get("np_yoy") is not None) else "—" for c in cards],
         _pick_edge(bares, [c["biz_info"].get("np_yoy") for c in cards])),
        ("Operating Margin (OPM %)",
         [f"{c['biz_info']['opm']:.1f}%" if c["biz_info"].get("opm") is not None else "—" for c in cards],
         _pick_edge(bares, [c["biz_info"].get("opm") for c in cards])),
        ("Institutional Flow (FII+DII)",
         [f"{'🟢' if c['inst_info'].get('label')=='ACCUMULATING' else '🔴' if c['inst_info'].get('label')=='DISTRIBUTING' else '⚪'} {c['inst_info'].get('label', '—')} "
          + (f"({c['inst_info']['d_inst_y']:+.1f}pp YoY)" if _sf(c["inst_info"].get("d_inst_y")) is not None else "") for c in cards],
         _pick_edge(bares, [_sf(c["inst_info"].get("d_inst_y")) for c in cards])),
        ("90D Institutional Bulk/Block Deals",
         [f"₹{c['deal_inst_cr']:+,.1f} Cr" if abs(c["deal_inst_cr"]) >= 0.05 else "Flat / None" for c in cards],
         _pick_edge(bares, [c["deal_inst_cr"] if abs(c["deal_inst_cr"]) >= 0.05 else np.nan for c in cards])),
    ]

    # Group 4: Valuation v5.0
    g4_rows = [
        ("Native Track", [c["val_card"].get("track_label", "—") if c["val_card"].get("ok") else "Not Valued" for c in cards], "—"),
        ("Valuation v5 Verdict",
         [f"{c['val_card'].get('verdict', '—')} ({c['val_card'].get('q_grade', '—')})" if c["val_card"].get("ok") else "—" for c in cards],
         _pick_edge(bares, [c["score_card"]["pillar_map"]["valuation"]["pct"] for c in cards])),
        ("Fair Band (Bear – P50 – Bull)",
         [f"₹{c['val_card']['p10']:,.0f} – ₹{c['val_card']['p50']:,.0f} – ₹{c['val_card']['p90']:,.0f} ({c['val_card']['upside_p50']:+.0f}%)"
          if (c["val_card"].get("ok") and c["val_card"].get("p50") and c["val_card"].get("upside_p50") is not None) else "—" for c in cards],
         _pick_edge(bares, [c["val_card"].get("upside_p50") if (c["val_card"].get("ok") and not c["val_card"].get("trap_flags")) else np.nan for c in cards])),
        ("Priced-In vs Delivered (Exp Gap)",
         [f"{c['val_card']['implied_metric']:.1f}% vs {c['val_card']['delivered_metric']:.1f}% ({c['val_card']['expectations_gap_pp']:+.1f} pp)"
          if (c["val_card"].get("ok") and c["val_card"].get("expectations_gap_pp") is not None) else "—" for c in cards],
         _pick_edge(bares, [c["val_card"].get("expectations_gap_pp") if c["val_card"].get("ok") else np.nan for c in cards])),
        ("Operating ROIC vs WACC",
         [f"{c['val_card']['roic_op']:.1f}% vs {c['val_card']['wacc']:.1f}%"
          if (c["val_card"].get("ok") and c["val_card"].get("roic_op") is not None and c["val_card"].get("wacc") is not None) else "—" for c in cards],
         _pick_edge(bares, [(c["val_card"]["roic_op"] - c["val_card"]["wacc"]) if (c["val_card"].get("ok") and c["val_card"].get("roic_op") is not None and c["val_card"].get("wacc") is not None) else np.nan for c in cards])),
        ("Zero-Rerate 3Y Upside",
         [f"{c['val_card']['cf_upside_pct']:+.0f}%" if (c["val_card"].get("ok") and c["val_card"].get("cf_upside_pct") is not None) else "—" for c in cards],
         _pick_edge(bares, [c["val_card"].get("cf_upside_pct") if c["val_card"].get("ok") else np.nan for c in cards])),
        ("Trap Guardrails & Cap Cycle",
         [f"🚨 {c['val_card']['trap_flags']}" if c["val_card"].get("trap_flags") else f"✅ Clear · {c['val_card'].get('cap_cycle_state', 'NEUTRAL')}" for c in cards],
         _pick_edge(bares, [0 if c["val_card"].get("trap_flags") else 1 for c in cards])),
    ]

    # Group 5: Scanner & Model-Book X-Ray
    g5_rows = [
        ("Model Books Held (of 6)",
         [", ".join(c["books_held"]) if c["books_held"] else "None" for c in cards],
         _pick_edge(bares, [len(c["books_held"]) for c in cards])),
        ("Technical Setup Radar",
         [", ".join(c["setup_hits"]) if c["setup_hits"] else "None" for c in cards],
         _pick_edge(bares, [len(c["setup_hits"]) for c in cards])),
        ("Scanner X-Ray Tally",
         [f"🟢 {c['n_hits']} Hits · 🔴 {c['n_warnings']} Warnings" for c in cards],
         _pick_edge(bares, [c["n_hits"] - 2 * c["n_warnings"] for c in cards])),
        ("Active Warnings / Vetoes",
         ["; ".join(f"{w['Engine / Scanner']}" for w in c["xray"]["warnings"][:3]) or "✅ None" for c in cards],
         _pick_edge(bares, [c["n_warnings"] for c in cards], higher_better=False)),
        ("Liquidity & Surveillance",
         [(f"₹{c['liq_cr']:.1f} Cr/d" if c["liq_cr"] is not None else "—") + (f" · {c['nse_flags']}" if c["nse_flags"] else " · Clean") for c in cards],
         _pick_edge(bares, [c["liq_cr"] for c in cards])),
    ]

    grouped = {
        "🏆 Score & Verdict": _make_df(g1_rows),
        "🎛️ Sector & Technicals": _make_df(g2_rows),
        "📊 PIT Earnings & Flows": _make_df(g3_rows),
        "💰 Valuation v5.0": _make_df(g4_rows),
        "📡 Scanner X-Ray": _make_df(g5_rows),
    }
    full_matrix = pd.concat(
        [d.assign(Section=sec_name)[["Section"] + list(d.columns)] for sec_name, d in grouped.items()],
        ignore_index=True,
    )

    return {
        "ok": True,
        "tickers": norm_tks,
        "bares": bares,
        "cards": cards,
        "pillar_crowns": pillar_crowns,
        "card_badges": card_badges,
        "allocation": alloc,
        "grouped_matrices": grouped,
        "full_matrix": full_matrix,
    }
