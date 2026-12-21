"""
Pattern engine — statistical "situations" + stock-specific & peer chart-history analogs.

Pure pandas (no Streamlit, no LLM required), shared by:
  - Dashboard tab: Analysis Lab -> 🧬 Pattern Lab (`utils/pattern_lab_ui.py`)
  - Deep Dive flag box (`views/deep_dive_and_misc.py`)
  - CLI (`pattern_cli.py`) & Antigravity / Claude skills (`/stock-pattern-analysis`)
  - MCP tool (`get_pattern_analogs` in `utils/agent_tools.py` & `dashboard_mcp.py`)

Four layers (100% causal — every state feature uses data available at close of day t):
1. SITUATIONS: 21 named chart situations (Claude's 50-DMA dip-depth family + 200-DMA / breakouts /
   bases + our proven Winner-Capture signals: Tight Spring Coil, 100-DMA Support Test,
   5d < 100-DMA Cyclical Exit Watch, 3d < 200-DMA Compounder Exit Watch, Parabolic Climax Warning).
2. OWN-STOCK ANALOGS (`find_analogs`): nearest-neighbour days in THIS stock's own history, enriched
   with strict point-in-time (PIT) annual (+92d) & quarterly (+48d) fundamentals, FII/DII/Retail
   shareholding flows, and real NSE Delivery %.
3. PEER-STOCK TWINS (`find_peer_twins`): cross-sectional nearest-neighbour days across OTHER NSE
   stocks (same sub-industry first, falling back to liquid NSE peers) so young listings like
   MANORAMA get a robust 20–30 stock base rate instead of a tiny 4–5 match sample.
4. SECTOR-ADAPTIVE EXIT WATCH: classifies stock/sector into Cyclical (`5d < 100-DMA`) vs Compounder
   (`3d < 200-DMA`) + flags Climax/Squat exhaustion (`>=50%` over 200-DMA).
"""
from __future__ import annotations

import glob
import os
import time
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIB_STATS = os.path.join(ROOT, "data", "pattern_library_stats.csv")
LIB_FLAGS = os.path.join(ROOT, "data", "pattern_flags_latest.csv")
FUND_CACHE = os.path.join(ROOT, "data", "fundamentals_cache.csv")
FUND_ANNUAL = os.path.join(ROOT, "data", "fundamentals_annual.csv")
FUND_ANNUAL_EXTRA = os.path.join(ROOT, "data", "fundamentals_annual_extra.csv")
FUND_QTR = os.path.join(ROOT, "data", "fundamentals_quarterly.csv")
CYCLE_PULSE = os.path.join(ROOT, "data", "sub_industry_cycle_pulse.csv")
DELIV_20D = os.path.join(ROOT, "data", "nse", "delivery_20d.parquet")
NIFTY1000 = os.path.join(ROOT, "data", "nifty1000_list.csv")

ANNUAL_PIT_LAG_DAYS = 92
QTR_PIT_LAG_DAYS = 48

COOLDOWN = 15            # sessions between counted events of the same situation per stock
MIN_TURNOVER_CR = 1.0    # liquidity floor (63d median daily turnover, Rs crore)

# Market-cap buckets (Rs crore), roughly aligned to AMFI large/mid cut-offs.
CAP_BUCKETS = [
    (100_000, "Large (>₹1L cr)"),
    (30_000, "Mid (₹30k–1L cr)"),
    (5_000, "Small (₹5k–30k cr)"),
    (0, "Micro (<₹5k cr)"),
]

# Cyclical / credit-cycle sub-industry buckets for discretionary Exit Watch guidance
CYCLICAL_KEYWORDS = (
    "metal", "steel", "aluminium", "copper", "zinc", "mining", "coal",
    "oil", "gas", "petro", "refin", "chemical", "fertiliz", "sugar",
    "cement", "paper", "textile", "shipping", "construction", "infra",
    "realty", "real estate", "power", "defence", "aerospace", "capital goods",
    "heavy electrical", "electrical equipment", "industrial",
    "psu bank", "finance", "nbfc", "microfinance", "small finance", "housing finance",
    "hotel", "hospitality", "leisure", "lodging", "resort",
)

_NIFTY_CACHE: Dict[Tuple[str, str], Tuple[float, pd.Series]] = {}
_NIFTY_CACHE_TTL_SEC = 1800  # 30-min TTL so long-running MCP daemon refreshes post-EOD
_HISTORY_CACHE: Dict[Tuple[str, str, str], Tuple[float, pd.DataFrame]] = {}
_HISTORY_CACHE_TTL_SEC = 900  # 15-min TTL (capped at 48 symbols) to avoid redundant Yahoo downloads
_PEER_SYM_FEAT_CACHE: Dict[Tuple[str, str], Optional[Dict[str, Any]]] = {}

MIN_MATCH_SIMILARITY = 60.0   # 100/(1+dist) >= 60  <=>  dist <= 0.667; never pad with weak matches!
MAX_MATCH_DIST = (100.0 / MIN_MATCH_SIMILARITY) - 1.0

SR_PIVOT_W = 7        # +/-7 sessions (~3 calendar weeks) to define swing highs/lows; confirmed causally at p + 7
SR_LOOKBACK = 630     # ~2.5 years of price memory for horizontal shelves
SR_ZONE_BAND = 0.06   # cluster swing pivots within a 6% band (+/-3% around zone center)
SR_MIN_VISIT_GAP = 20 # >=20 sessions (~1 month) between distinct touches of the same shelf


def cap_bucket(mcap_cr: Any) -> str:
    if mcap_cr is None or not np.isfinite(mcap_cr) or mcap_cr <= 0:
        return "Unknown"
    for floor, name in CAP_BUCKETS:
        if mcap_cr >= floor:
            return name
    return "Unknown"


def to_yf(ticker: str) -> str:
    t = str(ticker or "").strip().upper()
    return t if t.endswith((".NS", ".BO")) or t.startswith("^") else t + ".NS"


def bare_sym(ticker: str) -> str:
    return str(ticker or "").strip().upper().replace(".NS", "").replace(".BO", "")


def exit_archetype_for_industry(sub_industry: str) -> Dict[str, str]:
    """Classify discretionary exit watch rule (Cyclical: 5d < 100-DMA vs Compounder: 3d < 200-DMA)."""
    s = str(sub_industry or "").lower()
    if any(k in s for k in CYCLICAL_KEYWORDS):
        return {
            "archetype": "Cyclical / Capex Wave",
            "rule": "5 consecutive closes below 100-DMA",
            "dma": "100-DMA",
            "days": "5",
            "note": (
                "Cyclical & theme winners peak sharply and give back fast once momentum cracks. "
                "Waiting for 5 days below the 100-day average avoids 1-day shakeouts while protecting profits."
            ),
        }
    return {
        "archetype": "Structural Compounder",
        "rule": "3 consecutive closes below 200-DMA",
        "dma": "200-DMA",
        "days": "3",
        "note": (
            "Multi-year compounders routinely dip below the 50-DMA and even touch the 100-DMA mid-trend. "
            "Waiting for 3 closes below the 200-day average keeps you on board for 2x–5x runs."
        ),
    }


def _file_mtime(path: str) -> float:
    try:
        return os.path.getmtime(path)
    except OSError:
        return -1.0


def _nse_data_sig(root: str = ROOT) -> Tuple[str, int, float]:
    """Freshness signature for local NSE prices (auto-invalidates caches after EOD git pull)."""
    abs_root = os.path.abspath(root)
    mfiles = sorted(glob.glob(os.path.join(root, "data", "nse", "prices", "*.parquet")))
    dfiles = sorted(glob.glob(os.path.join(root, "data", "nse", "prices", "d", "*.parquet")))
    last_f = dfiles[-1] if dfiles else (mfiles[-1] if mfiles else "")
    return (abs_root, len(mfiles) + len(dfiles), _file_mtime(last_f) if last_f else -1.0)


# --------------------------------------------------------------------------- features
def _rsi(c: pd.Series, n: int = 14) -> pd.Series:
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rsi = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    rsi = np.where((dn == 0) & (up > 0), 100.0, np.where((dn == 0) & (up == 0), 50.0, rsi))
    return pd.Series(rsi, index=c.index)


def _consec_true(mask: pd.Series) -> pd.Series:
    """Count consecutive True sessions ending at each bar (strictly causal)."""
    arr = mask.fillna(False).astype(bool).values
    out = np.zeros(len(arr), dtype=int)
    run = 0
    for i, val in enumerate(arr):
        run = run + 1 if val else 0
        out[i] = run
    return pd.Series(out, index=mask.index)


def _detect_pivots(h: np.ndarray, l: np.ndarray, w: int = SR_PIVOT_W) -> List[Tuple[int, float, str]]:
    """Find local swing highs & lows using a +/-w window.
    STRICTLY CAUSAL USE: a pivot at bar `p` is ONLY visible at bars `t >= p + w`."""
    n = len(h)
    if n < 2 * w + 5:
        return []
    win = 2 * w + 1
    hs = pd.Series(h)
    ls = pd.Series(l)
    roll_hi = hs.rolling(win, center=True).max().values
    roll_lo = ls.rolling(win, center=True).min().values
    pivs: List[Tuple[int, float, str]] = []
    last_hi = -10 ** 6
    last_lo = -10 ** 6
    for p in range(w, n - w):
        if np.isfinite(h[p]) and h[p] == roll_hi[p] and (p - last_hi) >= w:
            pivs.append((p, float(h[p]), "H"))
            last_hi = p
        if np.isfinite(l[p]) and l[p] == roll_lo[p] and (p - last_lo) >= w:
            pivs.append((p, float(l[p]), "L"))
            last_lo = p
    pivs.sort(key=lambda x: x[0])
    return pivs


def _cluster_shelves(pivs: List[Tuple[int, float, str]], band: float = SR_ZONE_BAND, min_gap: int = SR_MIN_VISIT_GAP) -> List[Dict[str, Any]]:
    """Cluster confirmed swing pivots into horizontal price-memory shelves (>=2 distinct visits)."""
    if len(pivs) < 2:
        return []
    by_px = sorted(pivs, key=lambda x: x[1])
    clusters: List[List[Tuple[int, float, str]]] = []
    cur = [by_px[0]]
    anchor = by_px[0][1]
    for item in by_px[1:]:
        if anchor > 0 and item[1] <= anchor * (1.0 + band):
            cur.append(item)
        else:
            clusters.append(cur)
            cur = [item]
            anchor = item[1]
    clusters.append(cur)

    shelves: List[Dict[str, Any]] = []
    for cl in clusters:
        cl_t = sorted(cl, key=lambda x: x[0])
        visits: List[Tuple[int, float, str]] = []
        for idx, px, kind in cl_t:
            if not visits or (idx - visits[-1][0]) >= min_gap:
                visits.append((idx, px, kind))
            elif visits[-1][2] != kind and (idx - visits[-1][0]) >= 10:
                # Opposite-polarity flip (high -> low or low -> high) at least 2 weeks apart
                visits.append((idx, px, kind))
        if len(visits) < 2:
            continue
        prices = sorted(v[1] for v in visits)
        m = len(prices)
        med = prices[m // 2] if (m & 1) else 0.5 * (prices[m // 2 - 1] + prices[m // 2])
        n_h = sum(1 for v in visits if v[2] == "H")
        n_l = m - n_h
        shelves.append({
            "level": float(med),
            "zone_low": float(prices[0]),
            "zone_high": float(prices[-1]),
            "touches": m,
            "n_highs": n_h,
            "n_lows": n_l,
            "polarity": bool(n_h >= 1 and n_l >= 1),
            "last_idx": int(visits[-1][0]),
            "visits": visits,
        })
    shelves.sort(key=lambda s: s["level"])
    return shelves


def _pick_sr_for_bar(shelves: List[Dict[str, Any]], close_t: float, approach_px: float = np.nan):
    """Pick nearest horizontal Support Floor & Overhead Resistance Ceiling for bar `t` (strictly causal).
    Uses `approach_px` (median close of prior 15 sessions) to resolve mixed/polarity shelves cleanly:
    approaching a shelf from BELOW = Overhead Ceiling (resistance); from ABOVE = Support Floor."""
    sup = None
    res = None
    if not shelves or not np.isfinite(close_t) or close_t <= 0:
        return sup, res

    has_app = np.isfinite(approach_px) and approach_px > 0
    sup_cands = []
    res_cands = []
    for s in shelves:
        lvl = s["level"]
        in_test_band = (close_t * 0.98 <= lvl <= close_t * 1.02)
        if in_test_band and has_app:
            # Resolve polarity directly from approach direction (prevents rallying UP into an old-floor wall being called "support")
            if approach_px < lvl * 0.995:
                res_cands.append(s)
                continue
            elif approach_px > lvl * 1.005:
                if s["n_lows"] >= 1 or s.get("cleared", False):
                    sup_cands.append(s)
                    continue
        if lvl <= close_t * 1.02 and (s["n_lows"] >= 1 or s.get("cleared", False)):
            sup_cands.append(s)
        elif lvl >= close_t * 0.98:
            if lvl > close_t or (s["n_highs"] >= 1 and not s.get("cleared", False)):
                res_cands.append(s)

    if sup_cands:
        sup = max(sup_cands, key=lambda s: s["level"])
    if res_cands:
        res_filt = [s for s in res_cands if s is not sup]
        if res_filt:
            res = min(res_filt, key=lambda s: s["level"])
    return sup, res


def _init_shelf_cleared(shelves: List[Dict[str, Any]], h: np.ndarray, t: int) -> None:
    """Initialize running `cleared` flag on freshly clustered shelves up to bar `t` (strictly causal)."""
    for s in shelves:
        lo_i = min(t, s["last_idx"] + 1)
        thr = s["level"] * 1.03
        s["cleared"] = bool(lo_i <= t and float(np.nanmax(h[lo_i:t + 1])) >= thr)
        s["clear_thr"] = thr


def _add_sr_features(d: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal horizontal Support/Resistance shelf features for every bar.
    Fast O(N + P log P): re-clusters only when a pivot confirms/expires and updates `cleared` in O(1)."""
    n = len(d)
    c = d["close"].values.astype(float)
    h = d["high"].values.astype(float)
    l = d["low"].values.astype(float)

    sup_lvl = np.full(n, np.nan)
    res_lvl = np.full(n, np.nan)
    sup_tch = np.zeros(n, dtype=float)
    res_tch = np.zeros(n, dtype=float)
    sup_pol = np.zeros(n, dtype=bool)

    pivs = _detect_pivots(h, l, w=SR_PIVOT_W)
    app_arr = pd.Series(c).shift(1).rolling(15, min_periods=5).median().values
    if pivs:
        n_p = len(pivs)
        add_i = 0
        rem_i = 0
        active_shelves: List[Dict[str, Any]] = []
        dirty = False
        last_rebuild = -100
        for t in range(n):
            while add_i < n_p and (pivs[add_i][0] + SR_PIVOT_W) <= t:
                add_i += 1
                dirty = True
            while rem_i < add_i and (pivs[rem_i][0] + SR_LOOKBACK) < t:
                rem_i += 1
                dirty = True
            if dirty and ((t - last_rebuild) >= 10 or t == n - 1 or not active_shelves):
                active_shelves = _cluster_shelves(pivs[rem_i:add_i])
                _init_shelf_cleared(active_shelves, h, t)
                dirty = False
                last_rebuild = t
            elif active_shelves:
                ht = h[t]
                if np.isfinite(ht):
                    for s in active_shelves:
                        if not s["cleared"] and ht >= s["clear_thr"]:
                            s["cleared"] = True
            if not active_shelves:
                continue
            sup, res = _pick_sr_for_bar(active_shelves, c[t], app_arr[t])
            if sup is not None:
                sup_lvl[t] = sup["level"]
                sup_tch[t] = sup["touches"]
                sup_pol[t] = sup["polarity"] or (sup["n_highs"] >= 1)
            if res is not None:
                res_lvl[t] = res["level"]
                res_tch[t] = res["touches"]

    d["sr_sup_level"] = sup_lvl
    d["sr_res_level"] = res_lvl
    d["sr_sup_touches"] = sup_tch
    d["sr_res_touches"] = res_tch
    d["sr_sup_polarity"] = sup_pol
    d["dist_sup"] = c / np.where(sup_lvl > 0, sup_lvl, np.nan) - 1.0
    d["dist_res"] = np.where(c > 0, res_lvl / c - 1.0, np.nan)
    # Bounded features for pattern matching (0.35 = "open air" when no nearby shelf exists)
    d["dist_sup_clip"] = d["dist_sup"].clip(-0.05, 0.35).fillna(0.35)
    d["dist_res_clip"] = d["dist_res"].clip(-0.05, 0.35).fillna(0.35)
    d["at_sup_shelf"] = (d["sr_sup_touches"] >= 2) & (d["dist_sup"] >= -0.025) & (d["dist_sup"] <= 0.035)
    d["at_res_shelf"] = (d["sr_res_touches"] >= 2) & (d["dist_res"] >= -0.020) & (d["dist_res"] <= 0.035)
    return d


PRIOR_PEAK_LOOKBACK = 252      # sessions
PRIOR_PEAK_MIN_AGE = 10        # peak must be at least this many sessions old to count as "prior"
PRIOR_PEAK_MIN_GAP_PCT = 1.5   # and at least this far above today's close
PRIOR_PEAK_AT_RES_PCT = 3.5    # within this distance below it counts as "at the ceiling" (same as shelves)


def _prior_peak(h: np.ndarray, close_now: float, t: int, dates) -> Optional[Dict[str, Any]]:
    """Highest high of the last 252 sessions, as a resistance dict shaped like a formatted shelf.

    Returns None when the high is recent (< 10 sessions old: the stock is making new highs) or
    within 1.5% of the close (true Blue Sky)."""
    lo = max(0, t - PRIOR_PEAK_LOOKBACK + 1)
    win = h[lo:t + 1]
    if len(win) < 60 or not np.isfinite(close_now) or close_now <= 0 or not np.isfinite(win).any():
        return None
    k = int(np.nanargmax(win))
    peak = float(win[k])
    idx = lo + k
    if (t - idx) < PRIOR_PEAK_MIN_AGE or peak < close_now * (1.0 + PRIOR_PEAK_MIN_GAP_PCT / 100.0):
        return None
    return {
        "level": round(peak, 2),
        "zone_low": round(peak * 0.985, 2),
        "zone_high": round(peak, 2),
        "dist_pct": round((peak / close_now - 1.0) * 100.0, 1),
        "touches": 1,
        "n_highs": 1,
        "n_lows": 0,
        "role_reversal": False,
        "label": "Prior Peak (52W High)",
        "touch_dates": [f"{dates[idx].strftime('%Y-%m-%d')} (Peak ₹{peak:,.1f})"],
        "prior_peak": True,
    }


def sr_analysis(d: pd.DataFrame) -> Dict[str, Any]:
    """Current horizontal Support/Resistance Price-Memory Shelves + Stock's Own S/R Respect Scorecard.
    100% causal: today's shelves use only confirmed pivots up to bar `n - 1 - SR_PIVOT_W`;
    historical respect stats use only causal `at_sup_shelf` / `at_res_shelf` triggers."""
    n = len(d)
    if n < 60:
        return {"nearest_support": None, "nearest_resistance": None, "prior_peak": None, "all_shelves": [], "respect_scorecard": {}}

    c = d["close"].values.astype(float)
    h = d["high"].values.astype(float)
    l = d["low"].values.astype(float)
    dates = d.index
    t = n - 1
    close_now = float(c[t])

    pivs = _detect_pivots(h, l, w=SR_PIVOT_W)
    active_pivs = [pv for pv in pivs if (t - SR_LOOKBACK) <= pv[0] <= (t - SR_PIVOT_W)]
    shelves = _cluster_shelves(active_pivs)
    _init_shelf_cleared(shelves, h, t)
    app_now = float(np.nanmedian(c[max(0, t - 15):t])) if t >= 5 else np.nan
    sup, res = _pick_sr_for_bar(shelves, close_now, app_now)

    def _fmt_shelf(s: Optional[Dict[str, Any]], kind: str) -> Optional[Dict[str, Any]]:
        if s is None:
            return None
        dist_pct = ((close_now / s["level"] - 1.0) * 100.0) if kind == "support" else ((s["level"] / close_now - 1.0) * 100.0)
        tdates = [
            f"{dates[idx].strftime('%Y-%m-%d')} ({'Ceiling' if k == 'H' else 'Floor'} ₹{px:,.1f})"
            for idx, px, k in s["visits"]
        ]
        is_rev = bool(s["polarity"] or (kind == "support" and s["n_highs"] >= 1) or (kind == "resistance" and s["n_lows"] >= 1))
        return {
            "level": round(s["level"], 2),
            "zone_low": round(s["zone_low"], 2),
            "zone_high": round(s["zone_high"], 2),
            "dist_pct": round(float(dist_pct), 1),
            "touches": s["touches"],
            "n_highs": s["n_highs"],
            "n_lows": s["n_lows"],
            "role_reversal": is_rev,
            "label": "Old Ceiling -> New Floor" if (kind == "support" and is_rev) else (
                "Old Floor -> New Ceiling" if (kind == "resistance" and is_rev) else (
                    "Multi-Touch Floor" if kind == "support" else "Multi-Touch Ceiling"
                )
            ),
            "touch_dates": tdates,
        }

    # A single prior 52-week peak is real overhead supply. In a 2019-26 Stage-2 study (16,951 setups)
    # stocks 2-5% under a lone prior peak were rejected >=8% before breaking it 34% of the time vs
    # 31% under a multi-touch shelf, so it must not read as "Blue Sky".
    prior_peak = _prior_peak(h, close_now, t, dates)
    res_fmt = _fmt_shelf(res, "resistance")
    if prior_peak and (res_fmt is None or prior_peak["level"] < res_fmt["zone_low"]):
        res_fmt = prior_peak
    at_res_now = bool(d["at_res_shelf"].iloc[-1]) or bool(
        res_fmt and res_fmt.get("prior_peak") and res_fmt["dist_pct"] <= PRIOR_PEAK_AT_RES_PCT
    )

    near_shelves = []
    for s in sorted(shelves, key=lambda x: abs(x["level"] / close_now - 1.0))[:6]:
        if abs(s["level"] / close_now - 1.0) <= 0.40:
            k_lbl = "support" if s["level"] <= close_now * 1.02 else "resistance"
            near_shelves.append(_fmt_shelf(s, k_lbl))
    near_shelves.sort(key=lambda x: x["level"])

    # ---- Stock's Own S/R Respect Scorecard (strictly causal past tests, 20-session cooldown) ----
    def _cooldown_mask(mask_s: pd.Series, cd: int = 20) -> np.ndarray:
        arr = mask_s.fillna(False).values.astype(bool)
        out = np.zeros(len(arr), dtype=bool)
        last = -10 ** 6
        for i in np.flatnonzero(arr):
            if i - last >= cd and i + 21 < len(arr):
                out[i] = True
                last = i
        return out

    def _sup_stats(sub: pd.DataFrame) -> Dict[str, Any]:
        if sub.empty:
            return {"n": 0}
        f63 = sub["fwd63"].dropna()
        f21 = sub["fwd21"].dropna()
        held = sub["x_hold_sup_21"].dropna()
        return {
            "n": int(len(sub)),
            "held_21d_pct": round(float(held.mean()) * 100.0, 0) if len(held) else None,
            "broke_21d_pct": round(float((1.0 - held.mean())) * 100.0, 0) if len(held) else None,
            "up_1m_pct": round(float((f21 > 0).mean()) * 100.0, 0) if len(f21) else None,
            "up_3m_pct": round(float((f63 > 0).mean()) * 100.0, 0) if len(f63) else None,
            "med_1m_pct": round(float(f21.median()) * 100.0, 1) if len(f21) else None,
            "med_3m_pct": round(float(f63.median()) * 100.0, 1) if len(f63) else None,
            "med_mae63_pct": round(float(sub["mae63"].dropna().median()) * 100.0, 1) if sub["mae63"].notna().any() else None,
        }

    def _res_stats(sub: pd.DataFrame) -> Dict[str, Any]:
        if sub.empty:
            return {"n": 0}
        f63 = sub["fwd63"].dropna()
        f21 = sub["fwd21"].dropna()
        brk = sub["x_break_res_21"].dropna()
        return {
            "n": int(len(sub)),
            "broke_out_21d_pct": round(float(brk.mean()) * 100.0, 0) if len(brk) else None,
            "rejected_21d_pct": round(float((1.0 - brk.mean())) * 100.0, 0) if len(brk) else None,
            "up_3m_pct": round(float((f63 > 0).mean()) * 100.0, 0) if len(f63) else None,
            "med_1m_pct": round(float(f21.median()) * 100.0, 1) if len(f21) else None,
            "med_3m_pct": round(float(f63.median()) * 100.0, 1) if len(f63) else None,
        }

    sup_ev = d.loc[_cooldown_mask(d["at_sup_shelf"])]
    res_ev = d.loc[_cooldown_mask(d["at_res_shelf"])]

    recent_sup = []
    for dt_i, r in sup_ev.tail(6).iterrows():
        recent_sup.append({
            "date": dt_i.strftime("%Y-%m-%d"),
            "close": round(float(r["close"]), 2),
            "shelf": round(float(r["sr_sup_level"]), 2) if pd.notna(r["sr_sup_level"]) else None,
            "touches": int(r["sr_sup_touches"]),
            "vs_200dma": "Above 200D" if (pd.notna(r["d200"]) and r["d200"] >= 0) else "Below 200D",
            "held_21d": bool(r["x_hold_sup_21"] == 1.0) if pd.notna(r.get("x_hold_sup_21")) else None,
            "fwd_1m_pct": round(float(r["fwd21"]) * 100.0, 1) if pd.notna(r["fwd21"]) else None,
            "fwd_3m_pct": round(float(r["fwd63"]) * 100.0, 1) if pd.notna(r["fwd63"]) else None,
        })

    sup_all = _sup_stats(sup_ev)
    sup_abv = _sup_stats(sup_ev[sup_ev["d200"] >= 0])
    sup_blw = _sup_stats(sup_ev[sup_ev["d200"] < 0])
    res_all = _res_stats(res_ev)

    # Prominent S/R Respect Badge (our #1 proven separator in the 36-sample blind study: >=60% vs <50%)
    above_200_now = bool(pd.notna(d["d200"].iloc[-1]) and d["d200"].iloc[-1] >= 0)
    if above_200_now and sup_abv.get("n", 0) >= 5 and sup_abv.get("held_21d_pct") is not None:
        r_src, r_regime = sup_abv, "Above 200-DMA"
    elif (not above_200_now) and sup_blw.get("n", 0) >= 5 and sup_blw.get("held_21d_pct") is not None:
        r_src, r_regime = sup_blw, "Below 200-DMA"
    elif sup_all.get("n", 0) >= 5 and sup_all.get("held_21d_pct") is not None:
        r_src, r_regime = sup_all, "All History"
    else:
        r_src, r_regime = None, "Insufficient"

    if r_src is None:
        r_tier = "INSUFFICIENT"
        r_pct = None
        r_n = int(sup_all.get("n", 0))
        r_badge = f"⚪ Insufficient S/R History (n={r_n})"
        r_note = "Fewer than 5 past horizontal floor tests — rely on moving averages and peer stocks."
    else:
        r_pct = float(r_src["held_21d_pct"])
        r_n = int(r_src["n"])
        if r_pct >= 60.0:
            r_tier = "HIGH"
            r_badge = f"🟢 High S/R Respect ({r_pct:.0f}% · {r_regime}, n={r_n})"
            r_note = "Historically respects horizontal floors cleanly (in our blind study, ≥60% stocks had +11.6 pp better 3M returns and shallower dips)."
        elif r_pct >= 50.0:
            r_tier = "MIXED"
            r_badge = f"🟡 Mixed S/R Respect ({r_pct:.0f}% · {r_regime}, n={r_n})"
            r_note = "Holds horizontal floors roughly half the time — wait for a bounce confirmation rather than blind limit orders."
        else:
            r_tier = "LOW"
            r_badge = f"🔴 Low / Whippy S/R Respect ({r_pct:.0f}% · {r_regime}, n={r_n})"
            r_note = "Routinely undercuts horizontal floors (breaks >5% within a month more than half the time) — avoid tight stops right under support."

    return {
        "nearest_support": _fmt_shelf(sup, "support"),
        "nearest_resistance": res_fmt,
        "prior_peak": prior_peak,
        "at_support_now": bool(d["at_sup_shelf"].iloc[-1]),
        "at_resistance_now": at_res_now,
        "respect_tier": r_tier,
        "respect_pct": r_pct,
        "respect_n": r_n,
        "respect_regime": r_regime,
        "respect_badge": r_badge,
        "respect_note": r_note,
        "all_shelves": near_shelves,
        "respect_scorecard": {
            "support_all": sup_all,
            "support_above_200d": sup_abv,
            "support_below_200d": sup_blw,
            "resistance_all": res_all,
            "recent_support_tests": recent_sup,
        },
    }


def add_features(df: pd.DataFrame, nifty: Optional[pd.Series] = None) -> pd.DataFrame:
    """df: one ticker, DatetimeIndex, columns open/high/low/close/volume (+ optional deliv_pct).
    Returns copy with causal state features + forward outcomes (fwd_* / mae / mfe / extras)."""
    d = df.sort_index().copy()
    c = pd.to_numeric(d["close"], errors="coerce")
    h = pd.to_numeric(d["high"], errors="coerce")
    l = pd.to_numeric(d["low"], errors="coerce")
    o = pd.to_numeric(d["open"], errors="coerce")
    v = pd.to_numeric(d["volume"], errors="coerce").astype(float)
    d["close"], d["high"], d["low"], d["open"], d["volume"] = c, h, l, o, v

    d["ma20"] = c.rolling(20).mean()
    d["ma50"] = c.rolling(50).mean()
    d["ma100"] = c.rolling(100).mean()
    d["ma200"] = c.rolling(200).mean()
    d["d50"] = c / d["ma50"] - 1
    d["d100"] = c / d["ma100"] - 1
    d["d200"] = c / d["ma200"] - 1
    d["ma50_slope"] = d["ma50"] / d["ma50"].shift(20) - 1
    d["high252"] = h.rolling(252, min_periods=120).max()
    d["dd"] = c / d["high252"] - 1
    for k in (5, 21, 63, 126, 252):
        d[f"ret{k}"] = c / c.shift(k) - 1
    d["vavg50"] = v.rolling(50).mean().shift(1)
    d["vol_x"] = v / d["vavg50"].replace(0, np.nan)
    v63 = v.rolling(63).mean().replace(0, np.nan)
    d["vratio"] = (v.rolling(20).mean() / v63).replace([np.inf, -np.inf], np.nan)
    d["vratio10"] = (v.rolling(10).mean() / v63).replace([np.inf, -np.inf], np.nan)

    # Tight Spring Coil (VolComp_Vel): 20d daily range / 63d daily range
    day_rng = (h - l) / c.replace(0, np.nan)
    d["volcomp"] = day_rng.rolling(20, min_periods=15).mean() / day_rng.rolling(63, min_periods=40).mean().replace(0, np.nan)
    d["vol20"] = c.pct_change().rolling(20).std() * np.sqrt(252)
    d["volrel"] = d["vol20"] / d["vol20"].rolling(252, min_periods=120).median()
    d["rsi14"] = _rsi(c)
    bbw = 4 * c.rolling(20).std() / d["ma20"]
    d["bbw_rank"] = bbw.rolling(252, min_periods=120).rank(pct=True)

    d["above50_60"] = (c > d["ma50"]).astype(float).rolling(60).sum().shift(1)
    d["below200_120"] = (c < d["ma200"]).astype(float).rolling(120).sum().shift(1)
    d["consec_below_50"] = _consec_true(c < d["ma50"])
    d["consec_below_100"] = _consec_true(c < d["ma100"])
    d["consec_below_200"] = _consec_true(c < d["ma200"])

    d["turnover_cr"] = (c * v).rolling(63, min_periods=40).median() / 1e7
    nh = c >= c.rolling(252, min_periods=120).max()
    last_nh = pd.Series(np.where(nh, np.arange(len(d)), np.nan), index=d.index).ffill().shift(1)
    d["days_since_nh"] = np.arange(len(d)) - last_nh
    d["is_nh"] = nh

    # Parabolic Climax / Squat detector: >=50% over 200D + either wide-range churn/squat or >=25% over 50D
    # Handle upper/lower circuit locks (h == l) cleanly: +chg lock = 1.0 (NOT a squat), -chg lock = 0.0
    prev_c = c.shift(1)
    close_pos = (c - l) / (h - l).replace(0, np.nan)
    flat_bar = (h == l) & c.notna() & prev_c.notna()
    close_pos = close_pos.where(~(flat_bar & (c > prev_c)), 1.0)
    close_pos = close_pos.where(~(flat_bar & (c < prev_c)), 0.0)
    squat_bar = (d["vol_x"] >= 2.0) & (close_pos <= 0.45)
    d["climax_squat"] = (d["d200"] >= 0.50) & (squat_bar | (d["d50"] >= 0.25))

    if "deliv_pct" in d.columns:
        d["deliv_pct"] = pd.to_numeric(d["deliv_pct"], errors="coerce")
        d["deliv_20m"] = d["deliv_pct"].rolling(20, min_periods=5).median()
    else:
        d["deliv_pct"] = np.nan
        d["deliv_20m"] = np.nan

    if nifty is not None and not nifty.empty:
        n = nifty.reindex(d.index).ffill()
        d["nifty_d200"] = n / n.rolling(200).mean() - 1
        d["rs63"] = d["ret63"] - (n / n.shift(63) - 1)
        rs_line = c / n.replace(0, np.nan)
        d["rs126_nh"] = rs_line >= rs_line.rolling(126, min_periods=90).max()
    else:
        d["nifty_d200"] = np.nan
        d["rs63"] = np.nan
        d["rs126_nh"] = False

    # Causal Horizontal Support & Resistance Price-Memory Shelves
    d = _add_sr_features(d)

    # ---- forward outcomes (statistics only; strictly never used as features) ----
    for k in (21, 63, 126):
        d[f"fwd{k}"] = c.shift(-k) / c - 1
    rev_low = l[::-1].rolling(63, min_periods=40).min()[::-1].shift(-1)
    rev_high = h[::-1].rolling(63, min_periods=40).max()[::-1].shift(-1)
    d["mae63"], d["mfe63"] = rev_low / c - 1, rev_high / c - 1
    d["mae21"] = l[::-1].rolling(21, min_periods=15).min()[::-1].shift(-1) / c - 1
    fwd_min_c21 = c[::-1].rolling(21, min_periods=15).min()[::-1].shift(-1)
    fwd_max_c21 = c[::-1].rolling(21, min_periods=15).max()[::-1].shift(-1)
    d["x_hold_sup_21"] = np.where(d["sr_sup_level"].notna() & fwd_min_c21.notna(), (fwd_min_c21 >= d["sr_sup_level"] * 0.95).astype(float), np.nan)
    d["x_break_res_21"] = np.where(d["sr_res_level"].notna() & fwd_max_c21.notna(), (fwd_max_c21 >= d["sr_res_level"] * 1.03).astype(float), np.nan)
    above50 = (c > d["ma50"]).astype(float)
    d["x_reclaim50_20"] = above50[::-1].rolling(20, min_periods=15).max()[::-1].shift(-1)
    below200 = (c < d["ma200"]).astype(float)
    d["x_lose200_63"] = below200[::-1].rolling(63, min_periods=40).max()[::-1].shift(-1)
    deep200 = (c < d["ma200"] * 0.95).astype(float)
    d["x_break200_63"] = deep200[::-1].rolling(63, min_periods=40).max()[::-1].shift(-1)
    prev_close = c.shift(1)
    d["x_gapfill_20"] = ((l[::-1].rolling(20, min_periods=15).min()[::-1].shift(-1)) <= prev_close).astype(float)
    d["x_dd10_21"] = (d["mae21"] <= -0.10).astype(float)
    for col in ("x_reclaim50_20", "x_lose200_63", "x_break200_63", "x_gapfill_20", "x_dd10_21", "x_hold_sup_21", "x_break_res_21"):
        d.loc[d["fwd21"].isna(), col] = np.nan
    return d


# --------------------------------------------------------------------------- situations
def _uptrend(d: pd.DataFrame) -> pd.Series:
    return (d["ma50"] > d["ma200"]) & (d["close"] > d["ma200"]) & (d["ret126"] >= 0.15) & (d["above50_60"] >= 40)


SITUATIONS = [
    dict(
        id="tight_spring_coil", group="Winner Ignition (New)", name="Tight Spring Coil + 6M RS New High",
        desc="Daily swings squeezed tight (VolComp ≤ 0.85) within 15% of 52W high, above 100-DMA, with 6M RS at a new high.",
        note="Our #1 lowest-crash-risk entry from the 10Y study (+7.3% median 6m; only 20.6% crash risk). Catches quiet institutional coiling ~2 months before VCP!",
        fn=lambda d: (d["volcomp"] <= 0.85) & (d["dd"] >= -0.15) & (d["close"] > d["ma100"]) & d["rs126_nh"].fillna(False),
        extras=["x_dd10_21"],
    ),
    dict(
        id="healthy_50dma_dip_lowvol", group="Uptrend pause below 50-DMA", name="Healthy Low-Vol 50-DMA Dip (above 100-DMA)",
        desc="3–7% below 50-DMA while still holding above the 100-DMA, on dry/quiet volume (≤ 0.9× 50d avg).",
        note="Healthy mid-cap pause pattern — beats high-volume breakdowns. Watch the 100-DMA as the real support floor.",
        fn=lambda d: (d["d50"] <= -0.03) & (d["d50"] >= -0.07) & (d["close"] > d["ma100"]) & (d["ma50"] > d["ma200"]) & (d["vol_x"] <= 0.90),
        extras=["x_reclaim50_20", "x_lose200_63"],
    ),
    dict(
        id="pause50_0_3", group="Uptrend pause below 50-DMA", name="Pause 0–3% below 50-DMA",
        desc="Established uptrend (50>200-DMA, +15% over 6m, above 50-DMA ≥40 of last 60 sessions); close 0–3% below 50-DMA.",
        note="Shallowest pause — mid-caps reclaim the 50-DMA within 20 sessions ~77% of the time.",
        fn=lambda d: _uptrend(d) & (d["d50"] < 0) & (d["d50"] >= -0.03),
        extras=["x_reclaim50_20", "x_lose200_63"],
    ),
    dict(
        id="pause50_3_6", group="Uptrend pause below 50-DMA", name="Pause 3–6% below 50-DMA",
        desc="Same uptrend filter; close 3–6% below the 50-DMA.",
        note="Common mid-cap pause (~60% reclaim 50-DMA in 20d), BUT ~44% still slide to the 200-DMA first — check peer twins & sector state.",
        fn=lambda d: _uptrend(d) & (d["d50"] < -0.03) & (d["d50"] >= -0.06),
        extras=["x_reclaim50_20", "x_lose200_63"],
    ),
    dict(
        id="pause50_6_10", group="Uptrend pause below 50-DMA", name="Pause 6–10% below 50-DMA",
        desc="Same uptrend filter; close 6–10% below the 50-DMA.",
        note="Deeper dip: quick 20-day reclaim drops to ~45% and half of these visit the 200-DMA within 3 months.",
        fn=lambda d: _uptrend(d) & (d["d50"] < -0.06) & (d["d50"] >= -0.10),
        extras=["x_reclaim50_20", "x_lose200_63"],
    ),
    dict(
        id="pause50_10p", group="Uptrend pause below 50-DMA", name="Break >10% below 50-DMA",
        desc="Same uptrend filter; close >10% below the 50-DMA (still above 200-DMA).",
        note="Fast breakdown: only ~32% reclaim the 50-DMA quickly. Check whether 5d < 100-DMA is also firing.",
        fn=lambda d: _uptrend(d) & (d["d50"] < -0.10),
        extras=["x_reclaim50_20", "x_lose200_63"],
    ),
    dict(
        id="below50_above200", group="Uptrend pause below 50-DMA", name="3–10% below 50-DMA, above 200-DMA (any trend)",
        desc="Looser companion: close 3–10% below 50-DMA and above 200-DMA, without requiring a strong prior 6m run.",
        note="Useful for choppy or newly rebounding names (like TDPOWERSYS during consolidation).",
        fn=lambda d: (d["d50"] < -0.03) & (d["d50"] >= -0.10) & (d["close"] > d["ma200"]),
        extras=["x_reclaim50_20", "x_lose200_63"],
    ),
    dict(
        id="support_100dma_test", group="Trend support", name="100-DMA Institutional Support Test",
        desc="Uptrend (50>200-DMA, +15% over 6m), price testing within ±3% of the 100-DMA.",
        note="Real institutional defense zone — low crash risk (~25%) when the stock's sector is still healthy.",
        fn=lambda d: (d["ma50"] > d["ma200"]) & (d["d100"].abs() <= 0.03) & (d["ret126"] >= 0.15),
        extras=["x_lose200_63"],
    ),
    dict(
        id="confirmed_5d_below_100dma", group="Exit / Risk Watch (New)", name="5-Day Confirmed Break Below 100-DMA",
        desc="Stock closed below its 100-DMA for 5 consecutive sessions while previously in an uptrend.",
        note="Cyclical / theme exit trigger from our Winner Capture study: avoids 1-day shakeouts while flagging real trend loss.",
        fn=lambda d: (d["consec_below_100"] == 5) & (d["ma50"] > d["ma200"] * 0.95),
        extras=["x_lose200_63"],
    ),
    dict(
        id="confirmed_3d_below_200dma", group="Exit / Risk Watch (New)", name="3-Day Confirmed Break Below 200-DMA",
        desc="Stock closed below its 200-DMA for 3 consecutive sessions.",
        note="Structural compounder exit trigger: waiting 3 days below the 200-DMA more than doubled profit per trade vs 1-day stops.",
        fn=lambda d: (d["consec_below_200"] == 3),
        extras=["x_break200_63"],
    ),
    dict(
        id="parabolic_climax_warning", group="Exit / Risk Watch (New)", name="Parabolic Climax / Squat Warning",
        desc="Stretched ≥50% above 200-DMA AND either high-volume squat bar (≥2× vol, weak close) or ≥25% above 50-DMA.",
        note="Highest crash risk in our 10Y study (42.9% suffer a -15%+ pullback within 3 months!). Do NOT chase; tighten trailing stop.",
        fn=lambda d: d["climax_squat"].fillna(False),
        extras=["x_dd10_21"],
    ),
    dict(
        id="pullback200", group="Trend support", name="Pullback to 200-DMA in uptrend",
        desc="50-DMA above 200-DMA, stock was +25% over 12m, close within ±3% of the 200-DMA.",
        note="Make-or-break long-term support test for major uptrends.",
        fn=lambda d: (d["ma50"] > d["ma200"]) & (d["d200"].abs() <= 0.03) & (d["ret252"] >= 0.25),
        extras=["x_break200_63"],
    ),
    dict(
        id="reclaim200", group="Trend support", name="Reclaim 200-DMA after long downtrend",
        desc="First close above the 200-DMA after ≥100 of the prior 120 sessions below it.",
        note="Classic Stage-1-to-Stage-2 turnaround wake-up signal.",
        fn=lambda d: (d["close"] > d["ma200"]) & (d["close"].shift(1) <= d["ma200"].shift(1)) & (d["below200_120"] >= 100),
        extras=["x_break200_63"],
    ),
    dict(
        id="death_cross", group="Trend support", name="Death cross (50 below 200-DMA)",
        desc="50-DMA crosses below the 200-DMA today.",
        note="Lagging structural warning — trend has shifted to Stage 4 unless quickly reclaimed.",
        fn=lambda d: (d["ma50"] < d["ma200"]) & (d["ma50"].shift(1) >= d["ma200"].shift(1)),
        extras=[],
    ),
    dict(
        id="first_52wh", group="Breakouts", name="First 52-week high after ≥6-month base",
        desc="Close at a 252-day high; previous 252-day-high close was ≥120 sessions ago.",
        note="Fresh base breakout — strongest when paired with a leader sub-industry and big delivery volume.",
        fn=lambda d: d["is_nh"] & (d["days_since_nh"] >= 120),
        extras=["x_dd10_21"],
    ),
    dict(
        id="gap_up_vol", group="Breakouts", name="High-volume gap-up (results-type)",
        desc="Open ≥5% above prior close on ≥3× 50-day volume, closes at/above the open.",
        note="Episodic pivot / earnings-shock ignition — watch if the gap holds over the next 20 sessions.",
        fn=lambda d: (d["open"] / d["close"].shift(1) - 1 >= 0.05) & (d["vavg50"] > 0) & (d["volume"] >= 3 * d["vavg50"]) & (d["close"] >= d["open"]),
        extras=["x_gapfill_20"],
    ),
    dict(
        id="squeeze", group="Bases", name="Volatility squeeze in uptrend",
        desc="Bollinger bandwidth in the tightest 10% of its 1-year range, above a rising 200-DMA.",
        note="Quiet volatility contraction — big directional move usually follows.",
        fn=lambda d: (d["bbw_rank"] <= 0.10) & (d["close"] > d["ma200"]) & (d["ma50"] > d["ma200"]),
        extras=["x_dd10_21"],
    ),
    dict(
        id="dryup_pullback", group="Bases", name="Quiet pullback (volume dry-up)",
        desc="Uptrend (50>200-DMA), 8–20% off the 20-day high, 10-day volume ≤75% of 63-day average.",
        note="Sellers drying up inside a pullback — constructive if price reclaims short moving averages on rising volume.",
        fn=lambda d: (
            (d["ma50"] > d["ma200"])
            & (d["close"] / d["close"].rolling(20).max() - 1 <= -0.08)
            & (d["close"] / d["close"].rolling(20).max() - 1 >= -0.20)
            & (d["vratio10"] <= 0.75)
        ),
        extras=["x_reclaim50_20"],
    ),
    dict(
        id="oversold_up", group="Mean reversion", name="Oversold (RSI<30) above 200-DMA",
        desc="RSI(14) below 30 while the close is still above the 200-DMA.",
        note="Short-term panic washout inside a long-term uptrend.",
        fn=lambda d: (d["rsi14"] < 30) & (d["close"] > d["ma200"]),
        extras=["x_reclaim50_20"],
    ),
    dict(
        id="extended50", group="Mean reversion", name="Stretched ≥25% above 50-DMA",
        desc="Close at least 25% above the 50-DMA.",
        note="Short-term overextension — poor spot for fresh entries; wait for a pullback or sideways base.",
        fn=lambda d: d["d50"] >= 0.25,
        extras=["x_dd10_21"],
    ),
    dict(
        id="sr_support_above200", group="Support & Resistance (New)", name="Testing Multi-Touch Support Floor (Above 200-DMA)",
        desc="Stock is in an uptrend (above 200-DMA) and sitting within -2.5% to +3.5% of a confirmed ≥2-touch horizontal price-memory floor.",
        note="Pullback onto a proven horizontal floor while the long-term trend is intact — check this stock's own S/R respect rate.",
        fn=lambda d: d["at_sup_shelf"].fillna(False) & (d["close"] > d["ma200"]),
        extras=["x_hold_sup_21", "x_lose200_63"],
    ),
    dict(
        id="sr_support_below200", group="Support & Resistance (New)", name="Testing Multi-Touch Support Floor (Below 200-DMA)",
        desc="Stock is below its 200-DMA and sitting within -2.5% to +3.5% of a confirmed ≥2-touch horizontal price-memory floor.",
        note="Downtrend bounce test at an old horizontal shelf — higher breakdown risk than uptrend support; wait for reversal proof and keep tight stops.",
        fn=lambda d: d["at_sup_shelf"].fillna(False) & (d["close"] <= d["ma200"]),
        extras=["x_hold_sup_21", "x_dd10_21"],
    ),
    dict(
        id="sr_resistance_test", group="Support & Resistance (New)", name="Testing Multi-Touch Overhead Ceiling",
        desc="Stock is within -2% to +3.5% below a confirmed ≥2-touch horizontal overhead resistance ceiling.",
        note="Major supply shelf overhead — either wait for a high-volume breakout close above the zone or watch for rejection.",
        fn=lambda d: d["at_res_shelf"].fillna(False),
        extras=["x_break_res_21", "x_dd10_21"],
    ),
    dict(
        id="capitulation", group="Mean reversion", name="Capitulation day in deep drawdown",
        desc="≥40% below the 52-week high, falls ≥5% on ≥3× 50-day volume.",
        note="Panic selling in a broken chart — watch for base-building, never catch a falling knife blindly.",
        fn=lambda d: (d["dd"] <= -0.40) & (d["close"] / d["close"].shift(1) - 1 <= -0.05) & (d["vavg50"] > 0) & (d["volume"] >= 3 * d["vavg50"]),
        extras=[],
    ),
]
SIT_BY_ID = {s["id"]: s for s in SITUATIONS}

EXTRA_LABELS = {
    "x_reclaim50_20": "Reclaimed 50-DMA within 20 sessions",
    "x_lose200_63": "Closed below 200-DMA within 63 sessions",
    "x_break200_63": "Broke >5% below 200-DMA within 63 sessions",
    "x_gapfill_20": "Gap filled within 20 sessions",
    "x_dd10_21": "Fell ≥10% within 21 sessions",
    "x_hold_sup_21": "Held support shelf ≥21d (no >5% break)",
    "x_break_res_21": "Broke >3% above ceiling within 21d",
}


def situation_events(d: pd.DataFrame, sit: dict, cooldown: int = COOLDOWN, liquid_only: bool = True) -> pd.Series:
    """Boolean Series: first day of each occurrence (refractory `cooldown` sessions)."""
    m = sit["fn"](d).fillna(False).astype(bool)
    if liquid_only and "turnover_cr" in d:
        m &= d["turnover_cr"] >= MIN_TURNOVER_CR
    arr = m.values
    out = np.zeros(len(arr), bool)
    last = -10 ** 9
    for i in np.flatnonzero(arr):
        if i - last > cooldown:
            out[i] = True
            last = i
    return pd.Series(out, index=d.index)


def active_situations(d: pd.DataFrame) -> List[str]:
    """Situation ids true on the LAST row (state as of the latest close)."""
    act = []
    for s in SITUATIONS:
        try:
            v = s["fn"](d).iloc[-1]
        except Exception:
            v = False
        if bool(v) if pd.notna(v) else False:
            act.append(s["id"])
    return act


# --------------------------------------------------------------------------- statistics
def summarize_events(ev: pd.DataFrame, extras: List[str]) -> dict:
    ev = ev.dropna(subset=["fwd63"])
    if ev.empty:
        return dict(n=0)
    out = dict(
        n=len(ev),
        med_fwd21=ev["fwd21"].median(),
        med_fwd63=ev["fwd63"].median(),
        med_fwd126=ev["fwd126"].median(),
        hit63=(ev["fwd63"] > 0).mean(),
        med_mae63=ev["mae63"].median(),
        med_mfe63=ev["mfe63"].median(),
        p_dd15_63=(ev["mae63"] <= -0.15).mean(),
    )
    for x in extras:
        if x in ev.columns:
            out[x] = ev[x].mean()
    return out


def stock_situation_history(d: pd.DataFrame) -> pd.DataFrame:
    """For one stock: every past occurrence of every situation with its outcome."""
    rows = []
    for s in SITUATIONS:
        e = situation_events(d, s, liquid_only=False)
        for dt in d.index[e.values]:
            r = d.loc[dt]
            rows.append(dict(
                situation=s["name"], sit_id=s["id"], date=dt, close=r["close"],
                d50=r["d50"], fwd21=r["fwd21"], fwd63=r["fwd63"], fwd126=r["fwd126"],
                mae63=r["mae63"], mfe63=r["mfe63"],
                **{x: r[x] for x in s["extras"] if x in r.index},
            ))
    return pd.DataFrame(rows)


def load_library(root: str = ROOT) -> Optional[pd.DataFrame]:
    p = os.path.join(root, "data", "pattern_library_stats.csv")
    if os.path.exists(p):
        return pd.read_csv(p)
    if os.path.exists(LIB_STATS):
        return pd.read_csv(LIB_STATS)
    return None


def current_flags(d: pd.DataFrame, bucket: str, lib: Optional[pd.DataFrame] = None, root: str = ROOT) -> List[dict]:
    """Active situations for the latest bar + universe stats + this stock's own record."""
    lib = load_library(root=root) if lib is None else lib
    hist = stock_situation_history(d)
    out = []
    for sid in active_situations(d):
        s = SIT_BY_ID[sid]
        row = dict(
            id=sid, name=s["name"], group=s["group"], desc=s["desc"],
            note=s.get("note", ""), extras=s["extras"],
        )
        if lib is not None and not lib.empty:
            for b in (bucket, "All"):
                m = lib[(lib["sit_id"] == sid) & (lib["bucket"] == b)]
                if not m.empty and m.iloc[0]["n"] >= 30:
                    row["universe"] = m.iloc[0].to_dict()
                    break
        own = hist[hist["sit_id"] == sid].dropna(subset=["fwd63"]) if not hist.empty else pd.DataFrame()
        if len(own):
            row["own"] = summarize_events(own, s["extras"])
            row["own_events"] = own
        out.append(row)
    return out


# --------------------------------------------------------------------------- local PIT fundamentals, flows & sector state
def _date_aligned_prior(df_sym: pd.DataFrame, col: str, min_days: int, max_days: int) -> np.ndarray:
    """For a single symbol sorted by `period`, find the prior value `min_days..max_days` earlier (strict YoY/QoQ)."""
    dts = df_sym["period"].values.astype("datetime64[D]").astype(np.int64)
    vals = df_sym[col].values.astype(float)
    n = len(dts)
    out = np.full(n, np.nan, dtype=float)
    for i in range(n):
        target_lo = dts[i] - max_days
        target_hi = dts[i] - min_days
        # Walk backwards from i-1; rows are sorted ascending by period
        for j in range(i - 1, -1, -1):
            if dts[j] < target_lo:
                break
            if dts[j] <= target_hi and np.isfinite(vals[j]):
                out[i] = vals[j]
                break
    return out


@lru_cache(maxsize=4)
def _load_annual_pit_table_cached(abs_root: str, m1: float, m2: float) -> pd.DataFrame:
    """Load 8-10Y annual P&L fundamentals with +92d PIT lag and strict date-aligned 1Y YoY.
    Separates Sep-30 semi-annual balance-sheet rows (`cwip`/`fixed_assets`) so they never wipe out `sales`/`roce`."""
    parts = []
    for fn in ("fundamentals_annual.csv", "fundamentals_annual_extra.csv"):
        p = os.path.join(abs_root, "data", fn)
        if os.path.exists(p):
            try:
                parts.append(pd.read_csv(p, usecols=["ticker", "field", "period", "value", "basis"]))
            except Exception:
                try:
                    tmp = pd.read_csv(p, usecols=["ticker", "field", "period", "value"])
                    tmp["basis"] = "consolidated"
                    parts.append(tmp)
                except Exception:
                    pass
    if not parts:
        return pd.DataFrame()
    raw = pd.concat(parts, ignore_index=True)
    raw["sym"] = raw["ticker"].astype(str).str.upper().str.replace(".NS", "", regex=False).str.replace(".BO", "", regex=False)
    raw["period"] = pd.to_datetime(raw["period"], errors="coerce")
    raw["value"] = pd.to_numeric(raw["value"], errors="coerce")
    raw = raw.dropna(subset=["sym", "field", "period", "value"])
    raw["b_rank"] = np.where(raw["basis"].astype(str).str.lower() == "consolidated", 0, 1)
    raw = raw.sort_values(["sym", "period", "field", "b_rank"]).drop_duplicates(["sym", "period", "field"], keep="first")
    keep_fields = {"sales", "np", "opm", "roce", "roe", "cfo", "fixed_assets", "cwip"}
    raw = raw[raw["field"].isin(keep_fields)]
    if raw.empty:
        return pd.DataFrame()
    piv = raw.pivot_table(index=["sym", "period"], columns="field", values="value", aggfunc="first").sort_index()
    for col in keep_fields:
        if col not in piv.columns:
            piv[col] = np.nan
    piv = piv.reset_index()

    # Keep only genuine annual P&L rows (drop pure semi-annual Sep-30 balance-sheet rows that have sales=np=roce=NaN)
    pnl_mask = piv["sales"].notna() | piv["np"].notna() | piv["roce"].notna() | piv["roe"].notna()
    bs_cwip = piv[piv["cwip"].notna()][["sym", "period", "cwip"]].copy()
    piv = piv[pnl_mask].sort_values(["sym", "period"]).reset_index(drop=True)
    if piv.empty:
        return pd.DataFrame()

    # Date-aligned 1-year YoY (315..415 days prior — never compares across 6-12 year data gaps!)
    sales_yoy = np.full(len(piv), np.nan)
    pat_yoy = np.full(len(piv), np.nan)
    d_opm = np.full(len(piv), np.nan)
    sym_arr = piv["sym"].values
    chg = np.flatnonzero(sym_arr[1:] != sym_arr[:-1]) + 1
    starts = np.concatenate(([0], chg))
    ends = np.concatenate((chg, [len(piv)]))
    for s0, e0 in zip(starts, ends):
        sub = piv.iloc[s0:e0]
        ps = _date_aligned_prior(sub, "sales", 315, 415)
        pn = _date_aligned_prior(sub, "np", 315, 415)
        po = _date_aligned_prior(sub, "opm", 315, 415)
        sv = sub["sales"].values.astype(float)
        nv = sub["np"].values.astype(float)
        ov = sub["opm"].values.astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            sales_yoy[s0:e0] = np.where((ps > 1.0) & np.isfinite(sv), (sv / ps - 1.0) * 100.0, np.nan)
            pat_yoy[s0:e0] = np.where(
                (pn > 1.0) & np.isfinite(nv),
                (nv / pn - 1.0) * 100.0,
                np.where((pn <= 0.0) & (nv > 5.0), 150.0, np.nan),
            )
            d_opm[s0:e0] = ov - po

    piv["sales_yoy"] = sales_yoy
    piv["pat_yoy"] = pat_yoy
    piv["d_opm"] = d_opm
    piv["roce_eff"] = piv["roce"].fillna(piv["roe"])
    # Attach latest available CWIP strictly ON OR BEFORE each annual period (zero lookahead!)
    if not bs_cwip.empty and piv["cwip"].isna().any():
        _bs_sorted = bs_cwip[["sym", "period", "cwip"]].dropna(subset=["cwip"]).sort_values(["period", "sym"])
        _piv_sorted = piv[["sym", "period"]].copy()
        _piv_sorted["_orig_idx"] = piv.index
        _piv_sorted = _piv_sorted.sort_values(["period", "sym"])
        _merged = pd.merge_asof(_piv_sorted, _bs_sorted, on="period", by="sym", direction="backward")
        _merged = _merged.sort_values("_orig_idx").set_index("_orig_idx")
        piv["cwip"] = piv["cwip"].fillna(_merged["cwip"])
    piv["avail_date"] = piv["period"] + pd.Timedelta(days=ANNUAL_PIT_LAG_DAYS)
    return piv.sort_values(["sym", "avail_date"]).reset_index(drop=True)


def _load_annual_pit_table(root: str = ROOT) -> pd.DataFrame:
    abs_root = os.path.abspath(root)
    m1 = _file_mtime(os.path.join(abs_root, "data", "fundamentals_annual.csv"))
    m2 = _file_mtime(os.path.join(abs_root, "data", "fundamentals_annual_extra.csv"))
    return _load_annual_pit_table_cached(abs_root, m1, m2)


@lru_cache(maxsize=4)
def _load_qtr_pit_table_cached(abs_root: str, m_q: float) -> pd.DataFrame:
    """Load quarterly fundamentals + FII/DII/Promoter/Retail flows with +48d PIT lag and strict date-aligned YoY/QoQ.
    Keeps financial rows and off-cycle shareholding rows cleanly separated so Oct/Nov SHP rows never wipe Q2 earnings."""
    p = os.path.join(abs_root, "data", "fundamentals_quarterly.csv")
    if not os.path.exists(p):
        return pd.DataFrame()
    try:
        raw = pd.read_csv(p, usecols=["ticker", "field", "period", "value"])
    except Exception:
        return pd.DataFrame()
    raw["sym"] = raw["ticker"].astype(str).str.upper().str.replace(".NS", "", regex=False).str.replace(".BO", "", regex=False)
    raw["period"] = pd.to_datetime(raw["period"], errors="coerce")
    raw["value"] = pd.to_numeric(raw["value"], errors="coerce")
    raw = raw.dropna(subset=["sym", "field", "period", "value"])
    keep = {"sales", "np", "opm", "fii", "dii", "promoters", "holders", "gnpa", "nnpa"}
    raw = raw[raw["field"].isin(keep)]
    if raw.empty:
        return pd.DataFrame()
    piv = raw.pivot_table(index=["sym", "period"], columns="field", values="value", aggfunc="first").sort_index()
    for col in keep:
        if col not in piv.columns:
            piv[col] = np.nan
    piv = piv.reset_index().sort_values(["sym", "period"]).reset_index(drop=True)

    piv["has_fin"] = piv["sales"].notna() | piv["np"].notna() | piv["opm"].notna()
    piv["fii_dii"] = piv["fii"].fillna(0.0) + piv["dii"].fillna(0.0)
    piv.loc[piv["fii"].isna() & piv["dii"].isna(), "fii_dii"] = np.nan
    piv["has_shp"] = piv["fii_dii"].notna() | piv["promoters"].notna() | piv["holders"].notna()

    # Strict date-aligned YoY (335..395d prior) for financials and QoQ (60..125d prior) for shareholding
    q_sales_yoy = np.full(len(piv), np.nan)
    q_pat_yoy = np.full(len(piv), np.nan)
    q_d_opm = np.full(len(piv), np.nan)
    fd_chg = np.full(len(piv), np.nan)
    hd_chg = np.full(len(piv), np.nan)

    sym_arr = piv["sym"].values
    chg = np.flatnonzero(sym_arr[1:] != sym_arr[:-1]) + 1
    starts = np.concatenate(([0], chg))
    ends = np.concatenate((chg, [len(piv)]))
    for s0, e0 in zip(starts, ends):
        sub = piv.iloc[s0:e0]
        ps = _date_aligned_prior(sub, "sales", 335, 395)
        pn = _date_aligned_prior(sub, "np", 335, 395)
        po = _date_aligned_prior(sub, "opm", 335, 395)
        pfd = _date_aligned_prior(sub, "fii_dii", 55, 130)
        phd = _date_aligned_prior(sub, "holders", 55, 130)
        sv = sub["sales"].values.astype(float)
        nv = sub["np"].values.astype(float)
        ov = sub["opm"].values.astype(float)
        fdv = sub["fii_dii"].values.astype(float)
        hdv = sub["holders"].values.astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            q_sales_yoy[s0:e0] = np.where((ps > 1.0) & np.isfinite(sv), (sv / ps - 1.0) * 100.0, np.nan)
            q_pat_yoy[s0:e0] = np.where((pn > 1.0) & np.isfinite(nv), (nv / pn - 1.0) * 100.0, np.nan)
            q_d_opm[s0:e0] = ov - po
            fd_chg[s0:e0] = fdv - pfd
            hd_chg[s0:e0] = np.where((phd > 100.0) & np.isfinite(hdv), (hdv / phd - 1.0) * 100.0, np.nan)

    piv["q_sales_yoy"] = q_sales_yoy
    piv["q_pat_yoy"] = q_pat_yoy
    piv["q_d_opm"] = q_d_opm
    piv["fii_dii_chg_q"] = fd_chg
    piv["holders_chg_q_pct"] = hd_chg
    piv["avail_date"] = piv["period"] + pd.Timedelta(days=QTR_PIT_LAG_DAYS)
    return piv.sort_values(["sym", "avail_date"]).reset_index(drop=True)


def _load_qtr_pit_table(root: str = ROOT) -> pd.DataFrame:
    abs_root = os.path.abspath(root)
    m_q = _file_mtime(os.path.join(abs_root, "data", "fundamentals_quarterly.csv"))
    return _load_qtr_pit_table_cached(abs_root, m_q)


def pit_fundamentals_at(ticker: str, dt: pd.Timestamp, root: str = ROOT) -> Dict[str, Any]:
    """Strictly causal PIT fundamentals & FII/DII/Retail flows known as of `dt`."""
    sym = bare_sym(ticker)
    dt = pd.Timestamp(dt).normalize()
    out: Dict[str, Any] = {
        "pit_sales_yoy": np.nan, "pit_pat_yoy": np.nan, "pit_opm": np.nan, "pit_roce": np.nan,
        "fii_pct": np.nan, "dii_pct": np.nan, "fii_dii_pct": np.nan, "fii_dii_chg_q": np.nan,
        "promoters_pct": np.nan, "holders_chg_q_pct": np.nan, "gnpa": np.nan, "pit_source": "none",
    }
    ann = _load_annual_pit_table(root)
    if not ann.empty:
        sub_a = ann[(ann["sym"] == sym) & (ann["avail_date"] <= dt)]
        if not sub_a.empty:
            ra = sub_a.iloc[-1]
            out["pit_sales_yoy"] = float(ra["sales_yoy"]) if pd.notna(ra["sales_yoy"]) else np.nan
            out["pit_pat_yoy"] = float(ra["pat_yoy"]) if pd.notna(ra["pat_yoy"]) else np.nan
            out["pit_opm"] = float(ra["opm"]) if pd.notna(ra["opm"]) else np.nan
            out["pit_roce"] = float(ra["roce_eff"]) if pd.notna(ra["roce_eff"]) else np.nan
            out["pit_period"] = str(ra["period"])[:10]
            out["pit_source"] = "annual(+92d)"
    qtr = _load_qtr_pit_table(root)
    if not qtr.empty:
        sub_q = qtr[(qtr["sym"] == sym) & (qtr["avail_date"] <= dt)]
        if not sub_q.empty:
            # Read latest financial quarter & latest shareholding filing independently so off-cycle SHP rows never wipe earnings
            sub_fin = sub_q[sub_q["has_fin"]] if "has_fin" in sub_q.columns else sub_q
            if not sub_fin.empty:
                rf = sub_fin.iloc[-1]
                if pd.notna(rf["q_sales_yoy"]):
                    out["pit_sales_yoy"] = float(rf["q_sales_yoy"])
                if pd.notna(rf["q_pat_yoy"]):
                    out["pit_pat_yoy"] = float(rf["q_pat_yoy"])
                if pd.notna(rf["opm"]):
                    out["pit_opm"] = float(rf["opm"])
                if pd.notna(rf["gnpa"]):
                    out["gnpa"] = float(rf["gnpa"])
                out["qtr_period"] = str(rf["period"])[:10]
                out["pit_source"] = "quarterly(+48d)"
            sub_shp = sub_q[sub_q["has_shp"]] if "has_shp" in sub_q.columns else sub_q
            if not sub_shp.empty:
                rs = sub_shp.iloc[-1]
                out["fii_pct"] = float(rs["fii"]) if pd.notna(rs["fii"]) else np.nan
                out["dii_pct"] = float(rs["dii"]) if pd.notna(rs["dii"]) else np.nan
                out["fii_dii_pct"] = float(rs["fii_dii"]) if pd.notna(rs["fii_dii"]) else np.nan
                out["fii_dii_chg_q"] = float(rs["fii_dii_chg_q"]) if pd.notna(rs["fii_dii_chg_q"]) else np.nan
                out["promoters_pct"] = float(rs["promoters"]) if pd.notna(rs["promoters"]) else np.nan
                out["holders_chg_q_pct"] = float(rs["holders_chg_q_pct"]) if pd.notna(rs["holders_chg_q_pct"]) else np.nan
    return out


@lru_cache(maxsize=4)
def _load_sub_industry_map(root: str = ROOT) -> Dict[str, str]:
    """Map bare symbol -> Clean56 / Nifty-1000 sub-industry."""
    out: Dict[str, str] = {}
    try:
        from utils.nifty1000_list import SUB_INDUSTRY_MAP
        for k, v in SUB_INDUSTRY_MAP.items():
            if v:
                out[bare_sym(k)] = str(v)
    except Exception:
        pass
    p = os.path.join(root, "data", "nifty1000_list.csv")
    if os.path.exists(p):
        try:
            u = pd.read_csv(p)
            for _, r in u.iterrows():
                tk = bare_sym(r.get("Ticker", ""))
                si = r.get("Sub_Industry") or r.get("Sector")
                if tk and pd.notna(si) and tk not in out:
                    out[tk] = str(si)
        except Exception:
            pass
    return out


def sector_cycle_info(ticker: str, root: str = ROOT) -> Dict[str, Any]:
    """Current V3-Cycle sector state and sub-industry for `ticker`."""
    sym = bare_sym(ticker)
    smap = _load_sub_industry_map(root)
    ind = smap.get(sym, "")
    # Fallback to latest market_master if not in nifty1000
    if not ind:
        mm_files = sorted(glob.glob(os.path.join(root, "data", "cache", "market_master_*.parquet")))
        if mm_files:
            try:
                mm = pd.read_parquet(mm_files[-1], columns=["ticker", "sector", "sector_granular"])
                hit = mm[mm["ticker"].astype(str).str.upper().str.replace(".NS", "", regex=False) == sym]
                if not hit.empty:
                    ind = str(hit.iloc[0].get("sector_granular") or hit.iloc[0].get("sector") or "")
            except Exception:
                pass
    res: Dict[str, Any] = {"sub_industry": ind or "Unknown", "v3_state": "Unknown", "v3_rank": None, "b50": None, "b200": None}
    cp_path = os.path.join(root, "data", "sub_industry_cycle_pulse.csv")
    if ind and os.path.exists(cp_path):
        try:
            cp = pd.read_csv(cp_path)
            hit = cp[cp["industry"].astype(str).str.lower() == ind.lower()]
            if not hit.empty:
                r0 = hit.iloc[0]
                res["v3_state"] = str(r0.get("v3_state", "Unknown"))
                res["v3_rank"] = int(r0["v3_rank"]) if pd.notna(r0.get("v3_rank")) else None
                res["b50"] = round(float(r0["b50"]), 1) if pd.notna(r0.get("b50")) else None
                res["b200"] = round(float(r0["b200"]), 1) if pd.notna(r0.get("b200")) else None
        except Exception:
            pass
    res["exit_guide"] = exit_archetype_for_industry(res["sub_industry"])
    return res


@lru_cache(maxsize=1)
def _load_local_nse_prices_cached(sig: Tuple[str, int, float], max_months: int = 36) -> pd.DataFrame:
    """Load local NSE bhavcopy OHLCV + real deliv_pct (2024–2026) with exchange PREV_CLOSE split/demerger/rights
    adjustment, corp_actions.csv fallback, and symbol_changes.csv rename stitching."""
    root = sig[0]
    mfiles = sorted(glob.glob(os.path.join(root, "data", "nse", "prices", "*.parquet")))[-max_months:]
    dfiles = sorted(glob.glob(os.path.join(root, "data", "nse", "prices", "d", "*.parquet")))
    parts = []
    cols = ["date", "symbol", "series", "open", "high", "low", "close", "prev_close", "volume", "deliv_pct"]
    for fp in mfiles + dfiles:
        try:
            df = pd.read_parquet(fp)
            keep = [c for c in cols if c in df.columns]
            df = df[keep]
            if "series" in df.columns:
                df = df[df["series"].astype(str).str.upper().isin(["EQ", "BE", "BZ", "SM", "ST"])]
            parts.append(df)
        except Exception:
            continue
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.normalize()
    out["symbol"] = out["symbol"].astype(str).str.upper().str.strip()
    out = out.dropna(subset=["date", "symbol", "close"])

    # Stitch NSE symbol renames (e.g. LTIM -> LTM, SMLISUZU -> SMLMAH) so history stays unbroken
    sc_path = os.path.join(root, "data", "nse", "symbol_changes.csv")
    if os.path.exists(sc_path):
        try:
            sc = pd.read_csv(sc_path)
            if {"old_symbol", "new_symbol"} <= set(sc.columns):
                rename_map = {
                    str(o).strip().upper(): str(n).strip().upper()
                    for o, n in zip(sc["old_symbol"], sc["new_symbol"])
                    if pd.notna(o) and pd.notna(n) and str(o).strip() and str(n).strip()
                }
                # Resolve transitive rename chains (A -> B -> C)
                for _ in range(4):
                    changed = False
                    for k, v in list(rename_map.items()):
                        if v in rename_map and rename_map[v] != v:
                            rename_map[k] = rename_map[v]
                            changed = True
                    if not changed:
                        break
                if rename_map:
                    out["symbol"] = out["symbol"].replace(rename_map)
        except Exception:
            pass

    out = out.sort_values(["symbol", "date"]).drop_duplicates(["symbol", "date"], keep="last").reset_index(drop=True)

    # Canonical corporate-action adjustment via utils/nse_prices._factors_split_aware (1-to-1 parity with market_master:
    # handles splits, bonuses, consolidations, demergers like INDIAGLYCO/VEDL/TRIVENI, rights TERP, and CUPID-style gaps!)
    acts_by_sym: Dict[str, list] = {}
    _npx_mod = None
    try:
        from utils import nse_prices as _npx_mod
        acts_raw = _npx_mod._actions()
        # Carry old-symbol actions onto renamed symbols
        if os.path.exists(sc_path):
            try:
                sc_df = pd.read_csv(sc_path)
                if {"old_symbol", "new_symbol"} <= set(sc_df.columns):
                    rmap_a = {str(o).strip().upper(): str(n).strip().upper() for o, n in zip(sc_df["old_symbol"], sc_df["new_symbol"]) if pd.notna(o) and pd.notna(n)}
                    for _ in range(4):
                        for k_r, v_r in list(rmap_a.items()):
                            if v_r in rmap_a and rmap_a[v_r] != v_r:
                                rmap_a[k_r] = rmap_a[v_r]
                    for k_a, v_a in acts_raw.items():
                        tgt = rmap_a.get(k_a, k_a)
                        acts_by_sym.setdefault(tgt, []).extend(v_a)
            except Exception:
                acts_by_sym = dict(acts_raw)
        else:
            acts_by_sym = dict(acts_raw)
    except Exception:
        _npx_mod = None

    sym_arr = out["symbol"].values
    dt_arr = out["date"].values
    o_arr = pd.to_numeric(out["open"], errors="coerce").values.astype(np.float64) if "open" in out.columns else np.full(len(out), np.nan)
    c_arr = pd.to_numeric(out["close"], errors="coerce").values.astype(np.float64)
    has_pc = "prev_close" in out.columns
    pc_arr = pd.to_numeric(out["prev_close"], errors="coerce").values.astype(np.float64) if has_pc else np.full(len(out), np.nan)
    mult = np.ones(len(out), dtype=np.float64)
    vol_mult = np.ones(len(out), dtype=np.float64)

    change_idx = np.flatnonzero(sym_arr[1:] != sym_arr[:-1]) + 1
    starts = np.concatenate(([0], change_idx))
    ends = np.concatenate((change_idx, [len(out)]))
    for s0, e0 in zip(starts, ends):
        if e0 - s0 < 2:
            continue
        s_name = sym_arr[s0]
        c_s = c_arr[s0:e0]
        pc_s = pc_arr[s0:e0]
        acts = acts_by_sym.get(s_name)
        # Fast-path skip when no declared actions AND no material jump or PREV_CLOSE diff
        with np.errstate(divide="ignore", invalid="ignore"):
            pc_diff = np.any(np.isfinite(pc_s[1:]) & (c_s[:-1] > 0) & (np.abs(pc_s[1:] / c_s[:-1] - 1.0) > 0.005)) if has_pc else False
            big_jump = np.any((c_s[:-1] > 0) & (c_s[1:] > 0) & (np.abs(np.log(c_s[1:] / c_s[:-1])) > 0.30))
        if not acts and not pc_diff and not big_jump:
            continue
        if _npx_mod is not None:
            sub_g = pd.DataFrame({
                "date": dt_arr[s0:e0],
                "open": o_arr[s0:e0],
                "close": c_s,
                "prev_close": pc_s,
            })
            f_px, f_sh = _npx_mod._factors_split_aware(sub_g, acts)
        else:
            m_len = e0 - s0
            f_px = np.ones(m_len, dtype=np.float64)
            f_sh = np.ones(m_len, dtype=np.float64)
            if has_pc:
                with np.errstate(divide="ignore", invalid="ignore"):
                    ratios = np.where((c_s[:-1] > 0) & (pc_s[1:] > 0), pc_s[1:] / c_s[:-1], 1.0)
                for j in np.flatnonzero(np.isfinite(ratios) & (np.abs(ratios - 1.0) > 0.005) & (ratios > 0.01) & (ratios < 100.0)):
                    f_px[j + 1] = float(ratios[j])
                    if ratios[j] <= 0.55 or ratios[j] >= 1.8:
                        f_sh[j + 1] = float(ratios[j])
        if np.any(f_px != 1.0):
            cum_px = np.cumprod(f_px[::-1])[::-1]
            mult[s0:e0] = np.r_[cum_px[1:], 1.0]
        if np.any(f_sh != 1.0):
            cum_v = np.cumprod(f_sh[::-1])[::-1]
            vol_mult[s0:e0] = np.r_[cum_v[1:], 1.0]

    changed_px = mult != 1.0
    if np.any(changed_px):
        for col in ("open", "high", "low", "close"):
            if col in out.columns:
                vals = pd.to_numeric(out[col], errors="coerce").values.astype(np.float64)
                vals[changed_px] *= mult[changed_px]
                out[col] = vals
    changed_v = vol_mult != 1.0
    if "volume" in out.columns and np.any(changed_v):
        vvals = pd.to_numeric(out["volume"], errors="coerce").values.astype(np.float64)
        vvals[changed_v] /= vol_mult[changed_v]
        out["volume"] = vvals
    for drop_c in ("prev_close", "series"):
        if drop_c in out.columns:
            out = out.drop(columns=[drop_c])
    # Downcast OHLCV/delivery to float32 to halve steady-state RAM on 1 GB Streamlit Cloud containers
    for fcol in ("open", "high", "low", "close", "volume", "deliv_pct"):
        if fcol in out.columns:
            out[fcol] = pd.to_numeric(out[fcol], errors="coerce").astype(np.float32)
    return out


def _load_local_nse_prices(root: str = ROOT, max_months: int = 36) -> pd.DataFrame:
    """Unified mtime-aware loader (normalizes max_months to 36 so callers share one cache slot)."""
    return _load_local_nse_prices_cached(_nse_data_sig(root), max(int(max_months), 36))


# --------------------------------------------------------------------------- analogs (own-stock + peer twins)
ANALOG_FEATURES = {          # feature: weight
    "d50": 1.5, "d100": 1.0, "d200": 1.0, "ma50_slope": 1.0,
    "ret21": 1.0, "ret63": 1.5, "ret126": 1.0,
    "dd": 1.5, "vratio": 0.75, "volrel": 0.5, "rs63": 1.0, "rsi14": 0.75, "nifty_d200": 0.75,
    "dist_sup_clip": 1.0, "dist_res_clip": 0.75,
}
FEATURE_LABELS = {
    "d50": "distance from 50-DMA", "d100": "distance from 100-DMA", "d200": "distance from 200-DMA",
    "ma50_slope": "50-DMA slope (20d)", "ret21": "1-month return", "ret63": "3-month return",
    "ret126": "6-month return", "dd": "drawdown from 52w high", "vratio": "volume (20d vs 63d)",
    "volrel": "volatility vs its norm", "rs63": "3-month RS vs Nifty", "rsi14": "RSI(14)",
    "nifty_d200": "Nifty vs its 200-DMA",
    "dist_sup_clip": "distance above support floor", "dist_res_clip": "headroom below resistance ceiling",
}
PCT_FEATURES = {"d50", "d100", "d200", "ma50_slope", "ret21", "ret63", "ret126", "dd", "rs63", "nifty_d200", "dist_sup_clip", "dist_res_clip"}


def fmt_feature(f: str, v: Any) -> str:
    if v is None or not np.isfinite(v):
        return "—"
    if f in PCT_FEATURES:
        return f"{v * 100:+.1f}%"
    if f in ("vratio", "volrel"):
        return f"{v:.2f}×"
    return f"{v:.0f}"


def find_analogs(
    d: pd.DataFrame,
    k: int = 8,
    min_gap: int = 42,
    horizon: int = 63,
    exclude_recent: int = 63,
    asof: Optional[str] = None,
    since: Optional[str] = None,
    ticker: Optional[str] = None,
    max_dist: float = MAX_MATCH_DIST,
    strict_regime: bool = True,
    root: str = ROOT,
):
    """Nearest-neighbour days in THIS stock's own history, with hard quality & regime guards:
      1. Quality cutoff: only keeps matches with similarity >= 60 (dist <= 0.67) — never forces 8 weak matches!
      2. Same 200-DMA trend side: uptrends (>+2% above 200D) only match uptrends; downtrends (<-2% below 200D) only match downtrends.
      3. Same market regime: bull-market weakness (Nifty >+2% above 200D) never matches bear-market bottoms (Nifty <-1% below 200D).
    """
    if d is None or d.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.Series(dtype=float)
    if asof is None:
        t_idx = len(d) - 1
    else:
        t_idx = int(d.index.get_indexer([pd.Timestamp(asof)], method="pad")[0])
        if t_idx < 0:
            return pd.DataFrame(), pd.DataFrame(), pd.Series(dtype=float)
    # Strictly causal slice up to t_idx so mu, sd, feature counts, and paths never see future bars
    d = d.iloc[:t_idx + 1]
    t_idx = len(d) - 1
    feats = [f for f in ANALOG_FEATURES if f in d and d[f].notna().sum() > 100]
    if not feats:
        return pd.DataFrame(), pd.DataFrame(), pd.Series(dtype=float)
    today = d.iloc[t_idx]
    X = d[feats].astype(float).replace([np.inf, -np.inf], np.nan)
    mu, sd = X.mean(), X.std().replace(0, np.nan)
    Z = (X - mu) / sd
    zt = (today[feats].astype(float).replace([np.inf, -np.inf], np.nan) - mu) / sd
    usable = [f for f in feats if pd.notna(zt[f])]
    if not usable:
        return pd.DataFrame(), pd.DataFrame(), pd.Series(dtype=float)
    w = np.array([ANALOG_FEATURES[f] for f in usable], dtype=float)
    diff_sq = ((Z[usable] - zt[usable]) ** 2) * w
    dist = np.sqrt(diff_sq.sum(axis=1, min_count=len(usable)) / w.sum())
    cand = dist.values.astype(float).copy()
    pos = np.arange(len(d))
    cand[(pos > t_idx - exclude_recent) | (pos + horizon > t_idx)] = np.nan
    cand[d["fwd63"].isna().values] = np.nan
    if since is not None:
        cand[d.index < pd.Timestamp(since)] = np.nan

    # Hard trend-side & market-regime parity filters (prevents bull-vs-bear and uptrend-vs-downtrend false matches)
    if strict_regime:
        t_d200 = float(today["d200"]) if pd.notna(today.get("d200")) else np.nan
        if np.isfinite(t_d200):
            if t_d200 >= 0.02:
                cand[d["d200"].values < -0.01] = np.nan
            elif t_d200 <= -0.02:
                cand[d["d200"].values > 0.01] = np.nan
        t_n200 = float(today["nifty_d200"]) if pd.notna(today.get("nifty_d200")) else np.nan
        if np.isfinite(t_n200) and "nifty_d200" in d.columns and d["nifty_d200"].notna().sum() > 100:
            if t_n200 >= 0.02:
                cand[d["nifty_d200"].values < -0.01] = np.nan
            elif t_n200 <= -0.02:
                cand[d["nifty_d200"].values > 0.01] = np.nan

    # Quality cutoff: drop weak/forced matches below MIN_MATCH_SIMILARITY (60)
    if max_dist is not None and np.isfinite(max_dist):
        cand[cand > max_dist] = np.nan

    picks = []
    valid_idx = np.flatnonzero(np.isfinite(cand))
    order = valid_idx[np.argsort(cand[valid_idx])]
    for i in order:
        i = int(i)
        dv = float(cand[i])
        if all(abs(i - j) >= min_gap for j, _ in picks):
            picks.append((i, dv))
        if len(picks) >= k:
            break

    today_pit = pit_fundamentals_at(ticker, d.index[t_idx], root=root) if ticker else {}
    rows, paths = [], {}
    c = d["close"].values
    for i, dv in picks:
        r = d.iloc[i]
        zd = ((Z.iloc[i][usable] - zt[usable]) * np.sqrt(w)).abs().sort_values(ascending=False)
        diffs = []
        for f in zd.index[:3]:
            diffs.append(f"{FEATURE_LABELS[f]}: then {fmt_feature(f, r[f])} vs now {fmt_feature(f, today[f])}")
        pit = pit_fundamentals_at(ticker, d.index[i], root=root) if ticker else {}
        if pd.notna(pit.get("pit_pat_yoy")) and pd.notna(today_pit.get("pit_pat_yoy")):
            diffs.append(f"PIT PAT YoY: then {pit['pit_pat_yoy']:+.0f}% vs now {today_pit['pit_pat_yoy']:+.0f}%")
        if pd.notna(pit.get("fii_dii_pct")) and pd.notna(today_pit.get("fii_dii_pct")):
            diffs.append(f"FII+DII stake: then {pit['fii_dii_pct']:.1f}% vs now {today_pit['fii_dii_pct']:.1f}%")
        if pd.notna(r.get("deliv_pct")) and pd.notna(today.get("deliv_pct")):
            diffs.append(f"Delivery %: then {r['deliv_pct']:.0f}% vs now {today['deliv_pct']:.0f}%")

        # Zero-lookahead guard: mask fwd126 if 126 bars extend past t_idx
        f126 = r["fwd126"] if (i + 126 <= t_idx) else np.nan
        rows.append(dict(
            date=d.index[i], similarity=round(100 / (1 + dv), 1), distance=dv,
            close=r["close"], **{f: r[f] for f in usable},
            deliv_pct=r.get("deliv_pct", np.nan),
            pit_sales_yoy=pit.get("pit_sales_yoy", np.nan),
            pit_pat_yoy=pit.get("pit_pat_yoy", np.nan),
            pit_opm=pit.get("pit_opm", np.nan),
            fii_dii_pct=pit.get("fii_dii_pct", np.nan),
            fii_dii_chg_q=pit.get("fii_dii_chg_q", np.nan),
            fwd21=r["fwd21"], fwd63=r["fwd63"], fwd126=f126,
            mae63=r["mae63"], mfe63=r["mfe63"], key_differences=" | ".join(diffs),
        ))
        end = min(t_idx + 1, i + 127)
        paths[d.index[i].strftime("%Y-%m-%d")] = pd.Series(c[i:end] / c[i] - 1, index=range(end - i))
    return pd.DataFrame(rows), pd.DataFrame(paths), today[usable]


@lru_cache(maxsize=2)
def _load_peer_prices(root: str = ROOT) -> Tuple[pd.DataFrame, str]:
    """Load stitched multi-year (2018-present) split-adjusted peer OHLCV panel for `find_peer_twins()`.
    Combines compact `data/nse/peer_archive_2018_2024.parquet` (bull + bear cycles) with live `data/nse/prices/*.parquet`."""
    live = _load_local_nse_prices(root=root, max_months=36)
    arch_path = os.path.join(root, "data", "nse", "peer_archive_2018_2024.parquet")
    if not os.path.exists(arch_path):
        win = f"{live['date'].min().year}–{live['date'].max().year}" if not live.empty else "Unavailable"
        return live, win
    try:
        arch = pd.read_parquet(arch_path)
        arch["date"] = pd.to_datetime(arch["date"]).dt.normalize()
        arch["symbol"] = arch["symbol"].astype(str).str.upper().str.strip()
        if "deliv_pct" not in arch.columns:
            arch["deliv_pct"] = np.full(len(arch), np.nan, dtype=np.float64)
        keep_cols = ["symbol", "date", "high", "low", "close", "volume", "deliv_pct"]
        if live.empty:
            out = arch[keep_cols].sort_values(["symbol", "date"]).reset_index(drop=True)
        else:
            live_c = live[[c for c in keep_cols if c in live.columns]].copy()
            if "deliv_pct" not in live_c.columns:
                live_c["deliv_pct"] = np.full(len(live_c), np.nan, dtype=np.float64)
            else:
                live_c["deliv_pct"] = pd.to_numeric(live_c["deliv_pct"], errors="coerce").astype(np.float64)
            # Keep live bars over archive on any overlapping (symbol, date)
            min_live_by_sym = live_c.groupby("symbol")["date"].min()
            arch_cut = arch["symbol"].map(min_live_by_sym)
            arch = arch[arch_cut.isna() | (arch["date"] < arch_cut)].copy()
            # Re-scale archive prices across the 2024-11 seam when 2025-2026 splits/demergers adjusted live_c
            try:
                live_first = live_c.sort_values("date").groupby("symbol").first()[["date", "close"]]
                arch_last = arch.sort_values("date").groupby("symbol").last()[["date", "close"]]
                seam = live_first.join(arch_last, lsuffix="_l", rsuffix="_a", how="inner")
                gap_d = (seam["date_l"] - seam["date_a"]).dt.days
                ratio = seam["close_l"] / seam["close_a"].replace(0, np.nan)
                need = seam[(gap_d >= 1) & (gap_d <= 12) & ratio.notna() & (ratio > 0.02) & (ratio < 50.0) & ((ratio - 1.0).abs() > 0.15)]
                if not need.empty:
                    rmap = need["close_l"].div(need["close_a"]).to_dict()
                    sfac = arch["symbol"].map(rmap).fillna(1.0).values
                    for col in ("high", "low", "close"):
                        if col in arch.columns:
                            arch[col] = pd.to_numeric(arch[col], errors="coerce").values * sfac
                    if "volume" in arch.columns:
                        arch["volume"] = pd.to_numeric(arch["volume"], errors="coerce").values / sfac
            except Exception:
                pass
            out = pd.concat([arch[keep_cols], live_c[keep_cols]], ignore_index=True)
            out = out.sort_values(["symbol", "date"]).reset_index(drop=True)
        win = f"{out['date'].min().year}–{out['date'].max().year} ({out['date'].max().year - out['date'].min().year + 1}Y bull+bear)"
        return out, win
    except Exception:
        win = f"{live['date'].min().year}–{live['date'].max().year}" if not live.empty else "Unavailable"
        return live, win


@lru_cache(maxsize=1)
def _load_peer_sym_index_cached(sig: Tuple[str, int, float]) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]], Dict[str, Any]]:
    """Memory-lean, per-symbol float32 index over stitched 2018-present peer OHLCV (mtime-aware)."""
    root = sig[0]
    nse, peer_window = _load_peer_prices(root)
    if nse.empty:
        return {}, {"peer_window": peer_window, "min_year": 0, "max_year": 0, "liq_order": [], "cap_map": {}, "sig": sig}

    min_yr = int(nse["date"].min().year)
    max_dt = nse["date"].max()
    max_yr = int(max_dt.year)

    # Precompute recent-45d liquidity rank once
    recent = nse[nse["date"] >= max_dt - pd.Timedelta(days=45)]
    liq_order = (
        (pd.to_numeric(recent["close"], errors="coerce") * pd.to_numeric(recent["volume"], errors="coerce"))
        .groupby(recent["symbol"]).median().sort_values(ascending=False).index.tolist()
    )

    # Precompute market-cap map once
    cap_map: Dict[str, float] = {}
    fc = os.path.join(root, "data", "fundamentals_cache.csv")
    if os.path.exists(fc):
        try:
            fdf = pd.read_csv(fc, usecols=["ticker", "marketCap"])
            cap_map = {bare_sym(t): float(mc) / 1e7 for t, mc in zip(fdf["ticker"], fdf["marketCap"]) if pd.notna(mc)}
        except Exception:
            cap_map = {}

    # Slice sorted arrays per symbol in O(N) into compact float32/int64 tuples
    sym_arr = nse["symbol"].values
    dt_i64 = nse["date"].values.astype("datetime64[ns]").view("int64")
    h_arr = pd.to_numeric(nse["high"], errors="coerce").values.astype(np.float32)
    l_arr = pd.to_numeric(nse["low"], errors="coerce").values.astype(np.float32)
    c_arr = pd.to_numeric(nse["close"], errors="coerce").values.astype(np.float32)
    v_arr = pd.to_numeric(nse["volume"], errors="coerce").values.astype(np.float32)
    if "deliv_pct" in nse.columns:
        d_arr = pd.to_numeric(nse["deliv_pct"], errors="coerce").values.astype(np.float32)
    else:
        d_arr = np.full(len(nse), np.nan, dtype=np.float32)

    change_idx = np.flatnonzero(sym_arr[1:] != sym_arr[:-1]) + 1
    starts = np.concatenate(([0], change_idx))
    ends = np.concatenate((change_idx, [len(nse)]))

    sym_dict: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for s0, e0 in zip(starts, ends):
        if (e0 - s0) >= 230:
            sym_dict[str(sym_arr[s0])] = (
                dt_i64[s0:e0].copy(),
                h_arr[s0:e0].copy(),
                l_arr[s0:e0].copy(),
                c_arr[s0:e0].copy(),
                v_arr[s0:e0].copy(),
                d_arr[s0:e0].copy(),
            )
    # Free the giant DataFrame from _load_peer_prices cache so RAM stays lean on 1 GB VMs/containers
    _load_peer_prices.cache_clear()
    import gc as _gc
    del nse, sym_arr, dt_i64, h_arr, l_arr, c_arr, v_arr, d_arr
    _gc.collect()
    meta = {
        "peer_window": peer_window,
        "min_year": min_yr,
        "max_year": max_yr,
        "liq_order": liq_order,
        "cap_map": cap_map,
        "sig": sig,
    }
    return sym_dict, meta


def _load_peer_sym_index(root: str = ROOT) -> Tuple[Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]], Dict[str, Any]]:
    return _load_peer_sym_index_cached(_nse_data_sig(root))


_PEER_FEATS = ("d50", "d100", "d200", "dd", "ret63", "rs63", "nifty_d200", "vratio", "volcomp")


def _get_peer_sym_features(
    psym: str,
    sym_dict: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    n_d200_s: pd.Series,
    n_ret63_s: pd.Series,
    cache_ns: Tuple[Any, ...],
) -> Optional[Dict[str, Any]]:
    """Compute & cache compact float32 strided peer features ONCE per symbol (strictly causal end-dates)."""
    ckey = (cache_ns, psym)
    # Prune prior EOD namespaces so RAM stays flat across daily refreshes on 1 GB containers
    if _PEER_SYM_FEAT_CACHE:
        _first_ns = next(iter(_PEER_SYM_FEAT_CACHE))[0]
        if _first_ns != cache_ns:
            _PEER_SYM_FEAT_CACHE.clear()
    if ckey in _PEER_SYM_FEAT_CACHE:
        return _PEER_SYM_FEAT_CACHE[ckey]

    tup = sym_dict.get(psym)
    if tup is None:
        _PEER_SYM_FEAT_CACHE[ckey] = None
        return None
    dt_i64, h_f, l_f, c_f, v_f, dlv_f = tup
    n = len(c_f)
    if n < 230:
        _PEER_SYM_FEAT_CACHE[ckey] = None
        return None
    # Reject unadjusted split artifacts
    with np.errstate(divide="ignore", invalid="ignore"):
        pct1 = c_f[1:] / c_f[:-1] - 1.0
    if np.any(pct1 <= -0.45):
        _PEER_SYM_FEAT_CACHE[ckey] = None
        return None

    idx = pd.to_datetime(dt_i64)
    c = pd.Series(c_f.astype(np.float64), index=idx)
    h = pd.Series(h_f.astype(np.float64), index=idx)
    l = pd.Series(l_f.astype(np.float64), index=idx)
    v = pd.Series(v_f.astype(np.float64), index=idx)

    turn = (c * v).rolling(20).median() / 1e7
    ma50 = c.rolling(50).mean()
    ma100 = c.rolling(100).mean()
    ma200 = c.rolling(200).mean()
    hi252 = h.rolling(252, min_periods=120).max()
    rng = (h - l) / c.replace(0, np.nan)
    ret63 = c / c.shift(63) - 1.0
    nd200 = n_d200_s.reindex(idx).ffill().values if not n_d200_s.empty else np.full(n, np.nan)
    nret63 = n_ret63_s.reindex(idx).ffill().values if not n_ret63_s.empty else np.full(n, np.nan)

    d50 = (c / ma50 - 1.0).values
    d100 = (c / ma100 - 1.0).values
    d200 = (c / ma200 - 1.0).values
    dd = (c / hi252 - 1.0).values
    r63 = ret63.values
    rs63 = r63 - nret63
    vratio = (v.rolling(20).mean() / v.rolling(63).mean().replace(0, np.nan)).replace([np.inf, -np.inf], np.nan).values
    volcomp = (rng.rolling(20).mean() / rng.rolling(63).mean().replace(0, np.nan)).replace([np.inf, -np.inf], np.nan).values
    fwd21 = (c.shift(-21) / c - 1.0).values
    fwd63 = (c.shift(-63) / c - 1.0).values
    fwd126 = (c.shift(-126) / c - 1.0).values
    mae63 = (l[::-1].rolling(63, min_periods=40).min()[::-1].shift(-1) / c - 1.0).values
    t_vals = turn.values

    # Exact bar-level causal end dates for zero-lookahead asof slicing
    i64_max = np.iinfo(np.int64).max
    end63 = np.full(n, i64_max, dtype=np.int64)
    if n > 63:
        end63[:-63] = dt_i64[63:]
    end126 = np.full(n, i64_max, dtype=np.int64)
    if n > 126:
        end126[:-126] = dt_i64[126:]

    keep = (
        np.isfinite(d50) & np.isfinite(d200) & np.isfinite(dd)
        & np.isfinite(r63) & np.isfinite(fwd63) & (t_vals >= 2.0)
    )
    pos = np.flatnonzero(keep)[::5]
    if len(pos) == 0:
        _PEER_SYM_FEAT_CACHE[ckey] = None
        return None

    X = np.column_stack([
        d50[pos], d100[pos], d200[pos], dd[pos], r63[pos], rs63[pos], nd200[pos], vratio[pos], volcomp[pos]
    ]).astype(np.float32)
    bundle = {
        "dates": dt_i64[pos],
        "end63": end63[pos],
        "end126": end126[pos],
        "X": X,
        "d50": d50[pos].astype(np.float32),
        "d200": d200[pos].astype(np.float32),
        "nifty_d200": nd200[pos].astype(np.float32),
        "fwd21": fwd21[pos].astype(np.float32),
        "fwd63": fwd63[pos].astype(np.float32),
        "fwd126": fwd126[pos].astype(np.float32),
        "mae63": mae63[pos].astype(np.float32),
        "deliv_pct": dlv_f[pos],
    }
    _PEER_SYM_FEAT_CACHE[ckey] = bundle
    return bundle


def find_peer_twins(
    ticker: str,
    today_row: pd.Series,
    sub_industry: str,
    nifty: Optional[pd.Series] = None,
    k: int = 25,
    max_dist: float = MAX_MATCH_DIST,
    asof: Optional[str] = None,
    root: str = ROOT,
) -> Dict[str, Any]:
    """Cross-sectional Peer Twins: find top-k past moments in OTHER liquid NSE stocks (2018-present)
    matching today's chart state + relative strength + Nifty regime + 200-DMA side.
    Only keeps quality matches (similarity >= 60); if same sub-industry yields <15 quality
    matches, automatically expands to Same Cap Bucket liquid NSE peers.
    When `asof` is set, strictly slices peer & Nifty history to `<= asof` (zero lookahead)."""
    sym_dict, pmeta = _load_peer_sym_index(root)
    peer_window = pmeta["peer_window"]
    if not sym_dict:
        return {"pool": "Unavailable", "peer_window": peer_window, "n_twins": 0, "examples": []}

    asof_i64 = np.iinfo(np.int64).max
    if asof is not None:
        asof_ts = pd.Timestamp(asof).normalize()
        asof_i64 = int(asof_ts.value)
        peer_window = f"{pmeta['min_year']}–{min(pmeta['max_year'], int(asof_ts.year))}"

    sym_self = bare_sym(ticker)
    smap = _load_sub_industry_map(root)
    abs_root = os.path.abspath(root)

    # ALWAYS use full (untruncated) Nifty series when populating _PEER_SYM_FEAT_CACHE so blind `asof`
    # replays can NEVER poison post-asof bars in the shared cache (every bar i is still strictly causal!).
    nifty_full = fetch_nifty(period="max", root=root)
    if nifty_full.empty and nifty is not None and not nifty.empty:
        nifty_full = nifty
    n_d200_s = (nifty_full / nifty_full.rolling(200).mean() - 1.0) if not nifty_full.empty else pd.Series(dtype=float)
    n_ret63_s = (nifty_full / nifty_full.shift(63) - 1.0) if not nifty_full.empty else pd.Series(dtype=float)
    n_sig = str(nifty_full.index[-1])[:10] if not nifty_full.empty else "none"
    cache_ns = (pmeta.get("sig", abs_root), n_sig)

    t_vec = np.array([float(today_row.get(f, np.nan)) for f in _PEER_FEATS], dtype=np.float32)
    scales = np.array([0.08, 0.12, 0.18, 0.12, 0.20, 0.20, 0.06, 0.50, 0.30], dtype=np.float32)
    valid_m = np.isfinite(t_vec)
    if valid_m.sum() < 4:
        return {"pool": "Unavailable", "n_twins": 0, "examples": []}

    t_v_sub = t_vec[valid_m]
    sc_sub = scales[valid_m]
    t_d200 = float(today_row.get("d200", np.nan))
    t_n200 = float(today_row.get("nifty_d200", np.nan))

    def _scan_pool(cand_syms: List[str]) -> List[dict]:
        hits: List[dict] = []
        for psym in cand_syms:
            if psym not in sym_dict:
                continue
            b = _get_peer_sym_features(psym, sym_dict, n_d200_s, n_ret63_s, cache_ns)
            if b is None:
                continue
            mask = b["end63"] <= asof_i64
            if np.isfinite(t_d200):
                if t_d200 >= 0.02:
                    mask &= b["d200"] >= -0.01
                elif t_d200 <= -0.02:
                    mask &= b["d200"] <= 0.01
            if np.isfinite(t_n200):
                nd = b["nifty_d200"]
                if np.isfinite(nd).any():
                    # Keep NaN nifty rows (e.g. offline 2018-2023 bars) rather than silently dropping 6Y of history
                    if t_n200 >= 0.02:
                        mask &= np.isnan(nd) | (nd >= -0.01)
                    elif t_n200 <= -0.02:
                        mask &= np.isnan(nd) | (nd <= 0.01)
            idx_m = np.flatnonzero(mask)
            if len(idx_m) == 0:
                continue
            X = b["X"][idx_m][:, valid_m]
            finite_cnt = np.isfinite(X).sum(axis=1)
            with np.errstate(invalid="ignore"):
                dist = np.sqrt(np.nanmean(((X - t_v_sub) / sc_sub) ** 2, axis=1))
            dist = np.where(finite_cnt >= 4, dist, np.nan)
            if len(dist) == 0 or not np.isfinite(dist).any():
                continue
            loc = int(np.nanargmin(dist))
            best_d = float(dist[loc])
            if max_dist is not None and best_d > max_dist:
                continue
            bp = int(idx_m[loc])
            f126 = float(b["fwd126"][bp]) if (b["end126"][bp] <= asof_i64 and np.isfinite(b["fwd126"][bp])) else np.nan
            hits.append(dict(
                symbol=psym,
                date=pd.Timestamp(int(b["dates"][bp])).strftime("%Y-%m-%d"),
                dist=round(best_d, 3),
                similarity=round(100.0 / (1.0 + best_d), 1),
                d50=float(b["d50"][bp]),
                d200=float(b["d200"][bp]),
                nifty_d200=float(b["nifty_d200"][bp]) if np.isfinite(b["nifty_d200"][bp]) else np.nan,
                fwd21=float(b["fwd21"][bp]) if np.isfinite(b["fwd21"][bp]) else np.nan,
                fwd63=float(b["fwd63"][bp]),
                fwd126=f126,
                mae63=float(b["mae63"][bp]) if np.isfinite(b["mae63"][bp]) else np.nan,
                deliv_pct=float(b["deliv_pct"][bp]) if np.isfinite(b["deliv_pct"][bp]) else np.nan,
            ))
        return hits

    same_sec_syms = [s for s, ind in smap.items() if ind.lower() == str(sub_industry).lower() and s != sym_self]
    pool_label = f"Same Industry ({sub_industry})"
    matches = _scan_pool(same_sec_syms) if len(same_sec_syms) >= 15 else []

    if len(matches) < 15:
        my_mc = market_cap_cr(ticker, root=root)
        my_bkt = cap_bucket(my_mc)
        liq_order = pmeta["liq_order"]
        cap_map = pmeta["cap_map"]
        bkt_syms: List[str] = []
        if my_bkt != "Unknown" and cap_map:
            bkt_syms = [s for s in liq_order if s != sym_self and cap_bucket(cap_map.get(s)) == my_bkt][:220]
        if len(bkt_syms) >= 25:
            matches = _scan_pool(bkt_syms)
            pool_label = f"Same Cap Bucket ({my_bkt})"
        else:
            matches = _scan_pool([s for s in liq_order[:250] if s != sym_self])
            pool_label = "Broad Liquid NSE Peers"

    if not matches:
        return {"pool": pool_label, "peer_window": peer_window, "n_twins": 0, "examples": []}

    mdf = pd.DataFrame(matches).sort_values("dist").head(k).reset_index(drop=True)
    # Attach PIT PAT YoY + FII/DII for top 8 examples
    top_ex = []
    for _, row in mdf.head(8).iterrows():
        pit = pit_fundamentals_at(row["symbol"], pd.Timestamp(row["date"]), root=root)
        ex = row.to_dict()
        ex["pit_pat_yoy"] = pit.get("pit_pat_yoy", np.nan)
        ex["fii_dii_chg_q"] = pit.get("fii_dii_chg_q", np.nan)
        top_ex.append(ex)

    return {
        "pool": pool_label,
        "peer_window": peer_window,
        "n_twins": int(len(mdf)),
        "med_fwd21": float(mdf["fwd21"].median()) if mdf["fwd21"].notna().any() else np.nan,
        "med_fwd63": float(mdf["fwd63"].median()),
        "med_fwd126": float(mdf["fwd126"].median()) if mdf["fwd126"].notna().any() else np.nan,
        "hit63": float((mdf["fwd63"] > 0).mean()),
        "big_win_gt15": float((mdf["fwd63"] >= 0.15).mean()),
        "fail_lt_neg10": float((mdf["fwd63"] <= -0.10).mean()),
        "p_dd15_63": float((mdf["mae63"] <= -0.15).mean()) if mdf["mae63"].notna().any() else np.nan,
        "med_mae63": float(mdf["mae63"].median()) if mdf["mae63"].notna().any() else np.nan,
        "examples": top_ex,
    }


def analog_summary(an: pd.DataFrame, d: pd.DataFrame, since: Optional[str] = None) -> dict:
    if an.empty:
        return {}
    base = (d.loc[pd.Timestamp(since):] if since is not None else d)["fwd63"].dropna()
    return dict(
        n=len(an),
        med_fwd21=an["fwd21"].median(),
        med_fwd63=an["fwd63"].median(),
        med_fwd126=an["fwd126"].median(),
        hit63=(an["fwd63"] > 0).mean(),
        worst_mae63=an["mae63"].min(),
        med_mae63=an["mae63"].median(),
        stock_base_fwd63=base.median(),
        stock_base_hit63=(base > 0).mean(),
    )


# --------------------------------------------------------------------------- data access
_LIVE_DELIV_CACHE: Dict[str, Tuple[float, Dict[str, float]]] = {}


def _fetch_live_nse_delivery_for_date(dt: pd.Timestamp) -> Dict[str, float]:
    """Fetch official NSE `sec_bhavdata_full_DDMMYYYY.csv` delivery % map (`sym -> deliv_pct`) once per date.
    Published by NSE archives after ~6 PM IST; cached 6h on hit, 15m on miss (e.g. intraday before EOD publish)."""
    d_key = dt.strftime("%d%m%Y")
    now = time.monotonic()
    hit = _LIVE_DELIV_CACHE.get(d_key)
    if hit is not None:
        ts, data = hit
        ttl = 6 * 3600 if data else 900
        if (now - ts) < ttl:
            return data

    out: Dict[str, float] = {}
    try:
        import io as _io
        import requests as _req
        url = f"https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{d_key}.csv"
        resp = _req.get(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                "Accept": "text/csv,*/*;q=0.8",
            },
            timeout=6,
        )
        if resp.ok and len(resp.content) > 500 and b"DELIV_PER" in resp.content[:400]:
            bdf = pd.read_csv(_io.BytesIO(resp.content))
            bdf.columns = [str(c).strip() for c in bdf.columns]
            if {"SYMBOL", "DELIV_PER"}.issubset(bdf.columns):
                if "SERIES" in bdf.columns:
                    ser = bdf["SERIES"].astype(str).str.strip().str.upper()
                    rank_map = {"EQ": 0, "BE": 1, "BZ": 2, "SM": 3, "ST": 4}
                    bdf = bdf[ser.isin(rank_map)].copy()
                    bdf["_sr"] = ser[ser.isin(rank_map)].map(rank_map)
                    bdf = bdf.sort_values("_sr")
                syms = bdf["SYMBOL"].astype(str).str.strip().str.upper()
                dvals = pd.to_numeric(bdf["DELIV_PER"].astype(str).str.strip(), errors="coerce")
                for s_i, v_i in zip(syms, dvals):
                    if s_i and s_i not in out and np.isfinite(v_i) and 0.0 <= v_i <= 100.0:
                        out[s_i] = round(float(v_i), 2)
    except Exception:
        out = {}

    if len(_LIVE_DELIV_CACHE) >= 8:
        oldest = min(_LIVE_DELIV_CACHE, key=lambda k: _LIVE_DELIV_CACHE[k][0])
        _LIVE_DELIV_CACHE.pop(oldest, None)
    _LIVE_DELIV_CACHE[d_key] = (now, out)
    return out


def fetch_history(ticker: str, period: str = "max", root: str = ROOT) -> pd.DataFrame:
    """Fetch full price history (yfinance for long history, overlaid with local NSE real deliv_pct)."""
    raw_tk = str(ticker).strip().upper()
    is_bse = raw_tk.endswith(".BO")
    sym = bare_sym(ticker)
    cache_id = raw_tk if (raw_tk.startswith("^") or is_bse) else f"{sym}.NS"
    ckey = (cache_id, str(period), os.path.abspath(root))
    now = time.monotonic()
    hit = _HISTORY_CACHE.get(ckey)
    if hit is not None and (now - hit[0]) < _HISTORY_CACHE_TTL_SEC and not hit[1].empty:
        return hit[1].copy()

    df = pd.DataFrame()
    try:
        import yfinance as yf
        raw = yf.Ticker(to_yf(ticker)).history(period=period, auto_adjust=True)
        if raw is not None and not raw.empty:
            raw.index = pd.to_datetime(raw.index).tz_localize(None).normalize()
            raw.columns = [c.lower() for c in raw.columns]
            df = raw[["open", "high", "low", "close", "volume"]].dropna(subset=["close"]).copy()
    except Exception:
        pass

    # Merge local NSE prices for NSE equities only (never overlay NSE bhavcopy onto .BO or ^index tickers)
    if not raw_tk.startswith("^") and not is_bse:
        nse = _load_local_nse_prices(root)
        if not nse.empty:
            sub = nse[nse["symbol"] == sym].set_index("date").sort_index()
            if not sub.empty:
                if df.empty:
                    df = sub[["open", "high", "low", "close", "volume"]].copy()
                    if "deliv_pct" in sub.columns:
                        df["deliv_pct"] = sub["deliv_pct"]
                else:
                    if "deliv_pct" in sub.columns:
                        df["deliv_pct"] = sub["deliv_pct"].reindex(df.index)
                    # Append any newer local NSE bars missing from yfinance
                    extra = sub.loc[sub.index > df.index.max()]
                    if not extra.empty:
                        add_cols = [c for c in ("open", "high", "low", "close", "volume", "deliv_pct") if c in extra.columns]
                        df = pd.concat([df, extra[add_cols]]).sort_index()
                        df = df[~df.index.duplicated(keep="last")]

        # Backfill missing latest-bar deliv_pct (last 3 sessions) from live NSE archives CSV once published (~6 PM IST)
        if not df.empty:
            if "deliv_pct" not in df.columns:
                df["deliv_pct"] = np.nan
            tail_idx = df.index[-3:]
            for dt_bar in tail_idx:
                if pd.isna(df.at[dt_bar, "deliv_pct"]):
                    dmap = _fetch_live_nse_delivery_for_date(pd.Timestamp(dt_bar))
                    if sym in dmap:
                        df.at[dt_bar, "deliv_pct"] = dmap[sym]
    if not df.empty:
        if len(_HISTORY_CACHE) >= 48:
            oldest = min(_HISTORY_CACHE, key=lambda k: _HISTORY_CACHE[k][0])
            _HISTORY_CACHE.pop(oldest, None)
        _HISTORY_CACHE[ckey] = (now, df.copy())
    return df


def fetch_nifty(period: str = "max", root: str = ROOT) -> pd.Series:
    abs_root = os.path.abspath(root)
    now = time.monotonic()
    for candidate_key in ((str(period), abs_root), ("max", abs_root)):
        hit = _NIFTY_CACHE.get(candidate_key)
        if hit is not None:
            ts, cached_s = hit
            if (now - ts) < _NIFTY_CACHE_TTL_SEC and not cached_s.empty:
                return cached_s.copy()

    out = pd.Series(dtype=float)
    df = fetch_history("^NSEI", period, root=root)
    if not df.empty:
        out = df["close"]
    else:
        # Offline fallback from local NSE indices parquet (monthly + daily `d/*.parquet`)
        idx_files = (
            sorted(glob.glob(os.path.join(root, "data", "nse", "indices", "*.parquet")))[-24:]
            + sorted(glob.glob(os.path.join(root, "data", "nse", "indices", "d", "*.parquet")))
        )
        parts = []
        for fp in idx_files:
            try:
                x = pd.read_parquet(fp, columns=["date", "index", "close"])
                x = x[x["index"].astype(str).str.upper().isin(["NIFTY 50", "NIFTY50"])]
                parts.append(x)
            except Exception:
                continue
        if parts:
            ix = pd.concat(parts, ignore_index=True)
            ix["date"] = pd.to_datetime(ix["date"]).dt.normalize()
            out = ix.drop_duplicates("date", keep="last").set_index("date")["close"].sort_index().astype(float)

    if not out.empty:
        _NIFTY_CACHE[(str(period), abs_root)] = (now, out)
        return out.copy()
    return out


def market_cap_cr(ticker: str, root: str = ROOT) -> float:
    t = to_yf(ticker)
    fc = os.path.join(root, "data", "fundamentals_cache.csv")
    if os.path.exists(fc):
        try:
            f = pd.read_csv(fc, usecols=["ticker", "marketCap"])
            m = f.loc[f["ticker"] == t, "marketCap"]
            if len(m) and pd.notna(m.iloc[0]):
                return float(m.iloc[0]) / 1e7
        except Exception:
            pass
    try:
        import yfinance as yf
        mc = yf.Ticker(t).fast_info.get("marketCap")
        return float(mc) / 1e7 if mc else np.nan
    except Exception:
        return np.nan


def fundamentals_snapshot(ticker: str, root: str = ROOT) -> dict:
    """PIT annual (8–10Y) + quarterly (with FII/DII/Retail flows) from local files + snapshot cache."""
    out: Dict[str, Any] = {}
    t = to_yf(ticker)
    sym = bare_sym(ticker)
    fc = os.path.join(root, "data", "fundamentals_cache.csv")
    if os.path.exists(fc):
        try:
            f = pd.read_csv(fc)
            m = f[f["ticker"] == t]
            if len(m):
                out["snapshot"] = m.iloc[0].to_dict()
        except Exception:
            pass
    qtr = _load_qtr_pit_table(root)
    if not qtr.empty:
        sq = qtr[qtr["sym"] == sym].sort_values("period")
        if not sq.empty:
            cols = [c for c in ("period", "sales", "np", "opm", "q_sales_yoy", "q_pat_yoy", "promoters", "fii", "dii", "fii_dii", "fii_dii_chg_q", "holders", "gnpa") if c in sq.columns]
            out["quarters_local"] = sq[cols].tail(8).set_index("period")
    ann = _load_annual_pit_table(root)
    if not ann.empty:
        sa = ann[ann["sym"] == sym].sort_values("period")
        if not sa.empty:
            cols = [c for c in ("period", "sales", "sales_yoy", "np", "pat_yoy", "opm", "roce_eff", "cfo", "cwip") if c in sa.columns]
            out["annual_local"] = sa[cols].tail(8).set_index("period")
    return out


def analyze_ticker(
    ticker: str,
    k: int = 8,
    nifty: Optional[pd.Series] = None,
    asof: Optional[str] = None,
    since: Optional[str] = None,
    include_peers: bool = True,
    root: str = ROOT,
) -> dict:
    """One-call deterministic analysis used by the dashboard, CLI, and MCP (`get_pattern_analogs`)."""
    raw = fetch_history(ticker, root=root)
    if asof is not None:
        raw = raw.loc[:pd.Timestamp(asof)]
    if raw.empty or len(raw) < 220:
        return dict(error=f"Not enough price history for {ticker} ({len(raw)} bars).")
    nifty = fetch_nifty(root=root) if nifty is None else nifty
    d = add_features(raw, nifty)
    mc = market_cap_cr(ticker, root=root)
    bucket = cap_bucket(mc)
    sec = sector_cycle_info(ticker, root=root)
    asof_dt = d.index[-1]
    today_pit = pit_fundamentals_at(ticker, asof_dt, root=root)
    sr = sr_analysis(d)
    an, paths, today = find_analogs(d, k=k, since=since, ticker=ticker, root=root)
    peers = find_peer_twins(ticker, d.iloc[-1], sec["sub_industry"], nifty=nifty, k=25, asof=asof, root=root) if include_peers else {}

    return dict(
        ticker=to_yf(ticker),
        symbol=bare_sym(ticker),
        d=d,
        asof=asof_dt,
        mcap_cr=mc,
        bucket=bucket,
        sector_info=sec,
        today_pit=today_pit,
        sr_info=sr,
        flags=current_flags(d, bucket, root=root),
        analogs=an,
        paths=paths,
        today=today,
        summary=analog_summary(an, d, since),
        peer_twins=peers,
        history=stock_situation_history(d),
        since=since,
    )


def playbook_status_batch(tickers: List[str], root: str = ROOT) -> Dict[str, Dict[str, Any]]:
    """Fast 1-glance Playbook status for My Book holdings (local NSE prices + V3-Cycle pulse, zero Yahoo calls).
    Returns {ticker: {badge, v3_state, archetype, rule, b100, b200, climax_warn}}."""
    out: Dict[str, Dict[str, Any]] = {}
    if not tickers:
        return out
    syms = [bare_sym(t) for t in tickers]
    sym_to_tk = {bare_sym(t): t for t in tickers}
    nse = _load_local_nse_prices(root=root, max_months=18)
    smap = _load_sub_industry_map(root=root)

    cp_map: Dict[str, str] = {}
    cp_path = os.path.join(root, "data", "sub_industry_cycle_pulse.csv")
    if os.path.exists(cp_path):
        try:
            cp = pd.read_csv(cp_path, usecols=["industry", "v3_state"])
            cp_map = {str(i).strip().lower(): str(s) for i, s in zip(cp["industry"], cp["v3_state"]) if pd.notna(i)}
        except Exception:
            pass

    sub_nse = nse[nse["symbol"].isin(set(syms))] if not nse.empty else pd.DataFrame()
    by_sym = {s: g.set_index("date").sort_index() for s, g in sub_nse.groupby("symbol", sort=False)} if not sub_nse.empty else {}

    for sym in syms:
        tk = sym_to_tk[sym]
        ind = smap.get(sym, "Unknown")
        v3_st = cp_map.get(ind.lower(), "Unknown")
        eg = exit_archetype_for_industry(ind)
        is_cyc = eg["dma"] == "100-DMA"
        g = by_sym.get(sym)
        if g is None or len(g) < 105:
            badge = "🔴 SECTOR HARD_EXIT" if v3_st == "HARD_EXIT" else ("🟡 TRIM 50% (Sector Soft)" if v3_st == "SOFT_TRIM_50%" else "🟢 HOLD")
            out[tk] = dict(badge=badge, v3_state=v3_st, archetype=eg["archetype"], rule=eg["rule"], b100=0, b200=0, climax_warn=False)
            continue
        c = pd.to_numeric(g["close"], errors="coerce")
        h = pd.to_numeric(g["high"], errors="coerce")
        l = pd.to_numeric(g["low"], errors="coerce")
        v = pd.to_numeric(g["volume"], errors="coerce")
        ma50 = c.rolling(50).mean()
        ma100 = c.rolling(100).mean()
        ma200 = c.rolling(200, min_periods=160).mean()
        b100 = int(_consec_true(c < ma100).iloc[-1])
        b200 = int(_consec_true(c < ma200).iloc[-1]) if pd.notna(ma200.iloc[-1]) else 0
        below50 = bool(pd.notna(ma50.iloc[-1]) and c.iloc[-1] < ma50.iloc[-1])
        d50 = (float(c.iloc[-1]) / float(ma50.iloc[-1]) - 1.0) if pd.notna(ma50.iloc[-1]) and ma50.iloc[-1] > 0 else 0.0
        d200 = (float(c.iloc[-1]) / float(ma200.iloc[-1]) - 1.0) if pd.notna(ma200.iloc[-1]) and ma200.iloc[-1] > 0 else 0.0
        vavg50 = float(v.iloc[-51:-1].mean()) if len(v) >= 51 else float(v.mean())
        vol_x = float(v.iloc[-1]) / vavg50 if vavg50 > 0 else 1.0
        rng_last = float(h.iloc[-1]) - float(l.iloc[-1])
        if rng_last > 1e-6:
            cpos = (float(c.iloc[-1]) - float(l.iloc[-1])) / rng_last
        else:
            cpos = 1.0 if (len(c) >= 2 and float(c.iloc[-1]) >= float(c.iloc[-2])) else 0.0
        climax = bool(d200 >= 0.50 and (d50 >= 0.25 or (vol_x >= 2.0 and cpos <= 0.45)))

        if is_cyc and b100 >= 5:
            badge = f"🔴 EXIT WATCH ({b100}d < 100D)"
        elif (not is_cyc) and b200 >= 3:
            badge = f"🔴 EXIT WATCH ({b200}d < 200D)"
        elif v3_st == "HARD_EXIT" and (below50 or b100 >= 1):
            badge = "🔴 HARD_EXIT + <50D"
        elif climax:
            badge = "🟡 CLIMAX WARN (Trim?)"
        elif v3_st == "SOFT_TRIM_50%":
            badge = "🟡 TRIM 50% (Sector Soft)"
        elif v3_st == "HARD_EXIT":
            badge = "🟡 SECTOR HARD_EXIT"
        elif is_cyc and b100 >= 2:
            badge = f"🟡 WATCH ({b100}/5d < 100D)"
        elif (not is_cyc) and b200 >= 1:
            badge = f"🟡 WATCH ({b200}/3d < 200D)"
        else:
            badge = "🟢 HOLD CALMLY"

        out[tk] = dict(badge=badge, v3_state=v3_st, archetype=eg["archetype"], rule=eg["rule"], b100=b100, b200=b200, climax_warn=climax)
    return out


def refresh_today_flags(root: str = ROOT) -> pd.DataFrame:
    """Fast nightly refresh of data/pattern_flags_latest.csv using local split-adjusted NSE prices (zero Yahoo calls)."""
    nse = _load_local_nse_prices(root=root, max_months=36)
    if nse.empty:
        return pd.DataFrame()
    latest_date = pd.to_datetime(nse["date"]).max()
    nifty = fetch_nifty(period="5y", root=root)
    uni_path = os.path.join(root, "data", "nifty1000_list.csv")
    if os.path.exists(uni_path):
        uni = pd.read_csv(uni_path)
        uni_syms = {bare_sym(t): str(t) for t in uni["Ticker"].dropna().unique()}
        sector_map = {bare_sym(t): s for t, s in zip(uni["Ticker"], uni.get("Sub_Industry", pd.Series(dtype=str)))}
    else:
        uni_syms = {s: f"{s}.NS" for s in nse["symbol"].unique()}
        sector_map = _load_sub_industry_map(root=root)

    caps: Dict[str, float] = {}
    fc = os.path.join(root, "data", "fundamentals_cache.csv")
    if os.path.exists(fc):
        try:
            fdf = pd.read_csv(fc, usecols=["ticker", "marketCap"])
            caps = {bare_sym(t): float(mc) / 1e7 for t, mc in zip(fdf["ticker"], fdf["marketCap"]) if pd.notna(mc)}
        except Exception:
            pass

    sub = nse[nse["symbol"].isin(set(uni_syms.keys()))]
    flag_rows = []
    for sym, g in sub.groupby("symbol", sort=False):
        g = g.set_index("date").sort_index()
        if len(g) < 220 or g.index[-1] != latest_date:
            continue
        if (pd.to_numeric(g["close"], errors="coerce").pct_change() <= -0.45).any():
            continue
        cols = [c for c in ("open", "high", "low", "close", "volume", "deliv_pct") if c in g.columns]
        d = add_features(g[cols], nifty)
        if not np.isfinite(d["turnover_cr"].iloc[-1]) or d["turnover_cr"].iloc[-1] < MIN_TURNOVER_CR:
            continue
        tk = uni_syms[sym]
        mc = caps.get(sym, np.nan)
        b = cap_bucket(mc)
        r = d.iloc[-1]
        for sid in active_situations(d):
            flag_rows.append(dict(
                ticker=tk, sub_industry=sector_map.get(sym), bucket=b,
                mcap_cr=round(mc, 0) if np.isfinite(mc) else np.nan,
                sit_id=sid, situation=SIT_BY_ID[sid]["name"],
                close=round(float(r["close"]), 2),
                d50=round(float(r["d50"]) * 100, 1) if pd.notna(r["d50"]) else np.nan,
                d200=round(float(r["d200"]) * 100, 1) if pd.notna(r["d200"]) else np.nan,
                ret63=round(float(r["ret63"]) * 100, 1) if pd.notna(r["ret63"]) else np.nan,
                date=latest_date.date(),
            ))
    out_df = pd.DataFrame(flag_rows)
    out_path = os.path.join(root, "data", "pattern_flags_latest.csv")
    out_df.to_csv(out_path, index=False)
    return out_df
