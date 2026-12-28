"""
P/E & Valuation Discount Alerts (`utils/valuation_alerts.py`)
=============================================================
Durable GitHub-backed alerts (`data/valuation_alerts.json` on `alert-state`)
for buying quality businesses when the market discounts them or during broad
selloffs — without tracking them via technical breakout scanners.

Supported metrics:
  - `pe`        : Live Clean TTM P/E (`today_price / clean_eps`)
  - `pb`        : Live Price / Book (`today_price / bvps`)
  - `ev_ebitda` : Live EV / EBITDA (`spot_mult * today_price / snap_price`)
  - `val_pct`   : Live Valuation v6.2 Percentile (`P0–P100` re-percentiled at CMP)

Key properties:
  - Recomputes live multiples using TODAY's close price every evening (never
    waiting for bi-weekly fundamentals_cache.csv).
  - Automatically adjusts implied ₹ trigger prices whenever new quarterly
    EPS/BVPS updates `data/valuation_snapshot.csv`.
  - One-shot by default (`repeat=False`) with 1-click Re-arm; repeating mode
    enforces a 5-day cooldown + 3% hysteresis bounce before re-firing.
"""
from __future__ import annotations

import json
import os
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from utils.alert_store import AlertStore

_IST = timezone(timedelta(hours=5, minutes=30))

VAL_ALERTS_FILE = "data/valuation_alerts.json"
VAL_SNAPSHOT_FILE = "data/valuation_snapshot.csv"
STORE = AlertStore(VAL_ALERTS_FILE, "Valuation alerts")
_BG = not os.environ.get("GITHUB_ACTIONS")

DEFAULT_COOLDOWN_DAYS = 5
HYSTERESIS_PCT = 0.03

# metric_key -> (display_label, unit_suffix, (min_sane, max_sane))
VAL_METRICS: Dict[str, Tuple[str, str, Tuple[float, float]]] = {
    "pe":        ("Clean TTM P/E (×)", "×", (0.5, 500.0)),
    "pb":        ("Price / Book (×)", "×", (0.1, 100.0)),
    "ev_ebitda": ("EV / EBITDA (×)", "×", (0.5, 200.0)),
    "val_pct":   ("Valuation v6.2 Percentile (P0–P100)", "P", (0.0, 100.0)),
}

DIRECTIONS: Dict[str, str] = {
    "below": "Drops AT OR BELOW (≤)",
    "above": "Rises AT OR ABOVE (≥)",
}

_SNAP_CACHE: Dict[Tuple[str, float], Dict[str, Dict[str, Any]]] = {}


def _ist_today_str() -> str:
    return datetime.now(tz=_IST).strftime("%Y-%m-%d")


def _sf(v: Any) -> Optional[float]:
    try:
        x = float(v)
        return x if np.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def normalize_ticker(ticker: str) -> str:
    t = str(ticker or "").strip().upper()
    if not t:
        return ""
    if t.endswith((".NS", ".BO")):
        return t
    return f"{t}.NS"


def bare_sym(ticker: str) -> str:
    return re.sub(r"\.(NS|BO)$", "", str(ticker or "").strip().upper())


def storage_status() -> Dict[str, Any]:
    return STORE.status()


def sync_valuation_alerts() -> bool:
    return STORE.flush("retry sync")


def load_valuation_alerts() -> List[Dict[str, Any]]:
    return STORE.load()


def format_metric_value(metric: str, val: Optional[float]) -> str:
    if val is None or not np.isfinite(val):
        return "—"
    if metric == "val_pct":
        return f"P{val:.0f}"
    if metric == "pb":
        return f"{val:.2f}×"
    return f"{val:.1f}×"


def load_valuation_snapshot_map(root: str = ".") -> Dict[str, Dict[str, Any]]:
    """Load `data/valuation_snapshot.csv` keyed by bare uppercase symbol (mtime-cached)."""
    path = os.path.join(os.path.abspath(root), VAL_SNAPSHOT_FILE)
    if not os.path.exists(path):
        return {}
    mtime = os.path.getmtime(path)
    ck = (path, mtime)
    if ck in _SNAP_CACHE:
        return _SNAP_CACHE[ck]

    out: Dict[str, Dict[str, Any]] = {}
    try:
        vdf = pd.read_csv(path)
        for r in vdf.to_dict("records"):
            sym = bare_sym(r.get("ticker", ""))
            if sym:
                out[sym] = r
    except Exception:
        out = {}

    if len(_SNAP_CACHE) >= 4:
        _SNAP_CACHE.clear()
    _SNAP_CACHE[ck] = out
    return out


def _lookup_df_row(df: Optional[pd.DataFrame], ticker: str) -> Optional[pd.Series]:
    if df is None or df.empty or "ticker" not in df.columns:
        return None
    t_norm = normalize_ticker(ticker)
    sym = bare_sym(ticker)
    t_col = df["ticker"].astype(str).str.strip().str.upper()
    m = df[t_col.isin([t_norm, sym])]
    if m.empty:
        return None
    return m.iloc[-1]


def read_valuation_snapshot(
    df: Optional[pd.DataFrame],
    ticker: str,
    *,
    val_map: Optional[Dict[str, Dict[str, Any]]] = None,
    root: str = ".",
) -> Dict[str, Any]:
    """
    Compute LIVE valuation metrics for `ticker` using today's close price (`df`)
    scaled against Clean Operating EPS / BVPS / EBITDA / grid from `valuation_snapshot.csv`.
    """
    sym = bare_sym(ticker)
    vmap = val_map if val_map is not None else load_valuation_snapshot_map(root=root)
    vr = vmap.get(sym) or {}
    row = _lookup_df_row(df, ticker)

    # Resolve live CMP
    cmp_px: Optional[float] = None
    if row is not None:
        for c in ("price", "currentPrice", "Close", "close"):
            v = _sf(row.get(c))
            if v is not None and v > 0:
                cmp_px = v
                break
    val_px = _sf(vr.get("price"))
    if cmp_px is None and val_px is not None and val_px > 0:
        cmp_px = val_px

    mult_kind = str(vr.get("mult_kind") or "").strip().upper()
    spot_mult = _sf(vr.get("spot_mult"))
    val_ok = str(vr.get("status") or "") == "OK"

    # Derive live per-share denominators & live multiples
    pe_val: Optional[float] = None
    clean_eps: Optional[float] = None
    if val_ok and mult_kind == "PE" and spot_mult and spot_mult > 0 and val_px and val_px > 0:
        clean_eps = val_px / spot_mult
        if cmp_px and cmp_px > 0:
            pe_val = cmp_px / clean_eps
    if pe_val is None and row is not None:
        raw_pe = _sf(row.get("pe"))
        if raw_pe and raw_pe > 0:
            pe_val = raw_pe
            if cmp_px and cmp_px > 0:
                clean_eps = cmp_px / raw_pe

    pb_val: Optional[float] = None
    bvps: Optional[float] = None
    if val_ok and mult_kind == "P/B" and spot_mult and spot_mult > 0 and val_px and val_px > 0:
        bvps = val_px / spot_mult
        if cmp_px and cmp_px > 0:
            pb_val = cmp_px / bvps
    if pb_val is None and row is not None:
        raw_pb = _sf(row.get("pb"))
        if raw_pb and raw_pb > 0:
            pb_val = raw_pb
            if cmp_px and cmp_px > 0:
                bvps = cmp_px / raw_pb

    ev_ebitda_val: Optional[float] = None
    ev_scale_px: Optional[float] = None
    if val_ok and mult_kind == "EV/EBITDA" and spot_mult and spot_mult > 0 and val_px and val_px > 0:
        ev_scale_px = val_px / spot_mult
        if cmp_px and cmp_px > 0:
            ev_ebitda_val = spot_mult * (cmp_px / val_px)
    elif row is not None:
        raw_ev = _sf(row.get("ev_ebitda"))
        if raw_ev and raw_ev > 0:
            ev_ebitda_val = raw_ev
            if cmp_px and cmp_px > 0:
                ev_scale_px = cmp_px / raw_ev

    # Live re-percentiled Valuation v6.2 percentile
    val_pct: Optional[float] = None
    grid_arr: Optional[List[float]] = None
    if val_ok and vr.get("grid") and cmp_px and cmp_px > 0:
        try:
            g = json.loads(vr["grid"]) if isinstance(vr["grid"], str) else list(vr["grid"])
            if len(g) >= 10:
                grid_arr = [float(x) for x in g]
                from utils.valuation import rating_from_grid
                q, _ = rating_from_grid(
                    grid_arr,
                    cmp_px,
                    bool(vr.get("gates_ok", True)),
                    str(vr.get("confidence") or "MEDIUM"),
                    str(vr.get("identity") or "INDUSTRIAL"),
                )
                val_pct = _sf(q)
        except Exception:
            val_pct = _sf(vr.get("cmp_pct"))
    elif val_ok:
        val_pct = _sf(vr.get("cmp_pct"))

    return {
        "symbol": sym,
        "cmp": round(cmp_px, 2) if cmp_px is not None else None,
        "pe": round(pe_val, 2) if pe_val is not None else None,
        "pb": round(pb_val, 2) if pb_val is not None else None,
        "ev_ebitda": round(ev_ebitda_val, 2) if ev_ebitda_val is not None else None,
        "val_pct": round(val_pct, 1) if val_pct is not None else None,
        "clean_eps": clean_eps,
        "bvps": bvps,
        "ev_scale_px": ev_scale_px,
        "grid": grid_arr,
        "p50": _sf(vr.get("p50")) if val_ok else None,
        "val_rating": str(vr.get("rating") or "") if val_ok else "",
        "mult_kind": mult_kind,
    }


def compute_implied_trigger_price(snap: Dict[str, Any], metric: str, threshold: float) -> Optional[float]:
    """Compute the approximate ₹ share price at which `metric` hits `threshold`."""
    t = _sf(threshold)
    if t is None or t <= 0:
        return None
    if metric == "pe":
        eps = snap.get("clean_eps")
        return round(float(t * eps), 1) if (eps and eps > 0) else None
    if metric == "pb":
        bv = snap.get("bvps")
        return round(float(t * bv), 1) if (bv and bv > 0) else None
    if metric == "ev_ebitda":
        sc = snap.get("ev_scale_px")
        return round(float(t * sc), 1) if (sc and sc > 0) else None
    if metric == "val_pct":
        g = snap.get("grid")
        if g and len(g) >= 99:
            idx = int(np.clip(round(t), 1, 99)) - 1
            return round(float(g[idx]), 1)
    return None


def add_valuation_alert(
    ticker: str,
    threshold: float,
    *,
    metric: str = "pe",
    direction: str = "below",
    notes: str = "",
    repeat: bool = False,
    cooldown_days: int = DEFAULT_COOLDOWN_DAYS,
    df: Optional[pd.DataFrame] = None,
    val_map: Optional[Dict[str, Dict[str, Any]]] = None,
    root: str = ".",
    background: Optional[bool] = None,
) -> Dict[str, Any]:
    """Create and persist a new P/E or Valuation Discount alert."""
    t_norm = normalize_ticker(ticker)
    sym = bare_sym(t_norm)
    metric = metric if metric in VAL_METRICS else "pe"
    direction = direction if direction in DIRECTIONS else "below"
    thr = round(float(threshold), 2)

    existing = STORE.load()
    for a in existing:
        if (
            normalize_ticker(a.get("ticker", "")) == t_norm
            and a.get("metric") == metric
            and a.get("direction") == direction
            and abs(float(a.get("threshold", -9999)) - thr) < 1e-3
        ):
            return {**a, "duplicate": True}

    snap = read_valuation_snapshot(df, t_norm, val_map=val_map, root=root)
    cur_v = snap.get(metric)
    imp_px = compute_implied_trigger_price(snap, metric, thr)

    now_iso = datetime.now(tz=_IST).isoformat()
    alert = {
        "id": datetime.now(tz=_IST).strftime("%Y%m%d%H%M%S%f"),
        "ticker": t_norm,
        "symbol": sym,
        "metric": metric,
        "direction": direction,
        "threshold": thr,
        "repeat": bool(repeat),
        "cooldown_days": int(max(1, cooldown_days)),
        "notes": str(notes or "").strip(),
        "created": now_iso,
        "updated": now_iso,
        "fired": False,
        "trigger_count": 0,
        "last_triggered": None,
        "last_value": cur_v,
        "implied_trigger_px": imp_px,
    }
    bg = _BG if background is None else bool(background)
    STORE.commit({"adds": [alert]}, f"add val alert {sym} {metric} {direction} {thr}", background=bg)
    return alert


def remove_valuation_alert(alert_id: str, sym: str = "", *, background: Optional[bool] = None) -> None:
    bg = _BG if background is None else bool(background)
    STORE.commit({"removes": [alert_id]}, f"remove val alert {sym}".strip(), background=bg)


def rearm_valuation_alert(alert_id: str, *, background: Optional[bool] = None) -> None:
    bg = _BG if background is None else bool(background)
    now_iso = datetime.now(tz=_IST).isoformat()
    STORE.commit(
        {"patches": {alert_id: {"fired": False, "last_triggered": None, "updated": now_iso}}},
        "re-arm valuation alert",
        background=bg,
    )


def _is_sane(metric: str, val: Optional[float]) -> bool:
    if val is None or not np.isfinite(val):
        return False
    lo, hi = VAL_METRICS.get(metric, ("", "", (0.0, 1e6)))[2]
    return lo <= val <= hi


def _meets_condition(direction: str, cur: float, thr: float) -> bool:
    return (cur <= thr) if direction == "below" else (cur >= thr)


def _hysteresis_cleared(direction: str, last_val: Optional[float], thr: float) -> bool:
    if last_val is None or not np.isfinite(last_val):
        return True
    if direction == "below":
        return last_val > thr * (1.0 + HYSTERESIS_PCT)
    return last_val < thr * (1.0 - HYSTERESIS_PCT)


def check_valuation_alerts(
    df: Optional[pd.DataFrame],
    *,
    persist: bool = True,
    today: Optional[str] = None,
    val_map: Optional[Dict[str, Dict[str, Any]]] = None,
    alerts_override: Optional[List[Dict[str, Any]]] = None,
    root: str = ".",
) -> List[Dict[str, Any]]:
    """Evaluate all saved valuation alerts against live CMP & valuation snapshot."""
    alerts = alerts_override if alerts_override is not None else STORE.load()
    if not alerts:
        return []

    today_s = today or _ist_today_str()
    vmap = val_map if val_map is not None else load_valuation_snapshot_map(root=root)

    hits: List[Dict[str, Any]] = []
    last_values: Dict[str, float] = {}
    checked_ids: Dict[str, str] = {}

    for a in alerts:
        aid = str(a.get("id") or "")
        if not aid:
            continue
        checked_ids[aid] = str(a.get("updated") or "")
        ticker = normalize_ticker(a.get("ticker", ""))
        sym = bare_sym(ticker)
        metric = str(a.get("metric") or "pe")
        direction = str(a.get("direction") or "below")
        thr = _sf(a.get("threshold"))
        if metric not in VAL_METRICS or thr is None:
            continue

        snap = read_valuation_snapshot(df, ticker, val_map=vmap, root=root)
        cur = snap.get(metric)
        if not _is_sane(metric, cur):
            continue

        last_values[aid] = float(cur)
        if not _meets_condition(direction, float(cur), thr):
            continue

        repeat = bool(a.get("repeat", False))
        fired_before = bool(a.get("fired", False))
        last_trig = a.get("last_triggered")
        cooldown = int(a.get("cooldown_days") or DEFAULT_COOLDOWN_DAYS)

        if not repeat and fired_before:
            continue
        if repeat and last_trig:
            try:
                days_ago = (pd.Timestamp(today_s) - pd.Timestamp(str(last_trig)[:10])).days
            except Exception:
                days_ago = cooldown
            if days_ago < cooldown:
                continue
            prev_val = _sf(a.get("last_value"))
            if not _hysteresis_cleared(direction, prev_val, thr):
                continue

        lbl = VAL_METRICS[metric][0].split(" (")[0]
        op_s = "≤" if direction == "below" else "≥"
        cur_s = format_metric_value(metric, cur)
        thr_s = format_metric_value(metric, thr)
        cmp_px = snap.get("cmp")
        cmp_s = f" (CMP ₹{cmp_px:,.1f})" if cmp_px else ""
        p50 = snap.get("p50")
        v_rat = snap.get("val_rating") or ""
        val_bit = f" · v6.2 {v_rat} (P50 ₹{p50:,.0f})" if (p50 and v_rat) else ""
        msg = f"💰 {sym}: {lbl} {cur_s} {op_s} {thr_s}{cmp_s}{val_bit}"

        hits.append({
            "id": aid,
            "ticker": ticker,
            "symbol": sym,
            "metric": metric,
            "direction": direction,
            "threshold": thr,
            "current_value": float(cur),
            "cmp": cmp_px,
            "implied_trigger_px": compute_implied_trigger_price(snap, metric, thr),
            "p50": p50,
            "val_rating": v_rat,
            "notes": str(a.get("notes") or ""),
            "alert_message": msg,
        })

    if persist:
        persist_valuation_hits(hits, today=today_s, last_values=last_values, checked_ids=checked_ids)
    return hits


def persist_valuation_hits(
    hits: List[Dict[str, Any]],
    *,
    today: Optional[str] = None,
    last_values: Optional[Dict[str, float]] = None,
    checked_ids: Optional[Dict[str, str]] = None,
) -> None:
    """Atomically persist fired state and latest readings on the `alert-state` branch."""
    today_s = today or _ist_today_str()
    hit_by_id = {str(h["id"]): h for h in (hits or []) if h.get("id")}
    lv_map = last_values or {}
    c_ids = checked_ids or {}

    if not hit_by_id and not lv_map:
        return

    current = STORE.load()
    patches: Dict[str, Dict[str, Any]] = {}
    for a in current:
        aid = str(a.get("id") or "")
        if not aid:
            continue
        if c_ids and aid in c_ids and str(a.get("updated") or "") != c_ids[aid]:
            continue
        patch: Dict[str, Any] = {}
        if aid in lv_map:
            patch["last_value"] = round(float(lv_map[aid]), 2)
        if aid in hit_by_id:
            patch["fired"] = True
            patch["last_triggered"] = today_s
            patch["trigger_count"] = int(a.get("trigger_count") or 0) + 1
            if hit_by_id[aid].get("current_value") is not None:
                patch["last_value"] = round(float(hit_by_id[aid]["current_value"]), 2)
        if patch:
            patches[aid] = patch

    if patches:
        reason = f"{len(hit_by_id)} valuation alert(s) fired" if hit_by_id else "update valuation readings"
        STORE.commit({"patches": patches}, reason, background=_BG)


def get_valuation_alerts_with_status(
    df: Optional[pd.DataFrame],
    *,
    val_map: Optional[Dict[str, Dict[str, Any]]] = None,
    root: str = ".",
) -> List[Dict[str, Any]]:
    """Return all saved valuation alerts enriched with live multiple, implied ₹ trigger, and distance %."""
    alerts = STORE.load()
    if not alerts:
        return []
    vmap = val_map if val_map is not None else load_valuation_snapshot_map(root=root)
    enriched: List[Dict[str, Any]] = []
    for a in alerts:
        t_norm = normalize_ticker(a.get("ticker", ""))
        metric = str(a.get("metric") or "pe")
        direction = str(a.get("direction") or "below")
        thr = _sf(a.get("threshold")) or 0.0
        snap = read_valuation_snapshot(df, t_norm, val_map=vmap, root=root)
        cur = snap.get(metric)
        cmp_px = snap.get("cmp")
        imp_px = compute_implied_trigger_price(snap, metric, thr) or _sf(a.get("implied_trigger_px"))
        dist_pct = ((imp_px / cmp_px - 1.0) * 100.0) if (imp_px and cmp_px and cmp_px > 0) else None
        is_hit_now = bool(_is_sane(metric, cur) and _meets_condition(direction, float(cur), thr))
        enriched.append({
            **a,
            "symbol": bare_sym(t_norm),
            "cmp": cmp_px,
            "current_value": cur,
            "implied_trigger_px": imp_px,
            "dist_to_trigger_pct": round(dist_pct, 1) if dist_pct is not None else None,
            "p50": snap.get("p50"),
            "val_rating": snap.get("val_rating") or "",
            "is_hit_now": is_hit_now,
        })
    return enriched
