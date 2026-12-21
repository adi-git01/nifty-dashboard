"""
Execution Ladder Alert Watch (`utils/ladder_alerts.py`).
========================================================
One-click alerts for the Unified 4-Level Execution Ladder in the Single-Stock
Cockpit & Stock Report:
  1. Breakout Trigger  (price >= breakout_trigger)
  2. Calm Pullback Zone (pullback_lo <= price <= pullback_hi — only if a numeric
     floor/50-DMA zone is active, never for "Wait for Stage-2 base reclaim")
  3. Swing Stop        (price <= swing_stop)
  4. Disaster GTT      (price <= disaster_gtt)
  5. Core Exit Watch   (3 closes < 200-DMA for Compounder / 5 closes < 100-DMA
     for Cyclical, evaluated in the EOD daemon via adjusted NSE OHLCV)

Uses the durable GitHub-backed `AlertStore` on the `alert-state` branch
(`data/ladder_alerts.json`), matching `rs_alerts.py` and `industry_alerts.py`:
- Zero Streamlit Cloud redeploys when adding/updating/removing alerts
- Atomic conflict-safe updates between the dashboard and GitHub Actions EOD runs
- Works locally offline via `data/.alert_cache/ladder_alerts.pending.json`
"""
from __future__ import annotations

import os
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

_IST = timezone(timedelta(hours=5, minutes=30))


def _ist_today_str() -> str:
    return datetime.now(tz=_IST).strftime("%Y-%m-%d")

import numpy as np
import pandas as pd

from utils.alert_store import AlertStore

LADDER_ALERTS_FILE = "data/ladder_alerts.json"
STORE = AlertStore(LADDER_ALERTS_FILE, "Ladder alerts")
_BG = not os.environ.get("GITHUB_ACTIONS")

DEFAULT_COOLDOWN_DAYS = 5

LEVEL_META: Dict[str, Tuple[str, str]] = {
    "breakout_trigger": ("🟢 Breakout Trigger", "Breakout HIT"),
    "pullback_zone":    ("🎯 Calm Pullback Zone", "Inside Pullback Zone"),
    "swing_stop":       ("🔴 Swing Stop", "Swing Stop BREACHED"),
    "disaster_gtt":     ("🛡️ Disaster GTT", "Disaster GTT BREACHED"),
    "core_exit":        ("📉 Core Exit Watch", "Core Exit TRIGGERED"),
}


def norm_ticker(ticker: str) -> str:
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


def sync_ladder_alerts() -> bool:
    return STORE.flush("retry sync")


def load_ladder_alerts() -> List[Dict[str, Any]]:
    return STORE.load()


def load_ladder_alerts_local_only() -> List[Dict[str, Any]]:
    """Read local cache + pending outbox only (zero GitHub API calls — safe on cold app startup)."""
    import json
    base = []
    for p in (STORE.cache, STORE.path):
        if os.path.exists(p):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    obj = json.load(f)
                if isinstance(obj, list):
                    base = obj
                    break
            except Exception:
                continue
    return STORE.apply(base, STORE._outbox())


def _valid_price(v: Any) -> Optional[float]:
    try:
        fv = float(v)
        return round(fv, 2) if (np.isfinite(fv) and fv > 0) else None
    except Exception:
        return None


def _has_real_pullback_zone(lad: Dict[str, Any]) -> bool:
    lbl = str(lad.get("pullback_label") or "")
    if not lbl or "wait for" in lbl.lower():
        return False
    lo, hi = _valid_price(lad.get("pullback_lo")), _valid_price(lad.get("pullback_hi"))
    return lo is not None and hi is not None and lo <= hi


def build_alert_from_cockpit(
    ticker: str,
    ck: Dict[str, Any],
    *,
    notes: str = "",
    repeat: bool = False,
) -> Dict[str, Any]:
    """Extract all armed levels from a `technical_cockpit.build_cockpit()` payload."""
    t = norm_ticker(ticker)
    sym = bare_sym(t)
    lad = ck.get("ladder") or {}
    has_pb = _has_real_pullback_zone(lad)
    arch = str(lad.get("archetype") or "Structural Compounder")
    exit_rule = str(lad.get("core_exit_rule") or "")
    req_days = 5 if ("100-DMA" in exit_rule or "5 " in exit_rule) else 3
    exit_dma = 100 if "100-DMA" in exit_rule else 200

    levels: Dict[str, Any] = {
        "breakout_trigger": _valid_price(lad.get("breakout_trigger")),
        "pullback_lo": _valid_price(lad.get("pullback_lo")) if has_pb else None,
        "pullback_hi": _valid_price(lad.get("pullback_hi")) if has_pb else None,
        "pullback_label": str(lad.get("pullback_label") or "") if has_pb else "",
        "swing_stop": _valid_price(lad.get("swing_stop")),
        "disaster_gtt": _valid_price(lad.get("disaster_gtt")),
        "core_exit_dma": exit_dma,
        "core_exit_days": req_days,
        "core_exit_rule": exit_rule,
        "archetype": arch,
    }
    now_iso = datetime.now(tz=_IST).isoformat()
    aid = f"LAD_{sym}"
    return {
        "id": aid,
        "ticker": t,
        "symbol": sym,
        "ref_price": _valid_price(ck.get("close")),
        "as_of": str(ck.get("asof") or now_iso[:10]),
        "levels": levels,
        "repeat": bool(repeat),
        "notes": str(notes or (ck.get("verdict") or {}).get("headline") or "").strip(),
        "created": now_iso,
        "updated": now_iso,
        "fired_levels": {},       # {level_key: {"date": "YYYY-MM-DD", "price": float}}
        "last_price": _valid_price(ck.get("close")),
        "last_checked": None,
        "last_streak": 0,
    }


def add_or_update_ladder_alert(
    ticker: str,
    ck: Dict[str, Any],
    *,
    notes: str = "",
    repeat: bool = False,
    background: Optional[bool] = None,
) -> Dict[str, Any]:
    """Create a new ladder watch for `ticker` or refresh its 4 levels from `ck` (idempotent per symbol)."""
    rec = build_alert_from_cockpit(ticker, ck, notes=notes, repeat=repeat)
    bg = _BG if background is None else background
    STORE.commit({"adds": [rec]}, f"ladder watch {rec['symbol']}", background=bg)
    return rec


def remove_ladder_alert(alert_id: str, label: str = "", background: Optional[bool] = None) -> None:
    bg = _BG if background is None else background
    STORE.commit({"removes": [alert_id]}, f"remove ladder {label or alert_id}", background=bg)


def rearm_ladder_alert(alert_id: str, level: Optional[str] = None, background: Optional[bool] = None) -> None:
    """Clear fired status for all levels (or one specific level) atomically so it can alert again."""
    if level is None:
        bg = _BG if background is None else background
        STORE.commit({"patches": {alert_id: {"fired_levels": {}}}}, f"rearm ladder {alert_id}", background=bg)
        return

    def _clear_level(items: List[Dict[str, Any]]) -> bool:
        for a in items:
            if a.get("id") == alert_id:
                cur = dict(a.get("fired_levels") or {})
                if level in cur:
                    cur.pop(level, None)
                    a["fired_levels"] = cur
                    return True
                return False
        return False

    STORE.mutate(_clear_level, lambda _changed: f"rearm {alert_id}:{level}")


def _price_map(df: Optional[pd.DataFrame]) -> Dict[str, float]:
    if df is None or df.empty or "ticker" not in df.columns:
        return {}
    pcol = "currentPrice" if "currentPrice" in df.columns else ("price" if "price" in df.columns else None)
    if pcol is None:
        return {}
    out: Dict[str, float] = {}
    for tk, px in zip(df["ticker"], pd.to_numeric(df[pcol], errors="coerce")):
        if pd.notna(px) and px > 0:
            t_up = str(tk).strip().upper()
            out[t_up] = float(px)
            out[bare_sym(t_up)] = float(px)
    return out


def _in_cooldown(fired_info: Any, today_ts: pd.Timestamp, cooldown_days: int) -> bool:
    if not isinstance(fired_info, dict) or not fired_info.get("date"):
        return False
    try:
        return (today_ts - pd.Timestamp(fired_info["date"])).days < cooldown_days
    except Exception:
        return False


def _evaluate_one(
    alert: Dict[str, Any],
    price: Optional[float],
    today_str: str,
    cooldown_days: int,
    streak_info: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Pure evaluator for a single ladder alert. Returns (hits, patch_fields)."""
    if price is None or not np.isfinite(price) or price <= 0:
        return [], {}
    lv = alert.get("levels") or {}
    fired = dict(alert.get("fired_levels") or {})
    repeat = bool(alert.get("repeat", False))
    today_ts = pd.Timestamp(today_str)
    sym = alert.get("symbol") or bare_sym(alert.get("ticker", ""))
    hits: List[Dict[str, Any]] = []

    def _maybe_fire(key: str, cond: bool, msg: str, target_px: Optional[float]) -> None:
        if not cond:
            # If repeat mode is on and price moved back out of zone, keep fired record only for cooldown
            return
        prev = fired.get(key)
        if prev and (not repeat or _in_cooldown(prev, today_ts, cooldown_days)):
            return
        hits.append({
            "id": alert.get("id"),
            "ticker": alert.get("ticker"),
            "symbol": sym,
            "level": key,
            "level_label": LEVEL_META[key][0],
            "status_text": LEVEL_META[key][1],
            "price": round(float(price), 2),
            "target": target_px,
            "alert_message": msg,
            "notes": alert.get("notes", ""),
        })
        fired[key] = {"date": today_str, "price": round(float(price), 2)}

    bo = _valid_price(lv.get("breakout_trigger"))
    if bo is not None:
        _maybe_fire(
            "breakout_trigger",
            price >= bo,
            f"🟢 {sym} BREAKOUT TRIGGER HIT: ₹{price:,.2f} (≥ ₹{bo:,.2f})",
            bo,
        )

    pb_lo, pb_hi = _valid_price(lv.get("pullback_lo")), _valid_price(lv.get("pullback_hi"))
    if pb_lo is not None and pb_hi is not None:
        _maybe_fire(
            "pullback_zone",
            pb_lo <= price <= pb_hi,
            f"🎯 {sym} IN PULLBACK ZONE: ₹{price:,.2f} (zone ₹{pb_lo:,.2f}–₹{pb_hi:,.2f})",
            pb_hi,
        )

    sl = _valid_price(lv.get("swing_stop"))
    if sl is not None:
        _maybe_fire(
            "swing_stop",
            price <= sl,
            f"🔴 {sym} SWING STOP BREACHED: ₹{price:,.2f} (≤ ₹{sl:,.2f})",
            sl,
        )

    gtt = _valid_price(lv.get("disaster_gtt"))
    if gtt is not None:
        _maybe_fire(
            "disaster_gtt",
            price <= gtt,
            f"🛡️ {sym} DISASTER GTT BREACHED: ₹{price:,.2f} (≤ ₹{gtt:,.2f})",
            gtt,
        )

    streak_val = alert.get("last_streak", 0)
    if streak_info is not None:
        dma = int(lv.get("core_exit_dma") or 200)
        req = int(lv.get("core_exit_days") or (5 if dma == 100 else 3))
        st_days = int(streak_info.get(f"below_{dma}_streak") or 0)
        dma_val = _valid_price(streak_info.get(f"ma{dma}"))
        streak_val = st_days
        if st_days >= req and dma_val is not None:
            _maybe_fire(
                "core_exit",
                True,
                f"📉 {sym} CORE EXIT TRIGGERED: {st_days}d below {dma}-DMA ₹{dma_val:,.2f} (CMP ₹{price:,.2f})",
                dma_val,
            )

    patch = {
        "last_price": round(float(price), 2),
        "last_checked": today_str,
        "last_streak": streak_val,
    }
    if fired != (alert.get("fired_levels") or {}):
        patch["fired_levels"] = fired
    return hits, patch


def check_ladder_alerts(
    market_df: Optional[pd.DataFrame],
    *,
    persist: bool = True,
    today: Optional[str] = None,
    cooldown_days: int = DEFAULT_COOLDOWN_DAYS,
    streak_map: Optional[Dict[str, Dict[str, Any]]] = None,
    alerts_override: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Evaluate all armed ladder alerts against `market_df`. Persists atomically if `persist=True`."""
    pmap = _price_map(market_df)
    if not pmap:
        return []
    today_str = today or _ist_today_str()
    smap = streak_map or {}
    triggered: List[Dict[str, Any]] = []

    if persist:
        def _apply(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
            hits_run: List[Dict[str, Any]] = []
            for a in items:
                tk = str(a.get("ticker", "")).upper()
                sym = a.get("symbol") or bare_sym(tk)
                px = pmap.get(tk) if tk in pmap else pmap.get(sym)
                hits, patch = _evaluate_one(a, px, today_str, cooldown_days, smap.get(sym) or smap.get(tk))
                if hits:
                    hits_run.extend(hits)
                if patch:
                    a.update(patch)
            return hits_run

        res, _ = STORE.mutate(_apply, lambda r: f"{len(r or [])} hit(s) on {today_str}")
        return list(res or [])

    src_alerts = alerts_override if alerts_override is not None else load_ladder_alerts()
    for a in src_alerts:
        tk = str(a.get("ticker", "")).upper()
        sym = a.get("symbol") or bare_sym(tk)
        px = pmap.get(tk) if tk in pmap else pmap.get(sym)
        hits, _ = _evaluate_one(a, px, today_str, cooldown_days, smap.get(sym) or smap.get(tk))
        triggered.extend(hits)
    return triggered


def persist_fired_hits(
    hits: List[Dict[str, Any]],
    *,
    today: Optional[str] = None,
    streak_map: Optional[Dict[str, Dict[str, Any]]] = None,
    prices: Optional[Dict[str, float]] = None,
    checked_ids: Optional[Dict[str, str]] = None,
) -> int:
    """Persist ONLY the exact (alert_id, level) hits that were actually sent + safe metadata updates.

    Prevents silent suppression if a user adds/updates/re-arms an alert between evaluation and commit.
    """
    today_str = today or _ist_today_str()
    smap = streak_map or {}
    pmap = prices or {}
    by_id: Dict[str, List[Dict[str, Any]]] = {}
    for h in hits or []:
        if h.get("id") and h.get("level"):
            by_id.setdefault(str(h["id"]), []).append(h)

    def _apply(items: List[Dict[str, Any]]) -> int:
        n_marked = 0
        for a in items:
            aid = str(a.get("id") or "")
            if checked_ids is not None and aid not in checked_ids:
                continue
            # Do not overwrite an alert edited after the daemon snapshot run
            if checked_ids is not None and a.get("updated") and checked_ids.get(aid) and str(a["updated"]) > str(checked_ids[aid]):
                continue
            sym = a.get("symbol") or bare_sym(a.get("ticker", ""))
            tk = str(a.get("ticker", "")).upper()
            if sym in pmap or tk in pmap:
                a["last_price"] = round(float(pmap.get(tk) if tk in pmap else pmap[sym]), 2)
                a["last_checked"] = today_str
            si = smap.get(sym) or smap.get(tk)
            if si is not None:
                dma = int((a.get("levels") or {}).get("core_exit_dma") or 200)
                a["last_streak"] = int(si.get(f"below_{dma}_streak") or 0)
            if aid in by_id:
                fired = dict(a.get("fired_levels") or {})
                for h in by_id[aid]:
                    fired[str(h["level"])] = {"date": today_str, "price": round(float(h.get("price") or 0), 2)}
                    n_marked += 1
                a["fired_levels"] = fired
        return n_marked

    res, _ = STORE.mutate(_apply, lambda n: f"mark {n or 0} sent hit(s) on {today_str}")
    return int(res or 0)


def compute_dma_streaks(tickers: List[str]) -> Dict[str, Dict[str, Any]]:
    """Compute consecutive closes below 100-DMA and 200-DMA for watched tickers via local `nse_prices`."""
    out: Dict[str, Dict[str, Any]] = {}
    tks = sorted({norm_ticker(t) for t in tickers if t})
    if not tks:
        return out
    try:
        from utils import nse_prices as npx
        end_ts = pd.Timestamp(_ist_today_str()) + pd.Timedelta(days=1)
        start_ts = end_ts - pd.DateOffset(months=15)
        hmap = npx.history(tks, start=start_ts, end=end_ts)
    except Exception:
        return out
    for tk in tks:
        hdf = hmap.get(tk)
        if hdf is None or hdf.empty or "Close" not in hdf.columns:
            continue
        c = pd.to_numeric(hdf["Close"], errors="coerce").dropna()
        if len(c) < 100:
            continue
        row: Dict[str, Any] = {}
        for dma in (100, 200):
            if len(c) >= dma:
                ma = c.rolling(dma).mean()
                below = (c < ma).values
                streak = 0
                for b in below[::-1]:
                    if bool(b):
                        streak += 1
                    else:
                        break
                row[f"ma{dma}"] = float(ma.iloc[-1]) if pd.notna(ma.iloc[-1]) else None
                row[f"below_{dma}_streak"] = streak
        if row:
            out[bare_sym(tk)] = row
    return out


def format_armed_summary(alert: Dict[str, Any]) -> str:
    """Compact single-line summary of armed levels for UI toasts & captions."""
    lv = alert.get("levels") or {}
    parts = []
    if lv.get("breakout_trigger"):
        parts.append(f"BO ₹{lv['breakout_trigger']:,.1f}")
    if lv.get("pullback_lo") and lv.get("pullback_hi"):
        parts.append(f"PB ₹{lv['pullback_lo']:,.0f}–{lv['pullback_hi']:,.0f}")
    if lv.get("swing_stop"):
        parts.append(f"SL ₹{lv['swing_stop']:,.1f}")
    if lv.get("disaster_gtt"):
        parts.append(f"GTT ₹{lv['disaster_gtt']:,.1f}")
    return " · ".join(parts)


def get_ladder_alerts_with_status(market_df: Optional[pd.DataFrame]) -> List[Dict[str, Any]]:
    """Return every ladder alert enriched with live CMP and % distance to each armed level."""
    pmap = _price_map(market_df)
    out: List[Dict[str, Any]] = []
    for a in load_ladder_alerts():
        tk = str(a.get("ticker", "")).upper()
        sym = a.get("symbol") or bare_sym(tk)
        px = pmap.get(tk) if tk in pmap else (pmap.get(sym) or a.get("last_price"))
        lv = a.get("levels") or {}
        fired = a.get("fired_levels") or {}

        def _dist(level_px: Any) -> Optional[float]:
            lp = _valid_price(level_px)
            if lp is None or px is None or px <= 0:
                return None
            return round((lp / px - 1.0) * 100.0, 1)

        out.append({
            **a,
            "symbol": sym,
            "cmp": round(float(px), 2) if (px is not None and np.isfinite(px)) else None,
            "bo_dist_pct": _dist(lv.get("breakout_trigger")),
            "pb_dist_pct": _dist(lv.get("pullback_hi")),
            "sl_dist_pct": _dist(lv.get("swing_stop")),
            "gtt_dist_pct": _dist(lv.get("disaster_gtt")),
            "n_fired": len(fired),
            "summary": format_armed_summary(a),
        })
    return out
