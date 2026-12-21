"""
Universal Clickable Stock -> Stock Report Router (`utils/stock_link.py`).
=========================================================================
1. `handle_report_query_param()`: intercepts `?report=SYMBOL` in `st.query_params`
   and routes straight into `📋 Stock Report` for that stock.
2. `linkify_stock_df(df, column_config)`: converts any NSE symbol/ticker column in a
   DataFrame into a clickable `st.column_config.LinkColumn` pointing to `?report=SYMBOL`
   while displaying the clean bare symbol (e.g. `BANCOINDIA`).
3. `install_global_stock_links()`: idempotently wraps `st.dataframe` once at app boot
   so every screener, radar, model book, funnel, pattern lab, and portfolio table
   automatically links its stock symbol to `📋 Stock Report` without mutating the
   caller's DataFrame or breaking `on_select` row indices.
"""
from __future__ import annotations

import re
from typing import Any, Dict, Optional, Tuple
from urllib.parse import quote, unquote

import pandas as pd
import streamlit as st

_TICKER_COLS = (
    "sym", "symbol", "Symbol", "SYMBOL",
    "ticker", "Ticker", "TICKER",
    "Stock", "stock", "clean_ticker", "NSE Symbol",
)

_TICKER_RE = re.compile(r"^[A-Z0-9][A-Z0-9&-]{1,19}(?:\.(?:NS|BO))?$")

_NON_TICKER_WORDS = frozenset({
    "BUY", "SELL", "HOLD", "WAIT", "WATCH", "PASS", "FAIL", "VETO", "GO", "FADE",
    "CLEAN", "STRONG", "WEAK", "NEUTRAL", "UPTREND", "DOWNTREND", "LEADING",
    "IMPROVING", "WEAKENING", "LAGGING", "TOTAL", "MEDIAN", "AVERAGE", "MEAN",
    "SUMMARY", "NONE", "NAN", "NULL", "YES", "NO", "OK", "HIGH", "LOW", "MID",
    "LARGE", "SMALL", "MICRO", "ALL", "CASH", "NIFTY", "NIFTY50", "SENSEX",
    "ACCUMULATE", "REDUCE", "UNRATED", "ACTIVE", "CLOSED", "WATCHING",
})


def bare_symbol(val: Any) -> Optional[str]:
    """Return clean bare NSE symbol if `val` looks like an NSE ticker, else None."""
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    s = str(val).strip().upper()
    if not s or " " in s or s.startswith("?REPORT=") or s.startswith("HTTP"):
        return None
    if not _TICKER_RE.match(s):
        return None
    bare = s[:-3] if (s.endswith(".NS") or s.endswith(".BO")) else s
    if len(bare) < 2 or bare in _NON_TICKER_WORDS or bare.isdigit():
        return None
    return bare


def make_report_url(sym: str) -> str:
    bare = str(sym).strip().upper()
    if bare.endswith(".NS") or bare.endswith(".BO"):
        bare = bare[:-3]
    return f"?report={quote(bare, safe='-_')}"


def _is_us_page() -> bool:
    try:
        ws = str(st.session_state.get("active_workspace") or "")
        pm = str(st.session_state.get("page_market_specs") or st.session_state.get("page_market") or "")
        return ws == "🔍 Market Specs" and pm.startswith("🇺🇸")
    except Exception:
        return False


def linkify_stock_df(
    data: Any,
    column_config: Optional[Dict[str, Any]] = None,
) -> Tuple[Any, Optional[Dict[str, Any]]]:
    """
    If `data` is a plain DataFrame containing an NSE symbol/ticker column, return
    `(linked_copy, updated_column_config)` with `LinkColumn` -> `?report=SYMBOL`.
    Never mutates `data` in place.
    """
    if not isinstance(data, pd.DataFrame) or data.empty or _is_us_page():
        return data, column_config

    cfg: Dict[str, Any] = dict(column_config) if isinstance(column_config, dict) else {}
    target_col = None
    for c in _TICKER_COLS:
        if c in data.columns:
            # Skip if caller already configured a LinkColumn on this column
            existing = cfg.get(c)
            if isinstance(existing, dict) and existing.get("type_config", {}).get("type") == "link":
                return data, column_config
            s = data[c].dropna()
            if s.empty:
                continue
            sample = s.head(30)
            hits = sum(1 for v in sample if bare_symbol(v) is not None)
            if hits >= 1 and (hits / len(sample)) >= 0.60:
                target_col = c
                break

    if target_col is None:
        return data, column_config

    out = data.copy()
    out[target_col] = out[target_col].map(
        lambda v: make_report_url(bare_symbol(v)) if bare_symbol(v) is not None else v
    )

    # Preserve existing label / width if caller passed a string or ColumnConfig dict
    existing = cfg.get(target_col)
    label = target_col if target_col not in ("sym", "symbol", "ticker", "clean_ticker") else "Symbol"
    width = "small"
    if isinstance(existing, str):
        label = existing
    elif isinstance(existing, dict):
        if existing.get("label"):
            label = existing["label"]
        if existing.get("width"):
            width = existing["width"]

    cfg[target_col] = st.column_config.LinkColumn(
        label,
        display_text=r"\?report=([A-Z0-9%._-]+)",
        width=width,
        help="Click symbol to open full 📋 Stock Report",
    )
    return out, cfg


def handle_report_query_param() -> Optional[str]:
    """
    Check `st.query_params` for `?report=SYMBOL`. If present, route directly to
    `📋 Stock Report` for that symbol and clear the query param so navigation stays free.
    """
    try:
        raw = st.query_params.get("report")
        if not raw:
            return None
        if isinstance(raw, list):
            raw = raw[0] if raw else ""
        bare = bare_symbol(unquote(str(raw)))
        try:
            del st.query_params["report"]
        except Exception:
            pass
        if not bare:
            return None
        tk = f"{bare}.NS"
        st.session_state["report_ticker"] = tk
        st.session_state["nav_page"] = "📋 Stock Report"
        return tk
    except Exception:
        return None


def install_global_stock_links() -> None:
    """Idempotently wrap `st.dataframe` so every NSE screener/list table links symbols to Stock Report."""
    if getattr(st, "_nifty_stock_links_installed", False):
        return
    orig_df = st.dataframe

    def _linked_dataframe(data=None, *args, **kwargs):
        try:
            if isinstance(data, pd.DataFrame) and not data.empty:
                new_data, new_cfg = linkify_stock_df(data, kwargs.get("column_config"))
                if new_data is not data:
                    data = new_data
                    kwargs["column_config"] = new_cfg
        except Exception:
            pass
        return orig_df(data, *args, **kwargs)

    st._orig_dataframe = orig_df
    st.dataframe = _linked_dataframe
    st._nifty_stock_links_installed = True
