"""
Shared Screener Chart Preview (`utils/screener_chart.py`)
=========================================================
Renders the exact 2-row 18M Smooth-Leader Plotly figure
(Price + 50 DMA + 200 DMA + 3Y High | Volume + 50d CLV)
for any screener row across the dashboard, with EOD-stamped 30-minute Streamlit caching.
"""
from __future__ import annotations

import glob
import os
from typing import List

import numpy as np
import pandas as pd
import streamlit as st

_DEFAULT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_PREFIX_MARKERS = ("⭐", "🟢", "🟡", "🔴", "🚀", "💎", "🌀", "⚠️", "🔥", "🏆", "🌅", "❌", "✅")


def resolve_repo_root(root: str = ".") -> str:
    """Resolve `root='.'` safely to the repository root even if launched from another CWD."""
    if root and root != ".":
        return os.path.abspath(root)
    cwd = os.getcwd()
    if os.path.isdir(os.path.join(cwd, "data", "nse")):
        return cwd
    return _DEFAULT_ROOT


def eod_price_stamp(root: str = ".") -> str:
    """Fast cache-busting stamp from the latest NSE daily parquet file & mtime."""
    base = resolve_repo_root(root)
    files = glob.glob(os.path.join(base, "data", "nse", "prices", "d", "*.parquet"))
    if not files:
        files = glob.glob(os.path.join(base, "data", "nse", "prices", "*.parquet"))
    if not files:
        return "none"
    latest = max(files)
    try:
        mt = int(os.path.getmtime(latest))
    except OSError:
        mt = 0
    return f"{os.path.basename(latest)}:{mt}"


def selected_row_indices(ev: object, n_rows: int) -> List[int]:
    """Bounds-safe extraction of selected row positions from a Streamlit dataframe event."""
    if n_rows <= 0 or ev is None:
        return []
    rows = getattr(getattr(ev, "selection", None), "rows", None) or []
    return [int(i) for i in rows if isinstance(i, (int, np.integer)) and 0 <= int(i) < n_rows]


def clean_symbol(raw: object) -> str:
    """Normalize a display symbol like '⚠️ ⭐ KOPRAN', 'kopran.ns', or NaN -> 'KOPRAN' / ''."""
    if raw is None:
        return ""
    try:
        if pd.isna(raw):
            return ""
    except Exception:
        pass
    s = str(raw).strip()
    changed = True
    while changed and s:
        changed = False
        for prefix in _PREFIX_MARKERS:
            if s.startswith(prefix):
                s = s[len(prefix):].strip()
                changed = True
    s = s.upper().strip()
    if s.endswith(".NS") or s.endswith(".BO"):
        s = s[:-3].strip()
    if s in ("", "NAN", "NONE", "NULL"):
        return ""
    return s


def build_screener_chart_figure(symbol: str, *, context_label: str = "Screener View", root: str = "."):
    """Build the 2-row 18M Price/50D/200D/3Y-High + Volume/50d-CLV Plotly figure."""
    from utils.smooth_core import build_smooth_core_figure

    sym = clean_symbol(symbol)
    if not sym:
        return None
    eff_root = resolve_repo_root(root)
    fig = build_smooth_core_figure(sym, root=eff_root)
    if fig is None:
        return None
    old_title = str(getattr(fig.layout.title, "text", "") or "")
    date_part = ""
    if "·" in old_title:
        date_part = " · " + old_title.split("·", 1)[1].rstrip(")").strip()
    fig.update_layout(title=f"{sym} — {context_label} (18M + 3Y High & 50d CLV{date_part})")
    return fig


@st.cache_data(ttl=1800, show_spinner=False)
def _cached_screener_fig(sym: str, context_label: str, eff_root: str, _eod_stamp: str):
    return build_screener_chart_figure(sym, context_label=context_label, root=eff_root)


def render_screener_chart(
    symbol: object,
    *,
    context_label: str = "Screener View",
    key: str = "sc_chart",
    root: str = ".",
) -> None:
    """Render cached 18M interactive screener chart below a selectable dataframe."""
    sym = clean_symbol(symbol)
    if not sym:
        return
    eff_root = resolve_repo_root(root)
    try:
        fig = _cached_screener_fig(sym, context_label, eff_root, eod_price_stamp(eff_root))
    except Exception:
        fig = None
    if fig is not None:
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, key=key)
