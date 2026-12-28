"""
Shared Screener Chart Preview (`utils/screener_chart.py`)
=========================================================
Renders the exact 2-row 18M Smooth-Leader Plotly figure
(Price + 50 DMA + 200 DMA + 3Y High | Volume + 50d CLV)
for any screener row across the dashboard, with 30-minute Streamlit caching.
"""
from __future__ import annotations

import streamlit as st


def clean_symbol(raw: object) -> str:
    """Normalize a display symbol like '⭐ KOPRAN', 'KOPRAN.NS', or 'kopran' -> 'KOPRAN'."""
    s = str(raw or "").strip()
    # Strip leading emoji/star markers and whitespace
    for prefix in ("⭐", "🟢", "🟡", "🔴", "🚀", "💎", "🌀", "⚠️"):
        if s.startswith(prefix):
            s = s[len(prefix):].strip()
    s = s.upper()
    if s.endswith(".NS") or s.endswith(".BO"):
        s = s[:-3]
    return s.strip()


def build_screener_chart_figure(symbol: str, *, context_label: str = "Screener View", root: str = "."):
    """Build the 2-row 18M Price/50D/200D/3Y-High + Volume/50d-CLV Plotly figure."""
    from utils.smooth_core import build_smooth_core_figure

    sym = clean_symbol(symbol)
    if not sym:
        return None
    fig = build_smooth_core_figure(sym, root=root)
    if fig is None:
        return None
    old_title = str(getattr(fig.layout.title, "text", "") or "")
    # Preserve the trailing date stamp (e.g. '· 2026-12-28)') if present
    date_part = ""
    if "·" in old_title:
        date_part = " · " + old_title.split("·", 1)[1].rstrip(")").strip()
    fig.update_layout(title=f"{sym} — {context_label} (18M + 3Y High & 50d CLV{date_part})")
    return fig


@st.cache_data(ttl=1800, show_spinner=False)
def _cached_screener_fig(sym: str, context_label: str, root: str):
    return build_screener_chart_figure(sym, context_label=context_label, root=root)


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
    try:
        fig = _cached_screener_fig(sym, context_label, root)
        if fig is not None:
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False}, key=key)
    except Exception:
        pass
