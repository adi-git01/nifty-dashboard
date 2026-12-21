
import streamlit as st

# ─── Unified Color Palette ───
# Single source of truth for ALL colors used across the dashboard
COLORS = {
    # Core semantic colors
    'positive': '#00A389',       # Stripe Green
    'negative': '#D92D20',       # Destructive Red
    'warning': '#DC6803',        # Orange
    'info': '#0054D2',           # Blue
    'accent': '#635BFF',         # Stripe Blurple
    'accent_light': '#7F77F1',   # Hover Blurple
    
    # Surfaces
    'bg_primary': '#F7F9FC',     # App background (very light slate)
    'bg_card': '#FFFFFF',        # Clean white cards
    'bg_hover': '#F3F4F6',       # Light hover state
    'border': '#E3E8EE',         # Crisp light borders
    'border_hover': '#635BFF',   # Accent borders on hover
    
    # Text
    'text_primary': '#1A1F36',   # Deep slate (header text)
    'text_secondary': '#4F566B', # Mid slate (body text)
    'text_muted': '#8792A2',     # Light slate
    
    # Verdict
    'verdict_buy': '#00A389',
    'verdict_hold': '#FDB022',
    'verdict_avoid': '#D92D20',
}

# Single gradient used for ALL page headers
PAGE_HEADER_GRADIENT = 'linear-gradient(135deg, #635BFF 0%, #1A1F36 100%)'

def page_header(title, subtitle=""):
    """Unified page header with consistent gradient across all pages."""
    sub_html = f'<p style="color: rgba(255,255,255,0.8); margin-top: 8px; font-size: 1.05em;">{subtitle}</p>' if subtitle else ''
    return f"""
    <div style="background: {PAGE_HEADER_GRADIENT};
                padding: 28px 32px; border-radius: 16px; margin-bottom: 24px;
                box-shadow: 0 4px 20px rgba(102, 126, 234, 0.25);">
        <h1 style="color: white; margin: 0; font-size: 2em; font-weight: 700;
                   font-family: 'Outfit', sans-serif;">{title}</h1>
        {sub_html}
    </div>
    """

def css_styles():
    c = COLORS
    return f"""
    <style>
        /* ── Global Font & Colors ── */
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
        
        :root {{
            --color-positive: {c['positive']};
            --color-negative: {c['negative']};
            --color-warning: {c['warning']};
            --color-info: {c['info']};
            --color-accent: {c['accent']};
            --color-accent-light: {c['accent_light']};
            --color-bg: {c['bg_primary']};
            --color-text: {c['text_primary']};
            --color-text-secondary: {c['text_secondary']};
            --color-text-muted: {c['text_muted']};
        }}
        
        .stApp {{
            background-color: var(--color-bg);
            font-family: 'Outfit', sans-serif;
        }}
        
        /* ── Glassmorphism Cards (Now Solid White Cards) ── */
        .glass-card {{
            background: {c['bg_card']};
            border-radius: 12px;
            border: 1px solid {c['border']};
            padding: 24px;
            margin-bottom: 20px;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05), 0 1px 2px rgba(0, 0, 0, 0.1);
            transition: all 0.2s ease;
        }}
        .glass-card:hover {{
            transform: translateY(-2px);
            border-color: {c['border']};
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.08), 0 2px 4px rgba(0, 0, 0, 0.04);
        }}

        /* ── Verdict Badges ── */
        .verdict-badge {{
            display: inline-block;
            padding: 4px 12px;
            border-radius: 6px;
            font-weight: 600;
            font-size: 0.85em;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }}
        .verdict-buy {{
            background: #E3FBEF;
            color: var(--color-positive);
        }}
        .verdict-hold {{
            background: #FFF9E6;
            color: {c['warning']};
        }}
        .verdict-avoid {{
            background: #FEE4E2;
            color: var(--color-negative);
        }}
        
        /* ── Metric Styling ── */
        .metric-label {{
            color: var(--color-text-secondary);
            font-size: 0.85em;
            font-weight: 500;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }}
        .metric-value {{
            color: var(--color-text);
            font-size: 1.8em;
            font-weight: 600;
            letter-spacing: -0.5px;
        }}
        .metric-delta-pos {{ color: var(--color-positive); font-size: 0.9em; font-weight: 500; }}
        .metric-delta-neg {{ color: var(--color-negative); font-size: 0.9em; font-weight: 500; }}

        /* ── Standardized Headers ── */
        h1, h2, h3, h4, h5 {{
            color: var(--color-text);
            font-family: 'Outfit', sans-serif;
            font-weight: 600;
            letter-spacing: -0.5px;
        }}
        h1 {{ font-size: 2em; }}
        h2 {{ font-size: 1.5em; }}
        h3 {{ font-size: 1.2em; }}
        
        /* ── Data Table Enhancements ── */
        [data-testid="stDataFrame"] {{
            border: 1px solid {c['border']};
            border-radius: 8px;
            overflow: hidden;
            background: white;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
        }}
        [data-testid="stDataFrame"] tbody tr:nth-child(even) td {{
            background: #F9FAFB !important;
        }}
        [data-testid="stDataFrame"] tbody tr:hover td {{
            background: #F3F4F6 !important;
        }}
        [data-testid="stDataFrame"] thead th {{
            position: sticky;
            top: 0;
            z-index: 1;
            background: white !important;
            color: var(--color-text-secondary) !important;
            text-transform: uppercase;
            font-size: 0.8em;
            letter-spacing: 0.5px;
            border-bottom: 2px solid {c['border']} !important;
        }}
        
        /* ── Sidebar Visual Hierarchy ── */
        [data-testid="stSidebar"] {{
            background: white;
            border-right: 1px solid {c['border']};
        }}
        [data-testid="stSidebar"] .stMarkdown h3 {{
            font-size: 0.85em;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 1px;
            color: var(--color-text-secondary);
            margin-bottom: 8px;
        }}
        [data-testid="stSidebar"] hr {{
            border-color: {c['border']};
            margin: 16px 0;
        }}
        [data-testid="stSidebar"] .stCaption {{
            font-size: 0.78em;
        }}
        
        /* ── Smooth Scrollbars ── */
        ::-webkit-scrollbar {{
            width: 6px;
            height: 6px;
        }}
        ::-webkit-scrollbar-track {{
            background: transparent;
        }}
        ::-webkit-scrollbar-thumb {{
            background: rgba(0, 0, 0, 0.15);
            border-radius: 3px;
        }}
        ::-webkit-scrollbar-thumb:hover {{
            background: rgba(0, 0, 0, 0.25);
        }}
        
        /* ── Alert Cards (reusable) ── */
        .alert-card {{
            background: #FFFFFF;
            padding: 12px 16px;
            border-radius: 8px;
            border: 1px solid {c['border']};
            margin-bottom: 12px;
            box-shadow: 0 1px 2px rgba(0,0,0,0.05);
        }}
        .alert-card:hover {{
            background: #F9FAFB;
        }}
        .alert-card-danger {{ border-left: 4px solid var(--color-negative); }}
        .alert-card-success {{ border-left: 4px solid var(--color-positive); }}
        .alert-card-warning {{ border-left: 4px solid var(--color-warning); }}
        .alert-card-info {{ border-left: 4px solid var(--color-info); }}
        
        /* ── Responsive helpers ── */
        @media (max-width: 768px) {{
            .glass-card {{
                padding: 16px;
                border-radius: 12px;
            }}
            .metric-value {{
                font-size: 1.4em;
            }}
        }}
        
        /* ── Streamlit metric override for consistent look ── */
        [data-testid="stMetric"] {{
            background: {c['bg_card']};
            border: 1px solid {c['border']};
            border-radius: 12px;
            padding: 16px;
            box-shadow: 0 1px 2px rgba(0,0,0,0.03);
        }}
        [data-testid="stMetric"]:hover {{
            box-shadow: 0 4px 6px rgba(0,0,0,0.05);
        }}
        [data-testid="stMetricLabel"] {{
            color: var(--color-text-secondary) !important;
            font-size: 0.85em !important;
            font-weight: 500 !important;
            text-transform: none;
        }}
        [data-testid="stMetricValue"] {{
            color: var(--color-text) !important;
            font-weight: 600 !important;
            letter-spacing: -0.5px !important;
        }}
        [data-testid="stMetricDelta"] svg {{
            display: none;
        }}
        
        /* ── Tab styling ── */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 8px;
        }}
        .stTabs [data-baseweb="tab"] {{
            border-radius: 8px 8px 0 0;
            padding: 8px 20px;
            font-weight: 500;
        }}
        
        /* ── Button polish ── */
        .stButton > button {{
            border-radius: 10px;
            font-weight: 500;
            transition: all 0.2s ease;
        }}
        .stButton > button:hover {{
            transform: translateY(-1px);
            box-shadow: 0 4px 12px rgba(0,0,0,0.3);
        }}
        
        /* ── Loading progress ── */
        .load-step {{
            display: flex;
            align-items: center;
            gap: 12px;
            padding: 8px 0;
            font-size: 0.95em;
        }}
        .load-step .step-dot {{
            width: 8px; height: 8px;
            border-radius: 50%;
            background: var(--color-accent);
            animation: pulse 1.2s ease-in-out infinite;
        }}
        @keyframes pulse {{
            0%, 100% {{ opacity: 0.4; transform: scale(0.8); }}
            50% {{ opacity: 1; transform: scale(1.2); }}
        }}
        
        /* ── Hero P&L Card (Stripe-style) ── */
        .hero-pnl {{
            background: #FFFFFF;
            border: 1px solid {c['border']};
            border-radius: 16px;
            padding: 32px;
            margin-bottom: 24px;
            position: relative;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05), 0 2px 4px -1px rgba(0, 0, 0, 0.03);
            overflow: hidden;
        }}
        .hero-pnl::before {{
            content: '';
            position: absolute;
            top: 0; left: 0; right: 0;
            height: 4px;
            background: var(--color-accent);
        }}
        .hero-pnl .hero-value {{
            font-size: 3.2em;
            font-weight: 600;
            letter-spacing: -1.5px;
            color: var(--color-text);
            line-height: 1.1;
        }}
        .hero-pnl .hero-return {{
            font-size: 1.2em;
            font-weight: 500;
            margin-top: 8px;
            color: var(--color-positive);
        }}
        .hero-pnl .hero-label {{
            color: var(--color-text-secondary);
            font-size: 0.85em;
            font-weight: 500;
            text-transform: uppercase;
            letter-spacing: 1px;
            margin-bottom: 12px;
        }}
        .hero-pnl .hero-meta {{
            display: flex;
            gap: 32px;
            margin-top: 24px;
            padding-top: 24px;
            border-top: 1px solid {c['border']};
        }}
        .hero-pnl .hero-meta-item {{
            font-size: 0.85em;
        }}
        .hero-pnl .hero-meta-item .meta-label {{
            color: var(--color-text-secondary);
            font-size: 0.85em;
            font-weight: 500;
        }}
        .hero-pnl .hero-meta-item .meta-value {{
            color: var(--color-text);
            font-weight: 600;
            font-size: 1.1em;
        }}
        
        /* ── Ticker Tape Animation ── */
        .ticker-tape {{
            overflow: hidden;
            white-space: nowrap;
            background: #FFFFFF;
            border: 1px solid {c['border']};
            border-radius: 8px;
            padding: 8px 0;
            margin: 12px 0;
            box-shadow: 0 1px 2px rgba(0,0,0,0.03);
        }}
        .ticker-tape-inner {{
            display: inline-block;
            animation: scroll-left 30s linear infinite;
        }}
        @keyframes scroll-left {{
            0% {{ transform: translateX(0); }}
            100% {{ transform: translateX(-50%); }}
        }}
        
        /* ── Compact Grid Cards ── */
        .grid-card {{
            background: #FFFFFF;
            border: 1px solid {c['border']};
            border-radius: 12px;
            padding: 16px;
            box-shadow: 0 1px 2px rgba(0,0,0,0.03);
        }}
        .grid-card h4 {{
            margin: 0 0 8px 0;
            font-size: 0.9em;
            color: var(--color-text-secondary);
            text-transform: uppercase;
            letter-spacing: 1px;
        }}
        
        /* ── Persistent Alert Panel ── */
        .alert-panel {{
            max-height: 200px;
            overflow-y: auto;
            padding: 4px;
        }}
        .alert-item {{
            display: flex;
            align-items: center;
            gap: 8px;
            padding: 6px 10px;
            border-radius: 6px;
            margin-bottom: 4px;
            font-size: 0.82em;
            background: white;
            border: 1px solid {c['border']};
            color: var(--color-text-secondary);
            transition: background 0.15s;
        }}
        .alert-item:hover {{
            background: #F9FAFB;
        }}
        .alert-dot {{
            width: 6px; height: 6px;
            border-radius: 50%;
            flex-shrink: 0;
        }}
        .alert-dot--red {{ background: var(--color-negative); }}
        .alert-dot--green {{ background: var(--color-positive); }}
        .alert-dot--yellow {{ background: var(--color-warning); }}
        
        /* ── Live Badge ── */
        .live-badge {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            background: #E3FBEF;
            border: 1px solid #A6F4C5;
            border-radius: 6px;
            padding: 4px 10px;
            font-size: 0.75em;
            font-weight: 600;
            color: var(--color-positive);
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }}
        .live-badge::before {{
            content: '';
            width: 6px; height: 6px;
            border-radius: 50%;
            background: var(--color-positive);
            animation: pulse 1.5s ease-in-out infinite;
        }}
        
        /* ── Enhanced Mobile Responsiveness ── */
        @media (max-width: 768px) {{
            .hero-pnl {{
                padding: 18px 20px;
                border-radius: 14px;
            }}
            .hero-pnl .hero-value {{
                font-size: 2em;
            }}
            .hero-pnl .hero-meta {{
                flex-wrap: wrap;
                gap: 12px;
            }}
            [data-testid="stMetric"] {{
                padding: 8px 10px !important;
            }}
            [data-testid="stMetricValue"] {{
                font-size: 1.2em !important;
            }}
            /* Stack columns on mobile */
            [data-testid="column"] {{
                min-width: 100% !important;
            }}
        }}
        
        @media (max-width: 480px) {{
            .hero-pnl .hero-value {{
                font-size: 1.6em;
            }}
            .hero-pnl .hero-return {{
                font-size: 1.1em;
            }}
            .glass-card {{
                padding: 12px;
                border-radius: 10px;
            }}
        }}
        
    </style>
    """

def card_metric(label, value, delta=None):
    delta_html = ""
    if delta:
        is_positive = "+" in str(delta) or (isinstance(delta, str) and not delta.startswith("-"))
        color = COLORS['positive'] if is_positive else COLORS['negative']
        delta_html = f"<div style='color: {color}; font-size: 0.9em; margin-top: 4px;'>{delta}</div>"
        
    return f"""
    <div class="glass-card" style="padding: 16px; text-align: center;">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        {delta_html}
    </div>
    """

def card_verdict(verdict, score):
    v_class = "verdict-buy" if verdict == "BUY" else "verdict-hold" if verdict == "HOLD" else "verdict-avoid"
    return f"""
    <div class="glass-card" style="display: flex; justify-content: space-between; align-items: center;">
        <div>
            <div class="metric-label">Algorithmic Verdict</div>
            <div style="font-size: 1.5em; font-weight: bold; margin-top: 5px;">{score}/10</div>
        </div>
        <div class="{v_class} verdict-badge">{verdict}</div>
    </div>
    """

def hero_pnl_card(
    portfolio_value,
    return_pct,
    holdings_count,
    strategy_name="OptComp-V22",
    since="Feb '26",
    as_of=None,
    strategy_desc="Regime Shield + RS",
    max_positions_desc="15 equal-weight",
    return_decimals=1,
    sub_note=None,
):
    """Robinhood-style hero card with big P&L number."""
    ret_color = COLORS['positive'] if return_pct >= 0 else COLORS['negative']
    arrow = "▲" if return_pct >= 0 else "▼"
    ret_fmt = f"{return_pct:+.{int(return_decimals)}f}%"
    note_html = (
        f"<div style='font-size: 0.82em; color: var(--color-text-secondary); margin-top: 6px;'>{sub_note}</div>"
        if sub_note else ""
    )
    badge_txt = f"As of {as_of}" if as_of else "Live"

    return (
        "<div class='hero-pnl'>"
        "<div style='display: flex; justify-content: space-between; align-items: flex-start;'>"
        "<div>"
        f"<div class='hero-label'>{strategy_name} Model Portfolio</div>"
        f"<div class='hero-value'>₹{portfolio_value:,.0f}</div>"
        f"<div class='hero-return' style='color: {ret_color};'>{arrow} {ret_fmt}"
        f"<span style='font-size: 0.65em; color: var(--color-text-secondary); margin-left: 8px;'>since {since}</span>"
        "</div>"
        f"{note_html}"
        "</div>"
        f"<div class='live-badge'>{badge_txt}</div>"
        "</div>"
        "<div class='hero-meta'>"
        "<div class='hero-meta-item'>"
        "<div class='meta-label'>Holdings</div>"
        f"<div class='meta-value'>{holdings_count} stocks</div>"
        "</div>"
        "<div class='hero-meta-item'>"
        "<div class='meta-label'>Strategy</div>"
        f"<div class='meta-value'>{strategy_desc}</div>"
        "</div>"
        "<div class='hero-meta-item'>"
        "<div class='meta-label'>Max Positions</div>"
        f"<div class='meta-value'>{max_positions_desc}</div>"
        "</div>"
        "</div>"
        "</div>"
    )

def sidebar_alert_panel(alerts):
    """Persistent alert panel for sidebar — shows unread position alerts."""
    if not alerts:
        return "<div style='color: rgba(255,255,255,0.4); font-size: 0.8em; padding: 8px;'>No active alerts</div>"
    
    items_html = ""
    for a in alerts[:10]:  # Max 10 in sidebar
        ticker = a.get('ticker', '').replace('.NS', '').replace('.BO', '')
        alert_type = a.get('alert_type', 'ALERT')
        current = a.get('current_price', 0)
        
        if alert_type == 'STOP_LOSS':
            dot_class = 'alert-dot--red'
            icon = '🔴'
            label = 'SL HIT'
        elif alert_type == 'TARGET':
            dot_class = 'alert-dot--green'
            icon = '🎯'
            label = 'TARGET'
        else:
            dot_class = 'alert-dot--yellow'
            icon = '⚠️'
            label = 'ALERT'
        items_html += f"""
<div class="alert-item">
    <span class="alert-dot {dot_class}"></span>
    <span>{icon} <b>{ticker}</b> {label} ₹{current:.0f}</span>
</div>
"""
    
    return f"""
<div class="alert-panel">
{items_html}
</div>
"""


# ── Stock Report /100 Score Banner & Compare Stocks Hero Cards (Bloomberg/Linear Light) ──
COMPARE_PALETTE = ["#635BFF", "#00A389", "#DC6803", "#0054D2"]
BENCHMARK_COLOR = "#8792A2"


def _score_colors(score: float, tone: str = "") -> tuple[str, str, str]:
    """Return (fg, bg, border) for a /100 score or percentage."""
    if tone == "negative" or score < 50:
        return "#B42318", "#FEE4E2", "#FECDCA"
    if tone == "positive" or score >= 75:
        return "#007A66", "#E3FBEF", "#A7F3D0"
    if tone == "info" or score >= 65:
        return "#0054D2", "#EFF6FF", "#BFDBFE"
    return "#B54708", "#FFF9E6", "#FDE68A"


def _bar_color(pct: float) -> str:
    if pct >= 75:
        return "#00A389"
    if pct >= 55:
        return "#0054D2"
    if pct >= 38:
        return "#DC6803"
    return "#D92D20"


def render_score_banner_html(score_card: dict, *, xray_badge: str = "") -> str:
    """Compact 2-band /100 Stock Report Score Banner + 5-Pillar Progress Strip + Hard-Veto Cap Pill."""
    import html as _h
    tot = int(score_card.get("total", 0))
    raw = int(score_card.get("raw_total", tot))
    grade = _h.escape(str(score_card.get("grade", "—")))
    tier = _h.escape(str(score_card.get("tier", "")))
    tone = str(score_card.get("tone", ""))
    veto = score_card.get("veto_cap")
    fg, bg, bdr = _score_colors(tot, tone)

    if veto:
        v_cap = int(veto.get("cap", tot))
        v_rsn = _h.escape(str(veto.get("reason", "Hard Veto")))
        raw_html = f"<span style='text-decoration:line-through;color:#8792A2;margin-left:6px;font-weight:500;'>raw {raw}</span>" if raw > tot else ""
        veto_html = (
            f"<span style='display:inline-flex;align-items:center;gap:4px;background:#FEE4E2;border:1px solid #FECDCA;"
            f"color:#B42318;padding:4px 10px;border-radius:999px;font-size:12px;font-weight:700;'>"
            f"🛑 CAPPED ≤{v_cap} · {v_rsn}{raw_html}</span>"
        )
    else:
        veto_html = (
            "<span style='display:inline-flex;align-items:center;gap:4px;background:#E3FBEF;border:1px solid #A7F3D0;"
            "color:#007A66;padding:4px 10px;border-radius:999px;font-size:12px;font-weight:600;'>"
            "✅ No Veto Caps</span>"
        )

    xr_html = (
        f"<span style='font-size:12px;color:#4F566B;background:#F7F9FC;border:1px solid #E3E8EE;"
        f"padding:3px 9px;border-radius:999px;'>{_h.escape(xray_badge)}</span>"
        if xray_badge else ""
    )

    p_cells = []
    for p in score_card.get("pillars") or []:
        pct = float(p.get("pct", 0.0))
        bc = _bar_color(pct)
        pts_s = f"{float(p.get('pts', 0)):.1f}".rstrip("0").rstrip(".")
        max_s = int(p.get("max", 20))
        lbl = _h.escape(f"{p.get('icon', '')} {p.get('label', '')}".strip())
        note = _h.escape(str(p.get("note", "")))
        p_cells.append(
            "<div style='min-width:0;'>"
            "<div style='display:flex;justify-content:space-between;align-items:baseline;margin-bottom:4px;'>"
            f"<span style='font-size:11.5px;font-weight:600;color:#4F566B;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;'>{lbl}</span>"
            f"<span style='font-size:12px;font-weight:700;color:#1A1F36;font-variant-numeric:tabular-nums;margin-left:6px;'>{pts_s}/{max_s}</span>"
            "</div>"
            "<div style='height:6px;background:#E3E8EE;border-radius:999px;overflow:hidden;margin-bottom:4px;'>"
            f"<div style='width:{max(2, min(100, int(round(pct))))}%;height:100%;background:{bc};border-radius:999px;'></div>"
            "</div>"
            f"<div style='font-size:11px;color:#697386;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;' title='{note}'>{note}</div>"
            "</div>"
        )

    rws = [str(w) for w in (score_card.get("risk_warnings") or []) if w]
    rw_html = ""
    if rws:
        rw_items = "".join(
            f"<div style='font-size:11.5px;font-weight:600;color:#9A3412;padding:2px 0;'>⚠️ {_h.escape(w)}</div>"
            for w in rws
        )
        rw_html = (
            "<div style='padding:7px 16px;border-top:1px solid #FED7AA;background:#FFF7ED;'>"
            + rw_items
            + "</div>"
        )

    return (
        "<div style='background:#FFFFFF;border:1px solid #E3E8EE;border-radius:12px;overflow:hidden;"
        "box-shadow:0 1px 3px rgba(16,24,40,0.04);margin:8px 0 12px 0;font-variant-numeric:tabular-nums;'>"
        "<div style='display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;padding:12px 16px;'>"
        "<div style='display:flex;align-items:center;flex-wrap:wrap;gap:10px;'>"
        f"<div style='background:{bg};border:1px solid {bdr};color:{fg};padding:4px 12px;border-radius:10px;"
        f"display:inline-flex;align-items:baseline;gap:2px;'>"
        f"<span style='font-size:1.45rem;font-weight:800;letter-spacing:-0.5px;'>{tot}</span>"
        "<span style='font-size:0.8rem;font-weight:600;opacity:0.75;'>/100</span></div>"
        f"<span style='border:1.5px solid {bdr};color:{fg};background:#FFFFFF;padding:3px 9px;border-radius:7px;"
        f"font-size:12.5px;font-weight:700;'>Grade {grade}</span>"
        f"<span style='font-size:13.5px;font-weight:600;color:#1A1F36;'>{tier}</span>"
        f"{xr_html}"
        "</div>"
        f"<div>{veto_html}</div>"
        "</div>"
        "<div style='display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:14px;padding:10px 16px 12px;"
        "border-top:1px solid #E3E8EE;background:#FAFBFD;'>"
        + "".join(p_cells)
        + "</div>"
        + rw_html
        + "</div>"
    )


def render_compare_hero_card_html(
    card: dict,
    accent_color: str,
    badges: list[str],
    pillar_crowns: set[str],
) -> str:
    """Bloomberg/Linear Hero Scoreboard Card for Compare Stocks (2-4 equal columns)."""
    import html as _h
    sym = _h.escape(str(card.get("bare", "")))
    name = _h.escape(str(card.get("name", ""))[:26])
    sub_ind = _h.escape(str(card.get("industry", "—"))[:28])
    px = card.get("price")
    r1m = card.get("ret_1m")
    px_s = f"₹{px:,.1f}" if (px is not None and px > 0) else "—"
    r1m_col = "#00A389" if (r1m is not None and r1m >= 0) else "#D92D20"
    r1m_s = f"<span style='color:{r1m_col};font-weight:600;margin-left:6px;'>{r1m:+.1f}% 1M</span>" if r1m is not None else ""

    sc = card.get("score_card") or {}
    tot = int(sc.get("total", 0))
    raw = int(sc.get("raw_total", tot))
    grade = _h.escape(str(sc.get("grade", "—")))
    sleeve = _h.escape(str(sc.get("sleeve", "")))
    veto = sc.get("veto_cap")
    fg, bg, bdr = _score_colors(tot, sc.get("tone", ""))

    badge_html = ""
    if badges:
        chips = []
        for b in badges[:3]:
            b_bg = "#E3FBEF" if "Winner" in b or "Value" in b else ("#EFF6FF" if "Momentum" in b or "Risk" in b else "#FFF9E6")
            b_fg = "#007A66" if "Winner" in b or "Value" in b else ("#0054D2" if "Momentum" in b or "Risk" in b else "#B54708")
            chips.append(
                f"<span style='display:inline-block;background:{b_bg};color:{b_fg};padding:2px 7px;"
                f"border-radius:999px;font-size:11px;font-weight:700;margin:0 4px 4px 0;'>{_h.escape(b)}</span>"
            )
        badge_html = "<div style='margin-top:4px;'>" + "".join(chips) + "</div>"

    book_pill = ""
    if card.get("book_status") == "active":
        book_pill = "<span style='background:#EFF6FF;color:#0054D2;padding:1px 6px;border-radius:6px;font-size:10.5px;font-weight:700;margin-left:5px;'>💼 HELD</span>"
    elif card.get("book_status") == "watching":
        book_pill = "<span style='background:#FFF9E6;color:#B54708;padding:1px 6px;border-radius:6px;font-size:10.5px;font-weight:700;margin-left:5px;'>👀 WATCH</span>"

    veto_line = ""
    if veto:
        veto_line = (
            f"<div style='background:#FEE4E2;color:#B42318;border:1px solid #FECDCA;border-radius:6px;"
            f"padding:3px 7px;font-size:11px;font-weight:600;margin-top:6px;'>"
            f"🛑 Capped ≤{int(veto['cap'])} (raw {raw}) · {_h.escape(str(veto['reason']))}</div>"
        )

    p_rows = []
    for p in sc.get("pillars") or []:
        pct = float(p.get("pct", 0.0))
        bc = _bar_color(pct)
        pts_s = f"{float(p.get('pts', 0)):.1f}".rstrip("0").rstrip(".")
        crown = " 👑" if p.get("key") in pillar_crowns else ""
        p_rows.append(
            "<div style='margin-top:6px;'>"
            "<div style='display:flex;justify-content:space-between;font-size:11.5px;margin-bottom:2px;'>"
            f"<span style='color:#4F566B;font-weight:600;'>{_h.escape(p['icon'])} {_h.escape(p['label'])}{crown}</span>"
            f"<span style='color:#1A1F36;font-weight:700;font-variant-numeric:tabular-nums;'>{pts_s}/{int(p['max'])}</span>"
            "</div>"
            "<div style='height:5px;background:#E3E8EE;border-radius:999px;overflow:hidden;'>"
            f"<div style='width:{max(2, min(100, int(round(pct))))}%;height:100%;background:{bc};border-radius:999px;'></div>"
            "</div></div>"
        )

    foot = _h.escape(
        f"📡 {int(card.get('n_hits', 0))} Hits · {int(card.get('n_warnings', 0))} Warns   |   "
        f"{card.get('stop_brief', 'Stop n/a')}"
    )

    return (
        f"<div style='background:#FFFFFF;border:1px solid #E3E8EE;border-top:4px solid {accent_color};"
        "border-radius:12px;padding:13px 14px;box-shadow:0 1px 3px rgba(16,24,40,0.04);"
        "font-variant-numeric:tabular-nums;margin-bottom:8px;'>"
        "<div style='display:flex;justify-content:space-between;align-items:flex-start;gap:6px;'>"
        f"<div><span style='font-size:1.05rem;font-weight:800;color:#1A1F36;'>{sym}</span>{book_pill}"
        f"<div style='font-size:11.5px;color:#697386;margin-top:1px;'>{name}</div>"
        f"<div style='font-size:11px;color:#8792A2;'>{sub_ind}</div></div>"
        f"<div style='text-align:right;'><div style='font-size:1rem;font-weight:700;color:#1A1F36;'>{px_s}</div>"
        f"<div style='font-size:11.5px;'>{r1m_s}</div></div>"
        "</div>"
        f"{badge_html}"
        "<div style='display:flex;align-items:center;gap:10px;margin-top:9px;padding-top:9px;border-top:1px solid #EEF2F6;'>"
        f"<div style='background:{bg};border:1px solid {bdr};color:{fg};padding:4px 10px;border-radius:8px;"
        f"font-weight:800;font-size:1.2rem;'>{tot}<span style='font-size:0.72rem;opacity:0.75;'>/100</span></div>"
        f"<div style='min-width:0;'><div style='font-size:12px;font-weight:700;color:{fg};'>Grade {grade} · {_h.escape(str(card.get('fx_action', '—')))}</div>"
        f"<div style='font-size:11px;color:#4F566B;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;'>{sleeve}</div></div>"
        "</div>"
        f"{veto_line}"
        "<div style='margin-top:8px;padding-top:6px;border-top:1px solid #EEF2F6;'>"
        + "".join(p_rows)
        + "</div>"
        f"<div style='margin-top:9px;padding-top:7px;border-top:1px solid #EEF2F6;font-size:11px;color:#4F566B;'>{foot}</div>"
        "</div>"
    )

