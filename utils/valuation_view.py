"""
Valuation panels for the Technicals tab (mechanical v4.1, utils/valuation.py).

  table_columns(df)   adds val_rating / val_pct / val_cagr_base from
                      data/valuation_snapshot.csv, re-percentiled at today's price
  render_stock(...)   the single-stock valuation section that follows the
                      technical report: verdict tiles, fair-value histogram with
                      CMP and the entry/exit ladder, scenario build, multiple
                      model, 1C scorecard, gates, regimes, sensitivity, notes
  render_reference()  your own v4.1 runs (data/valuation_v41_reference.csv)
                      side by side with the mechanical rating
"""
from __future__ import annotations

import dataclasses
import json
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.valuation import (KNOWN_LIMITS, QUALITY, REFERENCE, VAL_BUCKETS, band_from_grid, combined_signal,
                             load_context,
                             rating_from_grid, signal_bucket, val_bucket, value_stock)

QUALITY_LEVELS = [f"{i} {g}" for i, g in QUALITY.values()]
__all__ = ["VAL_BUCKETS", "QUALITY_LEVELS", "table_columns", "snapshot_date", "render_stock", "render_reference"]
SNAPSHOT = "data/valuation_snapshot.csv"
RATING_ORDER = ["STRONG BUY", "BUY", "ACCUMULATE", "HOLD", "REDUCE", "SELL/AVOID", "STRONG SELL/AVOID"]
RATING_ICON = {"STRONG BUY": "🟢🟢", "BUY": "🟢", "ACCUMULATE": "🟩", "HOLD": "⚪", "REDUCE": "🟧",
               "SELL/AVOID": "🔴", "STRONG SELL/AVOID": "🔴🔴", "SELL": "🔴"}
SIGNAL_ICON = {"BUY": "🟢 BUY", "HOLD": "⚪ HOLD", "SELL": "🔴 SELL"}


@st.cache_data(ttl=3600, show_spinner=False)
def _snapshot(mtime: float) -> pd.DataFrame:
    return pd.read_csv(SNAPSHOT)


@st.cache_resource(ttl=6 * 3600, show_spinner=False)
def _ctx(key: tuple, extended: bool = False):
    return load_context(extended=extended)


@st.cache_resource(ttl=6 * 3600, show_spinner=False)
def _ctx_us(key: tuple):
    return load_context(market="US")


def _ctx_stamp(files) -> tuple:
    from utils import fund_paths
    return tuple(os.path.getmtime(p) if os.path.exists(p) else 0 for p in (fund_paths.resolve(f) for f in files))


def ctx_us():
    from utils.valuation import US_FILES
    return _ctx_us(_ctx_stamp(US_FILES.values()))


def ctx(extended: bool = False):
    files = ("data/fundamentals_annual.csv", "data/fundamentals_quarterly.csv",
             "data/monthly_prices.csv", "data/fundamentals_cache.csv",
             "data/valuation_overrides.csv", "data/sub_industry_cycle_pulse.csv")
    if extended:
        files = files + ("data/fundamentals_ext_annual.csv", "data/fundamentals_ext_quarterly.csv",
                         "data/fundamentals_annual_extra.csv")
    return _ctx(_ctx_stamp(files) + ("v62",), extended=extended)


def _base_label(r: str) -> str:
    r = str(r)
    for lab in sorted(RATING_ORDER, key=len, reverse=True):
        if r.startswith(lab):
            return lab
    return ""


@st.cache_data(ttl=3600, max_entries=8, show_spinner=False)
def _compute_table_cols(snap_mtime: float, keys: tuple) -> dict:
    S = _snapshot(snap_mtime).drop_duplicates(subset=["ticker"], keep="last").set_index("ticker") if snap_mtime else pd.DataFrame()
    rat, buck, note, pct, cagr, p50, sevs, band_txt, band_w = [], [], [], [], [], [], [], [], []
    exp_gap, cf_up, trap_col, track_col = [], [], [], []
    for t, p in keys:
        band_txt.append(""); band_w.append(np.nan)
        exp_gap.append(np.nan); cf_up.append(np.nan); trap_col.append(""); track_col.append("")
        if S.empty or t not in S.index:
            rat.append(""); buck.append("NOT VALUED"); note.append("no valuation data")
            pct.append(np.nan); cagr.append(np.nan); p50.append(np.nan); sevs.append(np.nan)
            continue
        r = S.loc[t]
        if r.status != "OK":
            rat.append("—"); buck.append("NOT VALUED")
            note.append(str(r.reason) if pd.notna(r.reason) and str(r.reason) else str(r.status).lower())
            pct.append(np.nan); cagr.append(np.nan); p50.append(np.nan); sevs.append(np.nan)
            continue
        if not bool(r.gates_ok):
            rat.append("⚪ UNRATED"); buck.append("NOT VALUED")
            note.append(str(r.rating) if pd.notna(r.rating) else "sanity gate failed")
            pct.append(np.nan); cagr.append(np.nan); p50.append(r.p50 if pd.notna(r.p50) else np.nan); sevs.append(3)
            continue
        try:
            px_ = float(p) if p is not None and np.isfinite(float(p)) else float(r.price)
            q, _ = rating_from_grid(json.loads(r.grid), px_, bool(r.gates_ok), r.confidence, r.identity)
        except Exception:                      # one malformed row must never take the page down
            q = np.nan
        vb = val_bucket(q)
        if not vb:
            rat.append("—"); buck.append("NOT VALUED"); note.append("no price or distribution")
            pct.append(np.nan); cagr.append(np.nan); p50.append(np.nan); sevs.append(np.nan)
            continue
        traps = str(r.get("trap_flags", "") or "") if pd.notna(r.get("trap_flags", np.nan)) else ""
        early_turn = bool(r.get("early_turnaround", False)) if pd.notna(r.get("early_turnaround", np.nan)) else False
        trap_col[-1] = traps
        track_col[-1] = str(r.get("track", "") or "") if pd.notna(r.get("track", np.nan)) else ""
        if "expectations_gap_pp" in r and pd.notna(r.expectations_gap_pp):
            exp_gap[-1] = float(r.expectations_gap_pp)
        if "cf_upside_pct" in r and pd.notna(r.cf_upside_pct):
            cf_up[-1] = float(r.cf_upside_pct)

        sev = int(r.q_sev) if "q_sev" in r and pd.notna(r.q_sev) else (0 if bool(r.gates_ok) else 2)
        icon = QUALITY[sev][0]
        lean = str(r.q_lean) if "q_lean" in r and pd.notna(r.q_lean) and str(r.q_lean) else ""
        why = str(r.q_note) if "q_note" in r and pd.notna(r.q_note) else ""
        # Compute percentile band width for tooltip without overriding exact single-stock rating label
        try:
            lo, _, hi = band_from_grid(json.loads(r.grid), px_, float(r.get("band_k_lo", 1.0) or 1.0),
                                       float(r.get("band_k_hi", 1.0) or 1.0))
            band_txt[-1], band_w[-1] = f"P{lo:.0f}–{hi:.0f}", hi - lo
        except Exception:
            pass
        # Exact parity with single-stock render_stock() verdict!
        if traps and vb in ("BUY", "ACCUMULATE") and not early_turn:
            vb_disp = "HOLD"
            rat.append(f"⚠️ HOLD (Trap) {icon}")
        elif early_turn and vb in ("BUY", "ACCUMULATE"):
            vb_disp = "HOLD"
            rat.append(f"🌅 TURNAROUND {icon}")
        else:
            vb_disp = vb
            conf_s = str(r.confidence) if pd.notna(r.confidence) else "LOW"
            if conf_s in ("MEDIUM", "HIGH") and q < 5:
                exact_lbl = "STRONG BUY"
            elif conf_s in ("MEDIUM", "HIGH") and q > 95:
                exact_lbl = "STRONG SELL/AVOID"
            elif vb == "SELL":
                exact_lbl = "SELL/AVOID"
            else:
                exact_lbl = vb
            rat.append(f"{RATING_ICON.get(exact_lbl, RATING_ICON[vb])} {exact_lbl} {icon}")
        buck.append(vb_disp)
        note.append(" · ".join(x for x in (why, lean) if x))
        sevs.append(sev)
        pct.append(q); cagr.append(r.cagr_base * 100 if pd.notna(r.cagr_base) else np.nan); p50.append(r.p50)
    return {
        "val_rating": rat, "val_bucket": buck, "val_note": note, "val_pct": pct,
        "val_band": band_txt, "val_band_width": band_w, "val_sev": sevs,
        "val_quality": [f"{QUALITY[int(x)][0]} {QUALITY[int(x)][1]}" if pd.notna(x) else "" for x in sevs],
        "val_cagr_base": cagr, "val_fv_p50": p50,
        "val_exp_gap": exp_gap, "val_cf_up": cf_up, "val_trap_flag": trap_col, "val_track": track_col,
    }


def table_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds val_bucket (BUY / ACCUMULATE / HOLD / REDUCE / SELL at today's price, or NOT VALUED), val_rating
    (icon + bucket, ⚠ when a v4.1 gate failed), val_note (why ⚠ / not valued), val_pct, val_cagr_base,
    val_fv_p50, and the combined signal (signal, signal_basis) using the forensics fields.
    """
    out = df.copy()
    snap_mtime = os.path.getmtime(SNAPSHOT) if os.path.exists(SNAPSHOT) else 0.0
    tick = out["ticker"].astype(str).str.replace(".NS", "", regex=False).str.replace(".BO", "", regex=False)
    p1 = pd.to_numeric(out["price"], errors="coerce") if "price" in out else pd.Series(np.nan, index=out.index)
    p2 = pd.to_numeric(out["currentPrice"], errors="coerce") if "currentPrice" in out else pd.Series(np.nan, index=out.index)
    price = p1.fillna(p2)
    keys = tuple((t, None if pd.isna(p) or not np.isfinite(p) else round(float(p), 4)) for t, p in zip(tick, price))
    cols = _compute_table_cols(snap_mtime, keys)
    for k_, v_ in cols.items():
        out[k_] = v_
    # combined signal
    ma50 = pd.to_numeric(out.get("fiftyDayAverage"), errors="coerce")
    d200 = pd.to_numeric(out.get("dist_200dma"), errors="coerce")
    below = ((price < ma50) & (d200 < 0)).fillna(False)
    act = out["fx_action"] if "fx_action" in out else pd.Series("", index=out.index)
    # weak valuations count one notch less, unreliable ones not at all (utils.valuation.signal_bucket)
    sig = [combined_signal(a == "BUY NOW", bool(b), signal_bucket(vb, int(sv) if pd.notna(sv) else 3))
           for a, b, vb, sv in zip(act, below, out.val_bucket, out.val_sev)]
    out["signal"] = [SIGNAL_ICON[s_] for s_, _ in sig]
    out["signal_raw"] = [s_ for s_, _ in sig]
    out["signal_basis"] = [w_ for _, w_ in sig]
    return out


def snapshot_date() -> str:
    if not os.path.exists(SNAPSHOT):
        return ""
    S = _snapshot(os.path.getmtime(SNAPSHOT))
    return str(S["as_of"].iloc[0]) if "as_of" in S and len(S) else ""


# ----------------------------------------------------------------------------
# single stock
# ----------------------------------------------------------------------------
def _hist(res: dict, cur: str = "₹") -> go.Figure:
    d, lad, price = res["dist"], res["ladder"], res["snapshot"]["price"]
    g = np.asarray(res["grid"])
    # density from the 1..99 grid (enough for a picture; the engine keeps the full N trials)
    edges = np.linspace(d["P5"] * 0.9, d["P95"] * 1.1, 60)
    probs = np.diff(np.interp(edges, g, np.arange(1, 100), left=0, right=100))
    fig = go.Figure(go.Bar(x=(edges[1:] + edges[:-1]) / 2, y=probs, marker_color="#2a78d6", opacity=0.75,
                           hovertemplate=cur + "%{x:,.0f}: %{y:.1f}% of trials<extra></extra>", showlegend=False))
    zones = [(edges[0], lad["deep_add"], "rgba(27,175,122,0.16)", "BUY ≤P20"),
             (lad["deep_add"], lad["accumulate"], "rgba(27,175,122,0.08)", "accumulate P20–40"),
             (lad["fair_hi"], lad["trim"], "rgba(235,104,52,0.08)", "reduce P70–88"),
             (lad["trim"], edges[-1], "rgba(227,73,72,0.14)", "sell >P88")]
    for x0, x1, col, lab in zones:
        fig.add_vrect(x0=x0, x1=x1, fillcolor=col, line_width=0, annotation_text=lab,
                      annotation_position="top left", annotation_font=dict(size=10, color="#52514e"))
    for lab, x, dash in (("P10", d["P10"], "dot"), ("P50", d["P50"], "dash"), ("P90", d["P90"], "dot")):
        fig.add_vline(x=x, line=dict(color="#52514e", dash=dash, width=1),
                      annotation_text=f"{lab} {cur}{x:,.0f}", annotation_position="bottom right", annotation_font=dict(size=10))
    fig.add_vline(x=price, line=dict(color="#0b0b0b", width=3),
                  annotation_text=f"<b>CMP {cur}{price:,.0f} · P{d['cmp_pct']:.0f}</b>", annotation_position="top right")
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=40, b=10), bargap=0.05,
                      title=dict(text="<b>Fair value per share</b> (present value, 3-year horizon) · "
                                      f"{d['n']:,} trials", x=0, font=dict(size=14)),
                      xaxis=dict(title=f"{cur} per share", range=[edges[0], max(edges[-1], price * 1.05)]),
                      yaxis=dict(title="% of trials", gridcolor="rgba(128,128,128,0.15)"))
    return fig


def _fmt(v, fmt: str, default: str = "—") -> str:
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return default
    return fmt.format(fv) if np.isfinite(fv) else default


def _executive_summary_html(
    res: dict,
    cur: str = "₹",
    combined_sig: tuple[str, str] | None = None,
) -> str:
    """Executive banner with full-text pills, plain-English takeaway, and horizontal CMP-vs-Envelope gauge."""
    import html as _html

    d, snap, m = res["dist"], res["snapshot"], res["multiple"]
    qa = res["quality"]
    exp = res.get("expectations") or {}
    vb = val_bucket(d["cmp_pct"])
    def _fnum(v) -> float:
        try:
            x = float(v)
            return x if np.isfinite(x) else np.nan
        except Exception:
            return np.nan

    price = _fnum(snap.get("price", np.nan))
    p10, p40, p50, p90 = _fnum(d.get("P10")), _fnum(d.get("P40")), _fnum(d.get("P50")), _fnum(d.get("P90"))
    pct = _fnum(d.get("cmp_pct"))
    disp_rating = str(res.get("rating", vb))
    track_lbl = str(res.get("track", res.get("identity", ""))).replace("_", " ").strip()

    # Accent tone based on where CMP sits in envelope
    if pct >= 85:
        border_col, bg_col = "rgba(239,68,68,0.45)", "rgba(239,68,68,0.06)"
    elif pct <= 35 and not (res.get("trap_flags") or []):
        border_col, bg_col = "rgba(22,163,74,0.45)", "rgba(22,163,74,0.06)"
    else:
        border_col, bg_col = "rgba(99,102,241,0.38)", "rgba(99,102,241,0.05)"

    pills = []
    if combined_sig is not None:
        sig, basis = combined_sig
        pills.append(
            f"<span title='{_html.escape(basis)}' style='padding:4px 10px;border-radius:999px;"
            f"background:rgba(15,23,42,0.08);border:1px solid rgba(100,116,139,0.35);font-weight:700;font-size:13px;'>"
            f"Combined: {SIGNAL_ICON.get(sig, sig)}</span>"
        )
    _disp_base = disp_rating.split(" ·")[0].strip()
    rat_icon = RATING_ICON.get(_disp_base, RATING_ICON.get(vb, "⚪")) if not disp_rating.startswith(("HOLD (Trap", "EARLY", "UNRATED")) else ""
    pills.append(
        f"<span style='padding:4px 10px;border-radius:999px;background:rgba(100,116,139,0.12);"
        f"border:1px solid rgba(100,116,139,0.30);font-weight:600;font-size:12.5px;'>"
        f"{rat_icon} {_html.escape(disp_rating)}</span>"
    )
    pills.append(
        f"<span style='padding:4px 10px;border-radius:999px;background:rgba(100,116,139,0.10);"
        f"font-size:12px;'>{qa['icon']} {_html.escape(qa['grade'])} · {_html.escape(str(res.get('uncertainty', 'MOD')))} band</span>"
    )
    pills.append(
        f"<span style='padding:4px 10px;border-radius:999px;background:rgba(79,70,229,0.10);"
        f"color:#4f46e5;font-weight:600;font-size:12px;'>{_html.escape(track_lbl)}</span>"
    )
    if m.get("cyclical_low_pe_mirage"):
        pills.append(
            "<span title='Cyclical Peak-EPS Mirage: Low P/E (<18x) on record cyclical OPM erases the normal value "
            "premium (PIT study: -1.7% vs +7.9% for Industrials at 1Y). Mid-cycle EPS normalization active & upward ImpG tilt blocked.' "
            "style='padding:4px 10px;border-radius:999px;background:rgba(239,68,68,0.16);"
            "color:#dc2626;font-weight:700;font-size:12px;'>🔴 Cyclical Peak-EPS Mirage (Low P/E on Record OPM)</span>"
        )
    elif m.get("cyclical_peak_guard"):
        pills.append(
            "<span style='padding:4px 10px;border-radius:999px;background:rgba(245,158,11,0.16);"
            "color:#b45309;font-weight:700;font-size:12px;'>⚠️ Peak-Margin Watch (Mid-Cycle EPS)</span>"
        )
    if res.get("confirmed_2q_pat_fall"):
        pills.append(
            "<span title='Two consecutive quarters of negative YoY PAT growth — walk-forward study showed -4.8% "
            "average drift over the following 9 months.' "
            "style='padding:4px 10px;border-radius:999px;background:rgba(239,68,68,0.14);"
            "color:#dc2626;font-weight:700;font-size:12px;'>📉 Confirmed 2Q PAT Decline</span>"
        )
    if res.get("high_conviction_trough"):
        _t_sc_raw = _fnum(res.get("trough_conviction_score", 4))
        _t_sc = int(_t_sc_raw) if np.isfinite(_t_sc_raw) else 4
        pills.append(
            "<span title='Display-only turnaround signal: Annual EPS slumped >20% while management actions stayed "
            "strong (capex, sales floor, cash/BS, dividend, washed-out bar — cut crash rate in half in PIT study). "
            "Confirm price agreement in Technical Cockpit before sizing up.' "
            "style='padding:4px 10px;border-radius:999px;background:rgba(13,148,136,0.14);"
            f"color:#0f766e;font-weight:700;font-size:12px;'>🌱 High-Conviction Trough ({_t_sc}/5 · Confirm Tape)</span>"
        )
    _p_stg = str(res.get("pivot_stage") or "")
    if _p_stg:
        _p_meta = {
            "Stage_3_Breakout": ("🚀 Pivot Stage 3 Breakout", "rgba(22,163,74,0.14)", "#15803d"),
            "Stage_2_Inflection": ("🌱 Pivot Stage 2 Inflection", "rgba(13,148,136,0.14)", "#0f766e"),
            "Stage_1_Capex_JCurve": ("🏗️ Pivot Stage 1 Capex J-Curve", "rgba(37,99,235,0.12)", "#1d4ed8"),
            "Stage_4A_Plateau": ("⏸️ Pivot Stage 4A Plateau", "rgba(100,116,139,0.14)", "#475569"),
            "Stage_4B_Rollover_Trap": ("📉 Pivot Stage 4B Rollover", "rgba(239,68,68,0.14)", "#dc2626"),
        }.get(_p_stg)
        if _p_meta is not None:
            _p_lbl, _p_bg, _p_col = _p_meta
            if res.get("clean_pivot"):
                _p_lbl += " · iROIC>ROIC"
            pills.append(
                f"<span title='Strictly PIT Quantitative Pivot Stage diagnostic.' "
                f"style='padding:4px 10px;border-radius:999px;background:{_p_bg};"
                f"color:{_p_col};font-weight:700;font-size:12px;'>{_html.escape(_p_lbl)}</span>"
            )
    if res.get("earnings_quality_cliff"):
        _acc = _fnum(res.get("accrual_ratio", np.nan))
        _acc_s = f" · Accrual {_acc:.1%}" if np.isfinite(_acc) else ""
        _pcf = str(res.get("pivot_cash_flag") or "")
        if _pcf == "YELLOW_FLAG":
            _cq_lbl = f"🟡 Cash-Quality Yellow Flag (Expanding Pivot WC){_acc_s}"
            _cq_bg, _cq_col = "rgba(245,158,11,0.16)", "#b45309"
        elif _pcf == "RED_TRAP":
            _cq_lbl = f"🔴 Cash-Quality Red Trap (Rollover + Weak Cash){_acc_s}"
            _cq_bg, _cq_col = "rgba(239,68,68,0.16)", "#dc2626"
        else:
            _cq_lbl = f"⚠️ Cash-Quality Watch{_acc_s}"
            _cq_bg, _cq_col = "rgba(245,158,11,0.16)", "#b45309"
        pills.append(
            "<span title='Display-only warning (zero FV/rating mutation): Non-BFSI stocks with CFO/PAT < 0.65 or "
            "Accrual > 5% had +4.8pp higher 1Y crash (<-25%) rate across 2018-2026.' "
            f"style='padding:4px 10px;border-radius:999px;background:{_cq_bg};"
            f"color:{_cq_col};font-weight:700;font-size:12px;'>{_html.escape(_cq_lbl)}</span>"
        )
    if res.get("weak_smallcap_avoid"):
        pills.append(
            "<span title='Display-only warning (zero FV/rating mutation): Small-Cap with High-Bar ImpG > 38% "
            "(>P75, 23.3% 2Y crash rate) combined with Rollover Red Trap or weak cash + ROIC < 15%. "
            "Walk-forward studies show valuation ranking edge in small caps comes primarily from avoiding these.' "
            "style='padding:4px 10px;border-radius:999px;background:rgba(220,38,38,0.16);"
            "color:#b91c1c;font-weight:700;font-size:12px;'>🚫 Fragile Small-Cap Avoid (High Bar + Weak Cash/ROIC)</span>"
        )
    if res.get("top250_ranking_caveat"):
        _ct = str(m.get("cap_tier") or "Large")
        pills.append(
            "<span title='Walk-forward study (2022-2026): FV-vs-CMP gap had no stock-ranking edge in Top-250 "
            "Large/Mid caps. Use the P10-P90 scenario range and quarterly EPS checkpoints instead of FV gap.' "
            "style='padding:4px 10px;border-radius:999px;background:rgba(59,130,246,0.11);"
            f"color:#1d4ed8;font-weight:600;font-size:12px;'>ℹ️ Top-250 ({_html.escape(_ct)}): Use Range &amp; EPS Path</span>"
        )

    # Auto-generated 1-sentence plain-English takeaway
    imp = _fnum(exp.get("implied", np.nan))
    imp_kind = exp.get("metric_kind", "5Y EPS CAGR")
    imp_s = f" Market prices in <b>{imp:.1%}</b> {imp_kind}." if np.isfinite(imp) else ""
    gb_m = _fnum(m.get("giveback_mult", 1.0))
    _spot_m = _fnum(m.get("spot", np.nan))
    _base_m = _fnum(m.get("base", np.nan))
    _env_lbl = (
        "Normalized-EPS 80% Present-Value envelope" if m.get("near_zero_eps_guard")
        else ("v6.2 Give-Back 80% Present-Value envelope" if (np.isfinite(gb_m) and abs(gb_m - 1.0) >= 0.03)
              else "80% Present-Value envelope")
    )
    if np.isfinite(price) and np.isfinite(p90) and price >= p90 * 0.92:
        pos_s = (f"<b>CMP {cur}{price:,.0f}</b> sits near/above <b>Bull PV ({cur}{p90:,.0f})</b> — "
                 f"upside requires beating Bull earnings or multiple expansion.{imp_s}")
    elif np.isfinite(price) and np.isfinite(p40) and price <= p40:
        pos_s = (f"<b>CMP {cur}{price:,.0f}</b> sits in the lower half of the {_env_lbl} "
                 f"(Base PV <b>{cur}{p50:,.0f}</b>) — modest expectations bar.{imp_s}")
    else:
        pos_s = (f"<b>CMP {cur}{price:,.0f}</b> sits near the middle of the {_env_lbl} "
                 f"(Bear <b>{cur}{p10:,.0f}</b> → Base <b>{cur}{p50:,.0f}</b> → Bull <b>{cur}{p90:,.0f}</b>).{imp_s}")
    if m.get("near_zero_eps_guard") and np.isfinite(_spot_m) and np.isfinite(_base_m):
        pos_s += f" Near-zero TTM EPS guard normalizes multiple <b>{_spot_m:.1f}× → {_base_m:.1f}×</b> on forecast earnings base."
    elif np.isfinite(_spot_m) and np.isfinite(_base_m) and np.isfinite(gb_m) and abs(gb_m - 1.0) >= 0.03:
        pos_s += f" OOS half give-back adjusts spot <b>{_spot_m:.1f}× → {_base_m:.1f}×</b> for forecast earnings change."
    elif m.get("cyclical_peak_guard"):
        pos_s += " Mid-cycle EPS normalization active."

    # Horizontal CMP-vs-Envelope Gauge
    lo_x = min(p10, price) * 0.90 if np.isfinite(price) else p10 * 0.90
    hi_x = max(p90, price) * 1.08 if np.isfinite(price) else p90 * 1.08
    span = max(hi_x - lo_x, 1e-6)
    pos = lambda x: float(np.clip((x - lo_x) / span * 100.0, 1.5, 98.5))
    x10, x50, x90 = pos(p10), pos(p50), pos(p90)
    xcmp = pos(price) if np.isfinite(price) else x50
    cmp_col = "#dc2626" if pct >= 85 else ("#16a34a" if pct <= 35 else "#4f46e5")

    return f"""
<div style="border:1px solid {border_col};background:{bg_col};border-radius:12px;padding:14px 16px 12px 16px;margin-bottom:12px;">
  <div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:8px;">
    {''.join(pills)}
  </div>
  <div style="font-size:13.5px;line-height:1.45;margin-bottom:14px;">{pos_s}</div>
  <div style="position:relative;height:56px;margin:4px 8px 0 8px;">
    <div style="position:absolute;top:22px;left:0;right:0;height:8px;border-radius:999px;background:rgba(148,163,184,0.22);"></div>
    <div style="position:absolute;top:22px;left:{x10:.1f}%;width:{max(x90 - x10, 1.0):.1f}%;height:8px;border-radius:999px;
                background:linear-gradient(90deg, rgba(22,163,74,0.55) 0%, rgba(99,102,241,0.50) 50%, rgba(239,68,68,0.55) 100%);"></div>
    <div style="position:absolute;top:17px;left:{x10:.1f}%;transform:translateX(-50%);width:2px;height:18px;background:#64748b;"></div>
    <div style="position:absolute;top:37px;left:{x10:.1f}%;transform:translateX(-50%);font-size:11px;color:#64748b;white-space:nowrap;">Bear {cur}{p10:,.0f}</div>
    <div style="position:absolute;top:15px;left:{x50:.1f}%;transform:translateX(-50%);width:2px;height:22px;background:#4f46e5;"></div>
    <div style="position:absolute;top:37px;left:{x50:.1f}%;transform:translateX(-50%);font-size:11px;font-weight:700;color:#4f46e5;white-space:nowrap;">Base {cur}{p50:,.0f}</div>
    <div style="position:absolute;top:17px;left:{x90:.1f}%;transform:translateX(-50%);width:2px;height:18px;background:#64748b;"></div>
    <div style="position:absolute;top:37px;left:{x90:.1f}%;transform:translateX(-50%);font-size:11px;color:#64748b;white-space:nowrap;">Bull {cur}{p90:,.0f}</div>
    <div style="position:absolute;top:18px;left:{xcmp:.1f}%;transform:translateX(-50%);width:14px;height:14px;border-radius:50%;
                background:{cmp_col};border:2.5px solid #ffffff;box-shadow:0 1px 4px rgba(0,0,0,0.35);"></div>
    <div style="position:absolute;top:-2px;left:{xcmp:.1f}%;transform:translateX(-50%);font-size:11.5px;font-weight:700;
                color:{cmp_col};white-space:nowrap;">CMP {cur}{price:,.0f} (P{pct:.0f})</div>
  </div>
</div>
"""


def _business_path_chart(res: dict, cur: str = "₹") -> go.Figure:
    """Interactive Plotly fan chart of Bear / Base / Bull EPS or BVPS vs Current TTM."""
    bp = res.get("business_path") or {}
    metric = bp.get("metric", "EPS")
    ttm = float(bp.get("ttm", np.nan))
    xs = ["Current TTM", "Year 1", "Year 2", "Year 3"]
    bear_y = [ttm] + [float(x) for x in bp["bear"]]
    base_y = [ttm] + [float(x) for x in bp["base"]]
    bull_y = [ttm] + [float(x) for x in bp["bull"]]

    fig = go.Figure()
    # Base line first so Bull and Bear fill cleanly toward Base
    fig.add_trace(go.Scatter(
        x=xs, y=base_y, name="Base", mode="lines+markers+text",
        line=dict(color="#4f46e5", width=3.0), marker=dict(size=7),
        text=["", f"{base_y[1]:,.1f}", f"{base_y[2]:,.1f}", f"{base_y[3]:,.1f}"],
        textposition="middle right", textfont=dict(size=11, color="#4f46e5"),
        hovertemplate="Base %{x}: " + cur + "%{y:,.1f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=xs, y=bull_y, name="Bull", mode="lines+markers+text",
        line=dict(color="#16a34a", width=2.2), marker=dict(size=6),
        fill="tonexty", fillcolor="rgba(22,163,74,0.12)",
        text=["", f"{bull_y[1]:,.1f}", f"{bull_y[2]:,.1f}", f"{bull_y[3]:,.1f}"],
        textposition="top center", textfont=dict(size=11, color="#16a34a"),
        hovertemplate="Bull %{x}: " + cur + "%{y:,.1f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=xs, y=base_y, showlegend=False, mode="lines",
        line=dict(color="rgba(0,0,0,0)", width=0), hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=xs, y=bear_y, name="Bear", mode="lines+markers+text",
        line=dict(color="#dc2626", width=2.0, dash="dash"), marker=dict(size=6),
        fill="tonexty", fillcolor="rgba(220,38,38,0.10)",
        text=["", f"{bear_y[1]:,.1f}", f"{bear_y[2]:,.1f}", f"{bear_y[3]:,.1f}"],
        textposition="bottom center", textfont=dict(size=11, color="#dc2626"),
        hovertemplate="Bear %{x}: " + cur + "%{y:,.1f}<extra></extra>",
    ))
    if np.isfinite(ttm):
        fig.add_hline(
            y=ttm, line=dict(color="#64748b", dash="dot", width=1.2),
            annotation_text=f"TTM {cur}{ttm:,.1f}", annotation_position="top left",
            annotation_font=dict(size=10.5, color="#64748b"),
        )
    metric_lbl = metric.replace("/sh", "/share") if "/sh" in metric else f"{metric}/share"
    fig.update_layout(
        height=285,
        margin=dict(l=12, r=24, t=34, b=16),
        title=dict(text=f"<b>Annual Business-Path Trajectory ({metric_lbl})</b>", x=0, font=dict(size=13.5)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        yaxis=dict(title=f"{cur} / share", gridcolor="rgba(128,128,128,0.15)"),
        xaxis=dict(showgrid=False),
        hovermode="x unified",
    )
    return fig


def _model_a_header_html(mab: dict) -> str:
    """Compact styled Model A summary card with visual Model A vs Naive 2Y EBIT comparison."""
    import html as _html

    sig = str(mab.get("signal_label", ""))
    univ = "Nifty 500" if mab.get("in_nifty500") else "Extended NSE"
    cyc_s = "Cyclical OPM" if mab.get("is_cyc") else "Steady OPM"
    m1, m2 = float(mab["model_a_1y_pct"]), float(mab["model_a_2y_pct"])
    n2 = float(mab["naive_2y_pct"])
    gap2 = float(mab["shrinkage_gap_2y_pp"])

    if "Fade" in sig:
        bd, bg, acc = "rgba(245,158,11,0.45)", "rgba(245,158,11,0.07)", "#b45309"
        if mab.get("is_cyc"):
            cue = "Trailing EBIT surge likely to cool — treat as momentum/delivery trade, honor stop, avoid averaging down."
        else:
            cue = "Outside-view 10Y NSE base-rate expects trailing EBIT pace to cool (high ROIC / weak tape / scale mean-reversion) — treat Valuation v6.2 Base as upside ceiling and watch next 2 quarters."
    elif "Uplift" in sig:
        bd, bg, acc = "rgba(22,163,74,0.45)", "rgba(22,163,74,0.07)", "#15803d"
        cue = "Depressed trailing base with rebound potential — wait for Stage-2 / 50D reclaim or B2B Volume confirmation."
    else:
        bd, bg, acc = "rgba(99,102,241,0.38)", "rgba(99,102,241,0.05)", "#4f46e5"
        cue = "Business pace aligned with trailing record — trust Base Business-Path and let chart trend lead."

    scale = max(abs(m2), abs(n2), 40.0)
    w_m = min(abs(m2) / scale * 100.0, 100.0)
    w_n = min(abs(n2) / scale * 100.0, 100.0)
    col_m = "#16a34a" if m2 >= 0 else "#dc2626"
    col_n = "#64748b"

    return f"""
<div style="border:1px solid {bd};background:{bg};border-radius:12px;padding:14px 16px;height:100%;">
  <div style="display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin-bottom:8px;">
    <span style="font-weight:700;font-size:14px;color:{acc};">{_html.escape(sig)}</span>
    <span style="padding:2px 8px;border-radius:999px;background:rgba(100,116,139,0.14);font-size:11.5px;">{_html.escape(univ)} · {_html.escape(cyc_s)} · FY{mab['fy']}</span>
  </div>
  <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;margin:10px 0;">
    <div>
      <div style="font-size:11.5px;color:#64748b;">Model A 2Y EBIT (1Y: {m1:+.1f}%)</div>
      <div style="font-size:20px;font-weight:700;color:{col_m};">{m2:+.1f}%</div>
      <div style="height:6px;border-radius:999px;background:rgba(148,163,184,0.2);margin-top:4px;">
        <div style="height:6px;border-radius:999px;width:{w_m:.0f}%;background:{col_m};"></div>
      </div>
    </div>
    <div>
      <div style="font-size:11.5px;color:#64748b;">Trailing 3Y Pace (2Y Extrap.)</div>
      <div style="font-size:20px;font-weight:700;color:{col_n};">{n2:+.1f}%</div>
      <div style="height:6px;border-radius:999px;background:rgba(148,163,184,0.2);margin-top:4px;">
        <div style="height:6px;border-radius:999px;width:{w_n:.0f}%;background:{col_n};"></div>
      </div>
    </div>
  </div>
  <div style="font-size:12.5px;margin-top:6px;"><b>2Y Shrinkage Gap:</b> <span style="color:{acc};font-weight:700;">{gap2:+.1f} pp</span> vs trailing</div>
  <div style="font-size:12px;color:#475569;margin-top:6px;line-height:1.4;">{cue}</div>
  <div style="font-size:11px;color:#64748b;margin-top:5px;">Outside View (10Y NSE statistical base-rate) vs Valuation v6.2 Inside View (company extrapolation).</div>
</div>
"""


def _model_a_drivers_chart(mab: dict) -> go.Figure:
    """Diverging horizontal bar chart of the top-6 Model A drivers' 2Y EBIT impact (pp) with plain-English hover."""
    from utils.model_a_benchmark import explain_model_a_driver

    is_cyc = bool(mab.get("is_cyc", False))
    top6 = sorted(mab.get("drivers") or [], key=lambda x: -abs(float(x.get("impact_2y_pp", 0.0))))[:6]
    drivers = list(reversed(top6))
    labels = [f"{d_['label']} ({d_['value_str']})" for d_ in drivers]
    vals = [float(d_["impact_2y_pp"]) for d_ in drivers]
    colors = ["#16a34a" if v >= 0 else "#ef4444" for v in vals]
    texts = [f"{v:+.1f} pp" for v in vals]
    custom = []
    for d_ in drivers:
        ex = d_ if "headline" in d_ else explain_model_a_driver(d_, is_cyc=is_cyc)
        custom.append([ex.get("headline", ""), ex.get("detail", "")])

    max_abs = max([abs(v) for v in vals] + [5.0]) * 1.32
    fig = go.Figure(go.Bar(
        y=labels,
        x=vals,
        orientation="h",
        marker_color=colors,
        opacity=0.88,
        text=texts,
        textposition="outside",
        customdata=custom,
        hovertemplate="<b>%{y}</b> (%{x:+.1f} pp)<br><b>%{customdata[0]}</b><br>%{customdata[1]}<extra></extra>",
        showlegend=False,
    ))
    fig.add_vline(x=0.0, line=dict(color="#64748b", width=1.2))
    fig.update_layout(
        height=245,
        margin=dict(l=10, r=32, t=30, b=10),
        title=dict(text="<b>Top 6 Drivers of 2Y EBIT (Pull vs NSE Peer Mean)</b>", x=0, font=dict(size=13)),
        xaxis=dict(title="2Y EBIT Pull vs NSE Mean (~+25% 2Y)", range=[-max_abs, max_abs], gridcolor="rgba(128,128,128,0.15)"),
        yaxis=dict(showgrid=False),
    )
    return fig


def _model_a_drivers_explain_html(mab: dict) -> str:
    """Plain-English top-6 driver breakdown card explaining what each Model A bar means for this stock."""
    import html as _html
    from utils.model_a_benchmark import explain_model_a_driver

    is_cyc = bool(mab.get("is_cyc", False))
    drivers = sorted(mab.get("drivers") or [], key=lambda x: -abs(float(x.get("impact_2y_pp", 0.0))))[:6]
    if not drivers:
        return ""

    rows_html = []
    for d_ in drivers:
        ex = d_ if "headline" in d_ else explain_model_a_driver(d_, is_cyc=is_cyc)
        imp = float(d_.get("impact_2y_pp", 0.0))
        tone = ex.get("tone", "neutral")
        if tone == "pos":
            pill_bg, pill_col = "rgba(22,163,74,0.14)", "#15803d"
        elif tone == "neg":
            pill_bg, pill_col = "rgba(239,68,68,0.13)", "#dc2626"
        else:
            pill_bg, pill_col = "rgba(100,116,139,0.13)", "#475569"

        lbl = _html.escape(f"{d_.get('label', '')} ({d_.get('value_str', '')})")
        hl = _html.escape(str(ex.get("headline", "")))
        det = _html.escape(str(ex.get("detail", "")))
        rows_html.append(
            "<div style='display:flex;gap:10px;align-items:flex-start;padding:6px 0;"
            "border-bottom:1px solid rgba(148,163,184,0.18);'>"
            f"<span style='min-width:66px;text-align:center;padding:2px 7px;border-radius:999px;"
            f"background:{pill_bg};color:{pill_col};font-weight:700;font-size:11.5px;margin-top:1px;'>"
            f"{imp:+.1f} pp</span>"
            "<div style='font-size:12.3px;line-height:1.42;'>"
            f"<b>{lbl}</b> &mdash; <span style='color:{pill_col};font-weight:600;'>{hl}:</span> "
            f"<span style='color:#334155;'>{det}</span>"
            "</div></div>"
        )

    return (
        "<div style='border:1px solid rgba(148,163,184,0.32);background:rgba(248,250,252,0.75);"
        "border-radius:10px;padding:10px 14px 6px 14px;margin-top:8px;margin-bottom:6px;'>"
        "<div style='font-size:12px;font-weight:700;color:#0f172a;margin-bottom:4px;'>"
        "💡 Plain-English Driver Read <span style='font-weight:400;color:#64748b;'>"
        "(top 6 drivers by impact vs. NSE peer mean)</span></div>"
        + "".join(rows_html)
        + "</div>"
    )


def render_stock(ticker: str, price: float, hi52: float | None = None, lo52: float | None = None,
                 tech_buy: bool | None = None, below_both: bool | None = None, market: str = "IN",
                 precomputed: dict | None = None, extended: bool = False, key_prefix: str = "val"):
    us = market == "US"
    cur = "$" if us else "₹"
    st.markdown("#### 💰 Valuation — v6.2 Horizon Give-Back, Pivot Stage & Business-Path Envelope" + (" (SEC EDGAR filings)" if us else ""))
    if precomputed is not None:
        res = precomputed
    else:
        if price is None or not (np.isfinite(float(price)) and float(price) > 0):
            st.info("No valid live price available to run valuation.")
            return
        c = ctx_us() if us else ctx(extended=extended)
        if us and c.annual.empty:
            st.info("US valuation inputs are not in the repo yet: run the 'US Valuation Inputs (SEC EDGAR)' workflow "
                    "(needs the SEC_USER_AGENT repository secret), then reload.")
            return
        if c.annual.empty:
            st.info("Valuation inputs are not in the repo yet -- run the Ranking / Rotation workflow with "
                    "script = fundamentals (about 40 minutes), then reload.")
            return
        res = value_stock(ticker, c, price=price, hi52=hi52, lo52=lo52)
        if not us and not extended and res.get("status") in ("NO DATA", "OUT OF SCOPE"):
            _norm_t = ticker if str(ticker).endswith(".NS") else f"{ticker}.NS"
            if _norm_t not in set(c.annual["ticker"]):
                c_ext = ctx(extended=True)
                if not c_ext.annual.empty and _norm_t in set(c_ext.annual["ticker"]):
                    res = value_stock(ticker, c_ext, price=price, hi52=hi52, lo52=lo52)
    if res.get("status") != "OK":
        st.warning(f"**{res.get('status')}** — {res.get('reason', '')}. Being out of scope is a property of the "
                   "business, not a criticism of it.")
        return
    if not us and res.get("identity") != "BFSI":
        _piv_on = st.toggle(
            "🚀 Apply Concall-Verified Pivot Override (Stage 2/3: Industrial + Hold Clean TTM Margin)",
            value=False,
            key=f"{key_prefix}_pivot_ov_{res.get('ticker', ticker)}",
            help="Use ONLY after verifying a durable business-model pivot in concalls/filings. Forces INDUSTRIAL track and holds terminal base margin at clean TTM margin without mutating saved overrides.",
        )
        if _piv_on and price is not None and np.isfinite(float(price)) and float(price) > 0:
            _m_ttm_ov = (res.get("scenario_inputs") or {}).get("margin_ttm", np.nan)
            _sym_k = str(res.get("ticker", ticker)).strip().upper().removesuffix(".NS").removesuffix(".BO")
            _ov_piv = {"identity": "INDUSTRIAL", "verified_pivot": True}
            if _m_ttm_ov is not None and np.isfinite(float(_m_ttm_ov)) and float(_m_ttm_ov) > 0.005:
                _ov_piv["m_base"] = float(_m_ttm_ov)
            _c_base = ctx(extended=extended)
            _norm_t = f"{_sym_k}.NS"
            if not extended and _norm_t not in set(_c_base.annual["ticker"]):
                _c_ext = ctx(extended=True)
                if not _c_ext.annual.empty and _norm_t in set(_c_ext.annual["ticker"]):
                    _c_base = _c_ext
            _prev_ov = dict((_c_base.overrides or {}).get(_sym_k) or (_c_base.overrides or {}).get(_norm_t) or {})
            _ov_map = dict(_c_base.overrides or {})
            _ov_map.pop(_norm_t, None)
            _ov_map[_sym_k] = {**_prev_ov, **_ov_piv}
            _c_piv = dataclasses.replace(_c_base, overrides=_ov_map)
            if hasattr(_c_base, "peer_mult") and (not hasattr(_c_piv, "peer_mult") or _c_piv.peer_mult.empty):
                _c_piv.peer_mult = _c_base.peer_mult
            _res_piv = value_stock(_sym_k, _c_piv, price=float(price), hi52=hi52, lo52=lo52)
            if _res_piv.get("status") == "OK":
                res = _res_piv
                st.caption(
                    f"ℹ️ **Concall-Verified Pivot Override active** (`{_res_piv.get('label', 'MECHANICAL + OVERRIDES')}`): "
                    f"`identity=INDUSTRIAL`" + (f", `m_base={float(_m_ttm_ov):.1%}` (clean TTM margin)" if "m_base" in _ov_piv else "") + "."
                )
            else:
                st.warning(f"Pivot override unavailable ({_res_piv.get('status')}: {_res_piv.get('reason', '')}) — showing standard valuation.")
    d, snap, m = res["dist"], res["snapshot"], res["multiple"]
    vb = val_bucket(d["cmp_pct"])
    qa = res["quality"]
    exp = res.get("expectations") or {}
    combined_sig = None
    if tech_buy is not None:
        combined_sig = combined_signal(bool(tech_buy), bool(below_both), signal_bucket(vb, qa["sev"]))

    # 1. Executive Summary Banner + Horizontal CMP-vs-Envelope Gauge (zero truncation!)
    st.markdown(_executive_summary_html(res, cur=cur, combined_sig=combined_sig), unsafe_allow_html=True)

    def _is_fin(v) -> bool:
        try:
            return v is not None and bool(np.isfinite(float(v)))
        except Exception:
            return False

    # 1B. 1-Click P/E & Valuation Discount Alert (NSE stocks)
    if not us:
        _va_sym = str(res.get("ticker", ticker)).strip().upper().removesuffix(".NS").removesuffix(".BO")
        _va_px = float(snap.get("price", np.nan)) if _is_fin(snap.get("price", np.nan)) else np.nan
        with st.expander(f"🔔 Set P/E or Valuation Discount Alert for {_va_sym}", expanded=False):
            from utils import valuation_alerts as _VA
            _def_m = "pb" if res.get("identity") == "BFSI" else ("ev_ebitda" if res.get("track") == "CAPEX_EV_EBITDA" else "pe")
            _m_keys = list(_VA.VAL_METRICS.keys())
            _c_m, _c_d, _c_t, _c_r = st.columns([1.4, 1.3, 1.0, 0.9])
            _sel_m = _c_m.selectbox(
                "Metric", _m_keys, index=_m_keys.index(_def_m),
                format_func=lambda k_: _VA.VAL_METRICS[k_][0],
                key=f"{key_prefix}_va_m_{_va_sym}",
            )
            _sel_d = _c_d.selectbox(
                "Trigger when", list(_VA.DIRECTIONS.keys()), index=0,
                format_func=lambda k_: _VA.DIRECTIONS[k_],
                key=f"{key_prefix}_va_d_{_va_sym}",
            )
            _cur_spot = (
                float(d["cmp_pct"]) if _sel_m == "val_pct"
                else (float(snap.get("spot_pe_clean") or snap.get("spot_pe") or m.get("spot") or 18.0) if _sel_m == "pe"
                      else float(m.get("spot") or 2.0))
            )
            if not np.isfinite(_cur_spot) or _cur_spot <= 0:
                _cur_spot = 20.0 if _sel_m == "val_pct" else 15.0
            _def_thr = (
                20.0 if _sel_m == "val_pct"
                else round(_cur_spot * (0.85 if _sel_d == "below" else 1.15), 2 if _sel_m == "pb" else 1)
            )
            _sel_thr = _c_t.number_input(
                "Target", min_value=0.1, max_value=500.0, value=float(max(_def_thr, 0.5)),
                step=1.0 if _sel_m == "val_pct" else (0.1 if _sel_m == "pb" else 0.5),
                key=f"{key_prefix}_va_t_{_va_sym}_{_sel_m}",
            )
            _sel_rep = _c_r.checkbox("Repeat", value=False, key=f"{key_prefix}_va_rep_{_va_sym}",
                                     help="Off = one-shot buy alert; On = re-fires after 5d cooldown & 3% bounce.")
            # Live implied trigger ₹ preview
            _imp_px_est = None
            if np.isfinite(_va_px) and _va_px > 0:
                if _sel_m == "val_pct" and res.get("grid") and len(res["grid"]) >= 99:
                    _imp_px_est = float(res["grid"][int(np.clip(round(_sel_thr), 1, 99)) - 1])
                elif _sel_m in ("pe", "pb", "ev_ebitda") and _cur_spot > 0:
                    _imp_px_est = _va_px * (_sel_thr / _cur_spot)
            _imp_bit = (
                f" → triggers around **₹{_imp_px_est:,.0f}** ({(_imp_px_est / _va_px - 1) * 100:+.1f}% vs CMP ₹{_va_px:,.0f}; auto-adjusts as EPS updates)"
                if (_imp_px_est and np.isfinite(_va_px) and _va_px > 0) else ""
            )
            st.caption(
                f"Now: **{_VA.format_metric_value(_sel_m, _cur_spot)}** · Alert at "
                f"**{'≤' if _sel_d == 'below' else '≥'} {_VA.format_metric_value(_sel_m, _sel_thr)}**{_imp_bit}"
            )
            _cn, _cb = st.columns([3.2, 1.3])
            _va_note = _cn.text_input("Thesis note (optional)", placeholder="e.g. Buy on 2W selloff discount",
                                      key=f"{key_prefix}_va_note_{_va_sym}", label_visibility="collapsed")
            if _cb.button("🔔 Save Alert", key=f"{key_prefix}_va_save_{_va_sym}", type="primary", width="stretch"):
                _saved = _VA.add_valuation_alert(
                    _va_sym, float(_sel_thr), metric=_sel_m, direction=_sel_d,
                    notes=_va_note, repeat=bool(_sel_rep), background=True,
                )
                if _saved.get("duplicate"):
                    st.info(f"That {_VA.VAL_METRICS[_sel_m][0]} alert on {_va_sym} already exists.")
                else:
                    st.success(f"Valuation alert saved for {_va_sym} ({_VA.format_metric_value(_sel_m, _sel_thr)}) — checked every EOD via Telegram.")
            # Show existing alerts for this stock
            _ex_va = [a for a in _VA.load_valuation_alerts() if _VA.bare_sym(a.get("ticker", "")) == _va_sym]
            if _ex_va:
                st.caption("**Active valuation alerts on this stock:**")
                for _ea in _ex_va:
                    _ec1, _ec2 = st.columns([5, 1])
                    _op_e = "≤" if _ea.get("direction") == "below" else "≥"
                    _ec1.write(
                        f"• {_VA.VAL_METRICS.get(_ea.get('metric', 'pe'), ('P/E',))[0]} **{_op_e} "
                        f"{_VA.format_metric_value(_ea.get('metric', 'pe'), _ea.get('threshold'))}**"
                        + (" · :red[🚨 FIRED]" if _ea.get("fired") else " · :green[Armed]")
                        + (f" — _{_ea['notes']}_" if _ea.get("notes") else "")
                    )
                    if _ec2.button("🗑️", key=f"{key_prefix}_va_del_{_ea['id']}", help="Delete alert"):
                        _VA.remove_valuation_alert(_ea["id"], _va_sym, background=True)
                        st.rerun()

    # 2. Four Spacious KPI Cards (no '...' clipping)
    k = st.columns(4)
    _cap_y = exp.get("implied_cap_years", np.nan)
    _cap_s = f" · CAP {float(_cap_y):.1f}y" if _is_fin(_cap_y) else ""
    if _is_fin(exp.get("implied", np.nan)):
        _gap = exp.get("gap_pp", np.nan)
        _deliv = exp.get("delivered", np.nan)
        if _is_fin(_gap) and _is_fin(_deliv):
            _g_f = float(_gap)
            _g_lbl = f"+{_g_f:.0f}pp cushion" if _g_f >= 0 else f"{_g_f:.0f}pp stretch"
            _gap_s = f"Delivered {float(_deliv):.0%} ({_g_lbl}){_cap_s}"
        else:
            _gap_s = _cap_s.lstrip(" · ")
        k[0].metric(
            f"Market Prices In ({exp.get('metric_kind', '5Y CAGR')})",
            f"{float(exp['implied']):.1%}",
            _gap_s,
            delta_color="off",
            help="Back-solved 5Y annual growth (or ROE for lenders) needed at CMP to earn your hurdle rate. "
                 "Cushion = company delivered MORE than priced in; Stretch = market prices in MORE than delivered. "
                 "CAP = Competitive Advantage Period (years of high-ROIC reinvestment implied by CMP).",
        )
    else:
        k[0].metric("CMP Percentile", f"P{d['cmp_pct']:.0f}", res["label"], delta_color="off")

    k[1].metric(
        "Fair Value Today (P50 PV)",
        f"{cur}{d['P50']:,.0f}",
        f"80% PV range: Bear {cur}{d['P10']:,.0f} – Bull {cur}{d['P90']:,.0f}",
        delta_color="off",
        help="Discounted Present Value today (weighted 1Y–3Y horizon at your hurdle rate) — NOT a Year-3 price target. "
             "Bear (P10) to Bull (P90) is the 80% Present-Value scenario envelope.",
    )
    _cf_cagr = res.get("cf_cagr_3y", np.nan)
    if not _is_fin(_cf_cagr):
        _bp_tmp = res.get("business_path") or {}
        _px_tmp = snap.get("price", np.nan)
        _sp_tmp = m.get("spot", np.nan)
        if _bp_tmp.get("base") and len(_bp_tmp["base"]) >= 3 and _is_fin(_px_tmp) and float(_px_tmp) > 0 and _is_fin(_sp_tmp) and float(_sp_tmp) > 0:
            _nd_tmp = float(_bp_tmp.get("net_debt_ps", 0.0) or 0.0) if _bp_tmp.get("metric") == "EBITDA/sh" else 0.0
            _cf_y3_tmp = max(float(_bp_tmp["base"][2]) * float(_sp_tmp) - _nd_tmp, 1.0)
            _dy_tmp = float(res.get("div_yield", 0.0) or 0.0)
            _cf_cagr = (_cf_y3_tmp / float(_px_tmp)) ** (1.0 / 3.0) - 1.0 + _dy_tmp
    k[2].metric(
        "3Y Base CAGR at CMP",
        _fmt(res["cagr"]["base"], "{:+.1%}"),
        f"Hurdle {res['hurdle']:.1%} · Zero-rerate CAGR {_fmt(_cf_cagr, '{:+.1%}')}",
        delta_color="off",
        help="Expected 3-year annualized total return (incl. dividends) at CMP if the Base earnings path plays out "
             "with the v6.2 give-back exit multiple. Zero-rerate CAGR shows the same 3Y annualized total return if "
             "today's exact spot multiple holds unchanged (compare both against Hurdle).",
    )
    _roic_v = snap.get("roic_op", np.nan)
    _wacc_v = snap.get("wacc", np.nan)
    _roic_s = _fmt(float(_roic_v) * 100 if _is_fin(_roic_v) else np.nan, "{:.1f}%")
    _wacc_s = _fmt(float(_wacc_v) * 100 if _is_fin(_wacc_v) else np.nan, "{:.1f}%")
    _iroic_v = snap.get("iroic_3y", np.nan)
    _iroic_s = f" (3Y iROIC {float(_iroic_v) * 100:.0f}%)" if _is_fin(_iroic_v) else ""
    k[3].metric(
        f"Multiple ({m['kind']}) & ROIC",
        _fmt(m.get("spot"), "{:.1f}× spot"),
        f"Exit Base {_fmt(m.get('base'), '{:.1f}×')} · ROIC {_roic_s}{_iroic_s} vs WACC {_wacc_s}",
        delta_color="off",
        help="Spot = today's clean operating multiple; Exit Base = spot adjusted by v6.2 earnings give-back; "
             "ROIC = return on operating capital; 3Y iROIC = incremental return on new capital added over the last "
             "3 years (> ROIC signals improving unit economics).",
    )

    # 3. Visual Quarterly Business-Path Fan Chart + Compact Checkpoints Table
    bp = res.get("business_path") or {}
    if bp.get("base"):
        bp_metric = bp.get("metric", "EPS")
        bp_ttm = float(bp.get("ttm", np.nan))
        col_bp_chart, col_bp_tbl = st.columns([1.45, 1.0])
        with col_bp_chart:
            st.plotly_chart(
                _business_path_chart(res, cur=cur),
                width="stretch",
                config={"displayModeBar": False},
                key=f"{key_prefix}_bp_{res.get('ticker', ticker)}_{market}",
            )
        with col_bp_tbl:
            def _vs_ttm(v):
                if np.isfinite(bp_ttm) and bp_ttm > 0 and np.isfinite(v):
                    return f"{(v / bp_ttm - 1.0) * 100:+.0f}%"
                return "—"
            bp_df = pd.DataFrame(
                {
                    "Case": [f"🟢 Bull {bp_metric}", f"🔵 Base {bp_metric}", f"🔴 Bear {bp_metric}"],
                    "Y1": [_fmt(bp["bull"][0], "{:,.1f}"), _fmt(bp["base"][0], "{:,.1f}"), _fmt(bp["bear"][0], "{:,.1f}")],
                    "Y1 vs TTM": [_vs_ttm(bp["bull"][0]), _vs_ttm(bp["base"][0]), _vs_ttm(bp["bear"][0])],
                    "Y2": [_fmt(bp["bull"][1], "{:,.1f}"), _fmt(bp["base"][1], "{:,.1f}"), _fmt(bp["bear"][1], "{:,.1f}")],
                    "Y2 vs TTM": [_vs_ttm(bp["bull"][1]), _vs_ttm(bp["base"][1]), _vs_ttm(bp["bear"][1])],
                    "Y3": [_fmt(bp["bull"][2], "{:,.1f}"), _fmt(bp["base"][2], "{:,.1f}"), _fmt(bp["bear"][2], "{:,.1f}")],
                }
            )
            st.markdown(f"**📋 Annual Business-Path Checkpoints** *(track quarterly TTM vs this · current TTM {cur}{_fmt(bp_ttm, '{:,.1f}')})*")
            st.dataframe(bp_df, hide_index=True, width="stretch")
            st.caption(
                "9Y OOS study: tracking quarterly TTM results vs Bear/Base/Bull is the engine's real edge "
                "(3Y earnings→price r = 0.52; beating Bull returned +117% median vs +2% below Bear). "
                "P10–P90 is a discounted Present-Value 80% envelope (v6.2 give-back), not a 1Y Buy/Sell trigger."
            )

    # 4. Visual Read-Only Model A v2 Hybrid Benchmark (12-DOF Full-Universe Ridge — does NOT alter Valuation v6.2)
    if not us and res.get("identity") != "BFSI":
        try:
            from utils import model_a_benchmark as _ma
            _mab = _ma.score_stock_model_a(res.get("ticker", ticker), root=".")
            if _mab.get("status") == "OK":
                st.markdown("**🧪 Model A v2 Hybrid Benchmark** *(12-DOF Full-Universe Ridge · Fundamental + Market-Implied · Read-Only)*")
                col_ma_l, col_ma_r = st.columns([1.0, 1.35])
                with col_ma_l:
                    st.markdown(_model_a_header_html(_mab), unsafe_allow_html=True)
                with col_ma_r:
                    st.plotly_chart(
                        _model_a_drivers_chart(_mab),
                        width="stretch",
                        config={"displayModeBar": False},
                        key=f"{key_prefix}_ma_{res.get('ticker', ticker)}_{market}",
                    )
                st.markdown(_model_a_drivers_explain_html(_mab), unsafe_allow_html=True)
                st.caption(
                    f"{_mab.get('oos_meta', '')}. Strictly a read-only sanity check alongside "
                    "Valuation v6.2 — does not modify fair-value scenarios or ratings."
                )
        except Exception:
            pass

    # Tier 3: Trap & Re-Rating Guardrails Banner
    _traps = res.get("trap_flags") or []
    _rerates = res.get("rerate_flags") or []
    _v3 = res.get("v3_cycle") or {}
    _cc = res.get("capital_cycle") or {}
    if _traps:
        st.error("🚨 **Value-Trap Guardrail Active:** " + " · ".join(x.replace("_", " ").title() for x in _traps)
                 + f"  |  Sector Weather: **{_v3.get('state', 'UNKNOWN')}** · Capital Cycle: **{_cc.get('cap_cycle_state', 'NEUTRAL')}**")
    elif res.get("early_turnaround"):
        st.info("🌅 **Early Turnaround in Depressed Sector:** PIT sales/PAT accelerating + institutional buying — wait for Stage-2 trend confirmation before sizing up.")
    elif _rerates:
        st.success("✅ **Re-Rating Tailwinds:** " + " · ".join(x.replace("_", " ").title() for x in _rerates)
                   + f"  |  Sector Weather: **{_v3.get('state', 'UNKNOWN')}** · Capital Cycle: **{_cc.get('cap_cycle_state', 'NEUTRAL')}**")
    shown = [i for i in qa["issues"] if i["sev"] >= 0]
    if shown:
        lines = []
        for i in sorted(shown, key=lambda i: -i["sev"]):
            arrow = {"optimistic": " → *may flatter the verdict*", "pessimistic": " → *may make it too harsh*"}.get(i["lean"], "")
            lines.append(f"- {QUALITY[max(i['sev'], 0)][0] if i['sev'] > 0 else 'ℹ️'} **{i['title']}** — {i['plain']}{arrow}")
        box = st.warning if qa["sev"] >= 2 else st.info
        box(f"**Valuation reliability: {qa['icon']} {qa['grade']}**" + (f" — overall the verdict {qa['lean']}" if qa["lean"] else "")
            + "\n\n" + "\n".join(lines))
    else:
        st.success("**Valuation reliability: ✅ Clean** — every v6.2 sanity gate passes.")
    bd = res.get("band")
    if bd:
        same = bd["bucket_lo"] == bd["bucket_hi"]
        msg = (f"**Percentile range P{bd['p_lo']:.0f}–{bd['p_hi']:.0f}** ({bd['firmness'].lower()}): "
               + (f"**{bd['bucket_lo']}** across every assumption tested." if same else
                  f"anywhere from **{bd['bucket_lo']}** to **{bd['bucket_hi']}** depending on the assumption — "
                  f"the single rating above is the middle case, not a firm call."))
        (st.success if same and bd["firmness"] == "FIRM" else st.info if same else st.warning)(msg)
        with st.expander("What moves the percentile (one assumption changed at a time)"):
            R = pd.DataFrame([{"Assumption changed": k_, "CMP percentile": v_, "vs point": v_ - d["cmp_pct"]}
                              for k_, v_ in sorted(bd["runs"].items(), key=lambda kv: kv[1])])
            st.dataframe(R, hide_index=True, width="stretch",
                         column_config={"CMP percentile": st.column_config.NumberColumn(format="P%.0f"),
                                        "vs point": st.column_config.NumberColumn(format="%+.0f")})
            st.caption("Lower percentile = cheaper. Active v6.2 knobs tested: 'hurdle ±1pp' shifts the discount rate; "
                       "'give-back ±0.15' varies the OOS earnings-multiple give-back elasticity; 'base growth ±2pp' "
                       "shifts annual base compounding across the 1–3Y weighted horizon.")
    if res["gates"]["D"]["triggered"]:
        st.warning(f"**This is a multiple-de-rating call.** {res['gates']['D']['detail']}")
    elif res["gates"]["D"]["near"]:
        st.caption(f"Gate D near-trigger: {res['gates']['D']['detail']}")
    if res.get("cycle", {}).get("statement"):
        st.info(f"**Cycle position (outside the simulation):** {res['cycle']['statement']}")
    st.plotly_chart(_hist(res, cur), width="stretch", config={"displayModeBar": False},
                    key=f"{key_prefix}_hist_{res.get('ticker', ticker)}_{market}")

    c1, c2 = st.columns(2)
    with c1:
        lv = res["lever"]
        kind = "BVPS" if res["identity"] == "BFSI" else "EPS"
        sc = pd.DataFrame({s.title(): [f"{x:,.1f}" for x in lv[s]] + [f"{m[s]:.1f}×", f"{cur}{res['blends'][s]:,.0f}",
                                                                   _fmt(res['cagr'][s], "{:+.1%}"), f"{p:.0%}"]
                           for s, p in zip(("bear", "base", "bull"), res["probs"])},
                          index=[f"{kind} Y1", f"{kind} Y2", f"{kind} Y3", "Exit Multiple (blended)",
                                 "Fair Value Today (PV)", "3Y Total CAGR at CMP", "Probability"])
        st.markdown("**Scenario build**")
        st.dataframe(sc, width="stretch")
        si = res["scenario_inputs"]
        if "growth" in si:
            st.caption(f"Revenue growth bear/base/bull {si['growth']['bear']:+.0%} / {si['growth']['base']:+.0%} / "
                       f"{si['growth']['bull']:+.0%} a year; terminal clean margin {si['terminal_margin']['bear']:.1%} / "
                       f"{si['terminal_margin']['base']:.1%} / {si['terminal_margin']['bull']:.1%} (clean TTM "
                       f"{_fmt(si['margin_ttm'], '{:.1%}')}, stress {_fmt(si['worst_margin'], '{:.1%}')}). {res['path_note']}.")
        else:
            st.caption(f"ROE bear/base/bull {_fmt(si['ROE']['bear'], '{:.1%}')} / {_fmt(si['ROE']['base'], '{:.1%}')} / {_fmt(si['ROE']['bull'], '{:.1%}')}, "
                       f"payout {_fmt(si['payout'], '{:.0%}')}, BVPS today {cur}{_fmt(si['BVPS0'], '{:,.1f}')}. {res['path_note']}.")
        mm = pd.DataFrame({"value": [m["spot"], m.get("giveback_mult", 1.0), m.get("impg_tilt_23", 1.0),
                                     m["base"], m["own_5y_median"], m["own_5y_p10"], m["peer_median"],
                                     m["sector_median"], m["neutral"], m["ceiling"]]},
                          index=["spot (clean operating)", "v6.2 OOS Give-Back factor (×)", "v6.2 Y2–Y3 ImpG tilt (×)",
                                 "v6.2 Exit Base Multiple (used in DCF)",
                                 f"own 5Y median ({m['own_months']}m, ref)", "own 5Y P10 trough (ref)",
                                 f"peers median ({m['peers']}, ref)", "sector median (ref)",
                                 "Track-Native Anchor (ref)", "sector / track ceiling (ref)"])
        st.markdown("**Multiple model**")
        st.dataframe(mm.round(2), width="stretch")
        flags = []
        if m["capped"]:
            flags.append("BASE capped")
        if m["precedence"]:
            flags.append("BASE set by the precedence rule")
        if m["indeterminate"]:
            flags.append("STRUCTURALLY INDETERMINATE")
        flags.append(f"durable re-rating test {'PASS' if m['rerating_test'] else 'fail'}")
        st.caption(" · ".join(flags))
        if m.get("peer_names"):
            fit = res.get("peer_fit", np.nan)
            fit_txt = ("good" if fit <= 0.17 else "fair" if fit <= 0.22 else "weak -- own history weighted 75%") if np.isfinite(fit) else "n/a"
            st.caption(f"Business-model peers (nearest on margin, ROCE, capital intensity, growth and the multiple the "
                       f"market has paid): {', '.join(m['peer_names'])} · match {fit_txt}"
                       + (f" ({fit:.2f})" if np.isfinite(fit) else ""))
    with c2:
        st.markdown("**1C probability scorecard**")
        scd = pd.DataFrame([(k_, v["score"], v["evidence"]) for k_, v in res["scorecard"].items()],
                           columns=["row", "score", "evidence"])
        st.dataframe(scd, hide_index=True, width="stretch", height=280)
        st.caption(f"Total {res['score_total']:+.1f} → probabilities bear/base/bull "
                   f"{' / '.join(f'{p:.0%}' for p in res['probs'])}")
        st.markdown("**Gates**")
        gt = pd.DataFrame([(g, "✅" if v["ok"] else "❌", v["detail"]) for g, v in res["gates"].items()] +
                          [("1F", "✅" if res["sanity_1f"]["ok"] else "❌",
                            f"base Y1 ÷ TTM = {_fmt(res['sanity_1f']['ratio'], '{:.2f}')}" +
                            (" (1.5-2.5x: explain)" if res["sanity_1f"]["flag"] else ""))],
                          columns=["gate", "", "detail"])
        st.dataframe(gt, hide_index=True, width="stretch")
        rg = pd.DataFrame({s: [f"{v['share']:.0%}", f"{cur}{v['mean']:,.0f}" if np.isfinite(v['mean']) else "—"]
                           for s, v in res["regimes"].items()},
                          index=["trial share", "conditional mean"])
        st.dataframe(rg, width="stretch")
        if res.get("sensitivity"):
            st.caption("P4 knob sensitivity (CMP percentile): " +
                       " · ".join(f"{k_} P{v:.0f}" for k_, v in res["sensitivity"].items()) +
                       (" — **KNOB-DEPENDENT**" if res.get("knob_dependent") else ""))
    lad = res["ladder"]
    st.caption(f"Entry/exit ladder, the same cut-offs as the rating (only meaningful when gates pass): buy ≤ {cur}{lad['deep_add']:,.0f} · "
               f"accumulate {cur}{lad['deep_add']:,.0f}-{lad['accumulate']:,.0f} · hold {cur}{lad['fair_lo']:,.0f}-{lad['fair_hi']:,.0f} · "
               f"reduce {cur}{lad['fair_hi']:,.0f}-{lad['trim']:,.0f} · sell > {cur}{lad['trim']:,.0f}. Pivot: {res['pivot']}.")
    if res["notes"]:
        st.markdown("\n".join(f"- {n}" for n in res["notes"]))
    ref = _reference()
    t = res["ticker"]
    if len(ref) and t in set(ref.ticker):
        r = ref[ref.ticker == t].sort_values("run_date").iloc[-1]
        st.info(f"**Your v4.1 run ({r.run_date}):** {r.verdict} at P{r.cmp_percentile:.0f}"
                + (f", fair value P50 {cur}{r.p50:,.0f}" if pd.notna(r.get("p50")) else "")
                + f" — mechanical: {res['rating']} at P{d['cmp_pct']:.0f}"
                + (f", P50 {cur}{d['P50']:,.0f}" if pd.notna(r.get("p50")) else ""))
    with st.expander("Known limits · engine"):
        st.markdown(KNOWN_LIMITS)
        st.caption(res["engine_line"] + f" · weights {res['weights']} · data: {snap['years']} annual years, "
                   f"{snap['quarters']} quarters, own multiple history {m['own_months']} months")


# ----------------------------------------------------------------------------
# your v4.1 runs vs the mechanical rating
# ----------------------------------------------------------------------------
@st.cache_data(ttl=3600, max_entries=4, show_spinner=False)
def _reference_cached(mtime: float) -> pd.DataFrame:
    R = pd.read_csv(REFERENCE)
    R["ticker"] = R["ticker"].astype(str).str.replace(".NS", "", regex=False).str.strip().str.upper()
    return R


def _reference() -> pd.DataFrame:
    if not os.path.exists(REFERENCE):
        return pd.DataFrame()
    return _reference_cached(os.path.getmtime(REFERENCE)).copy()


@st.cache_data(ttl=3600, max_entries=4, show_spinner=False)
def _reference_eval(ref_mtime: float, stamp: tuple) -> pd.DataFrame:
    R = _reference_cached(ref_mtime)
    if R.empty:
        return pd.DataFrame()
    c = ctx()
    rows = []
    for r in R.to_dict("records"):
        res = value_stock(r["ticker"], c, price=float(r["cmp"]), knobs=False) if pd.notna(r.get("cmp")) else {}
        if res.get("status") != "OK":
            rows.append(dict(ticker=r["ticker"], run_date=r["run_date"], v41=r["verdict"],
                             v41_pct=r.get("cmp_percentile"), mech=res.get("status", "n/a")))
            continue
        rows.append(dict(ticker=r["ticker"], run_date=r["run_date"], cmp=r["cmp"], v41=r["verdict"],
                         v41_pct=r.get("cmp_percentile"), mech=res["rating"], mech_prov=res.get("provisional", ""),
                         mech_pct=res["dist"]["cmp_pct"], v41_p50=r.get("p50"), mech_p50=res["dist"]["P50"],
                         same_bucket=_base_label(str(r["verdict"]).upper()) ==
                         _base_label(res["rating"] if not res["rating"].startswith(("UNRATED", "INDET")) else
                                     res.get("provisional", "").strip("(").split(")")[0])))
    T = pd.DataFrame(rows)
    if "mech_pct" in T:
        T["pct_gap"] = T.mech_pct - pd.to_numeric(T.v41_pct, errors="coerce")
    return T


def render_reference(df: pd.DataFrame):
    R = _reference()
    with st.expander(f"🧪 Valuation v6.2 vs your logged manual runs ({len(R)} logged)", expanded=False):
        st.caption(f"Log manual deep-dive runs in `{REFERENCE}` (`ticker, run_date, verdict, cmp_percentile, p10, p50, p90, cmp, notes`) "
                   "to benchmark Valuation v6.2 (Damodaran ROIC + Capital-Cycle + Expectations) at the same price.")
        if R.empty or not os.path.exists(SNAPSHOT):
            st.info("No reference runs logged yet." if R.empty else "Valuation v6.2 snapshot not built yet.")
            return
        files = ("data/fundamentals_annual.csv", "data/fundamentals_quarterly.csv",
                 "data/monthly_prices.csv", "data/fundamentals_cache.csv",
                 "data/valuation_overrides.csv", "data/sub_industry_cycle_pulse.csv")
        T = _reference_eval(os.path.getmtime(REFERENCE), _ctx_stamp(files) + ("v62",))
        if "pct_gap" in T:
            ok = T.dropna(subset=["pct_gap"])
            if len(ok):
                st.markdown(f"**Agreement:** same verdict bucket {ok.same_bucket.mean():.0%} of {len(ok)} runs · median "
                            f"percentile gap {ok.pct_gap.median():+.0f} · mean absolute gap {ok.pct_gap.abs().mean():.0f} points")
        st.dataframe(T, hide_index=True, width="stretch")
        st.caption("Note: the mechanical run uses the price you logged, but today's fundamentals files -- a run logged "
                   "before a results season is not compared like-for-like.")
