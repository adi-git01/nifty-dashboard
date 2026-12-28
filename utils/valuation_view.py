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
    return _ctx(_ctx_stamp(files) + ("v6",), extended=extended)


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


def render_stock(ticker: str, price: float, hi52: float | None = None, lo52: float | None = None,
                 tech_buy: bool | None = None, below_both: bool | None = None, market: str = "IN",
                 precomputed: dict | None = None, extended: bool = False, key_prefix: str = "val"):
    us = market == "US"
    cur = "$" if us else "₹"
    st.markdown("#### 💰 Valuation — v6.0 Quarterly Business-Path & Spot-Multiple Scenario Envelope" + (" (SEC EDGAR filings)" if us else ""))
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
    d, snap, m = res["dist"], res["snapshot"], res["multiple"]
    vb = val_bucket(d["cmp_pct"])
    qa = res["quality"]
    if tech_buy is not None:
        sig, basis = combined_signal(bool(tech_buy), bool(below_both), signal_bucket(vb, qa["sev"]))
        st.markdown(f"### Combined signal: {SIGNAL_ICON[sig]}  \n<span style='color:gray'>{basis}</span>",
                    unsafe_allow_html=True)
    k = st.columns(6)
    _disp_rating = res.get("rating", vb)
    k[0].metric("Valuation Verdict", f"{RATING_ICON.get(vb, '⚪')} {_disp_rating}" if not str(_disp_rating).startswith(("HOLD (Trap", "EARLY", "UNRATED")) else str(_disp_rating),
                f"{qa['icon']} {qa['grade']} · {res.get('uncertainty', 'MOD')} band", delta_color="off")
    exp = res.get("expectations") or {}
    if np.isfinite(exp.get("implied", np.nan)):
        _gap = exp.get("gap_pp", np.nan)
        _gap_s = f"delivered {exp['delivered']:.0%} ({_gap:+.0f}pp gap)" if np.isfinite(_gap) else ""
        k[1].metric(f"Market Prices In ({exp.get('metric_kind', '5Y CAGR')})", f"{exp['implied']:.1%}",
                    _gap_s, delta_color="off",
                    help="Back-solved 5Y annual growth (or ROE for lenders) needed at today's price to earn your hurdle rate.")
    else:
        k[1].metric("CMP percentile", f"P{d['cmp_pct']:.0f}", res["label"], delta_color="off")
    k[2].metric("Fair Value (P50)", f"{cur}{d['P50']:,.0f}", f"Bear {cur}{d['P10']:,.0f} · Bull {cur}{d['P90']:,.0f}", delta_color="off")
    k[3].metric("3y CAGR at CMP (base)", _fmt(res['cagr']['base'], "{:+.1%}"),
                f"hurdle {res['hurdle']:.1%} · zero-rerate {_fmt(res.get('cf_upside_pct'), '{:+.0f}%')}",
                delta_color="off")
    _roic_s = _fmt(snap.get("roic_op", np.nan) * 100 if np.isfinite(snap.get("roic_op", np.nan)) else np.nan, "{:.1f}%")
    _wacc_s = _fmt(snap.get("wacc", np.nan) * 100 if np.isfinite(snap.get("wacc", np.nan)) else np.nan, "{:.1f}%")
    _iroic_v = snap.get("iroic_3y", np.nan)
    _iroic_s = f" · iROIC {_iroic_v * 100:.0f}%" if np.isfinite(_iroic_v) else ""
    k[4].metric("Track & Quality", str(res.get("track", res["identity"])).replace("_", " "),
                f"ROIC {_roic_s} vs WACC {_wacc_s}{_iroic_s}", delta_color="off")
    _cap_y = exp.get("implied_cap_years", np.nan)
    _cap_s = f" · CAP {_cap_y:.1f}y" if np.isfinite(_cap_y) else ""
    k[5].metric(f"Multiple ({m['kind']})", _fmt(m['spot'], "{:.1f}× spot"), f"bear {m['bear']:.1f} · base {m['base']:.1f} · "
                f"bull {m['bull']:.1f}{_cap_s}", delta_color="off")

    # v6.0 Quarterly Business-Path Tracker (primary OOS-validated anchor!)
    bp = res.get("business_path") or {}
    if bp.get("base"):
        bp_metric = bp.get("metric", "EPS")
        bp_ttm = bp.get("ttm", np.nan)
        bp_df = pd.DataFrame(
            {
                "Current TTM": [_fmt(bp_ttm, "{:,.1f}"), _fmt(bp_ttm, "{:,.1f}"), _fmt(bp_ttm, "{:,.1f}")],
                "Y1": [_fmt(bp["bear"][0], "{:,.1f}"), _fmt(bp["base"][0], "{:,.1f}"), _fmt(bp["bull"][0], "{:,.1f}")],
                "Y2": [_fmt(bp["bear"][1], "{:,.1f}"), _fmt(bp["base"][1], "{:,.1f}"), _fmt(bp["bull"][1], "{:,.1f}")],
                "Y3": [_fmt(bp["bear"][2], "{:,.1f}"), _fmt(bp["base"][2], "{:,.1f}"), _fmt(bp["bull"][2], "{:,.1f}")],
            },
            index=[f"Bear {bp_metric}", f"Base {bp_metric}", f"Bull {bp_metric}"],
        )
        _pg_note = " · ⚠️ **Cyclical peak-margin guard active**" if m.get("cyclical_peak_guard") else ""
        st.markdown(f"**📋 Quarterly Business-Path Checkpoints ({bp_metric}/share)**{_pg_note}")
        st.dataframe(bp_df, width="stretch")
        st.caption(
            "9Y OOS study: track quarterly earnings against Bear/Base/Bull "
            "(3Y earnings→price r = 0.52; beating Bull returned +117% median vs +2% below Bear). "
            "The P10–P90 distribution below is an 'At Today's Multiple' 80% scenario envelope, "
            "not a 1Y Buy/Sell price trigger."
        )

    # Read-Only Model A Business-Path Benchmark (Nifty 500 5-DOF Ridge — does NOT alter Valuation v6.0)
    if not us and res.get("identity") != "BFSI":
        try:
            from utils import model_a_benchmark as _ma
            _mab = _ma.score_stock_model_a(res.get("ticker", ticker), root=".")
            if _mab.get("status") == "OK":
                _univ_tag = "Nifty 500" if _mab.get("in_nifty500") else "Extended NSE"
                st.markdown(f"**🧪 Model A Business-Path Benchmark** *(5-DOF Ridge · {_univ_tag} · Read-Only)*")
                _mc = st.columns(4)
                _mc[0].metric(
                    "Model A EBIT (1Y / 2Y)",
                    f"{_mab['model_a_1y_pct']:+.1f}% / {_mab['model_a_2y_pct']:+.1f}%",
                    f"FY{_mab['fy']} base",
                    delta_color="off",
                )
                _mc[1].metric(
                    "Naive Trailing Pace (2Y)",
                    f"{_mab['naive_2y_pct']:+.1f}%",
                    f"1Y {_mab['naive_1y_pct']:+.1f}%",
                    delta_color="off",
                )
                _mc[2].metric(
                    "Shrinkage Gap (2Y)",
                    f"{_mab['shrinkage_gap_2y_pp']:+.1f} pp",
                    f"1Y {_mab['shrinkage_gap_1y_pp']:+.1f} pp vs trailing",
                    delta_color="off",
                )
                _mc[3].metric(
                    "Cycle Read",
                    _mab["signal_label"],
                    "Cyclical OPM" if _mab.get("is_cyc") else "Steady OPM",
                    delta_color="off",
                )
                with st.expander("Model A 5-Driver Breakdown (vs Nifty 500 Peer Mean)", expanded=False):
                    _drv_df = pd.DataFrame([
                        {
                            "Driver": d_["label"],
                            "Stock Value": d_["value_str"],
                            "Nifty 500 Mean": d_["peer_mean_str"],
                            "2Y EBIT Impact (pp)": d_["impact_2y_pp"],
                        }
                        for d_ in (_mab.get("drivers") or [])
                    ])
                    st.dataframe(
                        _drv_df,
                        hide_index=True,
                        width="stretch",
                        column_config={
                            "2Y EBIT Impact (pp)": st.column_config.NumberColumn(format="%+.1f pp"),
                        },
                    )
                    st.caption(
                        f"{_mab.get('oos_meta', '')}. Strictly a read-only sanity check alongside "
                        "Valuation v6.0 — does not modify fair-value scenarios or ratings."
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
        st.success("**Valuation reliability: ✅ Clean** — every v6.0 sanity gate passes.")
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
            st.caption("Lower percentile = cheaper. 'Peer multiple ± 1 s.e.' moves the peer-median multiple by "
                       "its standard error (few or scattered peers → a bigger move). 'Growth = lowest/highest' "
                       "replaces the blended base growth with the weakest or strongest of the 3-year CAGR, "
                       "5-year CAGR and last-12-month growth.")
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
                          index=[f"{kind} Y1", f"{kind} Y2", f"{kind} Y3", "Multiple", "Blend (PV)", "3y CAGR at CMP",
                                 "Probability"])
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
        mm = pd.DataFrame({"value": [m["own_5y_median"], m["own_5y_p10"], m["peer_median"], m["sector_median"],
                                     m["neutral"], m["modifiers_sum"] * 100, m["ceiling"], m["spot"]]},
                          index=[f"own 5Y median ({m['own_months']} months)", "own 5Y P10 (trough)",
                                 f"peers median ({m['peers']})", "sector median", "Track-Native Anchor",
                                 "modifiers + cycle regime (%)", "sector / track ceiling", "spot"])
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
    with st.expander(f"🧪 Valuation v5.0 vs your logged manual runs ({len(R)} logged)", expanded=False):
        st.caption(f"Log manual deep-dive runs in `{REFERENCE}` (`ticker, run_date, verdict, cmp_percentile, p10, p50, p90, cmp, notes`) "
                   "to benchmark Valuation v5.0 (Damodaran ROIC + Capital-Cycle + Expectations) at the same price.")
        if R.empty or not os.path.exists(SNAPSHOT):
            st.info("No reference runs logged yet." if R.empty else "Valuation v5 snapshot not built yet.")
            return
        files = ("data/fundamentals_annual.csv", "data/fundamentals_quarterly.csv",
                 "data/monthly_prices.csv", "data/fundamentals_cache.csv",
                 "data/valuation_overrides.csv", "data/sub_industry_cycle_pulse.csv")
        T = _reference_eval(os.path.getmtime(REFERENCE), _ctx_stamp(files) + ("v6",))
        if "pct_gap" in T:
            ok = T.dropna(subset=["pct_gap"])
            if len(ok):
                st.markdown(f"**Agreement:** same verdict bucket {ok.same_bucket.mean():.0%} of {len(ok)} runs · median "
                            f"percentile gap {ok.pct_gap.median():+.0f} · mean absolute gap {ok.pct_gap.abs().mean():.0f} points")
        st.dataframe(T, hide_index=True, width="stretch")
        st.caption("Note: the mechanical run uses the price you logged, but today's fundamentals files -- a run logged "
                   "before a results season is not compared like-for-like.")
