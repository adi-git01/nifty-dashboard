"""Trend Scanner -> SIMBA tab (logic in utils/simba.py & utils/simba_books.py)."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils import simba, simba_books
from utils.ui_search import search_box

FUND_FILES = (
    "data/fundamentals_quarterly.csv",
    "data/fundamentals_annual.csv",
    "data/fundamentals_ext_quarterly.csv",
    "data/fundamentals_ext_annual.csv",
    "data/fundamentals_annual_extra.csv",
)
STAGE_ICON = {1: "1 · base", 2: "2 · advancing", 3: "3 · top", 4: "4 · declining"}
CAUTION = {0: "—", 1: "🟡 L1 watch", 2: "🟠 L2 trim", 3: "🔴 L3 exit"}
CAUTION_V2 = {0: "✅ clean", 2: "🟠 L2 warn", 3: "🔴 L3 exit"}
IND_ICON = {"LEADING": "🟢 Leading", "IMPROVING": "🟡 Improving", "NEUTRAL": "⚪ Neutral", "STAGE 4": "🔴 Stage 4"}
REG_ICON = {"WASHOUT": "🟣", "BEAR CONTRACTION": "🔴", "CORRECTION": "🟠", "NORMAL BULL": "🟢", "FROTH": "🟡",
            "UNKNOWN": "⚪"}
G_LABELS = ["G1 was dormant (150-DMA flat ~5 months)", "G2 150-DMA curving up", "G3 close > 150-DMA",
            "G4 50-DMA > 150-DMA and rising", "G5 higher low (no new low in 40 bars)",
            "G6 Mansfield RS > 0 and rising", "G7 not extended (≤ 25% above 150-DMA)"]
M_LABELS = ["M1 close > 50-day pivot high", "M2 tight base (15-bar range ≤ 15%)", "M3 volume ≥ 2× 50-day average",
            "M4 range ≥ 1.2× ATR", "M5 close in top 30% of range, up day"]


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def _fund(key: tuple) -> pd.DataFrame:
    return simba.fundamentals()


def _fundamentals() -> pd.DataFrame:
    from utils import fund_paths
    return _fund(tuple(os.path.getmtime(p) if os.path.exists(p) else 0 for p in (fund_paths.resolve(f) for f in FUND_FILES)))


def _held(known=None) -> set:
    try:
        from utils import positions as pos
        items = pos.get_all_positions("active")
        known_set = set(known) if known is not None else None
        out = set()
        for p in items:
            t = p.get("ticker")
            if not t:
                continue
            out.add(t)
            if known_set:
                resolved = pos.resolve_ticker(t, known_set)
                if resolved:
                    out.add(resolved)
        return out
    except Exception:
        return set()


def _ok(b) -> str:
    if b is None:
        return "❌"
    try:
        if pd.isna(b):
            return "❌"
    except Exception:
        pass
    return "✅" if bool(b) else "❌"


def _fmt_num(v, fmt: str = "{:.0f}", default: str = "—") -> str:
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return default
    return fmt.format(fv) if np.isfinite(fv) else default


def _how_graded_v1() -> None:
    with st.expander("ℹ️ How classic SIMBA v1 is graded (Archive)"):
        st.markdown(
            "**1. Ghoomega — has it turned?** All 7 must be true: it was dormant (150-day average flat for "
            "~5 months), the 150-day average now curves up, price is above it, the 50-day is above the "
            "150-day and rising, no new low in 40 sessions, Mansfield RS above 0 and rising, and price no "
            "more than 25% above the 150-day. Shown as **G1-G7**, e.g. `1111111` = all pass.\n\n"
            "**2. Machayega — is it breaking out?** All 5 on the same day: close above the 50-day high, a "
            "tight base (≤ 15% range over the prior 15 days), volume ≥ 2× average, a wide day (≥ 1.2× ATR), "
            "and a close in the top 30% of the day's range. Shown as **M1-M5**.\n\n"
            "**3. SI Opportunity** = a Machayega within 30 sessions of a Ghoomega, with daily/weekly/monthly "
            "RSI above 55/55/50 and the stock not overextended.\n\n"
            "**4. Score (out of 100):** Top-down 20 + Ghoomega 20 + Machayega 20 + Quality 25 + Float 10 + MTF 5.\n\n"
            "**5. Grade:** **A+ ≥ 80** · **A 65–79** · **B 50–64** · below 50 reject. "
            "**Hard gates:** turnover < ₹5 cr/day, price < ₹20, D/E > 1 or cash conversion < 60%, bear-contraction "
            "regime, overextended (G7 >25% above 150-DMA), or stop > 15% below.")


def _how_graded_v2() -> None:
    with st.expander("ℹ️ What changed in SIMBA v2 (2019–2026 Backtest: 147,935 causal checkpoints)"):
        st.markdown(
            "Every change below comes from our strictly causal 2019–2026 NSE test (1,690 stocks):\n\n"
            "| Rule | Classic v1 | Backtested v2 | Empirical Evidence |\n"
            "|---|---|---|---|\n"
            "| **G1 (dormancy ≤5%)** | Required | **Dropped** | Hurt returns: **−1.05 pp 4M / −1.41 pp 6M** |\n"
            "| **G7 (≤25% > 150D)** | Hard gate | **Dropped** | Stocks >25% above 150D returned **+1.58 pp 4M / +2.87 pp 6M** |\n"
            "| **G-Core (G2–G6)** | Part of 7-bit | **Core 16 pts** | **+2.08 pp 4M / +3.10 pp 6M (8/8 yrs positive, 6.4× signals)** |\n"
            "| **MTF RSI (D/W/M)** | 5 pts | **18 pts** | Strictly monotonic; **3/3 = +1.92 pp 4M / +2.60 pp 6M (8/8 yrs+)** |\n"
            "| **VCP Coil** | +3 always | **Bimodal** | **VCP+S2+MTF3 = +4.38 pp 4M (#1 cell)** · **VCP+S4 = −2.42 pp 4M (blocked)** |\n"
            "| **Dist. Days ≥4** | L1 Caution | **Ignored** | Tested inverted (**+0.49 pp 4M / 59.1% win**) |\n"
            "| **Stop > 15% gate** | Hard gate | **Dropped** | Penalized high-beta winners; Stage-4 & L3 exit guard risk instead |\n\n"
            "**Score v2 (out of 100):** Top-down **20** + Trend/G-Core **24** (G-Core 16 or Stage-2 8, VCP+S2+MTF3 +6, "
            "MRS>0 +2, VCP+S4 −10) + MTF RSI **18** (3/3→18, 2/3→10, 1/3→3) + Machayega **13** (≤10d non-S4 10, vol≥3× or "
            "dry-up +3) + Quality **21** + Float **4**.\n\n"
            "**Grade v2:** **A+ ≥ 75** · **A 60–74** · **B 45–59** · below 45 reject. "
            "**Hard gates v2:** liquidity < ₹5 cr/day, price < ₹20, forensics (D/E > 1 / CFO < 60% / lender ROE < 8%), "
            "bear contraction, Stage-4 declining, Caution v2 L3 (< falling 150D), or VCP + Stage-4 trap.")


def _render_v2_tab(df: pd.DataFrame, reg: dict, fund: pd.DataFrame, ind: dict) -> None:
    rg = reg["regime"]
    S = simba.score_table_v2(df, reg, fund, ind)
    if S.empty:
        st.info("No SIMBA readings in the loaded data.")
        return

    S["name"] = S.get("name", S["ticker"]).fillna(S["ticker"])
    S["stage"] = S["simba_stage"].map(STAGE_ICON)
    S["industry"] = S["industry_stage"].map(IND_ICON)
    S["caution"] = S["caution_v2"].map(CAUTION_V2).fillna("—")
    S["mtf"] = S.apply(lambda r: f"{r.simba_rsi_d:.0f} / {r.simba_rsi_w:.0f} / {r.simba_rsi_m:.0f}"
                       if pd.notna(r.simba_rsi_m) else "—", axis=1)
    pxs = pd.to_numeric(S.get("currentPrice", S.get("price")), errors="coerce")
    S["chase_pct"] = (pxs / pd.to_numeric(S["simba_m_pivot"], errors="coerce") - 1) * 100
    S["er_legs"] = S.apply(lambda r: ", ".join(k for k, f in [("op-lev", "er_oplev"), ("accel", "er_accel"),
                                                              ("margin", "er_margin"), ("turn", "er_turn")]
                                               if simba._b(r.get(f))) or "—", axis=1)

    _how_graded_v2()
    ALL = S
    S = search_box(S, "simba_v2_search", label="🔎 Search name or ticker — filters every SIMBA v2 table below")
    searching = len(S) < len(ALL)
    if searching and len(S):
        st.dataframe(
            S[["name", "ticker", "grade", "score", "tech_score", "gates", "pts_topdown", "pts_trend",
               "pts_mtf", "pts_machayega", "pts_quality", "pts_float", "g_core_bits", "stage", "caution", "simba_tags_str"]],
            hide_index=True, width="stretch",
            column_config={
                "name": "Company", "ticker": "Ticker", "grade": "Grade",
                "score": st.column_config.ProgressColumn("Score v2", min_value=0, max_value=100, format="%d"),
                "tech_score": "Tech /55", "gates": "Gates hit", "pts_topdown": "Top-dn /20",
                "pts_trend": "Trend /24", "pts_mtf": "MTF /18", "pts_machayega": "Mach /13",
                "pts_quality": "Qual /21", "pts_float": "Float /4", "g_core_bits": "G2-G6",
                "stage": "Stage", "caution": "Caution v2", "simba_tags_str": "SIMBA Flags",
            },
        )
    elif searching:
        st.info("No stock in the SIMBA v2 universe matches that search.")
        return

    n_gcore = int(S["g_core"].fillna(False).sum())
    n_cell1 = int(S["vcp_s2_mtf3"].fillna(False).sum())
    n_m10 = int(S["mach_10d"].fillna(False).sum())
    n_a = int(S["grade"].isin(["A+", "A"]).sum())
    n_trap = int(S["vcp_s4_trap"].fillna(False).sum())

    k = st.columns(5)
    k[0].metric("🚀 G-Core (G2–G6)", n_gcore)
    k[1].metric("💎 VCP+S2+MTF3 (#1 Cell)", n_cell1)
    k[2].metric("⚡ Machayega (≤10d)", n_m10)
    k[3].metric("🏆 Grade A / A+ (clean)", n_a)
    k[4].metric("🚨 VCP+S4 Traps", n_trap)

    cols = ["name", "ticker", "grade", "score", "tech_score", "gates", "stage", "industry",
            "g_core_bits", "simba_mtf", "mtf", "simba_m_since", "simba_vol_x_m", "chase_pct",
            "simba_mrs", "rs_rating", "er_legs", "roce", "caution", "simba_tags_str"]
    cfg = {
        "name": "Company", "ticker": "Ticker", "grade": "Grade",
        "score": st.column_config.ProgressColumn("Score v2", min_value=0, max_value=100, format="%d"),
        "tech_score": st.column_config.NumberColumn("Tech /55", format="%d"),
        "g_core_bits": st.column_config.TextColumn("G2-G6", help="Core 5 trend gates (G1 dormancy & G7 ext cap dropped)"),
        "simba_mtf": st.column_config.NumberColumn("MTF", format="%d/3"),
        "mtf": st.column_config.TextColumn("RSI D/W/M", help="Aligned >55 / >55 / >50"),
        "simba_m_since": st.column_config.NumberColumn("Mach (d)", format="%d"),
        "simba_vol_x_m": st.column_config.NumberColumn("Vol ×", format="%.1f×"),
        "chase_pct": st.column_config.NumberColumn("Above pivot", format="%+.1f%%"),
        "simba_mrs": st.column_config.NumberColumn("Mansfield RS", format="%+.1f"),
        "rs_rating": st.column_config.NumberColumn("RS rtg", format="%d"),
        "er_legs": "Earnings rev.",
        "roce": st.column_config.NumberColumn("ROCE", format="%.0f%%"),
        "caution": "Caution v2",
        "simba_tags_str": "SIMBA Flags",
    }

    t1, t2, t3, t4, t5, t6 = st.tabs([
        "🚀 G-Core + MTF 3/3", "💎 VCP+S2+MTF3 (#1 Cell)", "⚡ Machayega (≤10d)",
        "🏆 Scorecard v2", "🛡️ Bachayega v2", "📋 Checklist v2",
    ])

    with t1:
        st.caption("Confirmed uptrend core (**G2–G6** + **MTF RSI 3/3**, no Stage-4, no Caution L3). "
                   "Backtest 2019–2026: **+2.08 pp 4M / +3.10 pp 6M** (8/8 years positive).")
        v = S[(S["g_core"].fillna(False)) & (S["caution_v2"] < 3) & (S["simba_stage"] != 4)]
        v = v.sort_values(["vcp_s2_mtf3", "simba_mtf", "score"], ascending=[False, False, False]).reset_index(drop=True)
        if len(v):
            ev1 = st.dataframe(v[cols], hide_index=True, width="stretch", column_config=cfg,
                               on_select="rerun", selection_mode="single-row", key="simba2_tbl_t1")
            s1 = getattr(getattr(ev1, "selection", None), "rows", None) or []
            if s1:
                from utils.screener_chart import render_screener_chart
                render_screener_chart(str(v.iloc[s1[0]]["ticker"]), context_label="SIMBA v2 · G-Core + MTF 3/3", key="simba2_ch_t1")
            else:
                st.caption("👆 Click any row checkbox above to preview its 18M Price / 50D / 200D / Volume & 50d CLV chart.")
        else:
            st.info("No G-Core stocks today.")

    with t2:
        st.caption("Highest-edge SIMBA cell in our 2019–2026 test: **VCP Coil inside Stage-2 with MTF RSI 3/3** "
                   "(hist. **+4.38 pp 4M / +5.09 pp 6M, −8.3% MAE**).")
        v = S[S["vcp_s2_mtf3"].fillna(False) & (S["caution_v2"] < 3)].sort_values("score", ascending=False).reset_index(drop=True)
        if len(v):
            ev2 = st.dataframe(v[cols], hide_index=True, width="stretch", column_config=cfg,
                               on_select="rerun", selection_mode="single-row", key="simba2_tbl_t2")
            s2 = getattr(getattr(ev2, "selection", None), "rows", None) or []
            if s2:
                from utils.screener_chart import render_screener_chart
                render_screener_chart(str(v.iloc[s2[0]]["ticker"]), context_label="SIMBA v2 · VCP+S2+MTF3", key="simba2_ch_t2")
            else:
                st.caption("👆 Click any row checkbox above to preview its 18M Price / 50D / 200D / Volume & 50d CLV chart.")
        else:
            st.info("No VCP + Stage-2 + MTF 3/3 setups today.")

    with t3:
        st.caption("Fresh Machayega breakout (≤10 sessions) outside Stage-4. Paired with G-Core, "
                   "hist. **+2.91 pp 4M / +4.75 pp 6M, 60.7% win rate**.")
        v = S[S["mach_10d"].fillna(False)].sort_values(["g_core", "simba_m_since", "score"], ascending=[False, True, False]).reset_index(drop=True)
        if len(v):
            ev3 = st.dataframe(v[cols], hide_index=True, width="stretch", column_config=cfg,
                               on_select="rerun", selection_mode="single-row", key="simba2_tbl_t3")
            s3 = getattr(getattr(ev3, "selection", None), "rows", None) or []
            if s3:
                from utils.screener_chart import render_screener_chart
                render_screener_chart(str(v.iloc[s3[0]]["ticker"]), context_label="SIMBA v2 · Machayega (≤10d)", key="simba2_ch_t3")
            else:
                st.caption("👆 Click any row checkbox above to preview its 18M Price / 50D / 200D / Volume & 50d CLV chart.")
        else:
            st.info("No non-Stage-4 Machayega breakouts in the last 10 sessions.")

    with t4:
        a, b, c = st.columns(3)
        g_sel = a.multiselect("Grade v2", ["A+", "A", "B"], default=["A+", "A"], key="simba_v2_grades")
        show_gated = b.toggle("Include gated", value=False, key="simba_v2_gated")
        ind_sel = c.multiselect("Industry", list(IND_ICON.values()), default=[], key="simba_v2_ind")
        v = S if searching else S[S.grade.str.replace(" (gated)", "", regex=False).isin(g_sel)]
        if not show_gated and not searching:
            v = v[v.gates.fillna("") == ""]
        if ind_sel:
            v = v[v.industry.isin(ind_sel)]
        v = v.reset_index(drop=True)
        ev4 = st.dataframe(
            v[cols + ["pts_topdown", "pts_trend", "pts_mtf", "pts_machayega", "pts_quality", "pts_float"]],
            hide_index=True, width="stretch",
            on_select="rerun", selection_mode="single-row", key="simba2_tbl_t4",
            column_config={**cfg, "pts_topdown": "Top-dn /20", "pts_trend": "Trend /24",
                           "pts_mtf": "MTF /18", "pts_machayega": "Mach /13",
                           "pts_quality": "Qual /21", "pts_float": "Float /4"},
        )
        s4 = getattr(getattr(ev4, "selection", None), "rows", None) or []
        if s4 and len(v):
            from utils.screener_chart import render_screener_chart
            render_screener_chart(str(v.iloc[s4[0]]["ticker"]), context_label="SIMBA v2 · Scorecard", key="simba2_ch_t4")
        elif len(v):
            st.caption("👆 Click any row checkbox above to preview its 18M Price / 50D / 200D / Volume & 50d CLV chart.")

    with t5:
        held = _held(S["ticker"])
        st.caption("SIMBA v2 removes the noisy `dist_days ≥ 4` flag (tested inverted at +0.49 pp) and focuses "
                   "on real warnings: **L3 `< falling 150-DMA`** (−2.08 pp 6M, 7/8 yrs negative), **L2** "
                   "(Weekly RSI < 50 / MRS < 0), and **VCP + Stage-4 Trap** (11.2% crash rate).")
        hv = S[S.ticker.isin(held)]
        st.markdown(f"**Your active positions** ({len(hv)})")
        if len(hv):
            st.dataframe(hv[["name", "ticker", "caution", "stage", "vcp_s4_trap", "simba_rsi_w", "simba_mrs", "simba_dist_days", "simba_trail"]],
                         hide_index=True, width="stretch",
                         column_config={"vcp_s4_trap": "VCP+S4 Trap", "simba_rsi_w": st.column_config.NumberColumn("W-RSI", format="%.0f"),
                                        "simba_mrs": st.column_config.NumberColumn("MRS", format="%+.1f"),
                                        "simba_dist_days": "Dist. days (info only)",
                                        "simba_trail": st.column_config.NumberColumn("Trail", format="%d%%")})
        else:
            st.caption("No active positions in the Position Manager.")
        st.markdown(f"**🚨 VCP + Stage-4 Traps ({int(S['vcp_s4_trap'].fillna(False).sum())})**")
        traps = S[S["vcp_s4_trap"].fillna(False)]
        if len(traps):
            st.dataframe(traps[["name", "ticker", "stage", "caution", "simba_ext_ma150", "simba_mrs"]],
                         hide_index=True, width="stretch",
                         column_config={"simba_ext_ma150": st.column_config.NumberColumn("vs 150D", format="%+.1f%%")})
        st.markdown(f"**🔴 Caution v2 L3 Stage Breach ({int((S['caution_v2'] == 3).sum())})**")
        st.dataframe(S[S["caution_v2"] == 3][["name", "ticker", "stage", "simba_ext_ma150", "simba_mrs"]],
                     hide_index=True, width="stretch",
                     column_config={"simba_ext_ma150": st.column_config.NumberColumn("vs 150D", format="%+.1f%%")})

    with t6:
        opts = S.ticker.tolist()
        t = st.selectbox("Stock", opts, index=0, key="simba_v2_check_ticker",
                         format_func=lambda x, _nm=dict(zip(S['ticker'], S['name'])): f"{x.replace('.NS', '')} — {_nm.get(x, '')}")
        r = S.set_index("ticker").loc[t]
        st.markdown(f"#### {r['name']} · Score v2 **{int(r['score'])}** (Tech {int(r['tech_score'])}/55) · Grade **{r['grade']}**"
                    + (f"  \n⛔ {r['gates']}" if r['gates'] else ""))
        a, b = st.columns(2)
        with a:
            st.markdown("**Core v2 Trend & Signals**")
            st.write(f"{_ok(r['g_core'])} G-Core G2–G6 (`{r['g_core_bits']}`)")
            st.write(f"{_ok(r['simba_stage'] == 2)} Stage-2 Advancing ({r['stage']})")
            st.write(f"{_ok(r['simba_mtf'] == 3)} MTF RSI 3/3 (D/W/M {r['mtf']})")
            st.write(f"{_ok(r['vcp_s2_mtf3'])} VCP + Stage-2 + MTF 3/3 (#1 empirical cell)")
            st.write(f"{'🚨 TRAP' if r['vcp_s4_trap'] else '✅ Clear'} VCP + Stage-4 Trap check")
            st.write(f"{_ok(r['mach_10d'])} Machayega ≤10d outside Stage-4")
            st.write(f"{_ok(r['si_10d'])} SI Opportunity ≤10d")
            st.write(f"{_ok(r['caution_v2'] < 3)} Caution v2 clean ({r['caution']})")
        with b:
            st.markdown("**G1–G7 Detail (G1 & G7 informational in v2)**")
            for idx_g, (lab, bit) in enumerate(zip(G_LABELS, str(r["simba_g_bits"]))):
                tag = " *(dropped in v2)*" if idx_g in (0, 6) else ""
                st.write(f"{_ok(bit == '1')} {lab}{tag}")


def _render_books_tab() -> None:
    snap, curve, trades = simba_books.load_books_for_ui()
    if not snap:
        st.info("SIMBA 15-stock shadow books snapshot (`data/simba_books_snapshot.json`) not generated yet.")
        return

    v1 = snap.get("v1_classic") or {}
    v2 = snap.get("v2_backtested") or {}
    nf = snap.get("nifty_50") or {}

    st.caption(
        f"Apples-to-apples **15-stock equal-weight shadow portfolios** starting ₹10,00,000 each · "
        f"Rebalanced every {snap.get('rebalance_sessions', 10)} sessions · "
        f"{snap.get('cost_bps_per_side', 20):.0f} bps/side ({snap.get('cost_bps_per_side', 20) * 2:.0f} bps RT) · "
        f"Inception **{snap.get('inception_date', '')}** → As of **{snap.get('as_of', '')}**."
    )

    # Top comparison metrics
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("🚀 SIMBA v2 NAV", f"₹{v2.get('nav', 0):,.0f}", f"{v2.get('return_pct', 0):+.1f}% ({v2.get('cagr_pct', 0):+.1f}% CAGR)")
    c2.metric("📦 SIMBA v1 NAV", f"₹{v1.get('nav', 0):,.0f}", f"{v1.get('return_pct', 0):+.1f}% ({v1.get('cagr_pct', 0):+.1f}% CAGR)")
    c3.metric("📈 Nifty 50 NAV", f"₹{nf.get('nav', 0):,.0f}", f"{nf.get('return_pct', 0):+.1f}% ({nf.get('cagr_pct', 0):+.1f}% CAGR)")
    c4.metric("⚡ v2 vs v1 Spread", f"{v2.get('cagr_pct', 0) - v1.get('cagr_pct', 0):+.2f}% CAGR",
              f"Sharpe {v2.get('sharpe', 0):.2f} vs {v1.get('sharpe', 0):.2f}")
    c5.metric("🔗 Live Overlap", f"{snap.get('overlap_count', 0)} / 15",
              f"v2 cash {v2.get('cash_pct', 0):.0f}% · v1 cash {v1.get('cash_pct', 0):.0f}%", delta_color="off")

    # Summary table
    comp_rows = [
        {"Book": "🚀 SIMBA v2 (Backtested)", "NAV ₹": v2.get("nav"), "Total Ret %": v2.get("return_pct"),
         "CAGR %": v2.get("cagr_pct"), "Max DD %": v2.get("max_dd_pct"), "Sharpe": v2.get("sharpe"),
         "Period Win %": v2.get("win_rate_pct"), "Avg Cash %": v2.get("avg_cash_pct"),
         "Avg Holdings": v2.get("avg_holdings"), "Alpha vs Nifty (pp)": v2.get("alpha_vs_nifty_pp")},
        {"Book": "📦 SIMBA v1 (Classic)", "NAV ₹": v1.get("nav"), "Total Ret %": v1.get("return_pct"),
         "CAGR %": v1.get("cagr_pct"), "Max DD %": v1.get("max_dd_pct"), "Sharpe": v1.get("sharpe"),
         "Period Win %": v1.get("win_rate_pct"), "Avg Cash %": v1.get("avg_cash_pct"),
         "Avg Holdings": v1.get("avg_holdings"), "Alpha vs Nifty (pp)": v1.get("alpha_vs_nifty_pp")},
        {"Book": "📈 Nifty 50", "NAV ₹": nf.get("nav"), "Total Ret %": nf.get("return_pct"),
         "CAGR %": nf.get("cagr_pct"), "Max DD %": nf.get("max_dd_pct"), "Sharpe": nf.get("sharpe"),
         "Period Win %": nf.get("win_rate_pct"), "Avg Cash %": 0.0,
         "Avg Holdings": 50.0, "Alpha vs Nifty (pp)": 0.0},
    ]
    st.dataframe(pd.DataFrame(comp_rows), hide_index=True, width="stretch",
                 column_config={"NAV ₹": st.column_config.NumberColumn(format="₹%,.0f"),
                                "Total Ret %": st.column_config.NumberColumn(format="%+.1f%%"),
                                "CAGR %": st.column_config.NumberColumn(format="%+.2f%%"),
                                "Max DD %": st.column_config.NumberColumn(format="%.1f%%"),
                                "Alpha vs Nifty (pp)": st.column_config.NumberColumn(format="%+.1f")})

    # Equity curve plot
    if not curve.empty:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=curve["date"], y=curve["v2_nav"], name="SIMBA v2 (Backtested)",
                                 line=dict(color="#16a34a", width=2.5)))
        fig.add_trace(go.Scatter(x=curve["date"], y=curve["v1_nav"], name="SIMBA v1 (Classic)",
                                 line=dict(color="#64748b", width=2.0, dash="dash")))
        fig.add_trace(go.Scatter(x=curve["date"], y=curve["nifty_nav"], name="Nifty 50",
                                 line=dict(color="#2563eb", width=1.6, dash="dot")))
        fig.update_layout(
            title="₹10L Growth Curve: SIMBA v2 (Backtested) vs SIMBA v1 (Classic) vs Nifty 50",
            yaxis_title="Portfolio Value (₹)", height=400,
            margin=dict(l=20, r=20, t=44, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            hovermode="x unified",
        )
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    # Annual returns table
    ann = snap.get("annual_returns") or []
    if ann:
        st.markdown("#### Calendar-Year Returns")
        st.dataframe(pd.DataFrame(ann), hide_index=True, width="stretch",
                     column_config={
                         "year": "Year",
                         "v1_pct": st.column_config.NumberColumn("v1 Classic %", format="%+.1f%%"),
                         "v2_pct": st.column_config.NumberColumn("v2 Backtested %", format="%+.1f%%"),
                         "nifty_pct": st.column_config.NumberColumn("Nifty 50 %", format="%+.1f%%"),
                         "v2_minus_v1_pp": st.column_config.NumberColumn("v2 − v1 (pp)", format="%+.1f"),
                         "v2_minus_nifty_pp": st.column_config.NumberColumn("v2 − Nifty (pp)", format="%+.1f"),
                     })

    # Side-by-side live 15-stock holdings
    st.markdown("#### Live 15-Stock Holdings (Side by Side)")
    if snap.get("overlap_symbols"):
        st.caption(f"Shared in both books: **{', '.join(snap['overlap_symbols'])}**")
    hl, hr = st.columns(2)
    hcols = ["rank", "symbol", "reason_tag", "weight_pct", "entry_px", "last_px", "pnl_pct", "score"]
    hcfg = {
        "rank": "#", "symbol": "Ticker", "reason_tag": "Setup",
        "weight_pct": st.column_config.NumberColumn("Wt %", format="%.1f%%"),
        "entry_px": st.column_config.NumberColumn("Entry ₹", format="%.1f"),
        "last_px": st.column_config.NumberColumn("CMP ₹", format="%.1f"),
        "pnl_pct": st.column_config.NumberColumn("P&L %", format="%+.1f%%"),
        "score": st.column_config.NumberColumn("Score", format="%.0f"),
    }
    with hl:
        st.markdown(f"**🚀 SIMBA v2 ({v2.get('holdings_count', 0)}/15 held · Cash {v2.get('cash_pct', 0):.1f}%)**")
        df2 = pd.DataFrame(v2.get("holdings") or [])
        if not df2.empty:
            st.dataframe(df2[[c for c in hcols if c in df2.columns]], hide_index=True, width="stretch", column_config=hcfg)
        else:
            st.info("All cash.")
    with hr:
        st.markdown(f"**📦 SIMBA v1 ({v1.get('holdings_count', 0)}/15 held · Cash {v1.get('cash_pct', 0):.1f}%)**")
        df1 = pd.DataFrame(v1.get("holdings") or [])
        if not df1.empty:
            st.dataframe(df1[[c for c in hcols if c in df1.columns]], hide_index=True, width="stretch", column_config=hcfg)
        else:
            st.info("All cash (no stocks pass strict G1+G7+stop≤15%).")

    if not trades.empty:
        with st.expander(f"📜 Recent Trade Log (latest 40 of {len(trades)})"):
            st.dataframe(trades.sort_values("date", ascending=False).head(40), hide_index=True, width="stretch")
    st.caption(f"Provenance: {snap.get('backtest_provenance', '')}")


def _render_v1_archive_tab(df: pd.DataFrame, reg: dict, fund: pd.DataFrame, ind: dict) -> None:
    rg = reg["regime"]
    S = simba.score_table(df, reg, fund, ind)
    if S.empty:
        st.info("No SIMBA readings in the loaded data.")
        return
    S["name"] = S.get("name", S["ticker"]).fillna(S["ticker"])
    S["stage"] = S["simba_stage"].map(STAGE_ICON)
    S["industry"] = S["industry_stage"].map(IND_ICON)
    S["caution"] = S["simba_caution"].map(CAUTION)
    S["mtf"] = S.apply(lambda r: f"{r.simba_rsi_d:.0f} / {r.simba_rsi_w:.0f} / {r.simba_rsi_m:.0f}"
                       if pd.notna(r.simba_rsi_m) else "—", axis=1)
    pxs = pd.to_numeric(S.get("currentPrice", S.get("price")), errors="coerce")
    S["chase_pct"] = (pxs / pd.to_numeric(S["simba_m_pivot"], errors="coerce") - 1) * 100
    S["er_legs"] = S.apply(lambda r: ", ".join(k for k, f in [("op-lev", "er_oplev"), ("accel", "er_accel"),
                                                              ("margin", "er_margin"), ("turn", "er_turn")]
                                               if simba._b(r.get(f))) or "—", axis=1)
    if not S["simba_full"].fillna(False).any():
        st.caption("⚠️ Fewer than ~290 sessions of history in this snapshot: G1 (dormancy) and Mansfield RS "
                   "fill in from the next EOD run.")

    st.caption("Archived classic SIMBA v1 (exact reconstruction as written). Kept intact for side-by-side comparison vs SIMBA v2.")
    _how_graded_v1()
    ALL = S
    S = search_box(S, "simba_search", label="🔎 Search name or ticker — filters every classic SIMBA table below")
    searching = len(S) < len(ALL)
    if searching and len(S):
        st.markdown("**Scores for your search**")
        st.dataframe(S[["name", "ticker", "grade", "score", "gates", "pts_topdown", "pts_ghoomega", "pts_machayega",
                        "pts_quality", "pts_float", "pts_mtf", "stage", "industry", "simba_g_bits", "simba_m_bits",
                        "er_legs", "caution"]], hide_index=True, width="stretch",
                     column_config={"name": "Company", "ticker": "Ticker", "grade": "Grade",
                                    "score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100,
                                                                             format="%d"),
                                    "gates": "Gates hit", "pts_topdown": "Top-down /20", "pts_ghoomega": "Ghoomega /20",
                                    "pts_machayega": "Machayega /20", "pts_quality": "Earnings+quality /25",
                                    "pts_float": "Float /10", "pts_mtf": "MTF /5", "stage": "Stage",
                                    "industry": "Industry", "simba_g_bits": "G1-G7", "simba_m_bits": "M1-M5 today",
                                    "er_legs": "Earnings reversal", "caution": "Caution"})
    elif searching:
        st.info("No stock in the SIMBA universe matches that search.")
        return

    n_si = int((S.simba_si_since <= 5).sum())
    n_g = int(S.simba_g.fillna(False).sum())
    n_m = int((S.simba_m_since <= 5).sum())
    n_a = int(S.grade.isin(["A+", "A"]).sum())
    k = st.columns(4)
    k[0].metric("🎯 SI Opportunity (5 days)", n_si)
    k[1].metric("🌀 Ghoomega active", n_g)
    k[2].metric("🔥 Machayega (5 days)", n_m)
    k[3].metric("🏆 Grade A / A+ (no gate hit)", n_a)

    cols = ["name", "ticker", "grade", "score", "gates", "stage", "industry", "simba_g_bits", "simba_m_bits",
            "simba_g_since", "simba_m_since", "simba_vol_x_m", "simba_base_range", "chase_pct", "stop_pct", "mtf",
            "simba_mrs", "rs_rating", "er_legs", "roce", "promoters", "caution", "simba_trail"]
    cfg = {
        "score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%d"),
        "simba_g_bits": st.column_config.TextColumn("G1-G7", help="\n".join(G_LABELS)),
        "simba_m_bits": st.column_config.TextColumn("M1-M5 today", help="\n".join(M_LABELS)),
        "simba_g_since": st.column_config.NumberColumn("Ghoomega (days ago)", format="%d"),
        "simba_m_since": st.column_config.NumberColumn("Machayega (days ago)", format="%d"),
        "simba_vol_x_m": st.column_config.NumberColumn("Breakout vol ×", format="%.1f×"),
        "simba_base_range": st.column_config.NumberColumn("Base range", format="%.1f%%"),
        "chase_pct": st.column_config.NumberColumn("Above pivot", format="%+.1f%%"),
        "stop_pct": st.column_config.NumberColumn("Stop distance", format="%.1f%%"),
        "mtf": st.column_config.TextColumn("RSI D / W / M"),
        "simba_mrs": st.column_config.NumberColumn("Mansfield RS", format="%+.1f"),
        "rs_rating": st.column_config.NumberColumn("RS rating", format="%d"),
        "er_legs": st.column_config.TextColumn("Earnings reversal"),
        "roce": st.column_config.NumberColumn("ROCE", format="%.0f%%"),
        "promoters": st.column_config.NumberColumn("Promoter %", format="%.0f%%"),
        "simba_trail": st.column_config.NumberColumn("Trail", format="%d%%"),
    }
    t_si, t_g, t_m, t_score, t_bach, t_check = st.tabs(
        ["🎯 SI Opportunity", "🌀 Ghoomega", "🔥 Machayega", "🏆 Scorecard", "🛡️ Bachayega", "📋 Checklist"])

    with t_si:
        v = S[S.simba_si_since <= 5].sort_values(["simba_si_since", "score"], ascending=[True, False])
        st.dataframe(v[cols], hide_index=True, width="stretch", column_config=cfg) if len(v) else \
            st.info("No SI Opportunity in the last 5 sessions.")

    with t_g:
        v = S[S.simba_g.fillna(False)].sort_values(["simba_g_streak", "score"], ascending=[True, False])
        st.dataframe(v[cols + ["simba_g_streak"]], hide_index=True, width="stretch",
                     column_config={**cfg, "simba_g_streak": st.column_config.NumberColumn("Active (days)")}) \
            if len(v) else st.info("No stock passes all of G1–G7 today.")

    with t_m:
        v = S[S.simba_m_since <= 5].sort_values(["simba_m_since", "score"], ascending=[True, False])
        v = v.assign(weekly=v["simba_good_wc"].map({True: "✅ good", False: "❌ weak"}).fillna("pending"))
        st.dataframe(v[cols + ["weekly"]], hide_index=True, width="stretch",
                     column_config={**cfg, "weekly": "Weekly close"}) if len(v) else \
            st.info("No Machayega breakout in the last 5 sessions.")

    with t_score:
        a, b, c = st.columns(3)
        g_sel = a.multiselect("Grade", ["A+", "A", "B"], default=["A+", "A"], key="simba_grades")
        show_gated = b.toggle("Include gated", value=False, key="simba_gated")
        ind_sel = c.multiselect("Industry", list(IND_ICON.values()), default=[], key="simba_ind")
        v = S if searching else S[S.grade.str.replace(" (gated)", "", regex=False).isin(g_sel)]
        if not show_gated and not searching:
            v = v[v.gates.fillna("") == ""]
        if ind_sel:
            v = v[v.industry.isin(ind_sel)]
        st.dataframe(v[cols + ["pts_topdown", "pts_ghoomega", "pts_machayega", "pts_quality", "pts_float", "pts_mtf"]],
                     hide_index=True, width="stretch",
                     column_config={**cfg, "pts_topdown": "Top-down /20", "pts_ghoomega": "Ghoomega /20",
                                    "pts_machayega": "Machayega /20", "pts_quality": "Earnings+quality /25",
                                    "pts_float": "Float /10", "pts_mtf": "MTF /5"})

    with t_bach:
        held = _held(S["ticker"])
        hv = S[S.ticker.isin(held)]
        st.markdown(f"**Your active positions** ({len(hv)})")
        if len(hv):
            st.dataframe(hv[["name", "ticker", "caution", "stage", "simba_dist_days", "simba_rsi_w", "simba_mrs",
                             "simba_trail"]], hide_index=True, width="stretch")
        st.markdown(f"**Stage breach across the universe** ({int((S.simba_caution == 3).sum())})")
        st.dataframe(S[S.simba_caution == 3][["name", "ticker", "stage", "simba_ext_ma150", "simba_mrs"]],
                     hide_index=True, width="stretch")

    with t_check:
        opts = S.ticker.tolist()
        t = st.selectbox("Stock", opts, index=0, key="simba_check_ticker",
                         format_func=lambda x, _nm=dict(zip(S['ticker'], S['name'])): f"{x.replace('.NS', '')} — {_nm.get(x, '')}")
        r = S.set_index("ticker").loc[t]
        st.markdown(f"#### {r['name']} · score **{int(r['score'])}** · grade **{r['grade']}**"
                    + (f"  \n⛔ {r['gates']}" if r['gates'] else ""))
        a, b = st.columns(2)
        with a:
            st.markdown("**Top-down**")
            st.write(f"{_ok(rg != 'BEAR CONTRACTION')} Regime not bear contraction ({rg.title()})")
            st.write(f"{_ok(r['industry_stage'] in ('LEADING', 'IMPROVING'))} Industry Leading/Improving ({IND_ICON[r['industry_stage']]})")
            st.markdown("**Ghoomega**")
            for lab, bit in zip(G_LABELS, str(r["simba_g_bits"])):
                st.write(f"{_ok(bit == '1')} {lab}")
        with b:
            st.markdown("**Machayega (today)**")
            for lab, bit in zip(M_LABELS, str(r["simba_m_bits"])):
                st.write(f"{_ok(bit == '1')} {lab}")
            _stop_p = simba._f(r.get("stop_pct"))
            st.write(f"{_ok(np.isfinite(_stop_p) and 0 < _stop_p <= 15)} Stop ≤ 15% below ({_fmt_num(_stop_p, '{:.1f}%')})")


def render(df: pd.DataFrame) -> None:
    if df is None or df.empty:
        st.info("No market data loaded.")
        return
    if "extended" in df.columns:
        df = df[df["extended"] != True].copy()
    else:
        df = df.copy()
    st.markdown("### 🦁 SIMBA — Backtested v2 · 15-Stock Books · Classic v1 Archive")
    st.caption(
        "**SIMBA v2** keeps the empirically proven signals from our 2019–2026 causal study (147,935 checkpoints) "
        "and drops the gates that hurt returns (G1 dormancy, G7 ext cap, stop >15%, dist_days ≥4). "
        "Classic **SIMBA v1** is archived untouched alongside a live **15-stock side-by-side portfolio tracker**.")

    # ---------------------------------------------------------------- top-down
    px = pd.to_numeric(df.get("currentPrice", df.get("price")), errors="coerce")
    m200 = pd.to_numeric(df.get("twoHundredDayAverage"), errors="coerce")
    ok = px.notna() & m200.notna()
    breadth = float((px[ok] > m200[ok]).mean() * 100) if ok.sum() >= 50 else None
    reg = simba.market_regime(st.session_state.get("nifty_data"), breadth)
    try:
        ind = simba.industry_stages(df)
    except Exception:
        ind = {}
    rg = reg["regime"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("SIMBA regime", f"{REG_ICON.get(rg, '')} {rg.title()}")
    c2.metric("Breadth (> 200-DMA)", "n/a" if breadth is None else f"{breadth:.0f}%")
    if reg.get("risk_scale"):
        lo, hi = reg["holdings"]
        c3.metric("Risk Scale", f"{reg['risk_scale']} / 10")
        c4.metric("Hold", f"{lo}–{hi} stocks", f"full size ≈ {100 / hi:.0f}–{100 / lo:.0f}%", delta_color="off")

    fund = _fundamentals()
    tab_v2, tab_books, tab_v1 = st.tabs([
        "🚀 SIMBA v2 (Backtested)",
        "📊 15-Stock Books (v1 vs v2)",
        "📦 SIMBA v1 (Classic Archive)",
    ])

    with tab_books:
        _render_books_tab()

    if "simba_stage" not in df.columns or df["simba_stage"].notna().sum() == 0:
        with tab_v2:
            st.warning("⏳ SIMBA chart signals appear after the next EOD run (3:45 pm IST), or with Live Mode.")
        with tab_v1:
            st.warning("⏳ SIMBA chart signals appear after the next EOD run (3:45 pm IST), or with Live Mode.")
        return

    with tab_v2:
        _render_v2_tab(df, reg, fund, ind)

    with tab_v1:
        _render_v1_archive_tab(df, reg, fund, ind)
