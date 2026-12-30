"""Trend Scanner -> 🚀 Multibagger tab. Read-only: the nightly run writes the list, this page shows it."""
from __future__ import annotations

import os

import pandas as pd
import streamlit as st

from utils import multibagger as MB
from utils.screener_chart import render_screener_chart, selected_row_indices

HOW = {
    "steady": "Smooth rise over six months (top 20% of stocks), latest-quarter sales up more than 25%, and operating margin "
              "at least 1 point wider than a year ago.",
    "hidden": "Last full year's operating profit up 30% or more with the margin unchanged (within 1 point), while ROCE rose "
              "3+ points or sales grew 10%+ faster than assets.",
    "recovering": "Fell 50% or more within three years, now back above its 200-day average, with sales up 25%+ and a wider margin.",
    "held_jump": "Beat the market by 5%+ on its busiest day of the last 50, has held that price since, and operating profit is up 25%+.",
    "quiet_leader": "In the top 20% for six-month return while the rest of its industry is in the bottom 40%, and operating profit is up 25%+.",
    "two_big_days": "Two or more days of +8% on four times normal turnover in three months, and operating profit is up 25%+.",
    "cash_snap": "Last full year's CFO/OP jumped from below 40% to 75%+, cash conversion cycle tightened by 20+ days via "
                 "debtors/inventory (not stretched payables), and sales grew 15%+.",
}


@st.cache_data(show_spinner=False)
def _load(path: str, mtime: float) -> pd.DataFrame:
    return MB.load_latest(os.path.dirname(os.path.dirname(path)))


@st.cache_data(ttl=6 * 3600, show_spinner="Building the screen from the price store (about 20 seconds)…")
def _live() -> pd.DataFrame:
    return MB.scan()


@st.cache_data(show_spinner=False)
def _load_log(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_csv(path)


def _evidence_table() -> pd.DataFrame:
    rows = []
    for k, ((n1, h1, p1), (n2, h2, p2)) in MB.EVIDENCE.items():
        rows.append({"Pattern": MB.PATTERNS[k], "Verdict": "Passed" if k in MB.MAIN else "Watch only",
                     "Picks 2020-24": n1, "% that rose 50%+": h1, "% similar stocks": p1,
                     "Picks 2025": n2, "% that rose 50%+ (2026)": h2, "% similar stocks (2026)": p2, "What it looks for": HOW[k]})
    return pd.DataFrame(rows)


def _check_stock(d: pd.DataFrame) -> None:
    label = {t: f"{t.removesuffix('.NS')} · {n}" if isinstance(n, str) else t.removesuffix(".NS") for t, n in d["name"].items()}
    pick = st.selectbox("Check a stock", sorted(d.index), index=None, format_func=lambda t: label[t], key="mb_pick",
                        placeholder="Type a name to see what it passes and what is missing")
    if not pick:
        return
    r = d.loc[pick]
    num = lambda v, f: "no data" if pd.isna(v) else format(v, f)
    rows = [
        ("Smooth rise", bool(r["t_smooth"]), f"smoother than {num(r['smooth_rank'] * 100, '.0f')}% of stocks", "above 80%, and rising"),
        ("Sales growth", bool(r["t_sales"]), f"{num(r['sales_yoy'], '+.0f')}% on a year ago", "above +25%"),
        ("Wider margin", bool(r["t_margin"]), f"{num(r['margin_chg'], '+.1f')} points on a year ago", "above +1 point"),
    ]
    st.markdown(f"**{label[pick]}**: " + (r["which"] or "shows none of the patterns today"))
    st.dataframe(pd.DataFrame([{"Steady climber test": a, "": "✅" if ok else "❌", "Now": now, "Needs": need}
                               for a, ok, now, need in rows]), hide_index=True, width="stretch")


def _record() -> None:
    path = os.path.join(MB.ROOT, MB.LOG)
    st.markdown("#### Live record")
    if not os.path.exists(path):
        st.caption("Every new name is logged from the first evening run onwards, so 2027 becomes a clean test of these patterns.")
        return
    log = _load_log(path, os.path.getmtime(path))
    log = log[pd.to_numeric(log["sessions"], errors="coerce") > 0]
    if log.empty:
        st.caption("Logging has started. Results appear after the next session.")
        return
    g = log.groupby("pattern")
    t = pd.DataFrame({"Logged": g.size(), "Median return %": g["return_pct"].median(), "Median stock %": g["market_pct"].median(),
                      "Up 50%+": g["return_pct"].apply(lambda s: int((s >= 50).sum())),
                      "Down 20%+": g["return_pct"].apply(lambda s: int((s <= -20).sum()))})
    t = t.reindex([k for k in MB.PATTERNS if k in t.index]).rename(index=MB.PATTERNS).rename_axis("Pattern").reset_index()
    st.dataframe(t.round(1), hide_index=True, width="stretch")
    st.caption(f"Since {log['signal_date'].min()}, from the signal-day close to the latest close, before costs. "
               "The patterns were tested over one year, so early numbers mean little.")


def render(df: pd.DataFrame | None = None) -> None:
    st.markdown("### 🚀 Multibagger screen")
    st.caption("Stocks showing what past 50%+ winners showed early. It improves the odds; most names here still will not make it.")

    path = os.path.join(MB.ROOT, MB.LATEST)
    d = _load(path, os.path.getmtime(path)) if os.path.exists(path) else _live()
    if d.empty:
        st.info("No price or results data to screen yet.")
        return

    c = st.columns(4)
    c[0].metric("Steady climbers", int(d["steady"].sum()))
    c[1].metric("Hidden margin", int(d["hidden"].sum()))
    c[2].metric("One test short", int((d["steps"] == 2).sum()), help="Passes two of the three steady-climber tests.")
    c[3].metric("Stocks checked", f"{len(d):,}")

    names = {"Steady climber": "steady", "Hidden margin": "hidden", "Watch only": "watch", "One test short": "near"}
    view = st.segmented_control("Show", list(names), default="Steady climber", key="mb_view") or "Steady climber"
    key = names[view]
    f1, f2, f3, f4 = st.columns([1.3, 1.2, 1.7, 1.1])
    size = f1.selectbox("Market cap", ["Any", "Below ₹5,000 cr", "₹5,000–50,000 cr", "Above ₹50,000 cr"], key="mb_size")
    turn = f2.number_input("Least daily turnover, ₹ cr", min_value=1.0, value=2.0, step=1.0, key="mb_turn")
    inds = f3.multiselect("Industry", sorted(d["industry"].dropna().unique()), key="mb_ind")
    above_200 = f4.toggle("Above 200-DMA only", value=False, key=f"mb_above200_{key}",
                          help="Optional trend filter. Showed promise in 2020–24 (17 of 21 below-average picks came from one year) and reversed in 2025; off by default.")

    kind = None
    if key == "watch":
        kind = st.selectbox("Pattern", list(MB.WATCH), format_func=MB.WATCH.get, key="mb_watch")
        v = d[d[kind]] if kind in d.columns else d.iloc[:0]
        st.caption(HOW[kind] + " Did not clear the pass mark, so treat it as a list to look through.")
    elif key == "near":
        v = d[d["steps"] == 2]
        st.caption("Passes two of the three steady-climber tests. The Missing column says which one fails.")
    else:
        v = d[d[key]]
        st.caption(HOW[key])
    lo, hi = {"Any": (None, None), "Below ₹5,000 cr": (None, 5e3), "₹5,000–50,000 cr": (5e3, 5e4), "Above ₹50,000 cr": (5e4, None)}[size]
    v = v[v["turn_cr"] >= turn]
    v = v[v["mcap_cr"] >= lo] if lo else v
    v = v[v["mcap_cr"] < hi] if hi else v
    v = v[v["industry"].isin(inds)] if inds else v
    if above_200 and "vs_200d" in v.columns:
        v = v[v["vs_200d"] > 0]

    if v.empty:
        st.info("No stocks match these filters.")
    else:
        cfo2_s = v["cfo_op_2y"] if "cfo_op_2y" in v.columns else pd.Series(float("nan"), index=v.index)
        need_s = v["need_cagr"] if "need_cagr" in v.columns else pd.Series(float("nan"), index=v.index)
        tier_s = v["need_tier"].fillna("") if "need_tier" in v.columns else pd.Series("", index=v.index)
        care = [", ".join(x for x, on in (("sales jump needs checking", r.odd_sales), ("below 200-day average", r.vs_200d < 0),
                                          ("very large company", r.mcap_cr > 5e4),
                                          (f"exchange watch: {r.surveillance}", isinstance(r.surveillance, str))) if on)
                for r in v.itertuples()]
        show = pd.DataFrame({
            "Stock": v.index.str.removesuffix(".NS"), "Company": v["name"].values, "Industry": v["industry"].values,
            "Also shows": [", ".join(p for p in w.split(", ") if p and p != MB.PATTERNS.get(kind or key)) for w in v["which"]],
            "Missing": v["missing"].values, "Price ₹": v["close"].values, "M-cap ₹ cr": v["mcap_cr"].values,
            "6M %": v["ret_6m"].values, "Sales %": v["sales_yoy"].values, "Op. profit %": v["op_yoy"].values,
            "Margin pts": v["margin_chg"].values, "ROCE pts": v["roce_chg"].values, "2Y CFO/OP": cfo2_s.values,
            "P/E": v["pe"].values, "Needs 5Y %": need_s.values, "Bar": tier_s.values,
            "Off high %": v["off_high"].values, "Turnover ₹ cr": v["turn_cr"].values,
            "Results": pd.to_datetime(v["quarter"]).dt.strftime("%b %Y").values, "Take care": care,
        })
        if key != "near":
            show = show.drop(columns="Missing")
        if key == "hidden":
            show.insert(4, "Year op. profit %", v["op_year"].values)
            show.insert(5, "Year margin pts", v["margin_year"].values)
        elif key == "watch" and kind == "cash_snap":
            if "sales_year" in v.columns:
                show.insert(4, "Year sales %", v["sales_year"].values)
            if "ccc_chg" in v.columns:
                show.insert(5, "CCC chg (d)", v["ccc_chg"].values)
        cfg = {c: st.column_config.NumberColumn(format=f) for c, f in {
            "Price ₹": "%.1f", "M-cap ₹ cr": "%,.0f", "6M %": "%+.0f", "Sales %": "%+.0f", "Op. profit %": "%+.0f", "Margin pts": "%+.1f",
            "ROCE pts": "%+.0f", "2Y CFO/OP": "%.2f×", "P/E": "%.0f", "Needs 5Y %": "%.1f%%", "Off high %": "%.0f",
            "Turnover ₹ cr": "%.1f", "Year op. profit %": "%+.0f", "Year margin pts": "%+.1f",
            "Year sales %": "%+.0f", "CCC chg (d)": "%+.0f"}.items()}
        ev = st.dataframe(show, hide_index=True, width="stretch", height=min(42 + 35 * len(show), 560),
                          column_config=cfg, on_select="rerun", selection_mode="single-row", key=f"mb_tbl_{key}")
        st.caption(f"{len(show)} stocks · prices to {pd.to_datetime(d['as_of']).max():%d %b %Y} · click any row to preview its 18M chart.")
        st.download_button("Download this list", show.to_csv(index=False).encode(), f"multibagger_{key}.csv", "text/csv", key="mb_dl")
        sel = selected_row_indices(ev, len(show))
        pick_idx = sel[0] if sel else 0
        render_screener_chart(show.iloc[pick_idx]["Stock"], context_label=f"Multibagger · {view}", key=f"mb_chart_{key}")

    _check_stock(d)
    with st.expander("How good are these patterns?"):
        st.dataframe(_evidence_table(), hide_index=True, width="stretch")
        st.markdown(
            "- Lists were formed every 1 December and held a year. Similar stocks are the 15 closest in size and volatility.\n"
            "- **Steady climber** was found on this same history, so its numbers flatter it. **Hidden margin** was fixed before testing, "
            "and passed on yearly figures only; its 200-DMA split and `2Y CFO/OP` are informational/unproven (both reversed in 2025).\n"
            "- **Needs 5Y %** is neutral as a filter — neither expensive nor cheap Steady Climbers consistently outperformed across 2020–24.\n"
            "- **Cash & WC snap** (Pattern 5C) is on Watch: flat in 2020–24 (31% vs 31%), strong in 2025 (47% vs 18%), logged forward to test cleanly in 2027.\n"
            "- 2025 was heavily inspected when finding these patterns; only the forward log starting 29 Dec 2026 (`2027`) is a clean unseen test.\n"
            "- About one pick in six fell more than 20% within the year. Weak markets hurt every pattern: only 1 in 10 of the "
            "December 2024 steady climbers rose 50%.\n"
            "- Showing several patterns at once did not improve the odds before 2025, so there is no combined score.\n"
            "- Costs, tax and stop-losses are not included. Full write-up: `analysis/multibagger_study/README.md`."
        )
    _record()
