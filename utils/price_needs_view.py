"""Stock Report -> "What must be true" card. Read-only."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import streamlit as st

from utils import fund_paths, price_needs as PN


@st.cache_data(show_spinner=False)
def _windows(path: str, mtime: float) -> pd.DataFrame:
    return PN.load_windows()


@st.cache_data(show_spinner=False)
def _eps(stamp: tuple) -> dict:
    return PN.load_eps()


def _pct(x: float, sign: bool = False) -> str:
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:{'+' if sign else ''}.0f}%"


def render(ticker: str, R: dict, df: pd.DataFrame) -> None:
    from utils.nifty1000_list import SUB_INDUSTRY_MAP
    st.markdown("#### 🎯 What must be true at this price")
    path = fund_paths.resolve(fund_paths.ANNUAL)
    w = _windows(path, os.path.getmtime(path) if os.path.exists(path) else 0.0)
    pes = pd.to_numeric(df.drop_duplicates("ticker").set_index("ticker")["pe"], errors="coerce") if "pe" in df else pd.Series(dtype=float)
    mcap = float(R["mcap"]) / 1e7 if pd.notna(R.get("mcap")) else np.nan
    q_files = [fund_paths.resolve(f) for f in (fund_paths.QUARTERLY, fund_paths.EXT_QUARTERLY)]
    eps = _eps(tuple(os.path.getmtime(f) if os.path.exists(f) else 0.0 for f in q_files)).get(ticker, np.nan)
    args = (ticker, float(R["price"]), mcap, R["annual"], R["quarterly"], w, pes, SUB_INDUSTRY_MAP, eps)
    d = PN.assess(*args)
    if not d["ok"]:
        st.info(f"Not available for this stock: {d['reason']}.")
        return

    c1, c2, c3 = st.columns([1, 1, 2])
    want = c1.number_input("Return you want, % a year", 5.0, 30.0, PN.RETURN * 100, 1.0, key=f"pn_r_{ticker}")
    end = c2.number_input("P/E in five years", 3.0, 200.0, float(np.clip(round(d["end_pe"], 1), 3, 200)), 1.0, key=f"pn_pe_{ticker}",
                          help="Starts at today's P/E or the middle P/E of its industry, whichever is lower.")
    where = f"{d['industry']} stocks" if d["pe_source"] == "industry" else "all stocks"
    _peer_note = f"The middle P/E for {where} today is {d['pe_mid']:.0f} (n = {d['pe_peers_n']})."
    if d["pe_source"] == "all stocks" and d.get("industry"):
        _peer_note += f" ({d['industry']} had only {d['industry_peers_n']} peers, so all-stocks median is used.)"
    c3.caption(_peer_note + " "
               "One price fits many futures, so these two are your choice and profit growth is what is left to solve.")
    d = PN.assess(*args, want=want / 100, end_pe=end)

    if d["loss"]:
        _msg = (f"**The company is losing money.** To earn you {want:.0f}% a year it must make about "
                f"**₹{d['profit_needed']:,.0f} cr** of profit in five years." if np.isfinite(d["profit_needed"]) else
                "**The company is losing money**, and its market cap is not available to work out the profit it needs.")
        if np.isfinite(d.get("sales_mult_at_10pct", np.nan)):
            _msg += f" At a 10% net margin, that requires **{d['sales_mult_at_10pct']:.1f}× today's sales** (₹{d['profit_needed'] / 0.10:,.0f} cr)."
        st.markdown(_msg)
        if np.isfinite(d["margin_today_sales"]):
            st.markdown(f"That is a net margin of {d['margin_today_sales']:.0f}% on today's sales of ₹{d['sales']:,.0f} cr, "
                        f"or {d['margin_doubled_sales']:.0f}% if sales double.")
        return

    own, size, same = d["own"], d["size"], d["same"]
    m = st.columns(4)
    m[0].metric("Profit growth needed", f"{_pct(d['need'])} a year", d["verdict"], delta_color="off",
                help="Every year for five years. Ordinary: at least half of similar-sized companies managed it. "
                     "Demanding: 25-50%. Rare: 10-25%. Very rare: under 10%.")
    m[1].metric("Similar-sized companies that did it", "—" if not np.isfinite(size["pct"]) else f"{size['pct']:.0f}%",
                f"{size['companies']} companies", delta_color="off")
    m[2].metric("Same industry", "—" if same["companies"] < 5 else f"{same['pct']:.0f}%", f"{same['companies']} companies", delta_color="off")
    m[3].metric("This company's own 5-year stretches", f"{round(own['pct'] * own['n'] / 100)} of {own['n']}" if own["n"] else "No record",
                f"Latest {_pct(d['own_last'], True)}, best {_pct(d['own_best'], True)} a year" if own["n"] else None, delta_color="off")

    st.markdown(f"At ₹{d['price']:,.1f} the P/E is {d['pe']:.0f}. To earn {want:.0f}% a year with the P/E ending at {end:.0f}, "
                f"profit per share must grow **{_pct(d['need'])} a year for five years**, from ₹{d['eps']:,.1f} to "
                f"₹{d['eps'] * (1 + d['need']) ** PN.YEARS:,.1f}.")
    if d.get("margin"):
        x = d["margin"]
        st.warning(f"Profit is {'above' if x['now'] > x['usual'] else 'below'} its usual level: a net margin of {x['now']:.1f}% against "
                   f"{x['usual']:.1f}% in a typical year. Starting from the usual margin, the growth needed is {_pct(x['need'])} a year.")
    if d.get("other_income_pct"):
        st.warning(f"Other income is {d['other_income_pct']:.0f}% of TTM net profit — headline P/E and required growth may be flattered by non-operating income.")
    if d.get("holdco_flag"):
        st.info("Holding-company / minority-interest structure detected — per-share EPS is used here, but subsidiary SOTP & holding-company discount matter more than consolidated P/E.")
    if d["note"]:
        st.caption(d["note"])

    top = d["levers"][0]
    st.markdown(f"**What matters most here: {top[0].lower()}.** Each row changes one input and keeps the others as set above.")
    st.dataframe(pd.DataFrame([{"Input": n, **{h: f"{s} → ₹{v:,.0f}" for h, s, v in zip(("Low", "Middle", "High"), lab, val)}}
                               for n, lab, val in d["levers"]]), hide_index=True, width="stretch")
    st.caption(
        f"₹ figures are what the share would be worth today. Growth: lower quarter, middle and upper quarter of similar-sized companies. "
        f"P/E: the same for {where}. Return: 15%, 12% and 10%. · Record: total profit over every five-year stretch since 2015, "
        "in companies still listed, so the real odds are somewhat lower; it ignores new shares issued, which lower profit per share. "
        "· Reality check, not a hard buy/reject filter (neither expensive nor cheap Steady Climbers consistently beat the other across 2020–24). "
        "Valuation v6.2 above solves a 10Y cash-flow DCF with ROIC fade; this card solves flat 5Y P/E math "
        "(so stocks at/below peer median P/E simply show your return target minus dividend yield — cross-check cheap readings against Model A & cash-flow flags).")
