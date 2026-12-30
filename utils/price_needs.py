"""
What must be true: the profit growth a stock's price needs, and how often companies have delivered it.

    price x (1 + return)^5 = profit per share x (1 + growth)^5 x P/E at the end     (dividends count towards the return)

One price cannot settle three unknowns, so return and end P/E are stated and can be changed; growth is solved for.
This is a reality check, not a signal: in the repo's valuation tests implied growth added almost nothing beyond P/E.
"""
from __future__ import annotations

import os
from typing import Optional

import numpy as np
import pandas as pd

from utils import fund_paths

YEARS = 5
RETURN = 0.12                 # yearly return the buyer wants
RETURN_RANGE = (0.15, 0.12, 0.10)
MIN_START_CR = 5.0            # growth from a smaller profit than this says little
MIN_PEERS = 8
SIZE_BANDS = (3, 5, 10, 30)   # "similar size" = starting profit within 1/3x to 3x, wider if that gives too few
MIN_SIZE_PEERS = 25
MARGIN_OFF = 1.3              # profit margin this far from normal is pointed out
FALLBACK_PE = 25.0


def growth_needed(pe: float, end_pe: float, want: float = RETURN, dividend: float = 0.0, years: int = YEARS) -> float:
    """Yearly profit growth that gives `want` a year if the P/E ends at `end_pe`."""
    if not all(np.isfinite(x) for x in (pe, end_pe, want)) or pe <= 0 or end_pe <= 0:
        return np.nan
    return (1 + want - dividend) * (pe / end_pe) ** (1 / years) - 1


def value_today(eps: float, growth: float, end_pe: float, want: float = RETURN, dividend: float = 0.0, years: int = YEARS) -> float:
    return eps * (1 + growth) ** years * end_pe / (1 + want - dividend) ** years


def ttm(quarterly: pd.DataFrame, field: str) -> float:
    """Sum of the last four quarters, only if they are consecutive."""
    if quarterly is None or field not in quarterly:
        return np.nan
    s = quarterly[field].dropna().sort_index().tail(4)
    return float(s.sum()) if len(s) == 4 and 250 <= (s.index[-1] - s.index[0]).days <= 300 else np.nan


def pick_pe(price: float, eps: float, mcap_cr: float, profit_cr: float) -> tuple[float, str]:
    """(P/E, note). Per-share profit is right unless it looks unadjusted for a split; then market cap / profit is used."""
    if np.isfinite(eps) and eps <= 0:
        return np.nan, ""
    a = price / eps if np.isfinite(eps) and eps > 0 else np.nan
    b = mcap_cr / profit_cr if np.isfinite(profit_cr) and profit_cr > 0 and np.isfinite(mcap_cr) else np.nan
    if not np.isfinite(a):
        return b, ""
    if not np.isfinite(b):
        return a, ""
    ratio = a / b
    if ratio > 1.25:
        return a, "Reported profit is larger than shareholders' part of it, usually because of minority owners, so per-share profit is used here."
    if ratio < 0.35 and profit_cr >= 10.0:
        return b, "Per-share profit looks out of step with the share count, so market cap divided by profit is used here."
    return a, ""


def growth_windows(annual: pd.DataFrame, years: int = YEARS) -> pd.DataFrame:
    """Every company's yearly profit growth over each `years`-long stretch: ticker, end, start_np, cagr.

    Stretches start from a profit of at least MIN_START_CR and are matched by date. Ending in a loss counts as -100%."""
    d = annual[annual["field"] == "np"].dropna(subset=["value"])[["ticker", "period", "value"]].copy()
    d["period"] = pd.to_datetime(d["period"])
    d["month"] = d["period"].dt.month
    usual = d.groupby("ticker")["month"].agg(lambda m: m.mode().iloc[-1])
    d = d[d["month"] == d["ticker"].map(usual)].drop_duplicates(["ticker", "period"], keep="last")
    d["year"] = d["period"].dt.year
    start = d[["ticker", "year", "value"]].rename(columns={"value": "start_np"})
    start["year"] += years
    w = d.merge(start, on=["ticker", "year"])
    w = w[w["start_np"] >= MIN_START_CR]
    w["cagr"] = (w["value"].clip(lower=0) / w["start_np"]) ** (1 / years) - 1
    return w[["ticker", "period", "start_np", "cagr"]].rename(columns={"period": "end"}).reset_index(drop=True)


def load_windows(root: str = ".") -> pd.DataFrame:
    p = fund_paths.resolve(fund_paths.ANNUAL, root)
    if not os.path.exists(p):
        return pd.DataFrame(columns=["ticker", "end", "start_np", "cagr"])
    return growth_windows(pd.read_csv(p, usecols=["ticker", "field", "period", "value"]))


def load_eps(root: str = ".") -> dict:
    """Profit per share over the last four consecutive quarters, by ticker. The main file wins over the extended one."""
    out: dict = {}
    for f in (fund_paths.EXT_QUARTERLY, fund_paths.QUARTERLY):
        p = fund_paths.resolve(f, root)
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p, usecols=["ticker", "field", "period", "value"])
        d = d[d["field"] == "eps"].dropna(subset=["value"])
        d["period"] = pd.to_datetime(d["period"])
        last = d.sort_values(["ticker", "period"]).groupby("ticker").tail(4)
        g = last.groupby("ticker").agg(eps=("value", "sum"), n=("value", "size"), a=("period", "min"), b=("period", "max"))
        ok = (g["n"] == 4) & (g["b"] - g["a"]).dt.days.between(250, 300)
        out.update(g.loc[ok, "eps"].to_dict())
    return out


def similar_size(w: pd.DataFrame, profit: float) -> pd.DataFrame:
    if not np.isfinite(profit) or profit <= 0:
        return w
    for k in SIZE_BANDS:
        near = w[w["start_np"].between(profit / k, profit * k)]
        if near["ticker"].nunique() >= MIN_SIZE_PEERS:
            break
    return near


def how_often(w: pd.DataFrame, need: float) -> dict:
    """Stretches, companies, and the % of stretches that grew at least `need` a year."""
    if w.empty or not np.isfinite(need):
        return dict(n=len(w), companies=w["ticker"].nunique() if len(w) else 0, pct=np.nan)
    return dict(n=len(w), companies=w["ticker"].nunique(), pct=float((w["cagr"] >= need - 1e-9).mean() * 100))


def verdict(pct: float) -> str:
    if not np.isfinite(pct):
        return "No comparison"
    return ("Ordinary" if pct >= 50 else "Demanding" if pct >= 25 else "Rare" if pct >= 10 else "Very rare")


def assess(ticker: str, price: float, mcap_cr: float, annual: pd.DataFrame, quarterly: pd.DataFrame, windows: pd.DataFrame,
           peers_pe: pd.Series, industry_of: dict, eps: float = np.nan, want: float = RETURN,
           end_pe: Optional[float] = None) -> dict:
    """Everything the card shows. `annual` / `quarterly` are the stock's own tables (dates x fields, Rs crore);
    `peers_pe` holds today's P/E of all stocks; `industry_of` maps ticker to industry; `eps` is from load_eps()."""
    profit, sales = ttm(quarterly, "np"), ttm(quarterly, "sales")
    if not np.isfinite(price) or price <= 0:
        return dict(ok=False, reason="no price")
    if not np.isfinite(profit) and not np.isfinite(eps):
        return dict(ok=False, reason="four consecutive quarters of profit are not available")
    ind = industry_of.get(ticker)
    pool = peers_pe[(peers_pe > 0) & (peers_pe < 200)].drop(ticker, errors="ignore")
    mates = pool[[industry_of.get(t) == ind for t in pool.index]] if ind else pool.iloc[:0]
    src = "industry" if len(mates) >= MIN_PEERS else "all stocks"
    use = mates if src == "industry" else pool
    q25, q50, q75 = (float(x) for x in use.quantile([0.25, 0.5, 0.75])) if len(use) else (FALLBACK_PE * 0.7, FALLBACK_PE, FALLBACK_PE * 1.4)
    pe, note = pick_pe(price, eps, mcap_cr, profit)
    out = dict(ok=True, ticker=ticker, price=price, want=want, industry=ind, pe_source=src, pe_peers_n=int(len(use)),
               industry_peers_n=int(len(mates)), pe_mid=q50, note=note,
               holdco_flag=bool(("minority" in note) or (ind == "Holding Company")),
               profit=profit, sales=sales)

    if quarterly is not None and "other_income" in quarterly and np.isfinite(profit) and profit > 0:
        oi = ttm(quarterly, "other_income")
        if np.isfinite(oi) and oi / profit >= 0.25:
            out["other_income_pct"] = float(oi / profit * 100)

    if not np.isfinite(pe):                                                     # loss-making: solve for profit, not growth
        out["end_pe"] = end_pe or q50
        out["loss"] = True
        out["profit_needed"] = mcap_cr * (1 + want) ** YEARS / out["end_pe"] if np.isfinite(mcap_cr) else np.nan
        out["margin_today_sales"] = out["profit_needed"] / sales * 100 if np.isfinite(sales) and sales > 0 else np.nan
        out["margin_doubled_sales"] = out["margin_today_sales"] / 2
        out["sales_mult_at_10pct"] = (float((out["profit_needed"] / 0.10) / sales)
                                      if np.isfinite(out["profit_needed"]) and np.isfinite(sales) and sales > 0 else np.nan)
        return out

    a = annual if annual is not None else pd.DataFrame()
    pay = a["payout"].dropna() if "payout" in a else pd.Series(dtype=float)
    dividend = float(np.clip(pay.iloc[-1], 0, 100)) / 100 / pe if len(pay) else 0.0
    end = float(end_pe) if end_pe else round(min(pe, q50), 1)                   # by default the P/E is never assumed to rise
    need = growth_needed(pe, end, want, dividend)
    base = price / pe
    size = similar_size(windows[windows["ticker"] != ticker], profit)
    mine = windows[windows["ticker"] == ticker].sort_values("end")
    same = windows[(windows["ticker"].map(industry_of) == ind) & (windows["ticker"] != ticker)] if ind else windows.iloc[:0]
    out.update(loss=False, pe=pe, eps=base, end_pe=end, dividend=dividend, need=need, own=how_often(mine, need),
               own_last=float(mine["cagr"].iloc[-1]) if len(mine) else np.nan, own_best=float(mine["cagr"].max()) if len(mine) else np.nan,
               size=how_often(size, need), same=how_often(same, need))
    out["verdict"] = verdict(out["size"]["pct"])

    if {"np", "sales"} <= set(a.columns) and np.isfinite(profit) and np.isfinite(sales) and sales > 0:
        m = (a["np"] / a["sales"].where(a["sales"] > 0)).dropna().tail(7)
        now, usual = profit / sales, float(m.median()) if len(m) >= 4 else np.nan
        if np.isfinite(usual) and usual > 0.005 and not 1 / MARGIN_OFF <= now / usual <= MARGIN_OFF:
            out["margin"] = dict(now=now * 100, usual=usual * 100, need=(1 + need) * (now / usual) ** (1 / YEARS) - 1)

    g = size["cagr"] if len(size) >= 50 else windows["cagr"]
    rows = []
    if len(g):
        gs = [float(x) for x in g.quantile([0.25, 0.5, 0.75])]
        rows.append(("Profit growth a year", [f"{x * 100:.0f}%" for x in gs], [value_today(base, x, end, want, dividend) for x in gs]))
    rows.append(("P/E in five years", [f"{x:.0f}" for x in (q25, q50, q75)], [value_today(base, need, x, want, dividend) for x in (q25, q50, q75)]))
    rows.append(("Return wanted a year", [f"{x * 100:.0f}%" for x in RETURN_RANGE], [value_today(base, need, end, x, dividend) for x in RETURN_RANGE]))
    rows.sort(key=lambda r: r[2][2] / max(r[2][0], 1e-9), reverse=True)
    out["levers"] = rows
    return out
