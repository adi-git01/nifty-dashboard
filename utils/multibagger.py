"""
Multibagger screen: two patterns that passed a strict test, and four kept on watch.

Evidence, definitions and limits: analysis/multibagger_study/README.md. The thresholds below are the ones that were
tested there. Read-only: the scan is computed from the NSE price store and the fundamentals files.
"""
from __future__ import annotations

import os
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from utils import fund_paths, price_needs as PN

LATEST = "data/multibagger_latest.csv"
LOG = "data/multibagger_log.csv"
LOG_COLS = ["signal_date", "ticker", "pattern", "price", "need_cagr", "need_tier", "sessions", "return_pct", "market_pct"]
LOG_AGAIN_DAYS = 180         # the same stock and pattern is logged again only after this long
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SMOOTH_SESSIONS = 125        # about six months
SMOOTH_TOP = 0.80            # top 20% for net move / total movement
SALES_MIN = 25.0             # latest quarter's sales growth, % on a year ago
MARGIN_MIN = 1.0             # operating margin change, points on a year ago
OP_MIN = 25.0                # operating profit growth, % (two big days rule)
BIG_DAY = 0.08
BIG_DAY_MAX = 0.50           # larger moves are listing days or data errors
BIG_DAY_TURN = 4.0
BIG_DAY_WINDOW = 63
DEEP_FALL = -0.50            # fell this much from a peak within the last three years
JUMP_WINDOW = 50             # sessions searched for the busiest day
JUMP_MIN = 0.05              # that day's gain over the market
JUMP_TURN = 2.0
QUIET_INDUSTRY = 0.40        # industry's six-month return in the bottom 40%
LEADER_TOP = 0.80            # the stock's own six-month return in the top 20%
MIN_TURN_CR = 1.0            # stocks below this are left out of the rankings too
ODD_SALES = 150.0            # growth this large is usually an acquisition, a tiny base or a one-off
MAX_QUARTER_AGE = 200        # days; older results are treated as missing

HIDDEN_OP = 30.0             # last full year's operating profit growth, %
HIDDEN_MARGIN = 1.0          # with the margin inside +/- this many points
HIDDEN_ROCE = 3.0
HIDDEN_TURNS = 10.0          # sales / total assets, % change
CASH_SNAP_PREV_MAX = 0.40    # Pattern 5C: prior FY CFO/OP below this
CASH_SNAP_NOW_MIN = 0.75     # Pattern 5C: latest FY CFO/OP at or above this
CASH_SNAP_CCC_MAX = -20.0    # Pattern 5C: CCC and (debtor+inventory) days delta
CASH_SNAP_SALES_MIN = 15.0   # Pattern 5C: annual sales growth %
FINANCIALS = {"Banks", "Finance", "Insurance", "Capital Markets", "Financial Technology (Fintech)"}

MAIN = {"steady": "Steady climber", "hidden": "Hidden margin"}
WATCH = {"recovering": "Recovering star", "held_jump": "Jump that held", "quiet_leader": "Quiet-industry leader",
         "two_big_days": "Two big days", "cash_snap": "Cash & WC snap"}
PATTERNS = {**MAIN, **WATCH}
# Yearly cohorts formed on 1 December. % of picks up more than 50% a year later, and the same for the 15 stocks closest
# in size and volatility: (picks, hit, peers) for 2020-24, then for 2025. Source: analysis/multibagger_study/README.md
EVIDENCE = {"steady": ((198, 30, 23), (57, 28, 11)), "hidden": ((148, 41, 33), (34, 29, 15)),
            "recovering": ((251, 31, 27), (24, 25, 15)), "held_jump": ((358, 32, 28), (50, 32, 13)),
            "quiet_leader": ((92, 37, 32), (56, 38, 15)), "two_big_days": ((236, 31, 28), (48, 31, 16)),
            "cash_snap": ((61, 31, 31), (15, 47, 18))}
TESTS = {"t_smooth": "Smooth rise", "t_sales": "Sales growth", "t_margin": "Wider margin"}


def deepest_fall(daily: pd.Series, monthly: Optional[pd.Series] = None) -> float:
    """Largest fall from a peak in the last three years. Month-end closes fill the time before the daily store starts,
    scaled to the daily series on their first shared month so a later split cannot look like a fall."""
    start = daily.index[-1] - pd.DateOffset(years=3)
    c = daily[daily.index >= start]
    if monthly is not None and len(monthly):
        day = daily.groupby(daily.index.to_period("M")).last()
        mon = monthly.groupby(monthly.index.to_period("M")).last()
        both = day.index[1:].intersection(mon.index)
        if len(both) and mon[both[0]] > 0:
            old = mon[(mon.index < day.index[0]) & (mon.index >= start.to_period("M"))] * day[both[0]] / mon[both[0]]
            c = pd.concat([pd.Series(old.values, index=old.index.to_timestamp()), c])
    return float((c / c.cummax() - 1).min())


def price_features(bars: Dict[str, pd.DataFrame], monthly: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """One row per ticker from adjusted daily bars (Close, Volume). Too-short histories get NaN, never a pass."""
    out = {}
    months = {t: g.set_index("date")["close"].sort_index() for t, g in monthly.groupby("ticker")} if monthly is not None else {}
    market = pd.DataFrame({t: np.log(g["Close"].where(g["Close"] > 0)).diff().tail(JUMP_WINDOW + 10)
                           for t, g in bars.items() if len(g)}).median(axis=1)
    last = max((g.index.max() for g in bars.values() if len(g)), default=pd.NaT)
    for t, g in bars.items():
        c = g["Close"].astype(float)
        c = c[c > 0]
        if len(c) < 22 or (last - c.index[-1]).days > 10:       # suspended or delisted
            continue
        turn = c * g["Volume"].reindex(c.index).astype(float) / 1e7
        r = np.log(c).diff()
        row = {"close": c.iloc[-1], "as_of": c.index[-1], "turn_cr": turn.tail(63).median()}
        if len(c) > SMOOTH_SESSIONS:
            w = r.tail(SMOOTH_SESSIONS).clip(-0.3, 0.3)
            move = w.abs().sum()
            net = np.log(c.iloc[-1] / c.iloc[-(SMOOTH_SESSIONS + 1)])
            row["ret_6m"] = np.expm1(net) * 100
            row["smooth"] = net / move if move > 0 else np.nan
        if len(c) >= 200:
            row["vs_200d"] = (c.iloc[-1] / c.tail(200).mean() - 1) * 100
        row["off_high"] = (c.iloc[-1] / c.tail(252).max() - 1) * 100
        usual = turn.rolling(63, min_periods=40).median().shift(1)
        chg = np.expm1(r)
        big = (chg >= BIG_DAY) & (chg < BIG_DAY_MAX) & (turn >= BIG_DAY_TURN * usual)
        recent = big.tail(BIG_DAY_WINDOW)
        row["big_days"] = int(recent.sum()) if usual.tail(BIG_DAY_WINDOW).notna().any() else np.nan
        hits = recent[recent].index
        row["big_held"] = bool(c.iloc[-1] >= c.loc[hits[-1]]) if len(hits) else False
        times = (turn / usual).tail(JUMP_WINDOW)
        if times.notna().any() and times.max() >= JUMP_TURN:
            day = times.idxmax()
            row["jump_date"], row["jump"] = day, np.expm1(r[day] - market.get(day, 0.0)) * 100
            row["jump_held"] = bool(r[day] - market.get(day, 0.0) > JUMP_MIN and c.iloc[-1] >= c[day])
        row["deep_fall"] = deepest_fall(c, months.get(t)) * 100
        out[t] = row
    cols = ["close", "as_of", "turn_cr", "ret_6m", "smooth", "vs_200d", "off_high", "big_days", "big_held",
            "jump_date", "jump", "jump_held", "deep_fall"]
    return pd.DataFrame.from_dict(out, orient="index").reindex(columns=cols)


def _wide(long: pd.DataFrame, field: str) -> pd.DataFrame:
    d = long[long["field"] == field]
    return d.pivot_table(index="period", columns="ticker", values="value", aggfunc="last").sort_index()


def _latest_change(a: pd.DataFrame, field: str, as_of: pd.Timestamp):
    """(latest value, change on the year before) per ticker, only between year-ends about twelve months apart."""
    x = a[(a["field"] == field) & a["value"].notna()].sort_values(["ticker", "period"])
    g = x.groupby("ticker")
    gap = (x["period"] - g["period"].shift(1)).dt.days
    x = x.assign(chg=(x["value"] - g["value"].shift(1)).where(gap.between(330, 400)))
    x = x[x["chg"].notna() & ((as_of - x["period"]).dt.days <= 640)].drop_duplicates("ticker", keep="last").set_index("ticker")
    return x["value"], x["chg"]


def _latest_year(a: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    """Last full year against the year before: operating profit %, margin (points), sales / total assets %,
    sales growth %, cash conversion (CFO/OP 1Y, prior, 2Y), and working-capital snaps (CCC, debtor+inventory days)."""
    flds = ["sales", "op", "total_liab", "cfo", "ccc_days", "debtor_days", "inventory_days"]
    w = a[a["field"].isin(flds)].pivot_table(
        index=["ticker", "period"], columns="field", values="value", aggfunc="last").reset_index()
    w = w.reindex(columns=["ticker", "period", *flds]).sort_values(["ticker", "period"])
    was = w.groupby("ticker")[["period", *flds]].shift(1)
    gap_ok = (w["period"] - was["period"]).dt.days.between(330, 400)
    ok = gap_ok & (was["sales"] > 0) & (w["sales"] > 0)
    w["sales_year"] = (w["sales"] / was["sales"].where(was["sales"] > 0) - 1) * 100
    w["op_g"] = (w["op"] / was["op"].where(was["op"] > 0) - 1) * 100
    w["margin"] = (w["op"] / w["sales"] - was["op"] / was["sales"]) * 100
    w["turns"] = ((w["sales"] / w["total_liab"].where(w["total_liab"] > 0))
                  / (was["sales"] / was["total_liab"].where(was["total_liab"] > 0)) - 1) * 100
    w[["sales_year", "op_g", "margin", "turns"]] = w[["sales_year", "op_g", "margin", "turns"]].where(ok)
    w["cfo_op_1y"] = w["cfo"] / w["op"].where(w["op"] > 0)
    w["cfo_op_prev"] = (was["cfo"] / was["op"].where(was["op"] > 0)).where(gap_ok)
    sum_op = w["op"] + was["op"]
    w["cfo_op_2y"] = ((w["cfo"] + was["cfo"]) / sum_op.where(sum_op > 0)).where(gap_ok).fillna(w["cfo_op_1y"])
    w["ccc_chg"] = (w["ccc_days"] - was["ccc_days"]).where(gap_ok)
    w["deb_inv_chg"] = ((w["debtor_days"] + w["inventory_days"]) - (was["debtor_days"] + was["inventory_days"])).where(gap_ok)
    w = w.drop(columns="op").rename(columns={"op_g": "op"}).drop_duplicates("ticker", keep="last").set_index("ticker")
    return w[(as_of - w["period"]).dt.days <= 640]


def quiet_scores(ret_6m: pd.Series, industry: pd.Series) -> pd.Series:
    """How the OTHER stocks in each industry have done against the market, shrunk towards zero for small industries."""
    x = np.log1p(ret_6m / 100)
    x = x - x.median()
    ind = industry.where(industry.notna())
    g = x.groupby(ind)
    return (g.transform("sum") - x.fillna(0)) / (x.groupby(ind).transform("size") - 1 + 3)


def result_features(quarterly: pd.DataFrame, annual: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    """Latest quarter against the quarter a year earlier (matched by date, not position), and the change in ROCE."""
    q = quarterly.copy()
    q["period"] = pd.to_datetime(q["period"], errors="coerce")
    q = q[q["period"].notna() & (q["period"] <= as_of) & q["period"].dt.month.isin([3, 6, 9, 12])]
    S, O, E, N = _wide(q, "sales"), _wide(q, "op"), _wide(q, "eps"), _wide(q, "np")
    none = pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    out = {}
    for t in S.columns:
        s = S[t].dropna()
        if s.empty or (as_of - s.index[-1]).days > MAX_QUARTER_AGE:
            continue
        end = s.index[-1]
        row = {"quarter": end}
        gap = (end - s.index).days
        prior = s[(gap >= 320) & (gap <= 410)]
        o = O[t].dropna() if t in O else none
        if len(prior) and prior.iloc[-1] > 0:
            p = prior.index[-1]
            row["sales_yoy"] = (s.iloc[-1] / prior.iloc[-1] - 1) * 100
            if end in o.index and p in o.index:
                now, was = float(o[end]), float(o[p])
                if s.iloc[-1] > 0:
                    row["margin"] = now / s.iloc[-1] * 100
                    row["margin_chg"] = row["margin"] - was / prior.iloc[-1] * 100
                if was > 0:
                    row["op_yoy"] = (now / was - 1) * 100
                row["op_from_loss"] = bool(was <= 0 < now)
        e = E[t].dropna() if t in E else none
        e = e[e.index <= end].tail(4)
        if len(e) == 4 and e.index[-1] == end and (e.index[-1] - e.index[0]).days <= 300:
            row["eps_ttm"] = float(e.sum())
        np_s = N[t].dropna() if t in N else none
        np_s = np_s[np_s.index <= end].tail(4)
        if len(np_s) == 4 and np_s.index[-1] == end and (np_s.index[-1] - np_s.index[0]).days <= 300:
            row["np_ttm"] = float(np_s.sum())
        out[t] = row
    d = pd.DataFrame.from_dict(out, orient="index").reindex(
        columns=["quarter", "sales_yoy", "margin", "margin_chg", "op_yoy", "op_from_loss", "eps_ttm", "np_ttm"])
    a = annual.copy()
    a["period"] = pd.to_datetime(a["period"], errors="coerce")
    a = a[a["period"].notna() & (a["period"] <= as_of) & a["period"].dt.month.isin([3, 6, 9, 12])]
    if len(a):
        a = a.assign(_m=a["period"].dt.month)
        base = a[a["field"].isin(["sales", "op"])]
        if base.empty:
            base = a
        usual = base.groupby("ticker")["_m"].agg(lambda m: m.mode().iloc[-1])
        missing_t = set(a["ticker"]) - set(usual.index)
        if missing_t:
            usual_fb = a[a["ticker"].isin(missing_t)].groupby("ticker")["_m"].agg(lambda m: m.mode().iloc[-1])
            usual = pd.concat([usual, usual_fb])
        a = a[a["_m"] == a["ticker"].map(usual)].drop(columns="_m")
    d["roce"], d["roce_chg"] = (x.reindex(d.index) for x in _latest_change(a, "roce", as_of))
    y = _latest_year(a, as_of).reindex(d.index)
    d["year"], d["op_year"], d["margin_year"], d["turns_year"] = y["period"], y["op"], y["margin"], y["turns"]
    for col in ("sales_year", "cfo_op_1y", "cfo_op_prev", "cfo_op_2y", "ccc_chg", "deb_inv_chg"):
        d[col] = y[col] if col in y else np.nan
    return d


def screen(prices: pd.DataFrame, results: pd.DataFrame, info: Optional[pd.DataFrame] = None,
           windows: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Join the inputs, rank smoothness and six-month return across tradable stocks, and apply all rules."""
    d = prices.join(results, how="inner")
    d = d[d["turn_cr"] >= MIN_TURN_CR].copy()
    if info is not None and len(info):
        d = d.join(info, how="left")
    for c in ("name", "industry", "mcap_cr", "surveillance"):
        if c not in d:
            d[c] = np.nan
    for c in ("np_ttm", "sales_year", "cfo_op_1y", "cfo_op_prev", "cfo_op_2y", "ccc_chg", "deb_inv_chg"):
        if c not in d:
            d[c] = np.nan
    d["smooth_rank"] = d["smooth"].rank(pct=True)
    d["mom_rank"] = d["ret_6m"].rank(pct=True)
    d["quiet_rank"] = quiet_scores(d["ret_6m"], d["industry"]).rank(pct=True)
    d["t_smooth"] = (d["smooth_rank"] > SMOOTH_TOP) & (d["smooth"] > 0)
    d["t_sales"] = d["sales_yoy"] > SALES_MIN
    d["t_margin"] = d["margin_chg"] > MARGIN_MIN
    growth = d["t_sales"] & d["t_margin"]
    profit = (d["op_yoy"] > OP_MIN) | d["op_from_loss"].eq(True)
    d["steady"] = d["t_smooth"] & growth
    d["recovering"] = (d["deep_fall"] < DEEP_FALL * 100) & (d["vs_200d"] > 0) & growth
    d["hidden"] = ((d["op_year"] >= HIDDEN_OP) & (d["margin_year"].abs() <= HIDDEN_MARGIN)
                   & ((d["roce_chg"] >= HIDDEN_ROCE) | (d["turns_year"] >= HIDDEN_TURNS))
                   & ~d["industry"].isin(FINANCIALS))
    d["held_jump"] = d["jump_held"].eq(True) & profit
    d["quiet_leader"] = (d["quiet_rank"] < QUIET_INDUSTRY) & (d["mom_rank"] > LEADER_TOP) & profit
    d["two_big_days"] = (d["big_days"] >= 2) & profit
    d["cash_snap"] = ((d["cfo_op_prev"] < CASH_SNAP_PREV_MAX) & (d["cfo_op_1y"] >= CASH_SNAP_NOW_MIN)
                      & (d["ccc_chg"] <= CASH_SNAP_CCC_MAX) & (d["deb_inv_chg"] <= CASH_SNAP_CCC_MAX)
                      & (d["sales_year"] >= CASH_SNAP_SALES_MIN)
                      & ~d["industry"].isin(FINANCIALS)).fillna(False)
    d["patterns"] = d[list(PATTERNS)].sum(axis=1).astype(int)
    d["which"] = [", ".join(PATTERNS[k] for k in PATTERNS if r[k]) for r in d[list(PATTERNS)].to_dict("records")]
    d["steps"] = d[list(TESTS)].sum(axis=1).astype(int)
    d["missing"] = [", ".join(TESTS[k] for k in TESTS if not r[k]) for r in d[list(TESTS)].to_dict("records")]

    close_s = pd.to_numeric(d["close"], errors="coerce")
    eps_s = pd.to_numeric(d["eps_ttm"], errors="coerce")
    mcap_s = pd.to_numeric(d["mcap_cr"], errors="coerce")
    np_s = pd.to_numeric(d["np_ttm"], errors="coerce")
    d["pe"] = [PN.pick_pe(float(c), float(e), float(m), float(n))[0]
               for c, e, m, n in zip(close_s, eps_s, mcap_s, np_s)]

    valid_pe = d["pe"][(d["pe"] > 0) & (d["pe"] < 200)]
    mkt_med = float(valid_pe.median()) if len(valid_pe) else PN.FALLBACK_PE
    ind_groups = ({ind: g for ind, g in valid_pe.groupby(d.loc[valid_pe.index, "industry"])}
                  if len(valid_pe) and d["industry"].notna().any() else {})
    peer_meds = []
    for t, ind in zip(d.index, d["industry"]):
        g = ind_groups.get(ind) if pd.notna(ind) else None
        if g is not None:
            mates = g.drop(t, errors="ignore")
            if len(mates) >= PN.MIN_PEERS:
                peer_meds.append(float(mates.median()))
                continue
        peer_meds.append(mkt_med)
    peer_med_s = pd.Series(peer_meds, index=d.index, dtype=float)
    end_pe_s = np.minimum(d["pe"], peer_med_s).where(d["pe"] > 0)
    d["need_cagr"] = [PN.growth_needed(float(pe), float(ep)) * 100
                      if (pd.notna(pe) and pd.notna(ep) and pe > 0 and ep > 0) else np.nan
                      for pe, ep in zip(d["pe"], end_pe_s)]
    has_win = windows is not None and len(windows) > 0
    tiers = []
    for t, nc, np_v in zip(d.index, d["need_cagr"], np_s):
        if pd.isna(nc):
            tiers.append("Loss" if (pd.notna(np_v) and np_v <= 0) else "")
        elif has_win and pd.notna(np_v) and np_v > 0:
            near = PN.similar_size(windows[windows["ticker"] != t], float(np_v))
            tiers.append(PN.verdict(PN.how_often(near, float(nc) / 100)["pct"]))
        else:
            tiers.append("Ordinary" if nc <= 12 else "Demanding" if nc <= 20 else "Rare" if nc <= 30 else "Very rare")
    d["need_tier"] = tiers
    d["odd_sales"] = d["sales_yoy"] > ODD_SALES
    return d.sort_values(["steady", "hidden", "smooth_rank"], ascending=False)


def _read_long(path: str, root: str, fields) -> pd.DataFrame:
    p = fund_paths.resolve(path, root)
    if not os.path.exists(p):
        return pd.DataFrame(columns=["ticker", "field", "period", "value"])
    d = pd.read_csv(p, usecols=["ticker", "field", "period", "value"])
    return d[d["field"].isin(fields)]


def _with_extra(core: str, extra: str, root: str, fields) -> pd.DataFrame:
    """The main file wins; the extended file only adds stocks the main one does not have."""
    a, b = _read_long(core, root, fields), _read_long(extra, root, fields)
    return pd.concat([a, b[~b["ticker"].isin(set(a["ticker"]))]], ignore_index=True)


def _info(root: str) -> pd.DataFrame:
    parts = []
    for f in ("data/liquid_universe.csv", "data/extended_universe.csv", "data/nifty1000_list.csv"):
        p = os.path.join(root, f)
        if os.path.exists(p):
            parts.append(pd.read_csv(p).rename(columns={"Company_Name": "name", "Sub_Industry": "industry"}))
    if not parts:
        return pd.DataFrame()
    d = pd.concat(parts, ignore_index=True)
    return d.reindex(columns=["Ticker", "name", "industry", "mcap_cr", "surveillance"]).groupby("Ticker").first()


def _market_caps(annual: pd.DataFrame, close: pd.Series) -> pd.Series:
    """Screener's market cap moved to today's price; left alone if the two prices are too far apart (a split)."""
    x = annual[annual["field"].isin(["mcap_cr", "price_scr"])].copy()
    x["period"] = pd.to_datetime(x["period"], errors="coerce")
    w = x.sort_values("period").pivot_table(index="ticker", columns="field", values="value", aggfunc="last")
    if "mcap_cr" not in w:
        return pd.Series(dtype=float)
    k = close.reindex(w.index) / w["price_scr"] if "price_scr" in w else pd.Series(1.0, index=w.index)
    return w["mcap_cr"] * k.where(k.between(0.6, 1.6), 1.0)


def _bars(root: str, tickers) -> Dict[str, pd.DataFrame]:
    from utils import nse_prices
    return nse_prices.history(sorted(set(tickers)), start=pd.Timestamp(nse_prices.last_date()) - pd.DateOffset(years=3))


def scan(root: str = ROOT, bars: Optional[Dict[str, pd.DataFrame]] = None) -> pd.DataFrame:
    """The whole screen on the newest session in the NSE store."""
    from utils import nse_prices
    q = _with_extra(fund_paths.QUARTERLY, fund_paths.EXT_QUARTERLY, root, ["sales", "op", "eps", "np"])
    a = _with_extra(fund_paths.ANNUAL, fund_paths.EXT_ANNUAL, root,
                    ["roce", "sales", "op", "total_liab", "cfo", "ccc_days", "debtor_days", "inventory_days", "mcap_cr", "price_scr"])
    last = nse_prices.last_date()
    if q.empty or last is None:
        return pd.DataFrame()
    bars = _bars(root, q["ticker"]) if bars is None else bars
    if not bars:
        return pd.DataFrame()
    m = fund_paths.resolve(fund_paths.MONTHLY, root)
    monthly = pd.read_csv(m, parse_dates=["date"]).dropna(subset=["close"]) if os.path.exists(m) else None
    p = price_features(bars, monthly)
    info = _info(root)
    caps = _market_caps(a, p["close"])
    info = info.reindex(info.index.union(caps.index))
    info["mcap_cr"] = caps.reindex(info.index).fillna(pd.to_numeric(info.get("mcap_cr"), errors="coerce"))
    windows = PN.load_windows(root)
    return screen(p, result_features(q, a, pd.Timestamp(last)), info, windows=windows)


def grade(log: pd.DataFrame, bars: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return of every logged stock from its signal-day close to the newest close, next to the median stock's."""
    if log.empty:
        return log
    P = pd.DataFrame({t: g["Close"] for t, g in bars.items() if len(g)}).sort_index().ffill(limit=10)
    log = log.copy()
    for day, g in log.groupby("signal_date"):
        i = P.index.searchsorted(pd.Timestamp(day), side="right") - 1
        if i < 0:
            continue
        ret = (P.iloc[-1] / P.iloc[i] - 1) * 100
        log.loc[g.index, "return_pct"] = ret.reindex(g["ticker"]).round(2).values
        log.loc[g.index, "market_pct"] = round(float(ret.median()), 2)
        log.loc[g.index, "sessions"] = len(P) - 1 - i
    return log


def new_signals(d: pd.DataFrame, log: pd.DataFrame, day: str) -> pd.DataFrame:
    """Patterns showing today that were not logged for the same stock in the last LOG_AGAIN_DAYS."""
    since = pd.Timestamp(day) - pd.Timedelta(days=LOG_AGAIN_DAYS)
    seen = set(zip(*[log.loc[pd.to_datetime(log["signal_date"]) > since, c] for c in ("ticker", "pattern")])) if len(log) else set()
    has_nc = "need_cagr" in d.columns
    has_nt = "need_tier" in d.columns
    rows = []
    for k in PATTERNS:
        for t in d.index[d[k]]:
            if (t, k) in seen:
                continue
            nc = d.at[t, "need_cagr"] if has_nc else np.nan
            nt = d.at[t, "need_tier"] if has_nt else ""
            rows.append({
                "signal_date": day,
                "ticker": t,
                "pattern": k,
                "price": round(float(d.at[t, "close"]), 2),
                "need_cagr": round(float(nc), 1) if pd.notna(nc) and np.isfinite(nc) else np.nan,
                "need_tier": str(nt) if pd.notna(nt) else "",
            })
    return pd.DataFrame(rows, columns=LOG_COLS)


def update_log(root: str = ROOT) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Nightly: save today's screen, log new names, and re-grade the old ones. Returns (screen, new names)."""
    q = _with_extra(fund_paths.QUARTERLY, fund_paths.EXT_QUARTERLY, root, ["sales"])
    path = os.path.join(root, LOG)
    log = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame(columns=LOG_COLS)
    log = log.reindex(columns=LOG_COLS)
    bars = _bars(root, set(q["ticker"]) | set(log["ticker"].dropna()))
    d = scan(root, bars)
    if d.empty:
        raise RuntimeError("multibagger screen came back empty; nothing written")
    day = f"{d['as_of'].max():%Y-%m-%d}"
    # Backfill need_cagr/need_tier for existing rows from the same signal_date if missing
    if len(log) and "need_cagr" in d.columns and "need_tier" in d.columns:
        same_day = log["signal_date"].astype(str) == day
        if same_day.any():
            nc_map = d["need_cagr"].map(lambda v: round(float(v), 1) if pd.notna(v) and np.isfinite(v) else np.nan)
            nt_map = d["need_tier"].fillna("").astype(str)
            miss_nc = same_day & log["need_cagr"].isna()
            miss_nt = same_day & (log["need_tier"].isna() | (log["need_tier"].astype(str) == ""))
            log.loc[miss_nc, "need_cagr"] = log.loc[miss_nc, "ticker"].map(nc_map)
            log.loc[miss_nt, "need_tier"] = log.loc[miss_nt, "ticker"].map(nt_map)
    new = new_signals(d, log, day)
    log = grade(pd.concat([log, new], ignore_index=True) if len(log) else new, bars)
    log.to_csv(path, index=False)
    d.round({c: 3 if c.startswith(("smooth", "mom", "quiet")) else 2 for c in d.select_dtypes("number")}).rename_axis("ticker").to_csv(os.path.join(root, LATEST))
    return d, new


def load_latest(root: str = ROOT) -> pd.DataFrame:
    """The saved nightly screen, or an empty frame if there is none."""
    path = os.path.join(root, LATEST)
    if not os.path.exists(path):
        return pd.DataFrame()
    d = pd.read_csv(path, parse_dates=["as_of", "quarter", "year", "jump_date"], index_col="ticker")
    d["which"], d["missing"] = d["which"].fillna(""), d["missing"].fillna("")
    if "need_tier" in d:
        d["need_tier"] = d["need_tier"].fillna("")
    return d
