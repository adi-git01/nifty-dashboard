"""
Breakout / squeeze log
======================
Every fresh 52-week / all-time-high breakout and every Bollinger-squeeze release the daily engine sees,
one row per (ticker, kind, breakout date), with what was knowable that day (6-month momentum rank, Gate 1,
size tier, industry score, volume, loss-maker / absorption flags) and the return since.

Written by run_daily_signals.py after each EOD engine run (committed with data/*.csv), seeded from the
cached snapshots by `python -m utils.breakout_log --backfill`. Breakout fields exist in the snapshots
from 30 Sep 2026; squeeze releases from the first engine run that computes sq_days.

The momentum-entry rule (top-10% 6-month return + Gate 1 + a fresh breakout that held, or a squeeze
release) is the one that passed in entry_exit_study.py S5; the log keeps every breakout, momentum or
not, so the two can be compared as the log grows.
"""
from __future__ import annotations

import glob
import os
import re

import numpy as np
import pandas as pd

LOG_FILE = "data/breakout_log.csv"
COLS = ["breakout_date", "first_seen", "ticker", "name", "kind", "momentum", "mom_rank", "gate1", "size_tier",
        "ind_score", "vol_x", "anchor", "held", "loss_maker", "absorption", "signal_price", "current_price",
        "return_pct", "last_seen", "sessions_since"]
CACHE_GLOB = "data/cache/market_master_*.parquet"


def _snap_date(path: str) -> pd.Timestamp:
    m = re.search(r"(\d{4})_(\d{2})_(\d{2})", os.path.basename(path))
    return pd.Timestamp(f"{m.group(1)}-{m.group(2)}-{m.group(3)}")


def load_log() -> pd.DataFrame:
    if os.path.exists(LOG_FILE):
        try:
            d = pd.read_csv(LOG_FILE, parse_dates=["breakout_date", "first_seen", "last_seen"])
            return d.reindex(columns=COLS)
        except Exception:
            pass
    return pd.DataFrame(columns=COLS)


def _nse_session_dates() -> pd.DatetimeIndex:
    """Sorted NSE trading session dates from local parquet store (empty if unavailable)."""
    try:
        from utils import nse_prices
        raw = nse_prices.raw("stocks")
        if raw is not None and not raw.empty and "date" in raw.columns:
            return pd.DatetimeIndex(pd.to_datetime(raw["date"]).dropna().unique()).sort_values()
    except Exception:
        pass
    return pd.DatetimeIndex([])


def _shift_sessions(snap: pd.Timestamp, n: int, cal: pd.DatetimeIndex) -> pd.Timestamp:
    """Step back `n` actual NSE trading sessions from `snap`, falling back to business days."""
    n = int(n)
    snap_n = pd.Timestamp(snap).normalize()
    if len(cal):
        pos = int(cal.searchsorted(snap_n, side="right")) - 1
        if pos >= 0 and (snap_n - cal[pos]).days <= 5:
            target = max(0, pos - n)
            return pd.Timestamp(cal[target]).normalize()
    return (snap_n - pd.offsets.BDay(n)).normalize()


def _sessions_between(start_dt: pd.Timestamp, end_dt: pd.Timestamp, cal: pd.DatetimeIndex) -> int:
    """Count trading sessions elapsed from `start_dt` to `end_dt`."""
    s = pd.Timestamp(start_dt).normalize()
    e = pd.Timestamp(end_dt).normalize()
    if e <= s:
        return 0
    if len(cal) and cal[0] <= s and cal[-1] >= s:
        i0 = int(cal.searchsorted(s, side="left"))
        i1 = int(cal.searchsorted(e, side="right")) - 1
        if i1 >= i0:
            return max(0, i1 - i0)
    return max(0, len(pd.bdate_range(s, e)) - 1)


def _fill_missing_bar_stats_from_nse(df: pd.DataFrame, as_of: pd.Timestamp | None = None) -> pd.DataFrame:
    """Backfill missing vol_x (and anchor/held) for breakout/squeeze rows from local NSE OHLCV."""
    if df.empty:
        return df
    out = df.copy()
    out["vol_x"] = pd.to_numeric(out["vol_x"], errors="coerce")
    miss = out["vol_x"].isna()
    if not miss.any():
        return out
    try:
        from utils import nse_prices
        from utils.breakout_tags import clean_bars, held_since, vol_stats
        tickers = sorted(out.loc[miss, "ticker"].dropna().astype(str).unique().tolist())
        if not tickers:
            return out
        min_dt = pd.to_datetime(out.loc[miss, "breakout_date"]).min()
        max_dt = pd.Timestamp(as_of).normalize() if as_of is not None else pd.to_datetime(out.loc[miss, "last_seen"]).max()
        start = (min_dt - pd.Timedelta(days=120)).strftime("%Y-%m-%d")
        end = (max_dt + pd.Timedelta(days=2)).strftime("%Y-%m-%d")
        hist = nse_prices.history(tickers, start=start, end=end)
    except Exception:
        return out

    for idx in out.index[miss]:
        tk = str(out.at[idx, "ticker"])
        hdf = hist.get(tk)
        if hdf is None or hdf.empty:
            continue
        hdf = clean_bars(hdf)
        if hdf.empty:
            continue
        bdt = pd.Timestamp(out.at[idx, "breakout_date"]).normalize()
        hidx = pd.DatetimeIndex(pd.to_datetime(hdf.index)).normalize()
        # Find exact bar or nearest session within ±3 calendar days (handles legacy BDay drift)
        diffs = np.abs((hidx - bdt).days)
        best_pos = int(np.argmin(diffs))
        if diffs[best_pos] > 3:
            continue
        anc, vx = vol_stats(hdf, best_pos)
        if pd.notna(vx):
            out.at[idx, "vol_x"] = vx
            out.at[idx, "anchor"] = bool(anc)
            out.at[idx, "held"] = bool(held_since(hdf, best_pos))
    return out


def events_from_snapshot(df: pd.DataFrame, snap: pd.Timestamp) -> pd.DataFrame:
    """One row per fresh breakout / squeeze release visible in this snapshot."""
    from utils.breakout_tags import add_breakout_tags, add_momentum_tags
    t = add_momentum_tags(add_breakout_tags(df))
    price = pd.to_numeric(t.get("price", t.get("currentPrice")), errors="coerce")
    gate1 = t["fx_gate1"].fillna(False).astype(bool) if "fx_gate1" in t else pd.Series(False, index=t.index)
    cal = _nse_session_dates()
    rows = []
    for i, r in t.iterrows():
        base = dict(first_seen=snap, ticker=r["ticker"], name=r.get("name", ""), momentum=bool(r.mom_rank >= 90 and gate1[i]),
                    mom_rank=round(float(r.mom_rank), 1) if pd.notna(r.mom_rank) else np.nan, gate1=bool(gate1[i]),
                    size_tier=r.size_tier, ind_score=r.get("ind_score"), loss_maker=bool(r.loss_maker),
                    absorption=bool(r.absorption), signal_price=price[i], current_price=price[i], return_pct=0.0,
                    last_seen=snap, sessions_since=0)
        if r.get("bo_type", "") and pd.notna(r.get("bo_days")):
            rows.append({**base, "breakout_date": _shift_sessions(snap, int(r.bo_days), cal), "kind": f"{r.bo_type} breakout",
                         "vol_x": r.get("bo_volx"), "anchor": bool(r.get("bo_anchor", False)),
                         "held": bool(r.get("bo_held", True))})
        if pd.notna(r.get("sq_days", np.nan)):
            sq_vx = pd.to_numeric(r.get("sq_volx", np.nan), errors="coerce")
            sq_anc = r.get("sq_anchor", False)
            sq_hld = r.get("sq_held", True)
            rows.append({**base, "breakout_date": _shift_sessions(snap, int(r.sq_days), cal), "kind": "squeeze release",
                         "vol_x": float(sq_vx) if pd.notna(sq_vx) else np.nan,
                         "anchor": bool(sq_anc) if pd.notna(sq_anc) else False,
                         "held": bool(sq_hld) if pd.notna(sq_hld) else True})
    ev = pd.DataFrame(rows, columns=COLS)
    return _fill_missing_bar_stats_from_nse(ev, as_of=snap)


def update_log(df: pd.DataFrame, snap: pd.Timestamp, save: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add new events from this snapshot, refresh prices/returns & heal missing metadata of logged ones."""
    from utils.breakout_tags import add_breakout_tags, add_momentum_tags
    log = load_log()
    if "size_tier" in log.columns:
        log["size_tier"] = log["size_tier"].astype(object)
    ev = events_from_snapshot(df, snap)
    key = ["ticker", "kind", "breakout_date"]
    # a breakout seen again on later days (bo_days counts up) keeps its first sighting; ±1 business-day
    # drift between snapshots is absorbed by matching on ticker + kind within 3 days
    new = []
    for _, e in ev.iterrows():
        same = log[(log.ticker == e.ticker) & (log.kind == e.kind) &
                   ((pd.to_datetime(log.breakout_date) - e.breakout_date).abs() <= pd.Timedelta(days=5))]
        if len(same):
            j = same.index[-1]
            log.loc[j, "held"] = bool(log.loc[j, "held"]) and bool(e.held)
            if pd.isna(log.loc[j, "vol_x"]) and pd.notna(e.vol_x):
                log.loc[j, "vol_x"] = e.vol_x
                log.loc[j, "anchor"] = bool(e.anchor)
            if (pd.isna(log.loc[j, "size_tier"]) or str(log.loc[j, "size_tier"]).strip() == "") and str(e.size_tier).strip():
                log.loc[j, "size_tier"] = e.size_tier
            if pd.isna(log.loc[j, "ind_score"]) and pd.notna(e.ind_score):
                log.loc[j, "ind_score"] = e.ind_score
        else:
            new.append(e)
    new = pd.DataFrame(new, columns=COLS)
    log = pd.concat([log, new], ignore_index=True) if len(new) else log

    # Heal any previously logged rows that froze missing size_tier / ind_score / vol_x
    t_now = add_momentum_tags(add_breakout_tags(df)).drop_duplicates("ticker", keep="last").set_index("ticker")
    st_missing = log["size_tier"].isna() | log["size_tier"].astype(str).str.strip().isin(["", "nan", "None"])
    if st_missing.any() and "size_tier" in t_now.columns:
        healed_st = log.loc[st_missing, "ticker"].map(t_now["size_tier"])
        valid_st = healed_st.notna() & healed_st.astype(str).str.strip().ne("")
        log.loc[healed_st.index[valid_st], "size_tier"] = healed_st[valid_st]
    ind_missing = pd.to_numeric(log["ind_score"], errors="coerce").isna()
    if ind_missing.any() and "ind_score" in t_now.columns:
        healed_ind = pd.to_numeric(log.loc[ind_missing, "ticker"].map(t_now["ind_score"]), errors="coerce")
        log.loc[healed_ind.index[healed_ind.notna()], "ind_score"] = healed_ind[healed_ind.notna()]
    log = _fill_missing_bar_stats_from_nse(log, as_of=snap)

    # refresh current price / return for everything still in the universe
    px = pd.to_numeric(t_now.get("price", t_now.get("currentPrice")), errors="coerce")
    cur = log.ticker.map(px)
    ok = cur.notna()
    log.loc[ok, "current_price"] = cur[ok]
    try:                                   # splits / bonuses since the breakout (utils/corp_actions.py)
        from utils import corp_actions
        fac = corp_actions.factor_map(corp_actions.load(), log.ticker, pd.to_datetime(log.first_seen))
        fac.index = log.index
    except Exception:
        fac = pd.Series(1.0, index=log.index)
    log.loc[ok, "return_pct"] = (cur[ok] / (pd.to_numeric(log.loc[ok, "signal_price"]) * fac[ok]) - 1) * 100
    # Re-evaluate `held` beyond the 10-session fresh window so collapsed breakouts never stay frozen at held=True
    if "bo_low" in log.columns:
        bo_l = pd.to_numeric(log["bo_low"], errors="coerce") * fac
        broken = ok & bo_l.notna() & (cur < bo_l)
        log.loc[broken, "held"] = False
    else:
        broken = ok & (pd.to_numeric(log["return_pct"], errors="coerce") < -5.0)
        log.loc[broken, "held"] = False
    log.loc[ok, "last_seen"] = snap
    cal = _nse_session_dates()
    log["sessions_since"] = [_sessions_between(b, snap, cal) for b in pd.to_datetime(log.breakout_date)]
    log = log.sort_values(["breakout_date", "momentum", "ticker"], ascending=[False, False, True]).drop_duplicates(key)
    if save:
        os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
        log.to_csv(LOG_FILE, index=False)
    return log, new


def backfill() -> pd.DataFrame:
    """Rebuild the log from every cached snapshot that carries breakout fields, oldest first."""
    if os.path.exists(LOG_FILE):
        os.remove(LOG_FILE)
    log = load_log()
    for f in sorted(glob.glob(CACHE_GLOB)):
        df = pd.read_parquet(f)
        if "hi52_bo_days" not in df.columns:
            continue
        log, new = update_log(df, _snap_date(f))
        print(f"  {os.path.basename(f)}: +{len(new)} (log {len(log)})")
    return log


def this_week(log: pd.DataFrame, today: pd.Timestamp | None = None) -> pd.DataFrame:
    """Breakouts / squeezes dated Monday of the current week or later (all of them, no size or count limit)."""
    today = (today or pd.Timestamp.today()).normalize()
    monday = today - pd.Timedelta(days=today.weekday())   # on a weekend: the week that just ended
    d = pd.to_datetime(log.breakout_date)
    return log[(d >= monday) & (d < monday + pd.Timedelta(days=7))]


if __name__ == "__main__":
    import sys
    if "--backfill" in sys.argv:
        out = backfill()
        print(f"breakout log: {len(out)} rows, {out.ticker.nunique()} stocks -> {LOG_FILE}")
