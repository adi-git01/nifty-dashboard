"""
Daily Signal Logger
====================
Runs after trading_engine.py in the GitHub Actions pipeline.
Uses the parquet cache (already written today) to fire:
  1. Earnings Shock signals  → data/earnings_shock_log.csv
  2. Turnaround Catalyst signals → data/tc_log.csv
  3. RS Divergence signals   → data/rs_divergence_log.csv

No per-stock OHLCV download — works from cached market snapshots. RS divergence
needs one ^NSEI call for the index's return on the snapshot's bar date, because
the snapshot stores each stock's day change but not the index's.

Before this logger wrote it, the RS divergence log was only ever appended by the
dashboard, whose filesystem is ephemeral and never committed — so the file in
git was seeded once on 2026-05-19 and never changed.
"""

import argparse
import os
import re
import sys
import glob
import pandas as pd
from datetime import datetime

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.advanced_scanners import (
    find_turnaround_catalysts, save_turnaround_catalyst_signals,
    find_earnings_shocks_from_cache, save_earnings_shock_signals,
    find_rs_divergence, save_rs_divergence_signals,
    TC_LOG_FILE, TC_LOG_COLS,
    SHOCK_LOG_FILE, SHOCK_LOG_COLS,
    RS_LOG_FILE, RS_LOG_COLS,
    refresh_signal_log_prices, is_duplicate_snapshot,
)

CACHE_DIR = "data/cache"


def load_latest_parquets():
    """Return (today_df, prev_scores_map, prev_rs21_map)."""
    files = sorted(glob.glob(os.path.join(CACHE_DIR, "market_master_*.parquet")))
    if not files:
        print("❌ No parquet cache files found. Run trading_engine.py first.")
        return None, {}, {}

    today_df = pd.read_parquet(files[-1])
    print(f"  Today:     {os.path.basename(files[-1])}  ({len(today_df)} stocks)")

    prev_scores_map = {}
    prev_rs21_map   = {}
    if len(files) >= 2:
        prev_df = pd.read_parquet(files[-2])
        print(f"  Yesterday: {os.path.basename(files[-2])}  ({len(prev_df)} stocks)")
        prev_scores_map = prev_df.set_index("ticker")["trend_score"].dropna().to_dict()
        rs21_col = "rs_1m" if "rs_1m" in prev_df.columns else "return_1m"
        if rs21_col in prev_df.columns:
            prev_rs21_map = prev_df.set_index("ticker")[rs21_col].dropna().to_dict()

    # Normalise return_1m column name in today_df
    if "rs_1m" in today_df.columns and "return_1m" not in today_df.columns:
        today_df["return_1m"] = today_df["rs_1m"]

    return today_df, prev_scores_map, prev_rs21_map


def snapshot_date():
    """Bar date of the newest master snapshot, parsed from its filename."""
    files = sorted(glob.glob(os.path.join(CACHE_DIR, "market_master_*.parquet")))
    if not files:
        return None
    m = re.search(r"(\d{4})_(\d{2})_(\d{2})", os.path.basename(files[-1]))
    return pd.Timestamp(f"{m.group(1)}-{m.group(2)}-{m.group(3)}") if m else None


def nifty_bars_from_snapshot(df, bar_date):
    """Two-row Nifty frame from the snapshot's own stamp (same download as the stock prices)."""
    if df is None or not {"nifty_close", "nifty_prev_close", "bar_date"} <= set(df.columns):
        return None
    c, p = pd.to_numeric(df["nifty_close"], errors="coerce").dropna(), pd.to_numeric(df["nifty_prev_close"], errors="coerce").dropna()
    if c.empty or p.empty:
        return None
    return pd.DataFrame({"Close": [float(p.iloc[0]), float(c.iloc[0])]},
                        index=[bar_date - pd.Timedelta(days=1), bar_date])


def nifty_bars_for(bar_date):
    """
    Two-row Nifty frame ending ON bar_date, or (None, reason).

    find_rs_divergence compares each stock's day change with the index's day
    change, so both must be for the same session. If Yahoo has not published
    the index bar for the snapshot's date, or has published a later one only,
    returning the latest two bars would pair a stock's move on one day with the
    index's move on another. Refuse instead: a skipped day is silent, a
    mismatched day writes false signals into a permanent log.
    """
    from utils.yf_safe import safe_history
    try:
        nifty = safe_history("^NSEI", period="1mo")
    except Exception as e:
        return None, f"index fetch raised {e}"
    if nifty is None or nifty.empty:
        return None, "index fetch returned nothing"
    if nifty.index.tz is not None:
        nifty.index = nifty.index.tz_localize(None)
    nifty.index = nifty.index.normalize()
    nifty = nifty[~nifty.index.duplicated(keep="last")]
    upto = nifty.loc[:bar_date]
    if upto.empty or upto.index[-1] != bar_date:
        last = upto.index[-1].date() if not upto.empty else "none"
        return None, f"no index bar for {bar_date.date()} (latest at or before: {last})"
    if len(upto) < 2:
        return None, "fewer than two index bars"
    return upto.iloc[-2:], None


def send_telegram(msg):
    if os.environ.get("TELEGRAM_BATCH", "").strip():           # part of the one evening brief (scripts/send_brief.py)
        from utils.telegram_notifier import queue_message
        print(f"  Telegram: {queue_message(msg, os.environ['TELEGRAM_BATCH'])[1]}")
        return
    import requests
    token   = os.environ.get("TELEGRAM_TOKEN")
    chat_id = os.environ.get("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        return
    try:
        r = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": msg, "parse_mode": "HTML"},
            timeout=10,
        )
        if r.status_code != 200:
            # usually "can't parse entities": an '&' (Pharma & Healthcare, M&M) or '<' (Trend Break (< MA50)) in the text.
            # Send it as plain text rather than not at all.
            import re as _re
            print(f"  Telegram HTML refused ({r.status_code}: {r.text[:120]}); resending as plain text")
            plain = _re.sub(r"</?(b|i|u|code|pre|a)( [^>]*)?>", "", msg)
            requests.post(f"https://api.telegram.org/bot{token}/sendMessage", json={"chat_id": chat_id, "text": plain}, timeout=10)
    except Exception as e:
        print(f"  Telegram error: {e}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-tc", action="store_true", help="also log new Turnaround Catalyst signals (retired by default)")
    args = ap.parse_args(argv)

    print(f"\n[{datetime.now():%H:%M:%S}] Daily Signal Logger")
    print("=" * 50)

    today_df, prev_scores_map, prev_rs21_map = load_latest_parquets()
    if today_df is None:
        sys.exit(1)

    price_map = today_df.set_index("ticker")["price"].dropna().to_dict() if "price" in today_df.columns else {}

    # Everything below is dated by the session the prices are from (the snapshot's bar_date
    # stamp), not the run's clock.
    from utils import snapshots as _snaps
    files = sorted(glob.glob(os.path.join(CACHE_DIR, "market_master_*.parquet")))
    bar_date = _snaps.bar_date(today_df, files[-1]) or pd.Timestamp.today().normalize()
    print(f"  Session:   {bar_date.date()}")

    # Corporate actions seen between snapshots: returns in every log are computed on today's
    # price basis (utils/corp_actions.py).
    try:
        from utils import corp_actions
        _ca = corp_actions.build()
        print(f"  Corporate actions on record: {len(_ca)}")
    except Exception as e:
        print(f"  Corporate-action table not updated: {e}")

    # Holiday guard: a snapshot that copies the previous one would re-fire every
    # scanner on yesterday's move under today's date.
    _prev_df = pd.read_parquet(files[-2]) if len(files) >= 2 else None
    if len(files) >= 2 and (is_duplicate_snapshot(today_df, _prev_df)
                            or not _snaps.is_new_session(today_df, _prev_df)):
        print("\n⏸  Snapshot is a copy of the previous session (market holiday) — "
              "no signals logged.")
        return

    # ── 1. Turnaround Catalyst (retired nightly by default; --with-tc to scan) ──
    tc_list = []
    if args.with_tc:
        print("\n[TC] Running Turnaround Catalyst scanner...")
        tc_list = find_turnaround_catalysts(today_df, prev_scores_map, prev_rs21_map)
        save_turnaround_catalyst_signals(tc_list, signal_date=bar_date)
        refresh_signal_log_prices(TC_LOG_FILE, TC_LOG_COLS, price_map)
        print(f"  Found {len(tc_list)} TC signals today.")
    else:
        print("\n[TC] Nightly Turnaround Catalyst retired (pass --with-tc to enable); refreshing open log rows only.")
        if os.path.exists(TC_LOG_FILE):
            refresh_signal_log_prices(TC_LOG_FILE, TC_LOG_COLS, price_map)

    # ── 2. Earnings Shock (cache-based) ───────────────────────────────────
    print("\n[ES] Running Earnings Shock scanner (cache-based)...")
    shock_list = find_earnings_shocks_from_cache(today_df)
    save_earnings_shock_signals(shock_list, signal_date=bar_date)
    refresh_signal_log_prices(SHOCK_LOG_FILE, SHOCK_LOG_COLS, price_map)
    print(f"  Found {len(shock_list)} Earnings Shock signals today.")

    # ── 3. RS Divergence (green in a sea of red) ──────────────────────────
    print("\n[RS] Running RS Divergence scanner...")
    rs_list = []
    nifty2, why = nifty_bars_from_snapshot(today_df, bar_date), None
    if nifty2 is None:
        nifty2, why = nifty_bars_for(bar_date)
    if nifty2 is None:
        print(f"  Skipped: {why}")
    else:
        rs_list = find_rs_divergence(today_df, nifty2)
        save_rs_divergence_signals(rs_list, signal_date=bar_date)
        n_ret = (nifty2["Close"].iloc[-1] / nifty2["Close"].iloc[-2] - 1) * 100
        print(f"  Nifty {bar_date.date()}: {n_ret:+.2f}% "
              f"({'red day, scanner armed' if n_ret <= -0.3 else 'not a red day, nothing to log'})")
    # Refresh open rows even on skipped days so returns keep moving.
    refresh_signal_log_prices(RS_LOG_FILE, RS_LOG_COLS, price_map)
    print(f"  Found {len(rs_list)} RS Divergence signals.")

    # ── 3b. Breakout / squeeze log (utils/breakout_log.py) ─────────────────
    print("\n[BO] Updating breakout / squeeze log...")
    bo_new = pd.DataFrame()
    try:
        from utils.breakout_log import update_log
        bo_log, bo_new = update_log(today_df, bar_date)
        print(f"  {len(bo_new)} new breakout/squeeze events ({int(bo_new.momentum.sum()) if len(bo_new) else 0} "
              f"momentum entries); log {len(bo_log)} rows.")
    except Exception as e:
        print(f"  Breakout log failed: {e}")

    # ── 3c. Agreement log: SIMBA + Trend Scanner + Technicals (utils/consensus.py) ──
    print("\n[AGREE] Updating agreement log...")
    try:
        from utils import consensus, simba
        from utils.yf_safe import safe_history
        _snap = bar_date
        _n = safe_history("^NSEI", start=(_snap - pd.Timedelta(days=simba.HISTORY_DAYS)).strftime("%Y-%m-%d"))
        _nclose, _reg = None, None
        if _n is not None and not _n.empty:
            _n.index = _n.index.tz_localize(None) if getattr(_n.index, "tz", None) is not None else _n.index
            _n = _n[_n.index <= _snap + pd.Timedelta(days=1)]
            _nclose = float(_n["Close"].iloc[-1])
            _px = pd.to_numeric(today_df.get("currentPrice"), errors="coerce")
            _m2 = pd.to_numeric(today_df.get("twoHundredDayAverage"), errors="coerce")
            _ok = _px.notna() & _m2.notna()
            _reg = simba.market_regime(_n, float((_px[_ok] > _m2[_ok]).mean() * 100) if _ok.sum() >= 50 else None)
        ag_log, ag_new = consensus.update_log(today_df, _snap, _nclose, _reg)
        print(f"  {len(ag_new)} new agreement(s) ({int((ag_new.votes == 3).sum()) if len(ag_new) else 0} with all "
              f"three); log {len(ag_log)} rows.")
    except Exception as e:
        print(f"  Agreement log failed: {e}")

    # ── 3c1. Business scores for every stock, saved so the dashboard does not recompute them on a cold start ──
    try:
        from utils import fund_trends
        print(f"  Business scores saved for {fund_trends.build_brief_cache()} stocks.")
    except Exception as e:
        print(f"  Business score cache failed: {e}")

    # ── 3c2. Funnel log: today's passes and near misses (utils/funnel_log.py) ──
    fn_new = None
    try:
        from utils import funnel_log
        _fl, fn_new = funnel_log.update(today_df, bar_date)
        print(f"  Funnel log: {int((fn_new.kind == 'PASS').sum())} new pass(es), {int((fn_new.kind == 'NEAR').sum())} new near miss(es); "
              f"{len(_fl)} rows.")
    except Exception as e:
        print(f"  Funnel log failed: {e}")

    # ── 3c3. Winner Archetype Radar self-learning ledger (utils/winner_radar.py) ──
    wr_new = None
    try:
        from utils import winner_radar
        _wl, wr_new = winner_radar.update_log(today_df, bar_date)
        print(f"  Winner Radar: {len(wr_new)} new trigger(s) today; ledger {len(_wl)} rows.")
    except Exception as e:
        print(f"  Winner Radar failed: {e}")

    # ── 3c3b. Multibagger screen: today's list and the forward record (utils/multibagger.py) ──
    try:
        from utils import multibagger
        _mb, mb_new = multibagger.update_log()
        print(f"  Multibagger: {int(_mb['steady'].sum())} steady climbers, {int(_mb['hidden'].sum())} hidden margin; "
              f"{len(mb_new)} new signal(s) logged.")
    except Exception as e:
        print(f"  Multibagger failed: {e}")

    # ── 3c4. Pattern Lab: refresh Today's Flags from local NSE prices (~4s, zero Yahoo calls) ──
    try:
        from utils import pattern_engine as _pe_flags
        _pf = _pe_flags.refresh_today_flags()
        print(f"  Pattern Lab Today's Flags: {len(_pf)} active flag(s) -> data/pattern_flags_latest.csv")
    except Exception as e:
        print(f"  Pattern Lab Today's Flags failed: {e}")

    # ── 3d. Signal scorecard + model-portfolio benchmark (utils/signal_scorecard.py) ──
    try:
        from utils import signal_scorecard
        _sc = signal_scorecard.build()
        print(f"  Scorecard: {len(_sc)} rows -> {signal_scorecard.OUT}")
    except Exception as e:
        print(f"  Scorecard failed: {e}")

    # ── 3e. All closing prices in one file, so My Book opens without reading every snapshot ──
    try:
        from utils import book_logic
        print(f"  Close panel: {book_logic.build_close_panel()} sessions -> {book_logic.PANEL_FILE}")
    except Exception as e:
        print(f"  Close panel failed: {e}")

    # ── 4. Telegram: one message, in the order you would act (utils/daily_message.py) ──
    try:
        from utils import daily_message
        msg = daily_message.build(today_df, bar_date, nifty=locals().get("_n"), funnel_new=fn_new, shocks=shock_list, rs=rs_list,
                                  tc_count=len(tc_list or []))
    except Exception as e:
        print(f"  Daily message failed ({e}); sending counts only.")
        msg = (f"<b>📋 Daily Brief — {bar_date:%d %b %Y}</b>\n{len(shock_list or [])} earnings jumps, {len(rs_list or [])} red-day "
               f"gainers, {len(tc_list or [])} turnaround catalysts. Details in Signal Lab.")
    try:                                                     # real-money copy of the model: today's order ticket, if any
        from utils import model_book
        _px = pd.to_numeric(today_df.drop_duplicates("ticker").set_index("ticker")["currentPrice"], errors="coerce").dropna().to_dict()
        _mo = model_book.telegram_line(_px)
        if _mo:
            msg += "\n\n" + _mo
    except Exception as e:
        print(f"  Model orders line failed: {e}")
    try:                                                     # Winner Archetype Radar high-conviction hits (>=3/5)
        from utils import winner_radar as _wr_tg
        _wr_msg = _wr_tg.telegram_summary(wr_new)
        if _wr_msg:
            msg += "\n\n" + _wr_msg
    except Exception as e:
        print(f"  Winner Radar Telegram line failed: {e}")
    print(f"\nTelegram:\n{msg}\n")
    send_telegram(msg)

    print(f"[{datetime.now():%H:%M:%S}] Done.")


if __name__ == "__main__":
    main()
