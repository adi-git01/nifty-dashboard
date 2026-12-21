"""
Execution Ladder Alert Daemon (`ladder_alert_daemon.py`).
=========================================================
Headless EOD evaluator for the 1-click Execution Ladder Alert Watch created
from the Single-Stock Cockpit or Stock Report.

Reads the newest `data/cache/market_master_*.parquet` (and optional local
adjusted OHLCV for `3d<200D` / `5d<100D` Core Exit streaks), evaluates every
watched ladder, and pushes hits to Telegram (or queues into the evening brief
under `TELEGRAM_BATCH`). State is persisted atomically on the `alert-state`
branch only AFTER Telegram delivery succeeds.

Run: python ladder_alert_daemon.py [--dry-run]
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import sys
from datetime import datetime, timedelta, timezone

import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.ladder_alerts import (
    _price_map,
    check_ladder_alerts,
    compute_dma_streaks,
    load_ladder_alerts,
    persist_fired_hits,
    storage_status,
)
from utils.telegram_notifier import (
    is_telegram_configured,
    queue_commit,
    send_telegram_message,
)

IST = timezone(timedelta(hours=5, minutes=30))
CACHE_GLOB = "data/cache/market_master_*.parquet"
MAX_SNAPSHOT_AGE_DAYS = int(os.environ.get("LADDER_MAX_SNAPSHOT_AGE_DAYS", "5"))


def latest_snapshot():
    dated = []
    for path in glob.glob(CACHE_GLOB):
        m = re.search(r"(\d{4}_\d{2}_\d{2})", path)
        if m:
            dated.append((pd.Timestamp(m.group(1).replace("_", "-")), path))
    if not dated:
        return None, None, None
    date, path = max(dated)
    try:
        return pd.read_parquet(path), date, path
    except Exception as e:
        print(f"[LADDER] Failed to read {path}: {e}")
        return None, None, None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true",
                    help="evaluate and report without saving state or notifying")
    args = ap.parse_args()

    print(f"[LADDER] Execution Ladder alert check at {datetime.now(tz=IST):%Y-%m-%d %H:%M:%S} IST")

    alerts = load_ladder_alerts()
    if not alerts:
        print("[LADDER] No ladder alerts configured — nothing to do.")
        return 0
    print(f"[LADDER] {len(alerts)} watched stock(s)")

    df, date, path = latest_snapshot()
    if df is None:
        print("[LADDER] No usable market snapshot found — skipping.")
        return 0

    age = (pd.Timestamp(datetime.now(tz=IST).date()) - date).days
    print(f"[LADDER] Snapshot {os.path.basename(path)} ({len(df)} tickers, {age}d old)")
    if age > MAX_SNAPSHOT_AGE_DAYS:
        print(f"[LADDER] Snapshot older than {MAX_SNAPSHOT_AGE_DAYS}d — skipping.")
        return 0

    today_str = datetime.now(tz=IST).strftime("%Y-%m-%d")
    smap = compute_dma_streaks([a.get("ticker", "") for a in alerts])

    # Capture exact alert versions evaluated so concurrent adds/re-arms are never silently suppressed
    checked_ids = {str(a.get("id")): str(a.get("updated") or "") for a in alerts if a.get("id")}
    pmap = _price_map(df)
    triggered = check_ladder_alerts(df, persist=False, today=today_str, streak_map=smap, alerts_override=alerts)
    if not triggered:
        print("[LADDER] No ladder levels hit.")
        if not args.dry_run:
            persist_fired_hits([], today=today_str, streak_map=smap, prices=pmap, checked_ids=checked_ids)
        return 0

    print(f"[LADDER] {len(triggered)} level hit(s):")
    for t in triggered:
        print(f"     {t['alert_message']}")

    if args.dry_run:
        print("[LADDER] --dry-run: state not saved, no notification sent.")
        return 0

    lines = [t["alert_message"] for t in triggered]
    notes = []
    seen_sym = set()
    for t in triggered:
        sym = t.get("symbol") or ""
        if t.get("notes") and sym not in seen_sym:
            seen_sym.add(sym)
            notes.append(f"  {sym}: {t['notes']}")
    message = (
        "🎯 EXECUTION LADDER ALERT\n\n"
        + "\n".join(lines)
        + (("\n\nNotes:\n" + "\n".join(notes)) if notes else "")
        + f"\n\nSnapshot: {date:%d %b %Y}"
    )

    ok = True
    if is_telegram_configured():
        ok, msg = send_telegram_message(message)
        print(f"[LADDER] Telegram: {'sent' if ok else 'failed — ' + str(msg)}")
    else:
        print("[LADDER] Telegram not configured — hits logged only.")

    if ok:
        sent_hits = [{"id": t["id"], "level": t["level"], "price": t["price"]} for t in triggered]
        if bool(os.environ.get("TELEGRAM_BATCH", "").strip()) and queue_commit(
            {
                "kind": "ladder_persist",
                "hits": sent_hits,
                "today": today_str,
                "streak_map": smap,
                "prices": {t["symbol"]: t["price"] for t in triggered if t.get("symbol") and t.get("price")},
                "checked_ids": checked_ids,
            }
        ):
            print("[LADDER] hit persistence queued for daily brief delivery")
        else:
            persist_fired_hits(sent_hits, today=today_str, streak_map=smap, prices=pmap, checked_ids=checked_ids)
            print(f"[LADDER] store: {storage_status()}")
    else:
        print("[LADDER] state not saved — hits will retry on the next run")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
