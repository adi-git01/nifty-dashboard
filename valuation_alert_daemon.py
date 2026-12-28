"""
P/E & Valuation Discount Alert Daemon (`valuation_alert_daemon.py`)
===================================================================
Headless EOD evaluator for P/E, P/B, EV/EBITDA, and Valuation v6.2 Percentile
discount alerts created in Valuation Lab or Portfolio Manager -> Watchlist.

Reads the newest `data/cache/market_master_*.parquet` AND `data/valuation_snapshot.csv`,
recomputes live multiples (`today_price / clean_eps`) so broad market selloffs trigger
the same evening, and sends hits to Telegram (supporting `TELEGRAM_BATCH` evening brief).

Run: python valuation_alert_daemon.py [--dry-run]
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

from utils.telegram_notifier import (
    is_telegram_configured,
    queue_commit,
    send_telegram_message,
)
from utils.valuation_alerts import (
    check_valuation_alerts,
    load_valuation_alerts,
    persist_valuation_hits,
    read_valuation_snapshot,
    storage_status,
)

IST = timezone(timedelta(hours=5, minutes=30))
CACHE_GLOB = "data/cache/market_master_*.parquet"
MAX_SNAPSHOT_AGE_DAYS = int(os.environ.get("VAL_ALERT_MAX_SNAPSHOT_AGE_DAYS", "5"))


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
        print(f"[VAL-ALERT] Failed to read {path}: {e}")
        return None, None, None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true",
                    help="evaluate and report without saving state or notifying")
    args = ap.parse_args()

    print(f"[VAL-ALERT] Valuation alert check at {datetime.now(tz=IST):%Y-%m-%d %H:%M:%S} IST")

    alerts = load_valuation_alerts()
    if not alerts:
        print("[VAL-ALERT] No valuation alerts configured — nothing to do.")
        return 0
    print(f"[VAL-ALERT] {len(alerts)} alert(s) configured")

    df, date, path = latest_snapshot()
    if df is None:
        print("[VAL-ALERT] No usable market snapshot found — skipping.")
        return 0

    age = (pd.Timestamp(datetime.now(tz=IST).date()) - date).days
    print(f"[VAL-ALERT] Snapshot {os.path.basename(path)} ({len(df)} tickers, {age}d old)")
    if age > MAX_SNAPSHOT_AGE_DAYS:
        print(f"[VAL-ALERT] Snapshot older than {MAX_SNAPSHOT_AGE_DAYS}d — skipping.")
        return 0

    today_str = datetime.now(tz=IST).strftime("%Y-%m-%d")
    checked_ids = {str(a.get("id")): str(a.get("updated") or "") for a in alerts if a.get("id")}
    last_values = {}
    for a in alerts:
        aid = str(a.get("id") or "")
        metric = str(a.get("metric") or "pe")
        if aid:
            v = read_valuation_snapshot(df, a.get("ticker", "")).get(metric)
            if v is not None:
                last_values[aid] = float(v)

    triggered = check_valuation_alerts(df, persist=False, today=today_str, alerts_override=alerts)
    if not triggered:
        print("[VAL-ALERT] No valuation alerts triggered.")
        if not args.dry_run:
            persist_valuation_hits([], today=today_str, last_values=last_values, checked_ids=checked_ids)
        return 0

    print(f"[VAL-ALERT] {len(triggered)} alert(s) triggered:")
    for t in triggered:
        print(f"     {t['alert_message']}")

    if args.dry_run:
        print("[VAL-ALERT] --dry-run: state not saved, no notification sent.")
        return 0

    lines = [t["alert_message"] for t in triggered]
    notes = []
    seen = set()
    for t in triggered:
        sym = t.get("symbol") or ""
        if t.get("notes") and sym not in seen:
            seen.add(sym)
            notes.append(f"  {sym}: {t['notes']}")
    message = (
        "💰 VALUATION DISCOUNT ALERT\n\n"
        + "\n".join(lines)
        + (("\n\nNotes:\n" + "\n".join(notes)) if notes else "")
        + f"\n\nSnapshot: {date:%d %b %Y}"
    )

    ok = True
    if is_telegram_configured():
        ok, msg = send_telegram_message(message)
        print(f"[VAL-ALERT] Telegram: {'sent' if ok else 'failed — ' + str(msg)}")
    else:
        print("[VAL-ALERT] Telegram not configured — hits logged only.")

    if ok:
        sent_hits = [{"id": t["id"], "current_value": t["current_value"]} for t in triggered]
        if bool(os.environ.get("TELEGRAM_BATCH", "").strip()) and queue_commit(
            {
                "kind": "valuation_persist",
                "hits": sent_hits,
                "today": today_str,
                "last_values": last_values,
                "checked_ids": checked_ids,
            }
        ):
            print("[VAL-ALERT] hit persistence queued for daily brief delivery")
        else:
            persist_valuation_hits(sent_hits, today=today_str, last_values=last_values, checked_ids=checked_ids)
            print(f"[VAL-ALERT] store: {storage_status()}")
    else:
        print("[VAL-ALERT] state not saved — hits will retry on the next run")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
