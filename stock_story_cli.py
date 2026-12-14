"""
4-Month Story-of-the-Tape & Action Playbook CLI (100% deterministic Python).

Usage:
  python stock_story_cli.py NRBBEARING
  python stock_story_cli.py NRBBEARING --asof 2026-05-10 --days 110
  python stock_story_cli.py UJJIVANSFB --days 150 --out reports/patterns/UJJIVANSFB_story.md
"""
from __future__ import annotations

import argparse
import os

from utils import stock_timeline as ST


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ticker", help="NSE ticker (e.g. NRBBEARING, UJJIVANSFB, MANORAMA)")
    ap.add_argument("--days", type=int, default=110, help="Lookback window in calendar days (default 110 ≈ 3.5-4 months)")
    ap.add_argument("--asof", default=None, help="Optional strict blind replay cutoff YYYY-MM-DD")
    ap.add_argument("--out", default=None, help="Optional Markdown output path")
    a = ap.parse_args()

    tl = ST.build_stock_timeline(a.ticker, lookback_days=a.days, asof=a.asof)
    md = ST.render_markdown(tl)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as fh:
            fh.write(md)
        print(f"wrote {a.out}")
    else:
        print(md)


if __name__ == "__main__":
    main()
