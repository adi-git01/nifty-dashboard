---
name: stock-story-playbook
description: Complete 3-6 Month Story-of-the-Tape & Action Playbook for any NSE stock (live or blind replay) via MCP `get_stock_story` or `stock_story_cli.py`.
---

# Stock Story & Action Playbook

See `.agent/workflows/stock-story-playbook.md` and `utils/stock_timeline.py`.

1. Call MCP `get_stock_story(symbol="<TICKER>", lookback_days=110, asof=...)` or run `python stock_story_cli.py <TICKER>`.
2. Present: (1) Current Action Posture & exact ₹ Entry/Stop/GTT/Exit Watch + 3 "I'm Wrong If..." rules, (2) 5-checkpoint Phase-by-Phase Evolution Table (Market/Sector/S&R Respect Grade/9Y Peers), (3) Big Institutional Volume Bars + Last 12-Session Delivery % & Coil Tape (distinguishing Fresh-Base Episodic Pivot Surges `<+25%` over 200D from Late-Stage Climax Squats `>=+50%` over 200D), and (4) PIT Quarterly Earnings & FII+DII Flow trend.
3. On blind replays (`asof` set), NEVER peek past `asof` until asked to unmask.
