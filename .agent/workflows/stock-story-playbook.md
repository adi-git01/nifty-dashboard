---
description: Run the complete 3-6 Month Story-of-the-Tape & Action Playbook on any NSE stock (live or blind replay) via MCP get_stock_story or stock_story_cli.py (e.g. /stock-story-playbook NRBBEARING)
---

# Stock Story & Action Playbook

Uses `utils/stock_timeline.py` (exact same deterministic engine as **Analysis Lab → 🧬 Pattern Lab → 🎞️ 4-Month Story & Playbook** and MCP tool **`get_stock_story`**).

1. Pull data via MCP `get_stock_story(symbol="<TICKER>", lookback_days=110)` (preferred — add `asof="YYYY-MM-DD"` for strictly blind replays) OR run locally:
// turbo
`python stock_story_cli.py <TICKER>`

2. Deliver a crisp, zero-jargon 4-part expert brief:
   - **Current Action Posture & Exact ₹ Levels** ("If NOT holding" vs "If HOLDING", Breakout Trigger, Floor/Retest Zone, Swing Stop, Disaster GTT, Sector-Adaptive Exit Watch, and 3 "I'm Wrong If..." rules).
   - **Phase-by-Phase 4-Month Evolution Table** (Market & V3-Cycle Sector Weather + Price vs DMAs + S/R Floor/Ceiling & Respect Grade + 9-Year Industry Peers).
   - **Institutional Tape Forensics** (Big `>=1.8×` Volume Anchor Bars + Last 12-Session Delivery % & Coil Tape — distinguishing Fresh-Base Episodic Pivot Surges `<+25%` over 200D from Late-Stage Climax Squats `>=+50%` over 200D).
   - **Strict PIT Quarterly Earnings & FII+DII / Retail Flow Trajectory**.
