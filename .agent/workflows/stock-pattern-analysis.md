---
description: Plain-English historical pattern & twin analysis for any NSE stock via get_pattern_analogs MCP or pattern_cli.py (e.g. /stock-pattern-analysis SAREGAMA)
---

# Stock Pattern Analysis

Uses `utils/pattern_engine.py` (exact same deterministic engine as **Analysis Lab → 🧬 Pattern Lab** and MCP tool `get_pattern_analogs`).

1. Pull data via MCP `get_pattern_analogs(symbol="<TICKER>")` (preferred) OR run locally:
// turbo
`python pattern_cli.py <TICKER> --out reports/patterns/<TICKER>.md`

2. If the company re-rated or transformed its business (e.g. TDPOWERSYS since 2021), run a second pass with `since="2021-01-01"` and compare.

3. Write the plain-English brief in 5 short parts:
   - **Where it stands today:** Price vs 50/100/200-DMA & 52W high, **Horizontal Support & Resistance Shelves** (nearest floor, nearest ceiling, prior touch dates, Old Ceiling → New Floor flips, and how often this stock actually respected its shelves above vs. below 200-DMA), `V3-Cycle` sector state, real Delivery %, FII+DII flow trend, and PIT Sales/PAT YoY.
   - **Active situation flags:** Universe cap-bucket odds + own record (including Support Floor / Overhead Ceiling tests, 50-DMA reclaim odds, Tight Spring Coil, or Parabolic Climax warning).
   - **Own past vs. Peer stocks in the same setup:** Side-by-side 3m/6m median, win rate, and fail (`<=-10%`) rate — highlight differences in earnings, FII+DII flows, and Delivery %. Warn if own history is tiny (`<6`) or flattered by a past re-rating.
   - **Discretionary Exit Watch:** Cyclical (`5d < 100-DMA`) vs Compounder (`3d < 200-DMA`) + Climax warning.
   - **Action Plan:** Exact ₹ levels to watch, confirmation trigger, and 2–3 clear "I'm wrong if..." break rules.
