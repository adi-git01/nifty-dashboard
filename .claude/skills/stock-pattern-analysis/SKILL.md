---
name: stock-pattern-analysis
description: Plain-English stock pattern analysis for any NSE stock using utils/pattern_engine.py (MCP `get_pattern_analogs` or `pattern_cli.py`). Compares active statistical situations, this stock's own past vs peer stocks in the same setup, PIT earnings, FII+DII flows, real NSE Delivery %, V3-Cycle sector state, and sector-adaptive exit watches.
---

# Stock Pattern Analysis

See `.agent/workflows/stock-pattern-analysis.md` and `docs/SIGNALS_AND_WORKFLOW_GUIDE.md`.

1. Call MCP `get_pattern_analogs(symbol="<TICKER>")` or run `python pattern_cli.py <TICKER>`.
2. Report **Horizontal Support & Resistance Shelves** (`support_resistance`: nearest floor, nearest ceiling, prior touch dates, Old Ceiling → New Floor flips, and this stock's own S/R respect rate split above vs. below 200-DMA).
3. Compare **This Stock's Own Past** against **Peer Stocks in the Same Setup** (`peer_twins`) + highlight differences in **PIT earnings**, **FII+DII shareholding**, **real Delivery %**, and **V3-Cycle sector state**.
3. Apply the **Hindsight Guard**: when own-history `<6` matches (young listing like `MANORAMA`) or own 3m median beats peers by `>10 pp` (past re-rating like `TDPOWERSYS`), lean on peer stocks & universe odds.
4. State the **Discretionary Exit Watch** (Cyclical: `5d < 100-DMA`, Compounder: `3d < 200-DMA`, plus Parabolic Climax warning) and write 2–3 falsifiable "I'm wrong if..." invalidation levels.
