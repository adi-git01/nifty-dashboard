---
name: stock-pattern-analysis
description: Stock-specific chart pattern analysis for an NSE stock using the repo's pattern engine. Finds the statistical situations the stock is in today (e.g. uptrend pause 3–6% below the 50-DMA), the historical odds for its cap bucket and for the stock itself, the most similar past states in its own chart history and how they fared, and how today differs. Use when the user asks to analyse a stock's setup, "how did it behave last time it looked like this", what a dip below the 50-DMA usually means, or to plan around a situation (e.g. SAREGAMA, MANORAMA, TDPOWERSYS).
---

# Stock pattern analysis

The engine lives in `utils/pattern_engine.py`; the CLI is `pattern_cli.py`; the universe odds come from
`data/pattern_library_stats.csv` (built by `build_pattern_library.py`). The same analysis is in the dashboard under
**Analysis Lab → 🧬 Pattern Lab**.

## Steps

1. **Refresh the library if it is stale** (check the `date` column in `data/pattern_flags_latest.csv`; refresh if older
   than ~1 week, or if the user asks for today's flags):
   `python build_pattern_library.py` (uses `research/winner_capture_study/data_cache/prices_long.parquet` if present,
   otherwise downloads ~8 years via yfinance; add `--fetch` to force a download).

   Update NSE delivery data first (incremental, a few seconds per missing day; full backfill since 2020 takes a while):
   `python -m utils.bhavcopy`

2. **Run the report** (ticker without `.NS` is fine):
   `python pattern_cli.py <TICKER> --out reports/patterns/<TICKER>.md`
   - If the company re-rated or changed business (e.g. TD Power after 2021), run a second pass with
     `--since <YYYY-MM-DD>` so old, different-business periods don't dominate the analogs.
   - To test how the engine would have read a past moment, use `--asof <YYYY-MM-DD>` (strict point-in-time replay).

3. **Read the report** and write the analysis with these sections:
   - **Where it stands**: price vs 50-DMA / 200-DMA / 52-week high in ₹ and %, 3-month RS vs Nifty, volume ratio,
     and delivery (20d delivery %, delivery vs its norm, delivered-qty ratio). Rising price on rising delivery reads as
     genuine buying; a dip on falling delivery reads as a traded, not delivered, pullback.
   - **Situation flags**: for each active flag give the universe odds for the stock's cap bucket *and* the stock's own
     record, with `n`. Call out the 50-DMA family explicitly: reclaim-within-20-sessions odds and the odds of losing
     the 200-DMA. Use "Years beating base" as the robustness check; anything under half the years is a weak edge.
   - **Analogs**: what the closest past states did next (1m/3m/6m, worst dip). Say which analogs are most relevant
     given the "how today differs" notes (e.g. discount analogs taken in a different Nifty regime or with very different
     volume) and compare the analog median with the stock's own norm, not with zero.
   - **Fundamentals context**: recent quarters from the report; say plainly that older analogs can't be compared on
     fundamentals.
   - **Plan**: levels to watch (50-DMA, 200-DMA, recent swing low), what would confirm the constructive read
     (e.g. reclaim of the 50-DMA on rising volume) and what would invalidate it (e.g. close below the 200-DMA), with the
     historical odds attached.

## Rules

- These are base rates, not predictions. Quote sample sizes and never state a probability more precisely than the data.
- A stock's own record during a past 5–10× run looks great in hindsight. When the report flags this, weight the
  universe odds at least as much.
- Cap buckets use today's market cap. Delivery % / delivered quantity come from NSE bhavcopy (2020 onward); per-stock
  FII/DII holdings are not in the data.
- Do not present the output as investment advice.
