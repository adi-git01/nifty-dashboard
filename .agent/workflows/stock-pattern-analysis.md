---
description: Analyse an NSE stock's current chart situation against its own history and the Nifty-1000 base rates (e.g. /stock-pattern-analysis SAREGAMA)
---

# Stock pattern analysis

Uses the repo's pattern engine (`utils/pattern_engine.py`, CLI `pattern_cli.py`). Same analysis as the dashboard's
**Analysis Lab → 🧬 Pattern Lab** tab. Full guidance: `.claude/skills/stock-pattern-analysis/SKILL.md`.

1. Update NSE delivery data (incremental; the first full backfill since 2020 takes a while):
// turbo
`python -m utils.bhavcopy`

   If `data/pattern_flags_latest.csv` is more than ~1 week old, refresh the library:
// turbo
`python build_pattern_library.py`

2. Generate the report for the ticker the user named (no `.NS` needed):
// turbo
`python pattern_cli.py <TICKER> --out reports/patterns/<TICKER>.md`

3. If the company clearly re-rated or changed business, also run with `--since <YYYY-MM-DD>` (start of the current
   regime) and compare the two analog sets.

4. Open `reports/patterns/<TICKER>.md` and write the analysis in this order:
   - **Where it stands**: price vs 50-DMA / 200-DMA / 52-week high (₹ and %), RS vs Nifty, volume ratio, delivery
     (20d delivery %, vs its norm, delivered-qty ratio).
   - **Situation flags**: universe odds for its cap bucket *and* its own record, with sample sizes. For 50-DMA dips,
     state the odds of reclaiming the 50-DMA within 20 sessions and of losing the 200-DMA within 3 months. Treat
     "Years beating base" below half as a weak edge.
   - **Analogs**: what the closest past states did next; say which analogs matter most given the "how today differs"
     notes; compare the analog median with the stock's own norm, not with zero.
   - **Fundamentals**: recent quarters only; older analogs can't be compared on fundamentals.
   - **Plan**: levels to watch, what confirms the constructive read, what invalidates it, each with historical odds.

5. Caveats to state: base rates, not predictions; a stock's own record during a past big re-rating is flattered by
   hindsight; cap buckets use today's market cap; delivery data (NSE bhavcopy) starts in 2020; no per-stock FII/DII
   holdings.
   Not investment advice.
