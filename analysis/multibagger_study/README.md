# What we learned about multibaggers

December 2026. Covers the 90 stocks that rose more than 50% in 2026, the search for signs that were visible early, and the
tests of those signs back to December 2016. The dashboard screen built from it is **Trend Scanner → 🚀 Multibagger**.

- `winners_2026.csv`: all 90, with type, profit and P/E split, what happened, and source
- `PREREG_four_patterns.md`: definitions of the last four tests, committed (d582b34) before they were run

## In short

1. Profit did about two-thirds of the work, a higher P/E the rest. But profit alone is not enough: of companies whose profit
   rose 50-100%, 31% rose 50%+.
2. The best sign we found is the **steady climber**: a smooth six-month rise, sales up 25%+, and a wider operating margin.
   In yearly cohorts for 2020-24, 30% of picks rose 50%+ against 23% of similar stocks; in 2026, 28% against 11%.
3. **Hidden margin** (profit up 30%+ on an unchanged margin, with better use of capital) is the only one of four
   pre-registered patterns to reach the pass mark, and only on yearly figures.
4. Everything else we liked shrank or vanished against stocks of the same size and volatility.
5. Even the best list is about 70% stocks that do not rise 50%, and roughly one in six that falls more than 20%.

## 1. The 90 winners of 2026

Return is split as price = profit x multiple, on trailing profit to September 2025 and September 2026. Operating profit or
sales is used for 22 loss-making or one-off cases. 66% of the combined (log) gain came from profit and 34% from the
multiple. 38 were mostly profit, 30 mixed, 22 mostly multiple. The median P/E went from 57 to 72.

| Type | Stocks | From profit | Median return |
|---|---|---|---|
| New demand cycle | 23 | 76% | +110% |
| Turnaround | 21 | 81% | +76% |
| Price ahead of profit | 18 | 34% | +93% |
| Compounder | 13 | 59% | +101% |
| New capacity paying off | 10 | 89% | +114% |
| Corporate event | 5 | 30% | +87% |

The trigger is reported by a source for 42, inferred for 40 and not found for 8. The typical winner still fell 23% at some point.

Across 1,418 companies in 2026 (median return -8%):

| Profit change | Companies | Median return | Rose 50%+ |
|---|---|---|---|
| Fell | 311 | -21% | 2% |
| 0-25% | 346 | -8% | 8% |
| 25-50% | 245 | +5% | 17% |
| 50-100% | 166 | +22% | 31% |
| Doubled | 157 | +6% | 21% |

## 2. How the signs were tested

Point-in-time NSE panel; results count only from their publication date or filing deadline; about 410 of 1,823 tickers are
no longer covered, which limits but does not remove survivor bias. "Similar stocks" are the 15 closest by market-cap rank and
volatility rank on the same date. The strict version uses 1 December cohorts held one year, so nothing overlaps.

**Strict test, picks pooled. Hit = rose more than 50%.**

| Pattern | 2020-24 picks | Hit | Similar | Years ahead | Luck score (z) | 2025 picks | Hit | Similar |
|---|---|---|---|---|---|---|---|---|
| **Steady climber** | 198 | 30% | 23% | 5/5 | 2.4 | 57 | 28% | 11% |
| **Hidden margin, yearly figures** | 148 | 41% | 33% | 4/5 | 2.2 | 34 | 29% | 15% |
| Hidden margin, quarterly figures | 72 | 33% | 26% | 5/5 | 1.5 | 13 | 54% | 14% |
| Quiet-industry leader | 92 | 37% | 32% | 3/5 | 1.1 | 56 | 38% | 15% |
| Recovering star | 251 | 31% | 27% | 5/5 | 1.5 | 24 | 25% | 15% |
| Jump that held | 358 | 32% | 28% | 4/5 | 1.7 | 50 | 32% | 13% |
| Two big days | 236 | 31% | 28% | 3/5 | 1.1 | 48 | 31% | 16% |
| Fuller factories | 218 | 25% | 24% | 4/5 | 0.5 | 33 | 18% | 13% |

Pass mark: +5 points over similar stocks, ahead in 4 of 5 years, z of 2 or more, and ahead in 2025.

An earlier pass averaged 15-20 overlapping quarterly dates and looked better: steady climber 36% against 28%, fuller factories
+12 points, recovering star +9. Those figures give small early cohorts too much weight. Use the table above.

### Definitions

- **Steady climber**: net move over 125 sessions divided by the sum of daily moves, in the top 20% that day; latest-quarter
  sales up more than 25%; operating margin more than 1 point wider.
- **Hidden margin**: last full year's operating profit +30%, margin within 1 point, and ROCE up 3+ points or sales/assets up 10%+.
- **Recovering star**: fell 50%+ within three years, above its 200-day average, sales +25%, margin 1+ point wider.
- **Jump that held**: beat the market by 5%+ on its busiest day of the last 50 (2x turnover), price still at or above that close,
  operating profit +25%.
- **Quiet-industry leader**: top 20% six-month return, industry's other stocks in the bottom 40%, operating profit +25%.
- **Two big days**: two days of +8% on 4x turnover within 63 sessions, operating profit +25%.
- **Fuller factories**: fixed assets up less than 5%, sales +25%, margin 1+ point wider. Dropped from the screen.

## 3. The four pre-registered patterns

| Pattern | Era | Picks | Hit | Similar | Years ahead | Median return (similar) | Fell 20%+ (similar) | Overlap with steady climber |
|---|---|---|---|---|---|---|---|---|
| 1 Hidden margin, quarterly | 2020-24 | 72 | 33% | 26% | 5/5 | +14% (+22%) | 17% (15%) | 0% |
| | 2025 | 13 | 54% | 14% | 1/1 | +64% (-5%) | 8% (30%) | 0% |
| 1 Hidden margin, yearly | 2016-19 | 28 | 14% | 13% | 2/4 | -5% (+1%) | 21% (32%) | 0% |
| | 2020-24 | 148 | 41% | 33% | 4/5 | +35% (+26%) | 12% (13%) | 2% |
| | 2025 | 34 | 29% | 15% | 1/1 | -1% (+1%) | 29% (25%) | 4% |
| 2 CWIP wake-up, quarterly margin | 2020-24 | 84 | 24% | 25% | 2/5 | -1% (+16%) | 21% (16%) | 2% |
| | 2025 | 28 | 18% | 12% | 1/1 | -6% (-5%) | 25% (29%) | 4% |
| 2 CWIP wake-up, yearly margin | 2016-19 | 54 | 15% | 14% | 1/4 | -2% (+2%) | 32% (27%) | 0% |
| | 2020-24 | 110 | 21% | 23% | 2/5 | 0% (+11%) | 26% (18%) | 1% |
| | 2025 | 42 | 14% | 14% | 1/1 | -6% (-4%) | 31% (30%) | 2% |
| 3 Coiled growth, quarterly | 2020-24 | 52 | 31% | 25% | 3/5 | +11% (+13%) | 12% (17%) | 1% |
| | 2025 | 26 | 12% | 16% | 0/1 | -7% (-5%) | 42% (25%) | 0% |
| 3 with P/E up to 1.25x own median | 2020-24 | 20 | 30% | 33% | 1/4 | +3% (+20%) | 5% (12%) | 0% |
| 3 with P/E above 1.5x own median | 2020-24 | 2 | 0% | 27% | 0/2 | too few | too few | 0% |
| 4a Sign flip, quarterly | 2020-24 | 57 | 26% | 24% | 3/4 | +22% (+13%) | 18% (20%) | 10% |
| | 2025 | 10 | 20% | 15% | 1/1 | -3% (-7%) | 20% (35%) | 3% |
| 4a Sign flip, yearly | 2020-24 | 57 | 39% | 32% | 3/5 | +31% (+22%) | 12% (18%) | 5% |
| | 2025 | 10 | 0% | 20% | 0/1 | -19% (0%) | 50% (25%) | 2% |
| 4b De-leveraging | 2016-19 | 8 | 38% | 14% | 2/3 | +14% (-16%) | 25% (43%) | 0% |
| | 2020-24 | 12 | 17% | 24% | 1/4 | +7% (+11%) | 0% (19%) | 0% |
| | 2025 | 5 | 20% | 4% | 1/1 | -24% (-8%) | 60% (33%) | 0% |
| 5 Absorption (bonus) | 2025 | 5 | 40% | 13% | 1/1 | +17% (-1%) | 20% (35%) | 0% |
| 5b Absorption in a pullback | 2025 | 2 | 50% | 10% | 1/1 | +62% (-9%) | 0% (30%) | 0% |

Overlap is the Jaccard index: names in both lists / names in either.

**Year by year.** % of picks up more than 50% / % of similar stocks (number of picks), by the December the list was formed.

| Pattern | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 Hidden margin, quarterly |  |  |  | 0/20 (1) | 67/53 (3) | 31/15 (16) | 30/30 (23) | 42/36 (19) | 18/7 (11) | 54/14 (13) |
| 1 Hidden margin, yearly | 100/50 (2) | 20/3 (5) | 0/3 (8) | 8/16 (13) | 80/45 (10) | 20/27 (5) | 45/37 (67) | 40/38 (43) | 17/6 (23) | 29/15 (34) |
| 2 CWIP wake-up, quarterly |  |  |  | 0/22 (4) | 42/51 (12) | 0/22 (7) | 70/37 (10) | 30/28 (27) | 0/6 (28) | 18/12 (28) |
| 2 CWIP wake-up, yearly | 31/35 (16) | 0/2 (18) | 17/4 (12) | 12/12 (8) | 29/48 (14) | 5/17 (21) | 53/41 (19) | 37/28 (19) | 3/6 (37) | 14/14 (42) |
| 3 Coiled growth, quarterly |  |  |  | 0/27 (1) | 67/56 (3) | 42/19 (24) | 17/32 (18) | 33/27 (3) | 0/8 (4) | 12/16 (26) |
| 3 with P/E up to 1.25x own |  |  |  |  | 67/69 (3) | 33/21 (6) | 20/29 (10) | 0/33 (1) |  | 11/7 (9) |
| 3 with P/E above 1.5x own |  |  |  |  |  |  | 0/40 (1) |  | 0/13 (1) | 0/8 (4) |
| 3 Coiled growth, yearly | 100/47 (1) | 0/2 (3) |  |  | 100/54 (6) | 33/20 (6) | 26/34 (50) | 71/40 (7) | 0/7 (3) | 11/16 (37) |
| 4a Sign flip, quarterly |  |  |  |  |  | 33/18 (18) | 45/38 (11) | 18/35 (17) | 9/4 (11) | 20/15 (10) |
| 4a Sign flip, yearly | 50/52 (4) | 0/2 (3) | 0/7 (4) | 0/7 (2) | 0/44 (3) | 22/10 (9) | 46/43 (24) | 60/38 (15) | 0/4 (6) | 0/20 (10) |
| 4b De-leveraging | 100/57 (2) | 0/0 (1) | 20/0 (5) |  |  | 17/23 (6) | 50/37 (2) | 0/33 (2) | 0/7 (2) | 20/4 (5) |
| 5 Absorption |  |  |  |  |  |  |  |  |  | 40/13 (5) |
| 5b Absorption in a pullback |  |  |  |  |  |  |  |  |  | 50/10 (2) |
| Steady climber (reference) |  |  |  | 75/15 (4) | 82/61 (11) | 19/15 (57) | 49/39 (43) | 39/34 (36) | 10/4 (51) | 28/11 (57) |

- **1 passes on yearly figures only.** The quarterly version misses on z, and on March, June and September starts it shows almost no
  edge (30% against 28%). The yearly version holds there (39% against 35%, 5 of 5 years) by a smaller margin. Of its picks not in
  any other pattern, 36% hit against 34%, so as a separate source of ideas it is weak.
- **2 fails.** Plant coming on line was no signal in either era; the median pick did worse than its peers.
- **3 fails.** A cheaper own-history P/E did not rescue it. 42% of the 2025 picks fell more than 20%.
- **4a fails on the agreed December test**, but on the other three start months it hit 32% against 23% (251 picks, 5 of 5
  years). That is a lead for a fresh test, not a pass.
- **4b and 5 have too few cases to judge.** Over all four 2025 start dates the absorption pattern hit 22% against 13% (46 picks) and the
  pullback version 23% against 14% (30 picks), but the same stocks repeat, it is one market year, and the median pick did no better
  than its peers. Worth logging, not using.
- **Re-run on 30 December 2026:** the unchanged tests gave identical results.

**Tight-rate against easy-money years.** This could not be answered well. Market caps start in December 2016, balance-sheet data with
the 2015 year, and quarterly growth with the December 2019 cohort. Only pattern 2 has 50+ early picks, and it shows no edge in either era.

**Not testable.** Gross profit and gross margin are in no source we have, so those conditions were dropped in 1 and 2 and the
gross-margin-leads-operating-margin test was not run. Cash balances are missing, so gross debt stands in for net debt.

## 4. What did not work

- Several patterns at once: 30% with one, 31% with two or more, 27% with three or more (2020-24). No combined score.
- High ROCE as a level, low P/E, record sales, peers' growth, tight price bases, capacity just completed, profit catching up with
  a lagging price, cheap plus growing: all at or near the average for similar stocks.
- A six-point checklist and a machine-learning model did no better than a two-condition rule.
- A bad results day: stocks that fell 5%+ against the market on results lagged similar stocks afterwards.

## 5. What set winning climbers apart

Next-year profit grew 51-55% for the winners against 13-20% for the rest, and their P/E rose 21-25% while the others' fell 15-19%.
Things visible beforehand that helped a little: market cap below Rs 5,000 cr, ROCE rising 4+ points (not high ROCE), and a top-30%
six-month return. Above Rs 50,000 cr the odds dropped sharply (4% in 2026). Quiet winners were larger (median Rs 24,700 cr)
and never showed a big day, which is why the two-big-days rule missed them.

## 6. Limits

- More than 80 patterns were tried on the same history. Steady climber was found that way, so its numbers are flattered.
- There are only five or six independent years, and the December 2024 cohort lost with the market (10% hit).
- Costs, slippage, 20% short-term tax and stop-losses are not included.
- Corporate events, tariffs and orders do not show in these numbers. 17 of the 90 winners were never flagged by either of the first two rules.

## 7. The live record

The nightly run saves the list to `data/multibagger_latest.csv` and logs each new name in `data/multibagger_log.csv` with its return
since and the median stock's. The first entries are dated 29 December 2026, so 2027 is the first year no rule here has seen.
Rules and thresholds are in `utils/multibagger.py`; if one changes, start a new log.
