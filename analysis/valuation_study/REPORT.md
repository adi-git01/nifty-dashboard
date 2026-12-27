# Valuation study: what the engine gets right, what it gets wrong, and what we tried

27 December 2026. Prices to 24 December 2026.

## The answer in short

1. **The engine reads the business about right and the price wrong.** The typical company earned within 4% of plan at every horizon. The fair value still missed the later price by 64% after one year, because the market paid far more for those earnings than the engine assumed.
2. **The exit multiple is the fault, and the pull toward a "fair" multiple is what hurts.** Keeping today's multiple cut the one-year miss from 57.9% to 29.9% on companies and dates never used for tuning, better on all 5 dates.
3. **That fix is not a price forecast.** Assuming no price change missed by 26.4% and won on 4 of those 5 dates. No valuation rule we built beat it.
4. **Earnings velocity did not improve the exit multiple.** Its link with later prices, promising in tuning, mostly faded on new companies.
5. **Sector strength did hold up.** It ranked later one-year returns correctly on 13 of 14 new dates.
6. **Booming earnings in a healthy sector beat the typical stock** by about 3 to 4% over a year. This came from earnings growth: the reported P/E fell, it did not re-rate.
7. **The dashboard's sector states did not repeat their tuning results.** START_v3's +12% vanished. HARD_EXIT was weak for new companies but neutral across all companies.

**Nothing in the live valuation engine has been changed.** Section 7 lists what I would change, for a decision.

## 1. The premise

Three questions, in the order they were asked:

- If the engine had valued a company on a past date, blind to the future, how close would its bear, base and bull values have been after 6 months, 1, 2 and 3 years? Where did the business go, where did the price go, and are the two linked?
- Can the exit multiple be fixed? Tune on known companies and dates, test on unseen ones. Does the quarterly speed of EPS change explain the exit P/E?
- Is the engine blind to sector upswings? Use the dashboard's sector states and past cycles (defence, banks, sugar, steel, metals, microfinance, NBFCs), and march individual stocks through time as we did for Hero MotoCorp.

## 2. How it was tested

| | |
|---|---|
| Valuation backtest | 8,236 six-month forecasts on 1,419 stocks and 12 dates (Sep 2017 to Mar 2026); large to micro caps; compounders, cyclicals, commodities, lenders, asset-heavy |
| Quarterly earnings | 43,802 original NSE result filings, dated by when they were published; 241 could not be read |
| Tuning data | 589 companies, 6 dates up to Sep 2021 |
| Locked data | 30% of companies, chosen by a hash of the ticker, plus every date from 1 Sep 2022 |
| Order of work | Four rules frozen and fingerprinted, pass marks written down ([PREREG.md](PREREG.md)), data and rules audited, then the locked data scored once |

**Typical miss** is the median gap between forecast and later price, measured the same way for over- and undershooting. A 30% miss means half the forecasts were off by less than that. **Price unchanged** is the no-analysis guess that the price stays where it is; a useful fair value should beat it.

**Dates count for more than rows.** Every stock on one date shares the same market move, so 1,300 forecasts on 5 dates are closer to 5 observations than to 1,300. That is why results are given as dates won.

## 3. The valuation backtest

| After | Engine's typical miss | Price-unchanged miss | Price against base value | Above bull | Below bear |
|---|---|---|---|---|---|
| 6 months | 57% | 22% | +33% | 55% | 10% |
| 1 year | 64% | 31% | +35% | 52% | 10% |
| 2 years | 79% | 52% | +29% | 45% | 13% |
| 3 years | 97% | 72% | +40% | 45% | 12% |

- **Business against plan:** the median company came in +0.1% after 1 year, −2.3% after 2 and −3.8% after 3. Single companies were typically off by 20%, 34% and 47%.
- **Business against price:** the link was 0.34 after 1 year, 0.47 after 2 and 0.52 after 3 (1 is perfect). Companies that beat their bull earnings path gained a median 117% in three years; those below the bear path gained 2%.
- **Upside against returns:** no link at any horizon (−0.02 to +0.04). Stocks rated Buy did not reliably beat those rated Sell.
- **2025-26 was no better:** a one-year miss of 55% for March 2025 forecasts and 61% for September 2025, against 22% and 26% for price unchanged.

So the engine is a fair guide to the business and a poor price target. Details: [01](reports/01_valuation_backtest.md).

## 4. The locked test

### Primary: new companies on new dates, one year ahead

| Approach | Typical miss | Dates better than price unchanged |
|---|---|---|
| Engine as is | 57.9% | 0 of 5 |
| **New exit multiple (keep today's)** | **29.9%** | 1 of 5 |
| New multiple + velocity | 29.9% | 1 of 5 |
| New multiple + sector | 29.1% | 1 of 5 |
| Price unchanged | 26.4% | – |

By forecast date, one-year miss:

| | Sep 2022 | Sep 2023 | Sep 2024 | Mar 2025 | Sep 2025 |
|---|---|---|---|---|---|
| Engine as is | 65% | 72% | 49% | 49% | 61% |
| New exit multiple | 28% | 30% | 38% | 24% | 32% |
| Price unchanged | 23% | 37% | 25% | 23% | 27% |

It passed against the engine and failed against price unchanged. The same held at the other horizons: 22.8% against 20.7% at 6 months, 53.2% against 44.9% at 2 years, 65.3% against 59.5% at 3.

The gain over the engine is the removal of a harmful adjustment, not new forecasting skill. The new 80% range did its job a little too cautiously, holding 86 to 92% of outcomes.

### Secondary tests

Pass mark for the ranking tests: a mean link of at least 0.05 and the right sign on two thirds of dates. New companies on new dates, one year ahead:

| Test | Expected from tuning | Locked result | Verdict |
|---|---|---|---|
| Velocity ranks returns | +0.13 | +0.03, right on 6 of 12 dates | **Failed** |
| Sector score ranks returns | about +0.07 | **+0.10, right on 13 of 14 dates** | **Passed** |
| START_v3 state | +12% | −0.5%, 3 of 5 dates | Failed |
| HARD_EXIT to START_v3 | +16% | −2.1%, 3 of 5 | Failed |
| CLEAN_STAGE2 | +1% | +1.6%, 8 of 13 | Just short of the mark |
| SOFT_TRIM | −5% | +7.9%, up on 3 of 4 | Wrong direction |
| HARD_EXIT | −6% | −3.0%, down on 10 of 13 | Passed here; −0.3% (7 of 14) across all companies |
| Healthy sector + EPS up over 15% | no mark set | +3.0%, up on 10 of 13 | Supportive |
| Average-cycle earnings after a washout | better than price unchanged | 47% miss against 30%, on the one such date | Failed |

With this many secondary looks, one or two passes could be luck. The sector score is the most convincing: it was right on all four non-overlapping Septembers, and across all companies on 10 of 14 dates. It did **not** work for new companies on the older dates (average link about zero), so it is a tilt, not a law.

Across all companies, velocity did stay positive (+0.05, right on 11 of 12 dates at one year). Most of those companies were in the tuning set, so that is weaker evidence.

## 5. The upswing idea

The idea: the engine overestimates EPS and underestimates P/E; in an upswing with booming EPS, P/E re-rates hard, and out-of-favour sectors de-rate on small disappointments.

| Part of the idea | Finding |
|---|---|
| The engine underestimates P/E | **Yes.** The market's multiple was above the engine's in every group we checked |
| The engine overestimates EPS | **Not overall.** The median is on plan. It does overestimate companies whose earnings are falling, and underestimate booming ones |
| Booming EPS in a healthy sector pays | **Yes, modestly.** +3.0% over a year against the typical stock on new companies, +4.0% (11 of 13 dates) across all |
| It pays through a higher P/E | **No.** Reported P/E fell by about 6 to 7% against the typical stock. Price rose, but EPS rose more |
| Weak earnings in a weak sector get punished | **Yes.** −3.5% on new companies (down on 10 of 12 dates), −3.8% across all (9 of 13). The price falls; the reported P/E rises because EPS has shrunk |

The re-rating you can see on a chart tends to come **before** the earnings appear, in the quarter or two ahead (link 0.32 on the tuning years, positive in 5 of 6). By the time EPS is booming, the P/E is often already falling back. Hero and BEL show the early move.

## 6. Sector cycles

On the cycle sectors after September 2022, keeping today's multiple missed by 28.9% after a year against 29.1% for price unchanged: a tie. The engine missed by 65.1%.

| One-year miss | Defence | MFI / small finance | NBFC | Other metals | PSU banks | Private banks | Steel | Sugar |
|---|---|---|---|---|---|---|---|---|
| Engine | 184% | 54% | 69% | 70% | 39% | 52% | 68% | 72% |
| Today's multiple | 31% | 32% | 26% | 41% | 36% | 20% | 43% | 21% |
| Price unchanged | 37% | 28% | 28% | 42% | 46% | 21% | 28% | 25% |

- **Book value, average-cycle earnings, sector state and the upswing rule** were each tried on earlier cycles. None beat price unchanged.
- **Trailing P/E is a trap at both ends of a cycle.** Tata Steel looked expensive at 30 times tiny EPS in September 2020 and then rose 251%. It looked cheap at 3.3 times record EPS in 2022 and then rose 13%.
- **The engine's worst single error here was peak earnings times a high multiple:** Balrampur Chini at ₹172 in September 2017 was valued at ₹898, and fell to ₹76.
- We have only about one full cycle top and one bottom, and too few microfinance companies to say much about them.

Charts and tables for 15 stocks: [06](reports/06_time_marches.md).

## 7. What I would do with this

These are proposals. Each needs a decision before any code changes.

1. **Stop using fair value as a price target or a Buy/Sell trigger.** Its upside had no link with later returns.
2. **Keep the earnings paths.** Checking each result against bear, base and bull is where the engine earns its place.
3. **Replace the exit multiple with today's multiple** and show the wider, tested 80% range. The catch: fair value then sits close to the price by design, so the Buy/Sell rating loses its meaning and should be retired or rebuilt on other evidence.
4. **Never apply a rich multiple to peak cyclical earnings.** This follows from the sugar cases and was not tested as a rule.
5. **Use sector strength as a ranking tilt, not a valuation input.** It ranks stocks; it did not make fair values more accurate.
6. **Treat START_v3 and SOFT_TRIM as descriptions, not signals,** until they have more history.

## 8. Mistakes found and fixed along the way

- Owners' profit had been divided by a share count meant for total profit. An earlier claim in this work that owners' profit was the better input was wrong.
- Share counts came from annual reports not yet published on the forecast date; some recent repo data was used too early.
- Demergers, splits and share-count spikes distorted per-share figures.
- The first backtest used simplified sector states that missed 44% of real HARD_EXIT readings. The engine was rerun with the real states; headline misses moved by about 1 to 2 points.
- Filing dates during Covid were assumed rather than looked up.

Details: [07](reports/07_audit.md).

## 9. Limits

- **Survivors only.** Every company here is still listed today, so later prices look better than they really were.
- **Few independent periods.** Five one-year test dates, and only two at three years. Windows overlap.
- **Aggregate results had been seen.** Before the rules were frozen, I had seen the engine's overall results on all dates, including that leaning toward today's multiple helped. Test companies and dates were never used to fit a number, but the direction of the fix was not a blind guess.
- **Velocity coverage.** The earnings-surprise measure needs nine quarters, so it covers 1% of September 2025 forecasts and nothing before mid-2020 for the engine.
- **A 2022 filing gap** leaves trailing EPS missing for 25 to 28% of rows between December 2022 and June 2023.
- **Groups with large minority interests** have distorted P/Es (Bharti Airtel's is about 40% too low in 2021-22).
- **Related companies** (Tata, Bajaj, Adani) sit on both sides of the split.
- This is research on past data, not investment advice.

## 10. The individual studies

| | Report | One-line result |
|---|---|---|
| 01 | [Valuation backtest](reports/01_valuation_backtest.md) | Business right, price wrong |
| 02 | [Exit multiple](reports/02_exit_multiple.md) | Keep today's multiple; do not expect it to beat no change |
| 03 | [Earnings velocity](reports/03_earnings_velocity.md) | Did not hold on new companies |
| 04 | [Sector states and strength](reports/04_sector_states.md) | Strength held; the states did not |
| 05 | [Sector cycles](reports/05_sector_cycles.md) | No cycle rule beat no change |
| 06 | [Time marches](reports/06_time_marches.md) | 15 stocks, year by year |
| 07 | [Audit](reports/07_audit.md) | What was checked, found and left |
| 08 | [Stock-picking funnel](reports/08_stock_picking_funnel.md) | Relative strength does most of the work |
| 09 | [Technical labels](reports/09_technical_labels.md) | Better for skipping than for buying |
| 10 | [Entry and exit timing](reports/10_entry_exit_timing.md) | No tool calls the bottom or the top |
| 11 | [New parameters](reports/11_new_parameters.md) | Five held up; none beat relative strength |
| 12 | [Back-to-back volume](reports/12_back_to_back_volume.md) | Works only near highs, in uptrends |

Studies 08 to 12 came earlier and were not part of the locked test. How to rerun everything: [README.md](README.md).
