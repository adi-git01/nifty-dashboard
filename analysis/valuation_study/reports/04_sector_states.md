# Sector states, sector strength and the upswing idea

Sector states are the dashboard's own, rebuilt for each past date: START_v3 (early ignition, closest to Stage 1), CLEAN_STAGE2, SOFT_TRIM and HARD_EXIT. All returns are against the typical stock on the same date.

## States, one year ahead

| State | Tuning | New companies, new dates | All companies, new dates |
|---|---|---|---|
| START_v3 | +12.6% (5 of 5 dates) | −0.5% (3 of 5) | +1.8% (3 of 6) |
| HARD_EXIT to START_v3 | +15.7% (5 of 5) | −2.1% (3 of 5) | +1.6% (3 of 6) |
| CLEAN_STAGE2 | +1% (7 of 10) | +1.6% (8 of 13) | +2.5% (9 of 13) |
| CLEAN_STAGE2 held 6 months or more | +1% (3 of 3) | +0.9% (3 of 7) | +6.2% (6 of 9) |
| SOFT_TRIM | −5% (up on 2 of 3) | +7.9% (3 of 4) | +0.4% (3 of 7) |
| HARD_EXIT | −5.9% (2 of 8) | −3.0% (3 of 13) | −0.3% (7 of 14) |

Brackets show the dates on which the group beat the typical stock. START_v3's tuning result rested on 15 to 21 sector readings and was driven by a few sectors; counting each sector once, it was already flat to negative (0% to −3%). The locked result confirms that warning.

## Sector strength
The sector score is mostly the sector's 12-month relative strength, switched off when fewer than 28% of all stocks are above their 200-day average, plus a small term for company EPS growth.

| | 6 months | 1 year | 2 years |
|---|---|---|---|
| New companies, new dates | +0.08 (13 of 16) | **+0.10 (13 of 14)** | +0.07 (8 of 10) |
| Top fifth against the typical stock | +3.3% | +7.7% (12 of 14) | +13.3% (10 of 10) |
| New companies, old dates | +0.04 (7 of 12) | 0.00 (8 of 12) | −0.02 (5 of 12) |

It is a ranking signal. Used inside the fair value it moved the one-year miss only from 29.9% to 29.1%, on 3 of 5 dates. Windows overlap, so 14 dates are about four separate years.

## The upswing idea, one year ahead

| Known on the date | New companies, new dates | P/E change |
|---|---|---|
| Healthy sector, EPS up over 15% | **+3.0% (10 of 13)** | −6% |
| Healthy sector, EPS not booming | +0.5% (8 of 13) | +6% |
| HARD_EXIT, EPS up over 15% | −0.9% (7 of 12) | 0% |
| HARD_EXIT, EPS falling | **−3.5% (2 of 12)** | +7% |

The ordering is what the idea predicts, about 6 to 7 points a year from best to worst. The mechanism differs: the gain comes through earnings, not a higher reported P/E. On new companies over the older dates the healthy-and-booming group did not lead (−0.7%, 6 of 11).

## HARD_EXIT in healthy and washed-out markets
In a healthy market it lagged by 3.4% on new companies (10 of 12 dates) but only 0.6% across all. There was one washed-out date, March 2025, where it matched the market. In tuning, HARD_EXIT after the Covid crash was followed by a rebound. The rule's harsh treatment near market lows, as with Hero, looks wrong, but it rests on very few episodes.

Code: `../pipeline/exitpe/agents/sector/`. Output: `../results/exit_multiple/LOCKED_secondary.txt`.
