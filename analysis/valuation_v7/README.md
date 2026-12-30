# Fair value engine v7 (research build, not wired into the dashboard)

Prices to 24 December 2026. 1,409 stocks valued: [fair_values_2026-12-24.csv](fair_values_2026-12-24.csv). Rules: [PREREG.md](PREREG.md). Full output: [results.txt](results.txt).

## Result
Forecast dates from September 2022, same stocks, dates and prices for every method. "Miss" is the typical gap between forecast and later price.

| After | Price unchanged | v6.1 | v7 | v7 beats unchanged | v7 beats v6.1 |
|---|---|---|---|---|---|
| 1 year | 30.1% | 32.3% | **29.5%** | 6 of 14 dates | 13 of 14 |
| 2 years | 46.7% | 45.6% | **42.9%** | 6 of 10 | 7 of 10 |
| 3 years | 63.7% | 57.6% | **52.4%** | 6 of 6 | 6 of 6 |

- **Against the pass marks:** price passed at 3 years only. Ranges passed (80 to 83% inside). EPS passed against v6.1 at every horizon and against "+10% a year" on 13/14, 9/10 and 5/6 dates.
- **Ranking, all stocks:** link +0.13 at 1 year (13/14 dates), +0.18 at 2 (10/10), +0.16 at 3 (6/6).
- **Ranking, only stocks v6.1 can value:** +0.04 (9/14), +0.07 (9/10), +0.05 (5/6). Most of the ranking power is in avoiding weak companies v6.1 refuses to value.
- **Size:** no ranking power in the top 250 since 2022, though the tuning years showed it there. Do not use the gap for those stocks.
- **Steady 8% growth for every stock** scores 29.4%, 42.7% and 53.5%. Almost all of v7's price accuracy is that growth; the stock-specific part adds ranking, not accuracy.
- **Ceiling:** perfect knowledge of EPS a year ahead, at today's P/E, misses by 36%. Perfect knowledge of the market's move misses by 26%.

## How it works
1. **Worth today:** what the market pays for similar fundamentals, learned from other companies on that date.
2. **Business path:** 10% EPS growth, adjusted halfway toward a learned company-specific difference.
3. **Price path:** 8% a year plus a learned edge from valuation, growth, quality, price trend, sector strength and risk. Low and high come from past errors, scaled by the stock's own volatility.

Fair value today is the price at which only an average stock's return is expected over two years.

## Limits
- Only companies still listed today, so results are flattering for every method, most of all for micro caps.
- Few independent periods: four separate one-year windows and about two at three years.
- These dates had been seen in aggregate in earlier work, and the 8% growth rate was chosen knowing that. The test has now been read; further tuning needs new data.
- EPS low/high ranges are pooled across companies and too wide for steady ones.
- The scripts need the price and filing files built by `analysis/valuation_study/pipeline`; paths point at the build machine.

Order: `panel.py`, `ext.py`, `warrant.py`, `paths.py all <0.5|1|2|3>`, `run61.py <date>`, `final.py`, `diag.py`.
