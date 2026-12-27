# Earnings velocity

**Question:** does the quarterly rate of EPS change explain the exit P/E? **Answer:** no, once today's P/E is known. It ranked later prices modestly in tuning, and most of that vanished on new companies.

## What was measured
Twenty-six definitions built from original quarterly filings: year-on-year growth in EPS, core profit, operating profit and sales; acceleration; slope; streaks; quarter-on-quarter change; run-rate against the trailing year; and surprise against the company's own pattern. Best in tuning was the **core-profit surprise**: this quarter's core profit change against the company's usual change.

## Tuning (678 companies, June 2019 to March 2022)

| Known today | Link with 6-month price | 1-year price | Link with 1-year exit P/E, given today's P/E |
|---|---|---|---|
| Core-profit surprise | +0.21 (6 of 7 dates) | +0.13 (5 of 5) | −0.15 |
| Core profit, year on year | +0.14 (8 of 12) | +0.08 (7 of 10) | −0.08 |
| EPS, year on year | +0.14 (8 of 12) | +0.04 (7 of 10) | −0.04 |
| Core profit acceleration | +0.02 (8 of 11) | +0.04 (6 of 9) | −0.19 |
| Trailing-year EPS growth | +0.01 (5 of 9) | −0.15 (6 of 7 negative) | +0.16 |

With shuffled outcomes, the best of 26 definitions stays under 0.08 at six months and 0.10 at one year 95% of the time.

## Locked results for the core-profit surprise

| | 6 months | 1 year |
|---|---|---|
| New companies, new dates | +0.03 (8 of 14) | +0.03 (6 of 12) |
| All companies, new dates | +0.07 (14 of 14) | +0.05 (11 of 12) |
| New companies, old dates | +0.08 (6 of 8) | +0.04 (6 of 8) |
| Top fifth against the typical stock, new companies, new dates | +1.9% | −0.1% |

It fails the pass mark where it matters. Adding it to the exit multiple left the one-year miss at 29.9%.

## Why booming EPS does not lift the P/E
In tuning, the fifth of companies with the fastest EPS growth over the year saw EPS rise about 175%, the price about 58%, and the P/E **fall** about 44%. Much of this is arithmetic: when EPS jumps, the P/E falls unless the price jumps as much. The market pays for growth ahead of the results.

What does link strongly with price is the velocity **at the end** of the period (+0.46, 10 of 10 dates). That is not known in advance, and today's velocity says little about it.

Code: `../pipeline/exitpe/agents/velocity/`. The `*_slope` columns in the data are stored with the wrong sign; no frozen rule uses them.
