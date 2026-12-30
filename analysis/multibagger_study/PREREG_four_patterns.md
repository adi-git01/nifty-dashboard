# Four patterns: definitions fixed before the test

Written and committed before any result was computed. One threshold per condition, no changes afterwards.

## Set-up
- Panel: point-in-time NSE stocks, December 2016 onwards (market caps, needed for matching, do not exist earlier).
- Cohorts: formed on 1 December, held one year, no overlap. Early era 2016-2019, later era 2020-2024. The 2025 cohort
  (outcome in 2026) is reported separately and plays no part in the verdict beyond its sign.
- Hit: one-year return above +50%. Loss: below -20%.
- Peers: for each pick, the 15 closest stocks on that date by rank of market cap and of volatility, taken from stocks with
  the same inputs that do not show the pattern.
- Financial companies are left out of all four (operating margin, CWIP and net debt do not describe them).
- Quarterly results start with the June 2018 quarter, so year-on-year quarterly tests start with the December 2019 cohort.
  To cover 2016-2018, patterns 1, 2, 3 and 4a are also run with the last full year's figures in place of the
  latest quarter's ("annual version"), over all cohorts, reported on its own line.

## Not available, and what is done about it
- Gross profit and gross margin: not in any source here. Those conditions are DROPPED in 1 and 2 (in 2, operating margin
  no more than 100 bps lower stands in). The gross-margin-leads-operating-margin bonus test cannot be run.
- Quarterly CWIP and debt: companies report balance sheets half-yearly and the data is yearly. The prior year-end is
  used for "prior four-quarter peak".
- Cash: not available, so gross borrowings stand in for net debt.
- Shareholder counts start in December 2023: the absorption bonus test has one finished cohort only.

## Patterns
1. **Hidden-margin pass-through**: operating profit +30% or more on a year ago; operating margin within +/-100 bps;
   and ROCE up 3 points or more, or sales / total assets up 10% or more (last full year).
2. **Dormant CWIP wake-up**: prior year-end CWIP at least 25% of net block; CWIP since down 20% or more; net block up;
   operating margin no more than 100 bps lower on a year ago.
3. **Coiled growth**: price 15-35% below its 52-week high; 60-day volatility below 0.75 x 252-day; sales +25% and
   operating profit +25% or more. Split by P/E at or below 1.25 x, and above 1.5 x, its own median of the past
   three to five years.
4. **(a) Sign flip**: operating margin below 3% a year ago, 5% or more in each of the last two quarters, sales +15% or more.
   Annual version: below 3% last year, 5% or more this year.
   **(b) De-leveraging**: borrowings / market cap at least 0.35 at formation; borrowings down 25% or more over the year;
   operating cash flow at least as large as the fall in borrowings; share capital up less than 10%.
5. **Bonus, absorption**: market cap below Rs 15,000 cr; FII + DII holding up by at least 10% of the non-promoter float over a
   year; number of shareholders down 10% or more.

## Pass mark
All four needed: matched edge of at least +5 points in the pooled 2020-2024 picks; ahead of peers in at least 4 of the 5
cohorts with picks; at least two standard deviations better than random picks of the same size; and a positive matched edge
in 2025. Fewer than 50 picks in 2020-2024 = "too few to judge", whatever the numbers.

## Added 30 December 2026, before running it
**5b. Absorption inside a pullback**: pattern 5 with the price 15-35% below its 52-week high (the band already used in
pattern 3). Nothing else changes. The original absorption result (5 picks) was known when this was written; with one
finished cohort it can only be described, not judged. Patterns 1-4 are re-run unchanged to confirm the first results.
