# Earnings velocity and exit P/E: training-only result
Final files, 8,585 velocity rows, 678 companies, as-of Jun-2019 to Mar-2022. All correlations are rank correlations within a date: median across dates, then dates with the same sign.

**Verdict.** Quarterly velocity does not improve the exit multiple once today's multiple is kept. It does rank 6-12 month PRICE changes modestly; the best definition is the earnings surprise `core_sue`. The gain comes through EPS, not through a higher reported P/E.

| Today's feature | Price 6m | Price 1y | Price 2y | Exit P/E given start P/E 6m | 1y | 2y |
|---|---|---|---|---|---|---|
| core surprise (sue) | +0.21 6/7 | +0.13 5/5 | -0.12 (1 date) | -0.18 7/7 | -0.15 4/5 | -0.22 (1) |
| EPS surprise | +0.17 6/7 | +0.12 5/5 | -0.15 (1) | -0.19 7/7 | -0.13 4/5 | -0.07 (1) |
| core yoy | +0.14 8/12 | +0.08 7/10 | +0.03 3/6 | -0.27 10/12 | -0.08 9/10 | -0.03 5/6 |
| EPS yoy | +0.14 8/12 | +0.04 7/10 | +0.04 3/6 | -0.21 10/12 | -0.04 6/10 | -0.06 4/6 |
| sales yoy | +0.09 9/12 | +0.04 7/10 | +0.03 3/6 | -0.09 10/12 | +0.04 6/10 | -0.02 4/6 |
| core acceleration | +0.02 8/11 | +0.04 6/9 | +0.02 3/5 | -0.13 10/11 | -0.19 7/9 | -0.07 4/5 |
| core slope (sign corrected) | +0.09 7/9 | +0.04 4/7 | -0.03 2/3 | -0.21 9/9 | -0.11 6/7 | +0.04 2/3 |
| EPS streak (npos) | -0.10 6/9 | -0.16 7/7 | -0.20 3/3 | -0.04 5/9 | +0.11 5/7 | +0.09 2/3 |
| run-rate | +0.04 8/12 | +0.03 6/10 | -0.02 3/6 | -0.37 12/12 | -0.27 9/10 | -0.24 6/6 |
| trailing-year EPS growth | +0.01 5/9 | -0.15 6/7 | -0.14 3/3 | +0.03 5/9 | +0.16 5/7 | +0.07 3/3 |

Shuffled outcomes: best of 26 definitions stays under 0.077 (6m) and 0.097 (1y) 95% of the time. 3 years has two dates only. Dropping 2020-09 and 2021-09 changes the medians little (p1.txt).

1. **Level.** Weak. Within date x sector, core yoy vs ln P/E -0.03; vs price over two-year average EPS +0.11 (8/9); vs the engine's own multiple +0.12 (4/4). Trailing EPS growth vs P/E is -0.30, which is mechanical.
2. **Engine error, 1y.** ln(mstar/m0): core yoy +0.01 (2/4). ln(mstar/m_base): core yoy +0.30 (3/4). Velocity explains the engine multiple's error because today's multiple already contains it.
3. **End velocity.** 1y: end core yoy vs price +0.46 (10/10), start +0.09; end vs exit P/E -0.05. Start-to-end persistence of core yoy: +0.21 at 6m, -0.19 at 1y, -0.17 at 2y.
4. **EPS boom vs P/E.** Top fifth by 1y EPS growth: EPS +1.01 log, price +0.46, P/E -0.58. Bottom fifth: EPS -0.35, price +0.04, P/E +0.43. With EPS growth swapped between companies, the negative link between velocity and re-rating disappears (core yoy 6m: -0.20 real, +0.07 swapped), so it is mostly arithmetic.
5. **Formula, out of fold** (leave out date and company fold; slope refitted, feature chosen on all of train). Engine 1y, today's multiple kept: error 0.376 to 0.391 with core_sue (2 dates); core yoy 0.410 to 0.428 (4 dates). No definition gave a useful gain. On the wider panel core_sue cuts price error 0.229 to 0.226 (6m) and 0.360 to 0.355 (1y).

**Frozen.** ln multiple += 0.05 x clip(core_sue/2, -1, 1), horizons up to 1 year, else 0. `velocity_score` = core_sue clipped at +/-5 (NaN when missing). Hand-set size. On the engine at 1y with today's multiple: mean miss 0.3853 to 0.3847, median 0.3147 to 0.323; 6m worse, 0.2438 to 0.2469.

**Data notes.** `*_slope` is stored sign-inverted; corrected here, unused in the formula. Engine rows for 2017-09 and 2018-09 have no velocity; for 2020-03-31 the 1 Mar 2020 values were borrowed in the fits. core_sue needs nine quarters, so it covers 13% of engine rows and in practice two engine dates (2020-09, 2021-09), both Covid-distorted.
