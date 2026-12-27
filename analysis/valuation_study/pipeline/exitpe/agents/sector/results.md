# Sector state, booming earnings and the exit multiple (train files only, final READY data)
Velocity: 8,585 rows, 678 companies, 12 quarterly dates 2019-06..2022-03, overlapping windows (about 5-6 independent 6m, 3 independent 1y, 1-2 independent 2y periods). Engine: 6 dates 2017-2021. Sector up/out = top/bottom third by 12m relative price. Boom = EPS yoy (symmetric) >= +0.30, fall <= -0.10. All figures are log points.

**1. Engine bias.** Actual/planned earnings: median +0.02 (1y), -0.03 (2y), -0.07 (3y). Multiple paid on actual earnings vs engine's: +0.31, +0.36, +0.27; the 1y gap is positive on 5 of 6 dates, the 2y gap on 3 of 5. Engine's multiple is 0.27-0.30 below today's.
By company state (1y+2y+3y pooled, n rows): boom 483: earnings +0.19, multiple +0.31; flat 361: +0.01, +0.60; falling 468: -0.12, +0.56. By sector: up 1,180: +0.05, +0.33; mid 974: +0.01, +0.32; out 855: -0.04, +0.43.
The engine sets boomers 0.35 below today's multiple and falling-EPS names 0.13 below (1y rows).
Caution: ln(mstar/m_base) uses PLANNED earnings, so it mixes in the earnings miss; the multiple gap above removes it (= ln(mstar/m_base) - be), and needs positive actual earnings (2-5% are losses).

**2. Same-period link.** Slope of price change on EPS change, |EPS change| <= 0.5: 1y EPS up: upswing 0.83 / out-of-favour 0.56; EPS down: about 0 for both. All below 1 at 6m and 1y, so P/E partly offsets EPS. The slope is sensitive to range (0.27 vs 0.17 on the full range); shuffled-EPS placebo 0.00. Upswing steeper on 4 of 5 dates at 1y, 3 of 7 at 6m; shuffling sector labels gives a gap this big 11% of the time. 2y rests on one or two dates.
If the sector rises DURING the period: EPS +10..30% goes with 1y P/E +0.21 vs -0.13 where the sector falls. Known only afterwards, and partly circular (sector price is made of these prices).

**3. Predictive table**, price vs date median, median of rows (share of dates > 0):
| sector / company | 6m | 1y | 2y |
|---|---|---|---|
| up / boom | +0.054 (7/11) n759 | +0.014 (4/9) n564 | -0.023 (3/5) n115 |
| up / flat | +0.030 (7/11) | +0.037 (5/9) | +0.004 (3/5) |
| up / fall | -0.033 (4/9) | +0.018 (4/7) | -0.014 (2/3) |
| mid / boom | +0.032 (7/11) | +0.016 (6/9) | -0.088 (2/5) |
| mid / flat | -0.005 (5/12) | +0.011 (5/10) | +0.023 (3/6) |
| mid / fall | -0.059 (1/11) | -0.045 (5/9) | -0.005 (4/5) |
| out / boom | -0.013 (5/9) | -0.023 (2/7) | +0.044 (2/3) |
| out / flat | -0.035 (3/11) | -0.081 (3/9) | -0.087 (2/5) |
| out / fall | -0.026 (2/12) | -0.031 (4/10) | +0.038 (5/6) |
P/E of up/boom then FALLS relative to the date median: -0.070 at 6m (positive on 2/11 dates), -0.004 at 1y. Out + EPS yoy -0.3..0: price -0.045 (6m, n144), -0.061 (1y, n94), but P/E +0.04 / +0.08: price lag, not de-rating.

**4. Definitions** (mean rank correlation with next 6m / 1y return): price trend 0.07/0.08, breadth 0.07/0.05, earnings yoy 0.06/0.06, earnings breadth 0.06/0.04, earnings acceleration -0.01/0.03, price+earnings+breadth combination 0.10/0.09, company EPS + sector trend 0.11/0.08. At 2y all are near 0. Early vs mature upswing: 6m +0.04 (5/8) vs +0.06 (9/12); 1y -0.03 (2/6) vs +0.03 (5/10): no early-stage edge.
**Dashboard states (st_state), 1y price vs date median, average of dates.** Velocity: START_v3 +0.106 (4/4 dates, n115), CLEAN_STAGE2 +0.008 (7/10), SOFT_TRIM -0.048 (2/3), HARD_EXIT -0.061 (2/8). Engine dates: +0.028 (1/2), +0.022 (3/5), +0.030 (1/2), -0.009 (2/6). START is 15 sector-dates; counted by sector its median is 0.00. P/E after START -0.02 (1/3). EPS growth: START +0.13 (3/3), HARD_EXIT -0.08 (0/8). From HARD_EXIT to START: +0.148 (4/4), engine +0.024 (1/2). CLEAN held 6m+: 6m +0.091 (5/5), 1y +0.013 (3/3); engine 1y +0.005 (1/2). State x earnings: CLEAN+boom 6m +0.042 (8/9), CLEAN+weak -0.022 (2/11); at 1y +0.005 and -0.044.
**Market healthy vs washed out** (gap vs all other stocks). Bottom-third sector, healthy (b200 >= 0.5): 6m -0.034 (negative 6/8), 1y -0.064 (6/7). Washed (b200 <= 0.30): 1y 2019-09 -0.11, 2020-06 +0.19; engine 2019-09 -0.21, 2020-03 +0.19. HARD_EXIT, healthy: 1y -0.077 (4/5); engine -0.027 (2/3). Boom in upswing, healthy: 6m +0.034 (positive 6/8), 1y -0.019 (3/7); washed: one velocity date and one engine date, no pattern. Every engine row at 2020-03-31 with a state is HARD_EXIT, so that date cannot test the label.

**5. Formula, tested on held-out dates and companies** (no overlapping windows). Gain in mean absolute log error / rank correlation: vs today's multiple -0.010 / -0.08 (better 3/9); vs no price change, engine rows -0.010 / -0.07 (3/9), velocity rows 0.000 / +0.07 (21/28). Without 2020-09 and 2021-09: velocity +0.003 / +0.10 (19/23); engine -0.015 (one cell only). 15 forms were compared on 5 targets, so the best one is flattered. **No accuracy gain.** Interaction (upswing x boom) adds nothing.
Switch at b200 0.28 was picked on train: rank correlation 0.04 -> 0.07 on velocity, but no help on engine rows. It in effect encodes one episode, Covid.
Frozen: A=0.10, B=0.02, B200_MIN=0.28 (rounded from 0.107 / 0.022).

**Cycles** (1y vs date median): Sugar +0.40 (6/7), Steel +0.22 (7/9), private banks -0.18 (1/7), NBFC +0.01 (2/7). Each is one historical cycle, so not a rule.
