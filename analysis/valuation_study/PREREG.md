# Locked tests, written down before the locked files were scored (27 Dec 2026)
Locked = companies never used for tuning (hash split, 30%) and all forecast dates from 1 Sep 2022. The engine's own aggregate results on all dates had been seen in the first backtest; the four frozen rules had not been scored on any locked row.
T1 PRIMARY. 1-year typical miss, new companies AND new dates: new exit multiple (= today's multiple) against (a) the engine as is and (b) price unchanged. It "beats" a rival only if its miss is lower AND it wins most dates.
T2. Do the velocity, sector and cycle adjustments lower that miss further?
T3. Velocity score (core profit surprise): within-date rank correlation with the next 6-month and 1-year price change, wide quarterly panel. Expected from tuning: +0.21 and +0.13. Holds if positive on at least two thirds of dates with a mean of at least 0.05.
T4. Sector score: same measure. Expected about +0.07 at 1 year. Same bar.
T5. Dashboard states: median 1-year return against the date's median stock. Expected: START_v3 +12%, HARD_EXIT to START_v3 +16%, CLEAN_STAGE2 +1%, SOFT_TRIM -5%, HARD_EXIT -6%. Holds if the sign matches on at least two thirds of dates. Also shown with each sector counted once.
T6. User's upswing idea: EPS growth above 15% in a START_v3 or CLEAN_STAGE2 sector, next-year return and P/E change against the date's median.
T7. HARD_EXIT in a healthy market (whole-market breadth 28% or more) against a washed-out one (below 28%).
T8. Crash clue, cycle sectors only: average-cycle earnings x the stock's own past normal P/E, against today's P/E, when median sector breadth is below 25%.
T3 to T8 are secondary. With this many looks, one or two would pass by luck.
