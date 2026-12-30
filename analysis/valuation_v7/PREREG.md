# Fair value engine v7: rules fixed before any model was fitted (28 Dec 2026)
Three layers: (A) warranted value today: what the market pays for a business with these fundamentals; (B) business path: EPS and book value ahead;
(C) price path at 6m/1y/2y/3y with bear/base/bull taken from past forecast errors.
- Walk-forward: at each date only outcomes that had already finished may train. Every company is predicted by a model that never saw that company (5 company groups).
- Design choices use DEV only: outcomes finished by 1 Sep 2022, company folds 3-9. FINAL = forecast dates from 1 Sep 2022 (all companies), read once with one frozen design; folds 0-2 also reported apart.
- Yardsticks: price unchanged; steady drift known at the time; engine v6.1 (same rows).
- Main measure: typical miss = exp(median|ln(actual/forecast)|)-1, by date; dates won. Also rank link of upside with later return, top fifth minus bottom fifth, share inside bear-bull (target 80%).
- PASS price: lower mean dated miss than price unchanged AND at least 2/3 of dates at 1y,2y,3y. PASS ranking: mean link >=0.05, right sign on >=2/3 of dates. PASS range: 75-85% inside. PASS business: EPS miss below v6.1 path and below last EPS +10% a year.
- Known caveats: only companies still listed today; these dates were seen in aggregate in earlier work.
FROZEN Mon Dec 28 09:34:11 UTC 2026: price centre = 8%/yr + pooled edge (mean of lin/gbm/l1 at .5,1,2y, scale h^.75, multiplier 1); range = past 10/90% errors scaled by own volatility; EPS = half (+10%/yr) half model
