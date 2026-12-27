# Valuation backtest: bear, base and bull against what happened

## Setup
- The dashboard's own valuation engine (`utils/valuation.py`) was run as of 12 dates from September 2017 to March 2026, using only prices, accounts and sector states public on each date.
- Each run gave bear, base and bull values at 6 months, 1, 2 and 3 years. Each was compared with the later price and the later business figure: EPS for most companies, book value for lenders, operating profit for asset-heavy ones.
- Forecasts that failed the engine's own sanity checks, or whose price history had an unexplained jump, were dropped.
- March 2020 uses 31 March, so its one-year window starts near the Covid low.

This is the corrected second version, rerun with the dashboard's real sector states. First-version figures are in `../results/valuation_backtest/version1_summary.txt`.

## Results by start date, one year ahead

| Forecast made | Engine's miss | Price-unchanged miss | Median price change | Above bull | Below bear |
|---|---|---|---|---|---|
| Sep 2017 | 61% | 25% | −1% | 52% | 13% |
| Sep 2018 | 64% | 41% | −28% | 28% | 31% |
| Sep 2019 | 69% | 28% | +5% | 47% | 17% |
| Mar 2020 | 122% | 94% | +94% | 76% | 1% |
| Sep 2020 | 97% | 61% | +60% | 72% | 2% |
| Sep 2021 | 65% | 26% | 0% | 50% | 10% |
| Sep 2022 | 68% | 28% | +21% | 52% | 9% |
| Sep 2023 | 73% | 38% | +35% | 59% | 8% |
| Sep 2024 | 48% | 27% | −14% | 37% | 14% |
| Mar 2025 | 55% | 22% | +6% | 51% | 6% |
| Sep 2025 | 61% | 26% | 0% | 52% | 10% |

The engine lost to price unchanged on every date. Over one year its base value was the closer of the two on only 29% of forecasts.

## Did beating the plan pay?

| Business outcome after 3 years | Companies | Median price change | Price ended above bull |
|---|---|---|---|
| Below the bear path | 1,361 | +2% | 16% |
| Bear | 416 | +37% | 29% |
| Base | 908 | +56% | 42% |
| Bull | 337 | +76% | 64% |
| Above the bull path | 1,192 | +117% | 82% |

This is the strongest result in the study. The hard part is knowing in advance which companies will beat the plan; the engine's upside figure does not tell you.

## By type and size
- **Three-year miss by type:** commodities 134%, cyclicals 118%, asset-heavy 95%, lenders 93%, ordinary 84%, steady compounders 83%.
- **Three-year miss by size:** micro 106%, small 105%, mid 93%, large 82%.
- **Where the engine is most stingy, one year:** prices ended 53% above base for mid caps and 49% for large caps, against 18% for micro caps.

## Hero MotoCorp, March 2025
The engine used 15.4 times earnings: its own history said 20.8, peers 15.1, and because the sector was in HARD_EXIT peers got 75% of the weight, followed by a net 10% cut. The one-year base was ₹3,327 and bull ₹4,128. The price went from ₹3,681 to ₹5,710. EPS grew 32% (perhaps 15% without a likely one-off), so most of the rest was re-rating. The HARD_EXIT rule cut the multiple hardest close to the bottom.

Tables: `../results/valuation_backtest/`. Scripts: `../pipeline/valbt/` (first version, shared code) and `../pipeline/valbt2/` (final).
