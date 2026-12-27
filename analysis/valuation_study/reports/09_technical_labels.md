# Technical labels as buy and skip rules

Written in December 2026, before the locked valuation test. Scripts: `../pipeline/funnel/`. Results: `../results/funnel/`. The stock list is today's, so failed companies are missing and absolute returns are flattered; comparisons between tools stay fair.

The technical (forensics) labels work best as reasons **not** to buy, not as reasons to buy. Required as a buy condition, every one I tested lowered portfolio returns. Used to skip a stock, dropping "far overhang" and "VETO" names helped slightly.

Same setup as before: weekly replay, about 290,000 liquid stock-weeks from 2018 to 2026. The "good pool" below means V3B top 20%, Stage 2 and above the 200-day average.

## 1. Each label on its own

Extra 6-month return compared with the average liquid stock, then compared with the good-pool average.

| Label | All stocks | Years positive | Inside the good pool | Verdict |
|---|---|---|---|---|
| **BUY NOW** | +2.5% | 9 of 10 | +1.1% (7 of 10) | Works, modestly |
| BUY ON TRIGGER | +3.2% | 5 of 10 | +0.1% | Too rare (0.8% of weeks) and unreliable |
| WAIT | +1.5% | 9 of 10 | −0.8% | Neutral |
| **WATCH** | **−1.1%** | 1 of 10 | −1.3% (3 of 10) | Consistent mild negative |
| Gate-1 pass / fail | +2.3% / **−1.4%** | 9 of 10 / 1 of 10 | +0.6% / −1.4% | Fail is the useful signal |
| Event GO | +0.6% | 7 of 10 | +0.7% | Weak |
| **Event VETO** | −0.6% | 2 of 10 | −1.4% (3 of 10) | Works as an exclusion |
| FADE / MIXED anchor | −2.1% / −1.7% | | −4.5% (MIXED) | Negative, but rare |
| **CLEAN AIR** | +0.9% | 7 of 10 | −0.1% | Not a buy signal by itself |
| **INSIDE shelf** | +1.1% | 7 of 10 | **+0.9%** | Slightly positive |
| NEAR OVERHANG | +0.5% | 5 of 10 | −1.1% (3 of 10) | Raises crash odds by 1.5× in the pool |
| **FAR OVERHANG** | **−2.1%** | **1 of 10** | **−2.5%** | **The clearest avoid label**; crash odds 1.56× in the pool |
| ABSORPTION pullback | −0.8% | 3 of 10 | −0.8% | **Doesn't work** |
| DISTRIBUTION pullback | +0.3% | 6 of 10 | −0.1% | No penalty, so the label doesn't mean what it claims |
| NEUTRAL pullback | +0.8% | **10 of 10** | +1.3% (7 of 10) | Better than either named signature |
| Shakeout | +0.3% | 5 of 10 | +1.3% | Noise |
| BUY NOW + INSIDE shelf | +3.6% | 7 of 10 | **+2.7%** | Best pairing; doubler odds 2×, but rare |

Inside the good pool, the year-by-year effects are only ±1–3 points and often flip sign. The rank already does most of the work; the technical labels fine-tune it.

## 2. The forensics stop is usually too tight

| Stop distance | How often the 6-month low broke the stop | Extra 6-month return |
|---|---|---|
| Under 5% | **84%** | −0.4% |
| 5–8% | 68% | 0% |
| 8–12% | 57% | +0.9% |
| 12–20% | 44% | +2.7% |
| Over 20% | 27% | +4.6% |

Stops under 8% get hit most of the time, and a wide stop simply marks a strong, extended stock. That fits the earlier finding that exits are the weak point. Treat the forensics stop as a guide for position size, not a hard sell level, or set a minimum of about 10–12%.

## 3. Tested as a portfolio

Base is V3B top 20% + skip HARD_EXIT industries + market throttle. Figures are extra yearly return over the equal-weight portfolio, with 20 positions.

| Entry rule | All years | 2022–23 (validation) | 2024–26 (holdout) | Sharpe | Worst drawdown |
|---|---|---|---|---|---|
| Base | +13.2 | +7.1 | +11.8 | 1.27 | −30% |
| **Base, skipping FAR OVERHANG** | **+14.8** | **+13.4** | **+14.5** | **1.32** | −30% |
| Base, skipping VETO | +12.0 | +7.8 | +12.9 | 1.22 | −29% |
| Base, skipping both | +13.6 | +11.9 | +9.9 | 1.27 | −30% |
| Base + require BUY NOW | +10.8 | +2.2 | +9.4 | 1.20 | −29% |
| Base + require Gate-1 | +9.7 | +4.2 | +9.1 | 1.14 | −33% |
| Base + require CLEAN AIR | +10.2 | +3.6 | +12.8 | 1.15 | −33% |

With 10 positions the pattern held: skipping both labels had the best Sharpe (1.30), and every "require" rule cost 3–4 points.

Requiring a label hurts because it delays or blocks entries into the strongest names. The good moves happen before the chart looks tidy.

## What to keep and what to drop

- **Use as filters (skip the stock):** FAR OVERHANG; also VETO, Gate-1 fail and WATCH.
- **Use only as tie-breakers** when there are more candidates than slots: BUY NOW, INSIDE shelf, and especially the two together.
- **Don't rely on:** ABSORPTION / DISTRIBUTION signatures, Shakeout, BUY ON TRIGGER, CLEAN AIR as a buy reason, or tight stops.

The updated funnel is V3B top 20%, skip HARD_EXIT industries, skip FAR OVERHANG, throttle-scaled positions, and the same exits as before (but no stop tighter than about 10%).
