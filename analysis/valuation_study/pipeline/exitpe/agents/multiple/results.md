# Exit multiple calibration (training data only: 589 companies, 6 start dates, 5,984 forecast x horizon rows)

**Answer: drop the pull toward the engine's "fair" multiple and keep today's multiple.** That cuts the 1y miss from 0.55 to 0.33. It does not beat assuming no price change. Fair-value upside does not rank later returns.

PRIMARY variant to test: `formula.exit_multiple`.

## Miss = median |ln(later price / fair value)|
| | 6m | 1y | 2y | 3y | How obtained |
|---|---|---|---|---|---|
| Engine as is | 0.476 | 0.551 | 0.655 | 0.660 | no fit |
| No change (b) | 0.204 | 0.328 | 0.537 | 0.478 | no fit |
| Price +12%/yr (c) | 0.215 | 0.331 | 0.503 | 0.489 | no fit |
| **Today's multiple (d) = PRIMARY, `simple`** | 0.210 | 0.334 | 0.507 | 0.506 | no fitted centre |
| `rich`: today's multiple, half of growth handed back | 0.212 | 0.329 | 0.502 | 0.466 | 0.5 picked in-sample from a grid |
| Fitted blend weight per horizon | 0.211 | 0.340 | 0.513 | 0.532 | out-of-fold |
| Fitted half-life | 0.211 | 0.334 | 0.509 | 0.507 | out-of-fold; best half-life = infinite |
| Fitted growth hand-back | 0.218 | 0.341 | 0.532 | 0.512 | out-of-fold |
| Blend + own/peer anchor | 0.215 | 0.340 | 0.510 | 0.524 | out-of-fold |
| Weight by type / by cap | .214/.215 | .337/.354 | .521/.509 | .533/.527 | out-of-fold |
| Separate premium/discount fade | 0.226 | 0.360 | 0.542 | 0.539 | out-of-fold |
| Blend + market intercept | 0.236 | 0.368 | 0.571 | 0.538 | out-of-fold; worst, it fits the 2020-21 rally |

Out-of-fold = one date and one fifth of companies held out together. Start dates beaten by PRIMARY vs no change: 2/6, 2/6, 3/5, 1/3. `rich` beats PRIMARY on 13 of 20 date-horizons, mainly the ones where the market fell.

## Where the engine is wrong
- It sits low: the median stock traded 29% above its multiple (ln 0.25), and the price ended 32% (ln) above its 1y value.
- Miss grows with distance from today's multiple: 0.32 at 1y when the stock is 0-20% above the engine multiple, 0.74 at ln 0.5-1.0, 1.46 beyond that.
- Worst groups at 1y: EV/EBITDA names 0.65, cyclicals 0.65, commodity 0.64, lowest-ROCE quarter 0.72.
- Shuffling returns between companies on the same date leaves its miss unchanged (0.548 vs 0.551 at 1y).

## Persistence of ln(today's / engine multiple), within date
| | 6m | 1y | 2y | 3y |
|---|---|---|---|---|
| On forecast earnings (sets the formula) | 1.03 | 1.01 | 1.01 | 1.12 |
| 90% range (company bootstrap) | 1.00-1.04 | 0.99-1.04 | 0.94-1.07 | 1.06-1.26 |
| On actual later earnings, P/E names (diagnostic) | n/a | 0.73 | 0.66 | 0.77 |

No half-life fits. Actual P/Es do fade by about a quarter to a third, but the price does not give it back: earnings of highly rated stocks moved to fill the gap. A slope near 1 is also what shuffled returns give (1.00-1.05), so this shows the engine's view carries no information, not that premiums are deserved.

## Ranking skill (mean within-date Spearman of upside with later return)
Engine -0.04, -0.02, 0.01, -0.08. PRIMARY 0.01, 0.00, 0.00, -0.02. Shuffled 90% range is about +/-0.04 (3y +/-0.07). Of about 27 as-of features, none kept one sign with useful size across dates.

## Frozen formula
- mult_base = m0 (fallbacks: (price-K)/E0, then m_base). `rich`: m0 x (E0/E_base)^0.5.
- sd = s_h x cap factor. s = 0.32, 0.52, 0.77, 0.82 (`rich` 0.32, 0.50, 0.75, 0.75). Cap factor: Large 0.75, Mid 0.92, Small and Micro 1.21 (`simple` uses none).
- 80% interval = FV_base x exp(+/-1.2816 sd). Bear/bull multiples solve E_s x mult_s + K = interval end, limited to bear <= base <= bull (binds on 0.8% of rows each side).
- Out-of-fold coverage with cap scaling: 81%, 80%, 81%, 79%. The engine's own bear-bull range held 34%, 34%, 35%, 42%. Cap scaling improved the interval score on 16 of 20 date-horizons.

## Caveats
- Moving to today's multiple mechanically approaches "no change". The gain over the engine is removal of a harmful adjustment, not new skill.
- PRIMARY's only drift is the engine's forecast growth (about 8% a year). It helps in rising markets and hurts in flat ones.
- Coverage is right on average, not per date: at 1y it ran from 61% (March 2020) to 91%.
- Six overlapping start dates, three at 3y. Overlapping windows were not purged. The 3y numbers are weak.
- Micro companies appear only from Sept 2020, so their factor was set equal to Small by judgement (data said 0.95).
- Counting growth only between 0 and 15% a year gave 0.322 at 1y in-sample. Not adopted: one of several tries and within noise.
