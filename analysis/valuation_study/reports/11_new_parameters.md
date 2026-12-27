# Twenty-five new parameters

Written in December 2026, before the locked valuation test. Scripts: `../pipeline/funnel/`. Results: `../results/funnel/`. The stock list is today's, so failed companies are missing and absolute returns are flattered; comparisons between tools stay fair.

Yes. I built 25 parameters the dashboard doesn't have and tested each the same way as before. To limit cherry-picking, I chose the winners using 2018–21 data only, then checked them on 2022–26.

**The new parameters look at five things:**
- How a stock trades day to day.
- How it behaves when the market sells off.
- How clean its trend is.
- How it compares with its own industry peers.
- Business data the dashboard doesn't use yet: capex, asset turnover and cash conversion.

## 1. Which new parameters predict returns

The "match with future returns" columns run from −1 to +1. The best existing tools (V3B, RS 6-month) score about 0.09.

| New parameter (what it measures) | Match 2018–21 | Match 2022–26 | Top 10% vs bottom 10%, 6-month | Verdict |
|---|---|---|---|---|
| **Trend efficiency**: net 6-month move ÷ total daily movement, i.e. a smooth climb rather than a choppy one | 0.11 | 0.07 | +9.1% | ✅ As good as V3B; held in both periods |
| **Residual momentum**: 6-month return after removing the part explained by the market | 0.12 | 0.07 | +9.6% | ✅ As good as V3B |
| **Distance from 3-year high**: near a multi-year high | 0.10 | 0.08 | +4.0% | ✅ Steadiest; crash chance 0.73× |
| **Close-in-range**: where the stock closes within each day's high–low range, averaged over 50 days (buyers in control into the close) | 0.09 | 0.05 | +2.9% | ✅ Crash chance 0.65× |
| **Days since 52-week high** (fewer is better) | −0.10 | −0.05 | −4.7% | ✅ Stale highs underperform |
| **Cash conversion**: operating cash flow ÷ profit | 0.04 | 0.05 | +4.9% | ✅ Small but very steady |
| Sell-off resilience: relative move on market-down days | 0.13 | **0.02** | | ❌ Stopped working after 2021 |
| Turnover growth / leader within own industry | 0.06–0.07 | 0.02 | | ❌ Faded |
| Up/down volume, volume pick-up, volatility squeeze | ≤0.04 | ~0 | | ❌ No edge |
| Industry breadth thrust, industry dispersion, capex intensity | ~0 | ~0 | | ❌ No edge |
| Beta, lottery-like spikes, high-volume gap-ups | negative | ~0 | | ⚠️ More doublers *and* more crashes (crash chance 1.6×); a gamble, not an edge |
| ROCE / margin improvement (point-in-time) | −0.08 / −0.07 | ~0 | | ⚠️ Recent fundamental improvement is already in the price |

**Before V3B picks a stock up**, trend efficiency, residual momentum, distance from 3-year high and cash conversion still work. They are the best early markers so far (match 0.05–0.08 in both periods). Inside the V3B list, almost nothing adds further; trend efficiency adds the most.

## 2. Portfolio tests

Same setup throughout: skip HARD_EXIT industries, skip FAR OVERHANG, market throttle, trend exits. "New core score" averages the five parameters that held up: trend efficiency, residual momentum, distance from 3-year high, close-in-range and days since high. Figures are extra yearly return over the equal-weight portfolio, with 20 positions.

| Engine | All years | 2022–23 | 2024–26 | Sharpe | Worst drawdown |
|---|---|---|---|---|---|
| Current funnel (V3B) | **+14.8** | **+13.4** | **+14.5** | 1.32 | −30% |
| **New core score alone** | +13.4 | +4.4 | +12.1 | **1.35** | **−25%** |
| V3B + core score averaged | +14.3 | +7.5 | +13.1 | 1.33 | −27% |
| 11-parameter score (2018–21 selection) | +9.9 | +0.4 | +9.5 | 1.28 | **−23%** |
| Funnel re-ranked by core score | +7.7 | **−10.3** | +5.3 | 1.13 | −28% |
| Funnel + require cash conversion | +4.2 | −0.6 | +1.5 | 1.01 | −37% |
| Funnel + require trend efficiency | +10.2 | −1.5 | +10.8 | 1.15 | −31% |

## Conclusions
1. **The new core score is a real second engine.** It was built from different measurements and comes close to V3B on return (+13.4 vs +14.8) with a smaller worst drawdown (−25% vs −30%). Its weak spot is 2022–23 (+4.4). Running both side by side should smooth results, because they pick partly different stocks. I haven't tested the combined portfolio yet.
2. **None of the new parameters beat V3B on return.** Most of their value is lower drawdowns.
3. **Requiring any of them on top of V3B lowers returns**, the same pattern as the technical labels.
4. **Useful findings for spotting stocks early:**
   - smooth trends beat choppy ones;
   - stocks near multi-year highs keep going;
   - closing near the day's high is a quiet sign of accumulation;
   - cash conversion is a better business check than profit growth or ROCE.
5. **What didn't work:** volume pick-up, volatility squeezes, gap-ups, high beta and capex intensity. They feel predictive but either add nothing or add crash risk.

**Caveats:**
- I tested 25 ideas, so one or two will look good by luck. The five kept held up in both periods, which helps.
- The survivorship caveat still applies to absolute returns.
- Delivery %, institutional holdings, results surprises and valuation weren't in this data; they are worth testing next if we can source them.
