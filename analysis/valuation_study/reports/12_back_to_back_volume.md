# Back-to-back strong-volume days

Written in December 2026, before the locked valuation test. Scripts: `../pipeline/funnel/`. Results: `../results/funnel/`. Main script: `b2b.py`.

I scanned 10 years of daily data (2017–2026, about 1,380 liquid stocks) for runs of back-to-back strong-volume up days. A day counted if volume was at least 2× its 50-day average, it closed higher, and it closed in the upper half of the day's range.

## What happens after these runs (returns compared with the average stock on the same day)

| Setup | Times it happened | 1 month | 3 months | 6 months | 3-month win rate | Years positive |
|---|---|---|---|---|---|---|
| Any stock, any day (baseline) | — | 0.0% | 0.0% | 0.0% | 43% | — |
| **One spike day on its own** | 56,602 | −1.0% | −0.9% | −0.8% | 41% | **0 of 10** |
| **2 days back to back** | 11,786 | 0.0% | +0.8% | +1.5% | 43% | 7 of 10 |
| **3 days back to back** | 2,615 | −0.4% | +0.2% | +1.1% | 42% | 4 of 10 |
| **4 days back to back** | 625 | −0.5% | +1.8% | +5.7% | 44% | 7 of 10 |

A one-day volume spike is a mild negative: it underperformed in every one of the 10 years. Back-to-back days are better than a lone spike, but on their own they're only a small edge. **The context decides almost everything.**

## The context that matters

| | 2 days in a row (3-month result) | 3 days in a row (3-month result) | Verdict |
|---|---|---|---|
| Below the 200-day average | −2.4% (1 of 10 years) | **−5.3%** (1 of 10) | ❌ Avoid |
| 25–50% above the 200-day average | **+2.9%** (9 of 10) | **+3.5%** (9 of 10) | ✅ Best |
| More than 50% above the 200-day average | +1.3% | −0.6% | ⚠️ Stretched |
| 30% or more below the 52-week high | −2.7% | **−5.3%** (0 of 10) | ❌ Avoid |
| **Within 10% of the 52-week high** | **+1.8% (10 of 10)** | **+2.2%** | ✅ Best |
| **Gain during the run above 25%** | **−3.9%** (1 of 10) | −2.9% | ❌ Chasing; more than 21% end up with big losses |
| Average volume 4–8× normal | +1.2% (9 of 10) | +1.2% | ✅ Best range |
| **Average volume above 20× normal** | **−2.9%** (2 of 10) | −2.9% | ❌ Usually a news or operator event |
| Stock was down over the prior 6 months | −1.6% | **−4.4%** (0 of 10) | ❌ |
| Small caps (under ₹5 Cr traded a day) | **+2.5%** | +2.7% | ✅ The pattern works best in small caps |
| Large caps (over ₹25 Cr traded a day) | −1.1% | −1.6% | ❌ |

**The combination that works:** above the 200-day average, within 10% of the 52-week high, and the run gained less than 25%.

| | Times | 3 months | 6 months | Win rate | Years positive |
|---|---|---|---|---|---|
| 2-day run with all three conditions | 5,686 | **+2.1%** | +3.6% | 46% | **10 of 10** |
| 3-day run with all three conditions | 1,192 | **+3.3%** | **+5.0%** | 48% | 9 of 10 |
| All other runs | | −0.5% to −2.4% | | 37–41% | 2–3 of 10 |

**In plain terms:** heavy buying on consecutive days is a good sign when a stock is already in an uptrend and pushing toward its high, and the move is still modest. It's a bad sign when the stock is in a downtrend (a relief rally that fades), or when the jump is huge on extreme volume. Those usually give back their gains. Expect the stock to dip about 8% at some point in the month after entry, even in the good cases.

Delivery percentage was not in this data. High delivery on these days would be the obvious next filter to test.
