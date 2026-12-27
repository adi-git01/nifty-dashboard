# The exit multiple

**Result:** drop the pull toward the engine's "fair" multiple and keep today's. On unseen companies and dates this halved the one-year miss (57.9% to 29.9%), and still lost to price unchanged (26.4%).

## What was tuned
On 589 companies and six dates up to September 2021, we compared the engine, price unchanged, today's multiple, fitted blends of the two, fades with a fitted half-life, separate weights by type or size, anchors on own history and peers, and a version that hands back half of the forecast growth.

- No fade speed fitted: the best half-life was infinite.
- No fitted version beat simply keeping today's multiple once whole dates and companies were held out.
- The engine's miss grew with its distance from today's multiple. One year ahead it was 38% when the stock traded up to 20% above the engine's multiple, and far larger beyond that.
- Shuffling returns between companies on the same date left the engine's miss unchanged, so its view of "fair" carried no information.

Actual P/Es do fade by about a quarter to a third of the gap. The price does not give it back, because earnings of highly rated companies grow to fill it.

## Locked results: typical miss

| | 6m | 1y | 2y | 3y |
|---|---|---|---|---|
| **New companies, new dates** | | | | |
| Engine | 55.3% | 57.9% | 74.9% | 69.5% |
| Today's multiple (primary) | 22.8% | 29.9% | 53.2% | 65.3% |
| `rich` variant | 21.3% | 28.0% | 46.9% | 52.8% |
| Price unchanged | 20.7% | 26.4% | 44.9% | 59.5% |
| Price +12% a year | 21.3% | 28.5% | 47.1% | 54.4% |
| **Known companies, new dates** | | | | |
| Engine | 54.7% | 59.1% | 65.5% | 79.5% |
| Today's multiple | 22.7% | 30.5% | 53.1% | 66.6% |
| Price unchanged | 21.1% | 27.6% | 44.2% | 57.5% |
| **New companies, old dates** | | | | |
| Engine | 66.2% | 78.3% | 90.2% | 110.8% |
| Today's multiple | 24.5% | 40.3% | 58.3% | 67.8% |
| Price unchanged | 24.3% | 40.2% | 60.7% | 86.6% |

- The three-year gains on the older dates mostly reflect a rising market: any rule that adds growth to the price does well there, including a flat 12% a year.
- `rich` (today's multiple, handing back half of the growth) did better than the primary rule at every horizon here. It was not the primary choice, and it still lost to price unchanged up to two years, so treat it as a lead for a future test.
- Upside from the new multiple does not rank later returns either (link −0.01 at one year).

## The frozen rule
Base multiple = today's multiple on the engine's own earnings basis. The 80% range uses a spread of 0.32, 0.52, 0.77 and 0.82 log points at the four horizons, times 0.75 for large caps, 0.92 for mid and 1.21 for small and micro. It held 86 to 92% of locked outcomes.

Code: `../pipeline/exitpe/agents/multiple/formula.py`. Full output: `../results/exit_multiple/LOCKED_primary.txt`.
