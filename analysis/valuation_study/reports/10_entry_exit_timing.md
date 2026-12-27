# Entry and exit timing on past winners

Written in December 2026, before the locked valuation test. Scripts: `../pipeline/funnel/`. Results: `../results/funnel/`. The winners were picked with hindsight, which favours trend-following tools.

I took 56 of the best stocks across 9 cycles and marked each one's ideal buy (the cycle low) and ideal sell (the peak), with hindsight. Then I checked what each dashboard tool was saying at those weeks.

In short: no tool calls the bottom or the top. The fast trend tools agree with the ideal entry within a few weeks, but the funnel's V3B rank arrives about 5 months late. Every exit signal sells at roughly 70–85% of the peak price.

**Cycles and stocks used:**
- **Last 12 months:** CUPID, STLTECH, MTARTECH, SANSERA, NEOGEN, AVADHSUGAR, MENONBE, DIACABS.
- **Chemicals after Covid:** DEEPAKNTR, AARTIIND, NAVINFLUOR, TATACHEM, GNFC, NOCIL, ATUL, VINATIORGA, GUJALKALI, DCMSHRIRAM, SRF.
- **Amines:** ALKYLAMINE, BALAMINES.
- **Sugar 2020–24:** BALRAMCHIN, TRIVENI, DHAMPURSUG, EIDPARRY, RENUKA, DWARKESH, BAJAJHIND.
- **Oil & gas, last 18 months:** the 6 best by the data — CHENNPETRO, ANTELOPUS, DEEPINDS, SOTL, AEGISLOG, ASIANENE.
- **Metals after Covid:** TATASTEEL, SAIL, JINDALSTEL, NMDC, HINDALCO, NATIONALUM, VEDL.
- **Defence 2022–24:** HAL, BEL, BDL, MAZDOCK, COCHINSHIP.
- **PSU power, finance and rail:** RECLTD, PFC, NHPC, IRFC, IRCON, RVNL.
- **Capital markets:** BSE, CDSL, ANGELONE, MCX.

The ideal swings ran from +122% to +2,926%.

## Entry: how quickly each tool agreed after the ideal low

"Share of the move kept" means: if you bought the first week the tool turned on, how much of the low-to-peak move you still got.

| Tool | Already on near the low | Typical delay | Share of the move kept | Verdict |
|---|---|---|---|---|
| **Event GO** | 64% | 3 weeks | **90%** | Fastest |
| **CLEAN AIR** | 57% | 6 weeks | 88% | Fast |
| **Above 50 & 200-day average** | 48% | 6 weeks | 87% | Fast, and on for 71% of the run |
| Ghoomega ≥ 5 of 7 | 41% | 10 weeks | 85% | Good |
| Industry not HARD_EXIT | 34% | 11 weeks | 85% | Good |
| RS 3-month top 20% | 32% | 10 weeks | 84% | Good |
| SIMBA Stage 2 | 43% | 13 weeks | 83% | Good |
| Gate-1 / INSIDE shelf / 3 timeframes | 32–36% | 8–9 weeks | 81–82% | Good |
| Forensics BUY NOW | 25% | 15 weeks | 77% | Medium |
| RS 6-month top 20% | 27% | 19 weeks | 76% | Slow |
| **V3B top 20% (the funnel's engine)** | 25% | **22 weeks** | **72%** | Slow |
| Funnel entry (V3B + industry + supply) | 7% | 22 weeks | 62% | Slow; only 14–22% in oil and sugar |
| ABSORPTION, VCP, new high on 2× volume | 4–11% | 23–28 weeks | 48–61% | Late or missed |
| V3B top 5% / Ghoomega all 7 / earnings gate | 5–16% | — | **0–21%** | Missed most of these winners entirely |

The fast tools aren't selective. GO, CLEAN AIR and the moving-average test are each on for about half of all stocks at any time, so they agree with every big winner and with plenty of losers. That is why they scored only +0.6% to +1.9% on their own in the earlier study.

The tools that pick winners (the rank tools) need months of strength before they turn on. You can't have both from one tool.

## Exit: what each tool said around the ideal peak

"Price vs peak" is the price at the first signal, as a share of the peak. "False alarms" counts how many times the tool fired during the run-up and would have shaken you out.

| Tool | Timing vs the peak | Price vs peak | False alarms in the run-up | Verdict |
|---|---|---|---|---|
| **Industry SOFT_TRIM** | +1 week | **85%** | 2 | Best early warning; silent in 27% of cases |
| **SIMBA caution** | −1 week | 82% | 2 | Good warning; silent in 30% of cases |
| Event VETO | −2 weeks | 78% | 3–4 | Noisy |
| DISTRIBUTION pullback | −8 weeks | 79% | 4 | Too early, too noisy |
| **20% below 26-week high** | +6 weeks | 77% | **1** | Cleanest final exit |
| Funnel exit (V3B < 50, Stage 4, or below 200-day) | +7 weeks | 75% | 2 | OK |
| Close below 200-day average | +10 weeks | 74% | 2 | Late |
| SIMBA Stage 4 | +19 weeks | **70%** | 1 | Far too late |
| Below 50-day, WATCH, Gate-1 fail | −7 to −10 weeks | 76–77% | **5–6** | Constant false alarms |

SOFT_TRIM worked best in the strongest runs: chemicals 91%, defence 92% and capital markets 87% of peak. It failed in the last-12-month runs (54%).

## Portfolio check: can a faster entry fix the late V3B?

I tested an "early lane": RS 3-month top 20%, above the 50 and 200-day averages, the same industry and supply filters, and ranked by 3-month RS.

| Entry rule (20 positions) | Extra return, all years | 2022–23 | 2024–26 | Sharpe | Worst drawdown |
|---|---|---|---|---|---|
| **Funnel (V3B)** | +14.8 | **+13.4** | +14.5 | **1.32** | **−30%** |
| Early lane (RS 3-month) | **+16.5** | +2.1 | **+16.5** | 1.23 | −38% |
| Blend of both | +9.4 | −1.5 | +7.7 | 1.10 | −31% |

The faster entry earned a bit more overall but was unstable across periods, with a deeper drawdown. Mixing the two did worst. So the V3B funnel stays the core. The early lane is a possible separate, smaller sleeve, not a replacement.

## Conclusions
1. **Entry:** buying the low isn't achievable with these tools. V3B gives up about 25–40% of each winner's move in exchange for avoiding losers, and that trade paid off across the whole universe. If you want an earlier warning on a name: GO + above 50/200-day + CLEAN AIR + industry not HARD_EXIT is the fastest combination. Use it to add the stock to a watchlist, not as a buy.
2. **Exit:** a two-step exit matches the ideal tops best. Trim on Industry SOFT_TRIM or SIMBA caution (about 82–85% of peak), then sell the rest at 20% off the 26-week high or the funnel exit. Drop Stage 4 as an exit (too late), and drop below-50-day / WATCH / DISTRIBUTION (too noisy).

    This mostly contradicts the earlier portfolio test, where exiting fully on industry HARD_EXIT hurt. A half-trim on SOFT_TRIM is untested, so treat it as a hypothesis until it passes the same period-by-period check.

**Caveat:** choosing winners with hindsight favours tools that ride trends. This study shows when tools agree with good moves, not how often they fire on bad ones; the earlier study covered that.
