# Stock-picking funnel: which dashboard tools work

Written in December 2026, before the locked valuation test. Scripts: `../pipeline/funnel/`. Results: `../results/funnel/`. The stock list is today's, so failed companies are missing and absolute returns are flattered; comparisons between tools stay fair.

Four conclusions stand out:
- Relative strength (V3-Lean rank) is the tool that works most of the time.
- Industry state and the market throttle are worth adding, mainly because they cut drawdowns.
- BUY NOW timing, the earnings gate and Ghoomega each lowered returns when stacked on top.
- Timing a single stock in and out mostly protects you from losers; on winners it gives up return.

**How I tested it.** I replayed every dashboard tool week by week on about 1,400 stocks from 2018 to 2026, using only data available at each date. Trades fill at the next day's open, with 0.25% cost per side.

**One big caveat.** The stock list is today's Nifty 1000, so companies that collapsed or were delisted are missing. That inflates every absolute return. The comparisons that stay fair are tool against tool, and the portfolio against an equal-weight portfolio of the same stocks (16.4% a year).

## 1. Which tools work

This is the extra 6-month return over the average liquid stock when each signal is on.

| Tool | Extra 6-month return | Years positive | Verdict |
|---|---|---|---|
| V3-Lean (V3B) rank, top 5% | **+6.8%** | 8 of 10 | Strongest signal |
| 6-month relative strength, top 20% | +4.5% | 8 of 10 | Works |
| V3B rank, top 20% | +3.5% | 9 of 10 | Works |
| Forensics "BUY NOW" | +2.5% | 9 of 10 | Mostly the trend it contains |
| Stage 2 / above 50 and 200-day averages | +1.9% | 10 of 10 | Small but consistent |
| Ghoomega all 7 / Machayega all 5 | +1.6% / +1.2% | weak | **Not reliable on its own** |
| ABSORPTION pullback, VCP, volume dry-up | −0.8% to +0.1% | 3 of 10 | **No edge** |
| Point-in-time earnings gate (G4c) | −1.1% | 5 of 9 | **No edge** in this universe |
| Industry START | +3.4% | 5 of 8 | Rare. Doubles the chance of a doubler, cuts crash odds by 88% |
| **Avoid signals:** Stage 4, below 200-day average, bottom 20% relative strength, industry HARD_EXIT | −1% to −4% | 1–2 of 10 | **The most reliable "don't buy / exit" signals** |

The market throttle can't be judged in this table because it moves every stock together. Judged on absolute returns, when it was at 40% or below the next 6 months returned +4% on average, against +11% otherwise. So it is useful for deciding how much to invest.

## 2. Timing one stock in and out vs buy-and-hold (977 stocks)

| Stock group (by buy-and-hold result) | Timing rule beat buy-and-hold in |
|---|---|
| Worst 20% | **70–86%** of stocks |
| Best 20% (the winners) | only **4–12%** |

Across all 977 stocks, the timing rules beat buy-and-hold in only 25–38% of cases. What they did do is cut the typical worst drawdown from about −63% to between −36% and −48%.

Named examples:

| Stock | Buy-and-hold | Funnel rules | Worst drawdown |
|---|---|---|---|
| HAL | 51%/yr | 23%/yr | |
| DIXON | 49%/yr | 37%/yr | |
| TRENT | 29%/yr | 10%/yr | |
| YESBANK | −27%/yr | 0%/yr | |
| Cyclicals, median (Stage 2 in / Stage 4 out) | 12.7%/yr | 12.1%/yr | −66% → −42% |

Seven named stocks weren't tested: PCJEWELLER, DISHTV, HEG, VAKRANGEE, IBULHSGFIN, SPICEJET and IDEA. They are either missing from today's list or had too little trading history.

**What this means:** timing a name you already like is mostly downside insurance. The extra return comes from moving money into whichever stocks qualify right now, which is why the funnel has to be tested as a portfolio.

## 3. The funnel, tested as a portfolio

I tested 12 variants. The table shows the extra return over the equal-weight portfolio with 20 positions. The rows labelled "robust" stayed positive in almost every cell at 10 and 30 positions too.

| Variant | 2018–21 (design) | 2022–23 (validation) | 2024–26 (holdout) | Sharpe | Worst drawdown |
|---|---|---|---|---|---|
| V3B rank only | +21 | **−3** | +15 | 1.13 | −35% |
| **V3B + skip HARD_EXIT industries + throttle** | +15 | +7 | +12 | **1.27** | **−30%** |
| Same + Stage 2 required at entry | +14 | +3 | +15 | 1.25 | −30% |
| Adding BUY NOW timing | +5 | +1 | +9 | 1.00 | −42% |
| Adding the earnings gate (15 positions) | +7 | −4 | +1 | 0.92 | −35% |

**The recommended funnel:**
1. **Market:** number of open positions = 20 × the throttle's exposure level.
2. **Industry:** skip stocks whose industry's V3-Cycle state is HARD_EXIT.
3. **Rank:** V3B in the top 20%; fill free slots with the highest-ranked first.
4. **Entry:** next day's open. The stop is the forensics stop level.
5. **Exit:** V3B rank falls below the 50th percentile, or Stage 4, or close below the 200-day average, or the stop is hit. Re-enter if the stock qualifies again.

This compounded about 30% a year against 16% for the equal-weight portfolio. Treat the absolute number with care because of the missing companies.

One weakness: the 200-day-average exit gives back a lot. HAL peaked at +501% and exited at +353%; TRENT peaked at +296% and exited at +163%. A 25% trailing stop didn't fix it, so exits are the next thing to tune.
