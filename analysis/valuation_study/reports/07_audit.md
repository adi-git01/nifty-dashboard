# Audit record

A separate reviewer checked the data and scoring twice before the locked test was opened, then checked the frozen rules. Every item below was found before any locked result was seen.

## Found and fixed

| Problem | Effect | Fix |
|---|---|---|
| Owners' profit divided by a share count built from total profit | EPS wrong for groups with minority interests | One consistent basis; profit within 5% of the repo's figure rose from 75% to 90% of quarters |
| Share counts from annual reports not yet public | Look-ahead | Only reports published by the forecast date |
| Switch from NSE filings to repo quarterlies too early | Look-ahead | Later switch, with assumed filing lags |
| Core profit taken before depreciation in some rows and after it in others | False growth | One definition |
| Lenders' operating profit | Wrong base | Rebuilt |
| Demergers | 48 rows with false moves | Removed |
| Very small EPS | Meaningless P/Es | Dropped |
| Non-March year-ends | Wrong quarter matching | 21 companies corrected and added |
| Share-count spikes, 7.2% of company-years in the time-march table | Book value and EPS jumps | Repaired |
| Covid-period filing dates assumed | Results dated too early | Actual NSE dates, or the extended legal deadline |
| Splits the price source applied late or not at all | False price moves | Repaired; list in `../results/valuation_backtest/split_repairs.csv` |
| Simplified sector states in the first backtest | Missed 44% of real HARD_EXIT readings | All 13 forecast runs repeated with the dashboard's real states |

## Checked and passed before opening
- Fingerprints of all data files, the four rules, the scorers' inputs and the written pass marks matched. They are in `../results/exit_multiple/*.sha` and `frozen_now.txt`.
- No tuning row's outcome window reaches into the locked dates.
- The rules receive no outcome columns, open no files, and contain no company names.
- With outcomes shuffled, the tuning studies showed no ranking skill, as they should.

The committed scripts differ from the fingerprinted ones in one way: the temporary folder path was replaced with `/tmp/valstudy`. The rule files contain no such path, so their fingerprints still match.

## Left in place, and why it matters
1. The earnings-surprise measure needs nine quarters of history. It covers 1% of the September 2025 forecasts, so velocity was tested on four of the five one-year dates.
2. A gap in NSE's June 2022 filings leaves trailing EPS missing for 25 to 28% of rows between December 2022 and June 2023.
3. Groups with large minority interests still have distorted P/Es.
4. Resampling companies makes chances look too certain, because companies on one date move together. The reports use dates won instead.
5. The rerun also shifted the engine's hurdle rate and some lenders' bear earnings slightly. The rebuilt sector **scores** lack delivery data; the sector **states** are not affected.
6. Tata, Bajaj and Adani group companies fall on both sides of the split.
7. The engine's overall results on all dates had been seen before the rules were frozen. First-version cycle scores had also been seen before a data fix; the list of approaches did not change.

Audit scripts: `../pipeline/valbt/audit_inputs/`, `../pipeline/valbt/audit_scoring/` and `../pipeline/exitpe/agents/audit/`.
