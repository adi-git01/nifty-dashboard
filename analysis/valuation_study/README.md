# Valuation study, December 2026

Start with **[REPORT.md](REPORT.md)**. In one line: the valuation engine reads the business about right and the price wrong; keeping today's multiple halves its one-year miss but does not beat assuming no price change; sector strength held up on unseen companies and dates.

| Folder | What is in it |
|---|---|
| [REPORT.md](REPORT.md) | Premise, method, results, limits, proposals |
| [PREREG.md](PREREG.md) | The tests and pass marks, written before the locked data was opened |
| [reports/](reports/) | Twelve individual reports |
| [results/](results/) | Result tables and raw scorer output, including `exit_multiple/LOCKED_*.txt` |
| [pipeline/](pipeline/) | Every script, including the audit's |

These are research scripts, kept as a record. The dashboard does not import them, and no engine code was changed.

## Rerunning it

The scripts expect the repo at `/home/user/nifty-dashboard` and working files in `/tmp/valstudy`:

```bash
cp -r analysis/valuation_study/pipeline /tmp/valstudy
cd /tmp/valstudy && mkdir -p valbt/data valbt2/data exitpe/{data,train,LOCKED,out} funnel/{data,out}
export REPO_STORE_DISABLED=1
```

Run each script from its own folder. Beyond the repo's `requirements.txt` you need `scipy`, plus `matplotlib` for the chart.

| Step | Folder | Scripts, in order | Produces |
|---|---|---|---|
| 1 | `valbt` | `fetch.py`, `prep.py` | Split-adjusted prices and turnover from 2012 |
| 2 | `valbt` | `run.py` (all 13 runs; or name some, such as `2025-03-01:Q`), `score.py`, `analyse.py`, `extra.py`, `recent.py` | First backtest |
| 3 | `exitpe` | `fetch_q.py`, then `build_states.py` | NSE filings; real sector states |
| 4 | `valbt2` | `run.py`, `score.py`, `analyse.py`, `recent.py`; copy step 1's price files into `valbt2/data` first | Final backtest |
| 5 | `exitpe` | `chain.sh` (`build_q`, `build_vel`, `build_engine`, `build_sector`, `join_states`), then `build_march.py`, `clean_march.py` | Tuning and locked tables |
| 6 | `exitpe/agents/*` | The numbered scripts; each `formula.py` is a frozen rule and each `results.md` its tuning write-up | Four rules |
| 7 | `exitpe` | `final_score.py train`, then `LOCKED`; `final_score2.py` the same way | Locked results |
| 8 | `exitpe` | `march_report.py`, then `march_doc.py` from this folder | Time marches |
| 9 | `funnel` | `fetch.py`, `industry_inputs.py`, `replay.py`, `enrich.py`, then the study scripts | Reports 08 to 12 |

`run.py` reads nothing after its forecast date, and only `score.py` reads the future. In `valbt2`, `build.py`, `recj.py`, `fill.py` and `tpl.html` make the interactive page.

**The locked data has now been used.** Any new rule tuned after reading these results needs fresh dates or companies for an honest test.

## Data sources
- **Prices:** Yahoo Finance daily closes, with split repairs checked against the repo's corporate actions.
- **Accounts:** the repo's annual and quarterly tables, and original quarterly filings from NSE.
- **Sector states:** `utils/v3_cycle_book.py`, evaluated as of each date.

## Left out on purpose
The 43,802 raw filings, daily price tables and the intermediate parquet files (over 1 GB). The scripts above rebuild them, though Yahoo and NSE revise history, so small differences are likely.
