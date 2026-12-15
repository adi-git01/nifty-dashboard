# /100 Stock Rating — Survivorship-Safe, Multi-Horizon Backtest (Dec 2026)

Reproduce: `python research/backtest_stock_rating.py full` → `research/stock_rating_backtest_summary.json`
(byte-identical across reruns; provenance block records git HEAD + input hashes).

## What changed vs the earlier run
- **Universe:** every liquid NSE equity in the 2018–26 panel (price ≥ ₹10, 20d median turnover ≥ ₹2 Cr), not just
  today's `SUB_INDUSTRY_MAP`. ETFs/index funds/`-RE` rights excluded via `v3_lean._ETF_FALLBACK_RE`. Unmapped names get
  market-level breadth for P1 and no peer medians.
- **Forward returns:** rows with no close at t+h are kept at the last traded close (`last`, primary). Two
  sensitivities: `drop` (legacy) and `d100` (never trades again → −100%).
- **Horizons:** 1M / 3M / 6M / 12M for every pillar and spec, by split and calendar year.
- **Live weights** read from `utils/stock_rating.PILLAR_WEIGHTS` (`W7_LIVE`). Walk-forward picks a spec using only
  dates whose 12M window closed before the test year.

## Findings (20,673 stock-quarters, 27 dates 2019-04 → 2025-10)
- **Survivorship was not what flattered the old result.** 146 rows had no 12M close; only 43 (24 names) never traded
  again, and several of those are renames/demergers (LTIM, TATAMOTORS). 12M IC moves ≤ 0.002 across drop/last/d100.
  Residual bias: only 7% of dead-stock rows have fundamentals (they score neutral 50 on P3/P5).
- **Pillar IC, 12M (ALL / OOS 2023–25):** cycle +.04/+.07 · trend +.08/+.12 · business +.16/+.30 · setup +.01/+.03 ·
  valuation +.21/+.28. Setup is ~0 at every horizon (1M–12M) and in every year.
- **Horizon pattern:** trend is the best short-horizon pillar in 2018–22 (1M IC +.074, t 3.5); business/valuation
  strengthen with horizon and dominate from 2022 on. Business was negative in 2020–21.
- **Specs, 12M IC (ALL):** LIVE 20/35/15/15/15 = .175 · Equal = .205 · GARP 20/15/30/10/25 = .222 ·
  ValBiz-tilt 10/25/25/0/40 = .232. ValBiz beats LIVE in 5/7 years at both 3M and 12M (loses 2019, 2021 — momentum years).
- **Walk-forward (2023–25):** picks ValBiz-tilt every year; IC .314 vs LIVE .249. Only 3 test years — weak evidence.
- **CAP_STRICT hurts** IC at every horizon (LIVE 12M .175 → .136); caps protect crash rate but cost ranking.

## Decision (shipped Dec 2026): static 15 / 35 / 20 / 5 / 25

Chosen over 15/30/20/5/30 to keep trend at 35, and over 15/35/25/5/20 because valuation is the steadier pillar in 2019–22.
With production caps the OOS (2023–25) 12M IC is +0.227 (t 6.2) and the 30%-crash rate falls from 34.6% (<50) to 6.7% (80+).
Screener presets are now expressed as a share of each pillar's max, so they rescale with the weights.

**Regime-dynamic weights were tested and rejected.** Breadth- or momentum-switched weights matched static A within noise.
Adaptive weights (blend with trailing pillar IC) won 2023–25 but were worst in 2019–22 and swung trend 19↔45 quarter to
quarter. Hypothesis to watch, not tuned: below 40% breadth, trend IC turned negative (3 washout quarters only).

## Original recommendation
Cut `setup` hard (15 → 0–5) — the cleanest evidence. Move weight to valuation/business, but keep trend ≥ 25 because
it carries 1M–3M ranking in momentum regimes. Candidates (rank IC ALL, 1M / 3M / 6M / 12M; 12M by year 2019→2025):

| Weights (cyc/trd/biz/set/val) | 1M | 3M | 6M | 12M | 12M yearly |
|---|---|---|---|---|---|
| LIVE 20/35/15/15/15 | .089 | .115 | .168 | .175 | .16 .02 .15 .14 .35 .25 .16 |
| 15/30/20/5/30 | .092 | .130 | .188 | .222 | .14 .08 .15 .26 .42 .29 .20 |
| 15/25/20/5/35 | .090 | .129 | .186 | .228 | .11 .10 .14 .29 .43 .29 .20 |
| 10/25/25/0/40 | .089 | .130 | .186 | .232 | .11 .10 .13 .31 .43 .30 .21 |

15/30/20/5/30 keeps most of the gain while giving back the least in momentum years (2019, 2021). The candidate rows
were computed post hoc on the same data, so treat the 2023–25 gap as an upper bound. Re-run this script after any change; the test `test_rating_backtest_survivorship.py` fails if the committed
JSON was produced with different live weights.
