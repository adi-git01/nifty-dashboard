# Winner Capture Study — Historical Attribution, Entry/Exit Capture & Alpha Feature Discovery

**Universe:** Nifty-1000 (777 names) + cycle seeds · **Window:** 2018-06-01 → 2026-12-12
**Data:** 815 tickers, 1.375M daily bars (yfinance, auto-adjusted), benchmark `^NSEI`
**Discovery (IS):** troughs ≤ 2023-12-31 · **Test (OOS):** troughs ≥ 2024-01-01

> **PIT integrity.** Every *feature* is strictly causal — computed only from data available at the close of day *t* (rolling MAs, 252-day highs, Bollinger bandwidth ranks, cross-sectional sector ranks all use trailing windows). Only *winner/control labelling* uses hindsight; that is ground truth, not a signal. No feature reads a forward return.

---

## 1. Executive summary (revised after second-pass re-audit)

> **Read this first.** The first pass (§3, §6–§8) scored signals only on stocks already known to double, against a hand-picked set of failed pops, using unequal time windows. A second pass (§1b, `reaudit.py`) tested every signal fire on every liquid stock-day with next-day execution, forward returns, and full entry→exit trades with costs. **Its headline recommendation reverses.** The descriptive findings about winners (§2, §4, §5) still stand.

1. **The `comp_rs>0` gate does not work.** On the full population it made BigDay (Pattern A) worse than ungated in **6 of 8 signal-years**. Out of sample (2024–25), its median 1-year return fell from −9.8% to −11.8%, and the share of entries that drew down 30% rose from 51% to 57%. The first-pass gain came from selection bias: the gate cut fires on the *chosen* failed pops but did not improve forward outcomes.
2. **The turnaround patterns (A/B) are lottery tickets, not edge.** They raise the odds of a 1-year double **1.2–1.4×** and also raise the 30%-crash rate by **6–10 pts**. Their median 1-year return trails the market base in **6 of 8 years** (Pattern A); its only large positive year is 2020's COVID rebound.
3. **Relative-strength confirmation on trend signals is the one gate that holds up.** `sig_ts_up + rs_leads_price` beat the same-year base median in **6 of 8 years** and in both periods (IS 22.3% vs 20.1% base; OOS −1.6% vs −6.2%), with a lower crash rate (OOS 38% vs 48% for `sig_ts_up` alone). The edge is modest, about +2–5 pts.
4. **The "char_break gives back only 15%" result was partly an artifact.** The first-pass exit test only looked at fires *after the known peak*. As a real trade, `char_break|trend<50` keeps more of the big winners (74–78% of peak gain vs 55–64% for `trend<50`) but lowers profit factor in-sample (2.8 vs 4.9). It's a trade-off, not a free upgrade. `ext_z50>2` scored "0 giveback" for the same reason; as a full exit it has the best win rate and the worst profit factor.
5. **Regime matters more than any entry tweak.** In 2024–25 the median liquid stock-day returned **−6%** over the next year and **41%** suffered a 30% drawdown. Every long entry rule tested was flat-to-negative out of sample.

Revised roadmap: §9.

---

## 1b. Second-pass re-audit — unconditional, tradeable test (`reaudit.py`)

**What was wrong with the first pass**

| Flaw | Effect |
|---|---|
| Winner fires counted over `[trough−34d, peak]` (months–years); control fires over ±34d | "SNR" mostly measured window length. Golden cross's SNR of 40 came from firing late in any long uptrend. |
| Scored only on stocks known to double | Never asked how often a signal fires on stocks that *don't* double. |
| Exit test looked only at fires **on/after the known peak** | Extension signals scored "0 giveback" tautologically, because a stock is extended on its peak day. |
| Gates chosen on the full sample, then "walk-forward" tested | §8's OOS wasn't fully out of sample. |

**Method.** Every fire on a liquid stock-day (causal 63-day median turnover ≥ ₹1cr) is an event, with a 20-day cooldown per ticker. Entry is at the next day's open. Forward 252-day return, P(max gain ≥ +100% within a year), and P(drawdown ≥ 30%) are compared with **all liquid stock-days in the same period**. IS = signal date ≤ 2023; OOS = 2024–25 (signals late enough to have a full forward year).

### Event study (1-year forward)

| Rule | IS n | IS median | OOS n | OOS median | Double-odds lift IS / OOS | 30% crash IS / OOS | Years beating base |
|---|---|---|---|---|---|---|---|
| **BASE (all liquid stock-days)** | 462k | **20.1%** | 256k | **−6.2%** | 1.00 / 1.00 | 26% / 41% | — |
| `sig_patA` (BigDay) | 1,456 | 21.8% | 899 | −9.8% | 1.22 / 1.25 | 32% / 52% | 2/8 |
| `patA + comp_rs>0` | 941 | 30.4% | 492 | −11.8% | 1.39 / 1.22 | 29% / 57% | **1/8** |
| `patA + base_compressed` | 188 | 23.2% | 154 | −11.5% | 1.43 / 1.43 | 31% / 53% | 2/7 |
| `sig_patB` (TSJump) | 1,204 | 21.3% | 813 | −10.4% | 1.08 / 1.30 | 32% / 51% | 3/8 |
| `patB + comp_rs>0` | 747 | 23.7% | 485 | −10.5% | 1.18 / 1.27 | 30% / 52% | 2/7 |
| `sig_ts_up` | 2,503 | 16.2% | 1,149 | −9.2% | 1.02 / 1.12 | 31% / 48% | 2/8 |
| **`ts_up + rs_leads_price`** | 2,292 | **22.3%** | 1,108 | **−1.6%** | 0.98 / 1.04 | **25% / 38%** | **6/8** |
| `sig_rs_div` | 5,061 | 19.6% | 2,618 | −2.7% | 0.99 / 1.15 | 24% / 36% | 5/8 |
| `sig_golden` | 1,194 | 27.0% | 649 | −3.7% | 1.07 / 0.95 | 24% / 42% | 4/8 |
| `sig_near_high` | 2,801 | 19.9% | 1,089 | −3.1% | 1.11 / 1.33 | 26% / 40% | 5/8 |

"Years beating base" = signal-years (2018–2025, ≥15 events) in which the rule's median 1-year return beat the median of all liquid stock-days that year. Full table: `outputs/reaudit_yearly.csv`. The `rs_leads_price` gate on Patterns A/B is omitted: it leaves only 23–25 OOS events.

### Trade simulation — exit rules on BigDay entries

Next-open fills, 0.4% round-trip cost, one position per ticker, uniform −25% catastrophe stop. Each exit arms only after its condition has been false once since entry; without this, `trend<50` fires on day 1 for most turnaround entries. **Return / position-year** = total trade return ÷ total days held × 252 (a capital-efficiency measure, not a portfolio CAGR). **Kept of double** = for trades that reached ≥ +100% while held, the median of realized gain ÷ peak gain.

| Exit | IS profit factor | IS return / pos-yr | OOS profit factor | OOS return / pos-yr | Kept of double IS / OOS |
|---|---|---|---|---|---|
| `trend<50` (current) | 4.87 | 56% | **1.66** | 10% | 0.64 / 0.55 |
| `close<ma200` | 4.82 | 56% | 1.65 | 10% | 0.65 / 0.55 |
| `stage3or4` | **5.87** | 47% | 1.50 | 5% | 0.60 / 0.60 |
| `char_break \| trend<50` | 2.82 | 43% | 1.43 | **12%** | **0.74 / 0.78** |
| `close<ma50` | 2.35 | 46% | 1.20 | 9% | 0.78 / 0.70 |
| `close<ema21` | 1.66 | 39% | 1.07 | 5% | 0.78 / — |
| `ext_z50>2` (as full exit) | 2.74 | 34% | 1.23 | 7% | 0.99 / 0.90 |
| hold 252d | 4.85 | 51% | 1.10 | 2% | 0.85 / 0.71 |

**Gate check in trades** (`trend<50` exit): adding `comp_rs>0` to BigDay raised IS profit factor from 4.87 to 6.10 but cut OOS from 1.66 to 1.45, and OOS return/position-year from 10% to 0.6%. Adding `rs_leads_price` to `sig_ts_up` raised OOS profit factor from 1.07 to 1.35 and return/position-year from −1.4% to +2.8%. Full grid: `outputs/reaudit_trades.csv`.

**Statistical caveat.** Events cluster in time (many stocks fire in the same week), so the effective sample is closer to the number of market regimes than to the event count. Differences of a few points between rules are within noise; the year-by-year column is the more honest robustness check.

---

## 2. Universe & archetypes (Phase 1)

| | Count |
|---|---|
| Winning moves (≥100% trough→peak, 3–36 mo, ≥₹1cr median turnover) | **663** |
| — Multi-Year Compounders (>9 mo) | 511 |
| — Fast Cyclical Bursts (≤9 mo) | 152 |
| Distinct tickers | 413 |
| Matched controls (20–40% pop that gave back ≥80%) | 3,672 |
| IS winners / controls | 495 / 2,156 |
| OOS winners / controls | 168 / 1,516 |

**Regime caveat:** 202 of 663 troughs cluster in the 2020 COVID crash. These are near-vertical V-bottoms and inflate early-capture difficulty (see §4). Walk-forward (§7) deliberately tests on 2024+ troughs, which contain almost none of this cluster.

**Canonical winners recovered** (sanity check that the detector finds *real* cycles):

| Archetype | Examples (gain, months) |
|---|---|
| Compounder | ADANIENT +3349% (32mo), BALAMINES +2211% (chemicals, 18mo), GVT&D +2504% (T&D capex, 33mo), ANANTRAJ +2073% (realty, 30mo) |
| Cyclical burst | FACT +328% (fertilizer, 6mo), CHENNPETRO +299% (refining, 3mo), DCAL +339% (pharma, 4mo), CYIENTDLM +281% / HFCL +347% (2026 defence/telecom, 6–8mo) |

---

## 3. Dashboard Audit Scorecard (Phase 3)

> ⚠️ **First-pass, conditional on known winners.** The capture/lead columns are valid descriptions of how signals behaved *on stocks that went on to double*. The FP/SNR columns are biased by unequal windows (see §1b) and should not be used to rank signals.

Univariate, every existing + candidate signal scored on the winner entry-window and the control set. **Capture** = median fraction of the trough→peak move captured if you entered the day the signal fired. **Lead** = business days vs the true trough (negative = earlier). **FP** = fraction of controls that also fired. **SNR** = fire-rate ÷ FP (higher = cleaner).

| Signal | Fire | Capture | Lead (d) | FP | SNR | Cap cyc | Cap comp |
|---|---|---|---|---|---|---|---|
| `sig_patA` (BigDay) | 0.74 | **0.907** | **+9.3** | 0.384 | 1.92 | 0.854 | 0.918 |
| `sig_patB` (TSJump) | 0.70 | 0.872 | +25.0 | 0.242 | 2.89 | 0.824 | 0.890 |
| `sig_ts_up` (trend rising) | 1.00 | 0.828 | +30.0 | 0.458 | 2.18 | 0.729 | 0.846 |
| `trend>=50` | 1.00 | 0.830 | +28.6 | 0.487 | 2.05 | 0.732 | 0.848 |
| `sig_rs_div` (RS divergence) | 0.98 | 0.788 | +63.6 | 0.238 | 4.12 | 0.639 | 0.812 |
| `sig_golden` (50>200) | 0.96 | 0.785 | +80.7 | **0.024** | **40.1** | 0.548 | 0.817 |
| `sig_near_high` | 0.98 | 0.729 | +98.6 | 0.096 | 10.2 | 0.538 | 0.770 |

**Three findings, stated plainly:**

- **The capture/timeliness/noise trilemma.** Capture and lead are inversely related to cleanliness. BigDay catches the move earliest (+9d) and fullest (0.91) but 38% of failed pops also trip it. Golden-cross is near-spotless (FP 0.024) but arrives 81 days in, having already forfeited ~21% of the move. The dashboard currently leans on the clean-but-late end.
- **Systematic compounder bias.** `cap_cyclical < cap_compounder` for *every* signal. The late signals are nearly blind to fast bursts (golden 0.55 vs 0.82; near-high 0.54 vs 0.77). The early microstructure signals have the smallest gap (BigDay 0.85 vs 0.92) — i.e. **only the early signals see cyclicals at all.**
- **`sig_ts_up` / `trend>=50` are the weak links** — FP ~0.46–0.49, nearly a coin-flip against controls. They are the first candidates for a confirmation gate.

---

## 4. Failure autopsy — where the system is genuinely blind (Phase 4)

Only **6 / 663** winners had best-existing-capture < 50%:

| Ticker | Archetype | Trough | Gain | Best capture |
|---|---|---|---|---|
| CREDITACC | Fast Cyclical Burst | 2020-04 | 159% | 0.32 |
| HSCL | Fast Cyclical Burst | 2020-03 | 114% | 0.31 |
| EDELWEISS | Fast Cyclical Burst | 2020-03 | 169% | 0.34 |
| ZENTEC | Fast Cyclical Burst | 2025-02 | 129% | 0.42 |
| BFINVEST | Compounder | 2020-03 | 159% | 0.47 |
| AVANTIFEED | Compounder | 2020-03 | 151% | 0.46 |

**4 of 6 are Fast Cyclical Bursts; 5 of 6 are 2020 COVID V-bottoms.** These are near-vertical snapbacks with *no base* — price runs trough→peak in 4–5 months, so no trend-confirmation entry can be early enough. This is a **structural limit, not a tuning bug**: the only features that fire early enough on these are pre-breakout ignition flags (`base_compressed`, `sector_breadth_thrust`) off a deeply beaten-down base, and even those fire rarely. The honest conclusion: **accept that vertical cyclical snapbacks are a known, bounded blind spot** and flag the regime rather than pretend a trend signal will catch it.

---

## 5. Cyclicals vs Compounders — Playbook

| | **Multi-Year Compounders** (511) | **Fast Cyclical Bursts** (152) |
|---|---|---|
| **Shape** | Multi-month base → sustained trend | Near-vertical, ≤9 mo, often off a crash low |
| **What already works** | Golden cross / near-high / trend (cap 0.77–0.92) — late entry still captures 80%+ because the trend is long | Little. Late signals forfeit 20–45% (golden cap 0.55) |
| **Best entry** | Trend/RS confirmation is fine; `rs_leads_price` tag marks the A+ names | **Early microstructure only:** BigDay (+9d, cap 0.85) gated by `comp_rs>0`; `base_compressed` ignition off `dist_52w<-30%` |
| **Best exit** | `char_break` — ride EMA21, giveback **0.128**. Do *not* over-trim; `ext_z` flags would clip the compound | `char_break` giveback **0.197** (they fall faster) → `ext_z50>2` trim-into-strength matters more |
| **Alpha leak** | Low — system handles these | **High — this is where the dashboard loses money by being late** |

---

## 6. Top new parameters (with math + evidence)

> ⚠️ **First-pass, superseded by §1b.** These lift numbers are measured on winners vs hand-picked failed pops. On the full population, `comp_rs>0` and `base_compressed` did **not** improve forward outcomes. `rs_leads_price` helped only as a confirmation on trend signals (6/8 years). `char_break` is a trade-off (keeps more of big winners, lower in-sample profit factor).

All four are **orthogonal** to the existing trend score (they encode relative strength, volatility compression, cross-sectional rank, or extension — not price-vs-MA). Incremental lift is measured as an AND-filter on an existing trigger.

### 6.1 `comp_rs > 0` — relative-strength confirmation **(highest impact)**
**Math:** `comp_rs = 0.10·rs₁w + 0.50·rs₁m + 0.40·rs₃m`, where `rs_X = stock_return_X − nifty_return_X`. Positive ⇒ the stock is *already* beating the index on a blended 1w/1m/3m basis.

| Trigger | FP before → after | SNR before → after | Capture | Fires |
|---|---|---|---|---|
| BigDay (patA) | 0.384 → **0.138** | 1.92 → **4.66** | 0.907 → 0.854 | 0.64 |
| TSJump (patB) | 0.242 → **0.135** | 2.89 → **4.35** | 0.872 → 0.851 | 0.59 |

Cuts false positives by ~55–65% for a ~5pt capture give-up. **Broad coverage** (fires on ~60% of winners). *Case:* on the 2022 fertilizer burst (FACT +328%), `comp_rs` turned positive on the first high-volume gap — the same day BigDay fired — so the gate kept the signal; on the matched failed pops it was still negative, filtering them out.

### 6.2 `rs_leads_price` — RS-line new high before price **(precision tag)**
**Math:** the ratio line `stock/nifty` prints a new N-day high while price has *not yet* printed its own N-day high. Classic Dow/O'Neil "RS line leads" tell.

| Trigger | FP before → after | SNR | Capture | Fires |
|---|---|---|---|---|
| BigDay (patA) | 0.384 → **0.010** | → 9.18 | 0.84 | 0.10 |
| trend rising (`ts_up`) | 0.458 → **0.049** | → **17.9** | 0.74 | 0.88 |

Near-eliminates false positives. Standalone it is **late** (+59d), so use it as a **high-conviction / size-up tag**, not an ignition trigger. Every one of the top-objective asymmetric combos contains it (e.g. `trend≥50 & rs_leads_price`: FP 0.05, SNR 17.6).

### 6.3 `base_compressed` — volatility-compression ignition **(cyclical early-warning)**
**Math:** `bbw = (BB_upper − BB_lower)/MA20`; `base_compressed = bbw_rank < 0.25` (bandwidth in the tightest quartile of its trailing window). Fires *before* expansion.

| Trigger | FP before → after | SNR | Capture | Fires |
|---|---|---|---|---|
| BigDay (patA) | 0.384 → **0.024** | → 5.86 | 0.886 | 0.14 |
| TSJump (patB) | 0.242 → **0.029** | → 6.21 | 0.875 | 0.18 |

Rare (fires ~14–18%) but almost no false positives and **highest capture retained** — the only filter that stays >0.88. This is the tool for the §4 blind spot: a tight base on a beaten-down name is the one early tell on vertical cyclical snapbacks.

### 6.4 `char_break` — character-change exit (see §7)
First close below EMA21 after a trailing `ret_3m > 40%`. Giveback 0.15 vs 0.35–0.43 for existing exits.

---

## 7. Exit forensics (Phase 4C)

> ⚠️ **First-pass, biased.** This test only looked at exit fires on or after the *known* peak, so signals that are true at the top (`ext_z50/200>2`, `rs_accel<0`) score ~0 giveback by construction. See the §1b trade simulation for exits tested as real trades.

**Giveback** = fraction of the peak gain surrendered before the exit fires. **Lag** = days after the true peak.

| Exit signal | Fire | Giveback | Lag (d) | Role |
|---|---|---|---|---|
| `ext_z50 > 2` | 0.46 | **0.00** | 0 | Fires *at* the peak → **trim into strength** (partial) |
| `ext_z200 > 2` | 0.44 | **0.00** | 0 | Same, longer-horizon stretch |
| `rs_accel < 0` | 0.98 | 0.06 | 2 | RS deceleration → **earliest warning** |
| **`char_break`** | 0.29 | **0.15** | **10** | **Primary trailing exit** |
| `climax_churn` | 0.67 | 0.27 | 80 | Late |
| `trend < 50` *(existing)* | 0.87 | 0.35 | 56 | Current exit — slow |
| `stage3or4` *(existing)* | 0.67 | 0.43 | 127 | Far too slow |

`ext_z50/200 > 2` are extension z-scores: `(close − MA)/σ(close − MA)`. Giveback 0 means they flag *at* the top — perfect **partial-trim** alerts, wrong as full exits (they'd clip a compounder mid-run, hence kept distinct). `char_break` is the actionable full exit: **+20pts of peak saved** and **46–117 days faster** than the current `trend<50` / stage logic.

---

## 8. Anti-overfitting validation (Phase 5)

> ⚠️ **First-pass, superseded by §1b.** This walk-forward reused the conditional winner/control frame, and the gates were picked on the full sample. On the unconditional OOS test the `comp_rs>0` gate fails.

### 8.1 Walk-forward (discover IS ≤2023 · test OOS ≥2024)

| Rule | IS cap | IS FP | IS SNR | OOS cap | OOS FP | OOS SNR |
|---|---|---|---|---|---|---|
| patB (baseline) | 0.885 | 0.234 | 2.92 | 0.844 | 0.254 | 2.95 |
| **patB + comp_rs>0** | 0.871 | 0.123 | **4.60** | 0.829 | 0.150 | **4.23** |
| patB + base_compressed | 0.876 | 0.033 | 5.63 | 0.847 | 0.023 | 6.96 |
| **patA + comp_rs>0** | 0.868 | 0.134 | **4.82** | 0.829 | 0.145 | **4.43** |
| patA + base_compressed | 0.884 | 0.025 | 5.73 | 0.893 | 0.022 | 5.74 |

The recommended gates **do not decay out-of-sample** — `comp_rs>0` keeps SNR ~4.2–4.4 and capture ~0.83 on 2024+ data it was never tuned on. `base_compressed` actually improves OOS.

### 8.2 Sensitivity (±15–20% threshold perturbation)

| Param | θ sweep | Capture | SNR | Verdict |
|---|---|---|---|---|
| `patB + comp_rs>θ` | −3 → +3 | 0.859 → 0.841 | 3.71 → 6.20 | monotone, **no cliff** |
| `patB + bbw_rank<θ` | 0.20 → 0.30 | 0.875 → 0.868 | 6.27 → 5.91 | flat, **no cliff** |

Neither rule depends on a knife-edge threshold — capture is flat and SNR changes smoothly. **Not overfit.**

---

## 9. Actionable upgrade roadmap (revised after re-audit)

1. **Do not ship the `comp_rs>0` gate.** It was the first pass's #1 recommendation. On the full population it made BigDay worse in 6 of 8 years and failed out of sample.
2. **Add `rs_leads_price` as a confirmation tag on trend-up signals.** It is the only gate that beat the base in both periods and 6 of 8 years, and it lowered the 30%-crash rate. The edge is modest (+2–5 pts median), so use it for ranking and watchlist promotion, not as a standalone trigger.
3. **Check how production applies exits to turnaround entries.** Patterns A/B fire on stocks that are already below trend, so a plain `trend<50` / `close<ma200` exit is true on day 1. In the simulation, the exit has to "arm" after its condition first clears. If the dashboard does not do this, its exit advice on fresh turnaround signals is meaningless.
4. **Present Patterns A/B as high-variance setups, not high-conviction buys.** They raise both double-odds (1.2–1.4×) and crash-odds (+6–10 pts), and their median trails the market in most years. Pair them with small size and a hard stop in any UI guidance.
5. **Treat `char_break` as an optional "protect a big winner" exit, not a replacement.** Layered on `trend<50` it keeps ~75% of doubles' peak gain vs ~60%, but costs profit factor in-sample. It suits users who prioritise keeping gains on big runners.
6. **Next research step (untested): a market/breadth regime filter.** The 2024–25 regime drove every entry rule to flat-or-negative. A filter such as Nifty above its 200-DMA or small-cap breadth > X is the most likely lever, but it is a new hypothesis and needs the same unconditional, year-by-year test before any recommendation.

---

## 10. Reproducibility & file manifest

Pipeline (run in order from `research/winner_capture_study/`): `data_fetch.py` → `features.py` → `winners.py` → `audit.py` → `discovery.py` → `validate.py` → `reaudit.py` (second pass, ~30 s). Config in `config.py`. No production code modified.

| Output | Contents |
|---|---|
| `outputs/winners.csv` / `controls.csv` | Labelled universe + archetype + cycle tag |
| `outputs/scorecard_entry.csv` / `scorecard_exit.csv` | §3 univariate audit (overall + archetype split) |
| `outputs/combos_entry.csv` | Asymmetric 2–3 atom entry combos ranked by objective |
| `outputs/feature_lift.csv` | §6 incremental lift of each novel feature |
| `outputs/exit_scorecard.csv` | §7 exit giveback/lag |
| `outputs/failure_autopsy.csv` | §4 capture-gap winners |
| `outputs/walkforward.csv` / `sensitivity.csv` | §8 IS/OOS + perturbation (first pass) |
| `outputs/reaudit_event_study.csv` | §1b unconditional event study, IS/OOS |
| `outputs/reaudit_yearly.csv` | §1b rule-minus-base median by signal year |
| `outputs/reaudit_trades.csv` | §1b entry × exit trade simulation, IS/OOS |

## 11. Caveats

- **2020 regime concentration** (202/663 troughs). Mitigated by OOS=2024+ walk-forward, but IS medians carry COVID V-bottom bias.
- **Survivorship:** universe is the *current* Nifty-1000; delisted failures are under-represented, so control FP rates are if anything optimistic.
- **Fundamentals excluded by scope** — this study is price/volume/cross-sectional only. PIT fundamental signals should be audited separately on the 54-name MASTER_SIGNAL_DB panel.
- **Capture is an oracle upper bound** (perfect exit at the hindsight peak). Live capture will be lower; the *relative* ranking of signals is the usable result, not the absolute capture levels.
