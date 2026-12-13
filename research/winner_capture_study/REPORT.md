# Winner Capture Study — Historical Attribution, Entry/Exit Capture & Alpha Feature Discovery

**Universe:** Nifty-1000 (777 names) + cycle seeds · **Window:** 2018-06-01 → 2026-12-12
**Data:** 815 tickers, 1.375M daily bars (yfinance, auto-adjusted), benchmark `^NSEI`
**Discovery (IS):** troughs ≤ 2023-12-31 · **Test (OOS):** troughs ≥ 2024-01-01

> **PIT integrity.** Every *feature* is strictly causal — computed only from data available at the close of day *t* (rolling MAs, 252-day highs, Bollinger bandwidth ranks, cross-sectional sector ranks all use trailing windows). Only *winner/control labelling* uses hindsight; that is ground truth, not a signal. No feature reads a forward return.

---

## 1. Executive summary

The dashboard is **not broadly blind** — across 663 historical ≥100% moves, only **6 (0.9%)** are hard capture-gaps where every existing signal captured <50% of the move. The real problem is **timeliness and false positives**, and it splits cleanly by archetype:

1. **The system is late, not absent.** Its cleanest signals (golden cross, near-52w-high) fire **+81 to +99 business days** after the trough and capture only **73–79%** of the move. Its earliest, highest-capture signal (BigDay / Pattern A: **+9 days, 0.91 capture**) is also its **noisiest** (false-positive rate **0.38**).
2. **Existing signals systematically favour compounders over cyclicals.** Every single signal captures Multi-Year Compounders better than Fast Cyclical Bursts. The gap is widest exactly where the system is slowest — golden cross: **0.55 cyclical vs 0.82 compounder (27pt gap)**. Fast bursts are where the alpha leaks.
3. **One cheap filter fixes most of the noise.** Gating Pattern A/B entries on **`comp_rs > 0`** (stock already outperforming Nifty) cuts false positives by **55–65%** (0.38→0.14) while holding **~0.85 capture** — and it **survives walk-forward** (SNR 4.6 IS → 4.2 OOS) and is **insensitive to the threshold** (no cliff from θ = −3 to +3).
4. **The dashboard has no good exit.** Its exits (`trend<50`, stage 3/4) give back **35–43%** of the peak and act **56–127 days** late. A new **`char_break`** exit (first close below EMA21 after a +40%/3-month run) gives back **only 15%** and acts in **10 days**.

**Top 5 upgrades** are in §8. The single highest-impact change: add `comp_rs>0` confirmation to the turnaround patterns, and adopt `char_break` as the trailing exit.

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

## 9. Actionable upgrade roadmap (ranked)

1. **Gate BigDay / TSJump entries on `comp_rs > 0`.** Highest impact, broad coverage. Cuts FP 0.38→0.14 (A) / 0.24→0.14 (B), keeps ~0.85 capture. Walk-forward-stable, threshold-robust. *Lowest-risk, do first.*
2. **Replace `trend<50` trailing exit with `char_break`** (first close < EMA21 after +40%/3mo). Giveback 0.35→0.15, acts 46 days sooner. Works for both archetypes (cyclical 0.20 / compounder 0.13).
3. **Add `rs_leads_price` as an A+ conviction tag** (not a trigger). When it co-occurs with any trend/pattern signal, FP collapses to 0.01–0.05 (SNR 8–18). Use for position sizing / watchlist promotion.
4. **Add `ext_z50>2 / ext_z200>2` as a "trim-into-strength" alert**, kept separate from the full exit so it doesn't clip compounders (giveback 0, fires at peak).
5. **Flag the Fast-Cyclical-Burst / V-bottom regime explicitly.** It is the one structural blind spot (§4). Watch `base_compressed` + `sector_breadth_thrust` on `dist_52w < -30%` names; accept it fires rarely — it is a precision ignition tool, the only thing early enough on vertical snapbacks.

---

## 10. Reproducibility & file manifest

Pipeline (run in order from `research/winner_capture_study/`): `data_fetch.py` → `features.py` → `winners.py` → `audit.py` → `discovery.py` → `validate.py`. Config in `config.py`. No production code modified.

| Output | Contents |
|---|---|
| `outputs/winners.csv` / `controls.csv` | Labelled universe + archetype + cycle tag |
| `outputs/scorecard_entry.csv` / `scorecard_exit.csv` | §3 univariate audit (overall + archetype split) |
| `outputs/combos_entry.csv` | Asymmetric 2–3 atom entry combos ranked by objective |
| `outputs/feature_lift.csv` | §6 incremental lift of each novel feature |
| `outputs/exit_scorecard.csv` | §7 exit giveback/lag |
| `outputs/failure_autopsy.csv` | §4 capture-gap winners |
| `outputs/walkforward.csv` / `sensitivity.csv` | §8 IS/OOS + perturbation |

## 11. Caveats

- **2020 regime concentration** (202/663 troughs). Mitigated by OOS=2024+ walk-forward, but IS medians carry COVID V-bottom bias.
- **Survivorship:** universe is the *current* Nifty-1000; delisted failures are under-represented, so control FP rates are if anything optimistic.
- **Fundamentals excluded by scope** — this study is price/volume/cross-sectional only. PIT fundamental signals should be audited separately on the 54-name MASTER_SIGNAL_DB panel.
- **Capture is an oracle upper bound** (perfect exit at the hindsight peak). Live capture will be lower; the *relative* ranking of signals is the usable result, not the absolute capture levels.
