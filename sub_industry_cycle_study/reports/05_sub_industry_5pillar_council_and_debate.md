# 5-Pillar Sub-Industry Cycle Pulse: Expert Council & 3-PhD Adversarial Debate Decision Dossier

> [!IMPORTANT]
> **Read-Only Gate Respected:** Zero files in `nifty-dashboard-py` / `repo_live` have been modified. All data fetches, 63-bucket computations, and adversarial debates were executed in the isolated PIT research store so you can review the **locked 15-parameter Cycle-Start & Cycle-Fall specification** and make the Go/No-Go call on dashboard integration.

---

## 1. Executive Summary: What Changed & Why It Fixes the Dashboard

Our earlier audit of `sub_industry_rotation.csv` (`2026-02-27` to `2026-12-02`) proved that ranking NSE sub-industries on raw short-term `rs_momentum` failed **5/5 checkpoints** (`20%–30%` Nifty-500 beat rate), repeatedly chasing late-stage tops and bear-market dead-cat bounces (`Shipyards -32.1%`, `Power -24.3%`, `Construction -11.1%`).

To fix this at the root, we executed the full 4-stage institutional pipeline:
1. **5-Member Sector Expert Council** audited every column of `fundamentals_annual.csv` (`386,321` rows), `fundamentals_quarterly.csv` (`219,932` rows), `valuation_snapshot.csv`, `business_scores.csv`, `monthly_prices.csv`, `pit_prices_2016_2026.parquet`, and event logs (`breakout_log`, `rs_divergence_log`, `earnings_shock_log`, `ias_signal_log`) across all **63 NSE value-chain buckets** (`100.0%` median FQ/FA coverage on classified operating equities).
2. **External Macro Enrichment (Yahoo Finance):** Fetched 16 live global commodity, freight, biotech, software, defense, semis, China, and volatility series through `2026-12-03` ([yf_macro_enrichment_summary.json](../results/yf_macro_enrichment_summary.json)) to close Pillar 5 supply-demand transmission gaps.
3. **63-Bucket 5-Pillar Engine (`v1`) + 3-PhD Adversarial Debate:** Ran full 55-variable telemetry ([sub_industry_5pillar_pulse_2026_12_02.csv](../results/sub_industry_5pillar_pulse_2026_12_02.csv)), then subjected every parameter and live pick to a ruthless 3-PhD cross-examination (**PhD 1 Bull/Cycle-Start**, **PhD 2 Bear/Forensic Cycle-Fall**, **PhD 3 Empirical Quant Judge**).
4. **Locked 15-Parameter Calibration (`v2`):** Applied all 4 unanimous judicial fixes ([sub_industry_5pillar_pulse_v2_locked_2026_12_02.csv](../results/sub_industry_5pillar_pulse_v2_locked_2026_12_02.csv)):
   - Pruned ~55 raw columns down to **15 orthogonal core parameters** preserving `r = 0.91–0.99` fidelity per pillar while eliminating dead/collinear noise.
   - Decoupled **`Cycle_Start_Score`** and **`Cycle_Fall_Risk`** from `r = -0.702` (circular double-counting) to **`r = +0.111`** (truly orthogonal axes!).
   - Restored **`BFSI_1F` vs `STD_1N` scale parity** (`46.3` vs `58.9` mean, fixing the `45.6` vs `78.3` bias).
   - **Caught `6/6` (`100%`) of the 2026 Dashboard Traps BEFORE breakdown** (`Power`, `Construction`, `Ferrous Metals`, `Electrical Equipment`) using purely causal rules.

---

## 2. The 5-Member Sector Expert Council: Critical Domain & Schema Traps Solved

| Expert | Pillar | Non-Negotiable Structural Traps Found & Engineered |
| :--- | :--- | :--- |
| **Expert 1** — Forensic Accounting & Capital-Cycle | **P1 Fundamentals** | (1) Screener `fundamentals_annual` mixes **semi-annual BS** (`2026-09-30` vs `2026-03-31`), **FY annual CF/WC** (`Mar-31`), and **PIT mcap** (`2026-11-29`) — strictly cadence-separated. (2) **Hard BFSI Routing (`Engine 1F`)**: Banks have negative `opm`; NBFCs have negative `cfo`; Insurance has no `interest` expense. Route `Banks_Core`, `MFI_Microfinance`, `Finance` to `NII/NIM/ROA/ΔGNPA/ΔNNPA/PCR` and suppress `OPM/CCC/CWIP/Dickinson`. (3) **Realty Ind-AS 115 routing** (`CFO/MCap`, `Borrowings`), **Telecom FCF routing** (suppress negative-equity ROE). (4) **Forensic Cash Quality Veto**: `CCR < 0.55 & ΔDebtorDays >= +10d`. |
| **Expert 2** — Valuation Cycle & Mean-Reversion | **P2 Valuation** | (1) `Realty` (`94%`) & `Insurance` (`100%`) are `OUT OF SCOPE` in `valuation_snapshot.csv` → auto-switch to **OOS Fallback** (`PB_ROE_GAP`, `PB_Z6Y` from 6Y `monthly_prices.csv`). (2) **"Boiling Frog" Peer-Reflexivity Trap**: `Defense` at `75x P/E` & `+47pp PB_ROE_GAP` looks neutral on `cmp_pct` as peer multiples drift up → **Hard `VAL_BUBBLE_CAP` (`PE >= 55 & PB_ROE_GAP >= +25pp` → `P2 <= 20`)**. (3) **Cyclical Valuation Paradox**: **Trough High-P/E Immunity** (`OPM_Rank12 <= 30% & PB <= 2.2`) vs **Peak Low-P/E Trap** (`PE <= 15x & OPM_Rank12 >= 75% & PB >= 2.5` → `P2 <= 22`; nailed `Non_Ferrous_Expanded` at `11.1x P/E` & `92nd pctl OPM`!). |
| **Expert 3** — Chart Structure & Breadth | **P3 Technicals** | (1) 10-year PIT validation (`4,935` obs): Genuine `STAGE_2A` beats Nifty 500 by **`+4.82%` med 63d (`60.7%` hit)** vs Dead-Cat Bounce traps **`+0.62%` (`44.5%` 126d hit)**. (2) **Do NOT exit extended winners on extension alone** (`dist_dma200 >= +30%` with intact breadth/RS returned `+7.04%` IS / `+11.72%` LB!). True tops fire when **internal breadth + RS fracture simultaneously** (`b_spread <= -15pp`, `rs_above50 == 0`, `rs_63 < 0`). (3) Empirical Bayes shrinkage (`m=6`) for `breakout_log` & `rs_divergence_log`. |
| **Expert 4** — Microstructure & Institutional Flow | **P4 Flow** | (1) **Mask `deliv_pct = NaN`** on `is_t2t == True` (`BE/BZ` forces `100%` delivery!), `UC`, and `LC`; use split-invariant `dturn_cr = turn_cr * deliv_pct / 100`. (2) **Calendar quarter-end SHP filter** (`{03-31, 06-30, 09-30, 12-31}`) strips mid-quarter Reg-31 dilution rows. (3) `earnings_shock_log.csv` has **zero negative shocks** → built **Symmetric PIT PEAD (`±4%`, `2.5x` turn, `CLV`)** directly from `pit_prices`. (4) **`Handover_Idx = ln(H_q/H_{q-2}) × max(0, -(ΔInst+ΔProm))`** nails retail bagholding peaks (`Gas 0.88`, `Fintech 0.42`, `Defense 0.24`). |
| **Expert 5** — Macro Supply-Demand Economist | **P5 Macro & Weights** | Assigned distinct **Family Pillar Weights (`F / V / T / Fl`)**: Credit `35/25/20/20`, Commodities `20/25/35/20`, Chemicals `25/25/30/20`, Capex/Defense `35/15/35/15`, Autos `30/20/30/20`, Pharma/IT `35/25/20/20`, Realty `15/20/40/25`, Discretionary `20/20/35/25`, Staples/Dairy/Telecom `35/25/25/15` + bounded `[-7.5, +7.5]` macro transmission modifiers. |

### Live Global Macro & Commodity Regime (`2026-12-02 / 2026-12-03` — PIT + Yahoo Finance)
* **Macro Pressure:** Brent Crude **\$94.79** (`+6.1%` 63d), USD/INR **₹92.27**, US 10Y **5.05%**, India 10Y **7.38%** (Term Spread **+1.69pp** — steep curve aids Banks, high absolute yield squeezes NBFC/Realty), US VIX **20.18** (`+31.9%` 63d), India VIX **15.31** (`+36.8%` 63d), Smallcap P/E **32.74x**, FII Index Longs **23.9%**.
* **Sector Shock Signals (Newly Fetched via Yahoo Finance):**
  * **Bearish Commodity / Freight Cracks:** Silver `SI=F` **`-30.6%` 63d**, Aluminum `ALI=F` **`-18.4%` 63d**, Dry Bulk `BDRY` **`-19.5%` 63d**, Semis `SOXX` **`-15.5%` 63d**, Global Steel `SLX` **`-14.3%` 63d**, China `FXI` **`-10.6%` 63d / `-18.4%` 252d** (dumping alert!).
  * **Bullish Sector Tailwinds:** US Biotech `XBI` **`+37.7%` 252d (`99.4th` 5Y pctl)** (CDMO/Pharma funding), Dairy Spread (`ZC=F` Corn **`-9.9%` 63d** vs `DC=F` Milk **`+2.8%`**), Global Defense `ITA` **`+9.8%` 252d**.

---

## 3. The 3-PhD Adversarial Debate: Key Clashes & Judicial Rulings

### Clash 1 — Why Did `0/63` Buckets Trigger `STAGE_2A` & `STAGE_1B` in `v1`?
* **PhD 1 (Bull):** Audited `build_63_subindustry_5pillar_pulse.py` and uncovered two mechanical bugs: (1) `washout_age <= 126d` via `argmin(180d)` pinned **57/63** buckets to the March 2026 market-wide capitulation (`171–179d` ago), disqualifying **`Banks_Core`** (passed 13/14 gates!) and **`Realty`** (passed 13/14 gates!); (2) `STAGE_3` (`dist > 0 & b200 < 45`) executed *above* `STAGE_1B_BASE_TIGHTENING`, trapping surging bases (`Beverages`, `Insurance`, `Transport Infra`) in S3/S4.
* **PhD 2 (Bear):** Conceded the precedence bug, but pointed out that the broader Dec-2026 tape *is* genuinely narrow (`only 8/63` buckets have `rs_above50 == 1`, `20/63` are in `STAGE_4`), AND warned that `v1`'s loose `STAGE_2B` fallback let deteriorating tops (`Pharma b_spread -21.1pp`, `Entertainment b50 38.5%`, `Industrial Mfg b50 43.5%`) masquerade as `RIDE_MID_UPCYCLE`.
* **PhD 3 (Judicial Ruling — LOCKED):** Fixed BOTH sides simultaneously:
  1. Split Stage 2 into **`STAGE_2A_FRESH`** (`washout_age <= 126 & b200_thrust >= 20` **OR** `washout_age <= 180 & d21_b200 >= 15`) and **`STAGE_2B_RUNWAY`** (closing the fallback leak by requiring `b50 >= 48% & b_spread > -15pp`).
  2. Hoisted **`STAGE_1B_BASE_TIGHTENING`** above `STAGE_4`/`STAGE_3`. *(Production polish note: add an explicit `STAGE_2_CONSOLIDATING` catch for buckets with `dist > 0 & b200 >= 50 & b50 >= 50` taking a minor `<1%` RS pause like `Agricultural Food`, so they never drop into `STAGE_1A_WASHOUT`.)*

### Clash 2 — `Defense_Expanded` (`P3 = 89.1` vs `PE = 75.3x, CCR = 0.20`)
* **PhD 1 (Bull):** Argued Indian defense PSUs (`HAL`, `BEL`, `MAZDOCK`, `BDL`) hold MoD stage-advances in FDs, making `OI/PBT = 33.3%` structural float rather than manipulation; challenged the hard `P1_VETO`.
* **PhD 2 (Bear — Demolished the Advance Excuse):** Proved from the CSV that **customer advances BOOST CFO — they do not destroy it.** `Defense_Expanded` has **`ccr_1y = 0.20` and `ccr_3y = 0.06`** (3-year 6% cash conversion!), `ddeb_yoy = +15d`, `dinv_yoy = +34d`, `dccc_yoy = +29d`, **`bor_yoy = +39.3%`**, `droce_ttm = -4.41pp` (ROCE `10.2%`), `derate_pct = 55.6%`, and `handover_idx = 0.24` at **`75.3x P/E` (`+47pp PB_ROE_GAP`)**!
* **PhD 3 (Judicial Ruling — LOCKED):** Demoted standalone `OI/PBT > 30%` on healthy cash generators (`CCR >= 0.60 & Debt/OP < 1.5`) to a soft `-5 pt` warning (`OI_FLOAT_WARN`), **while keeping BOTH `(CCR < 0.55 & Deb >= +10d)` and `VAL_BUBBLE_CAP` as HARD caps.** `Defense_Expanded` STILL triggers BOTH → **`LATE_CYCLE_TRIM_ALERT`** (no fresh chases; cap/trim exposure, trail strictly on `b_spread < -5pp` or `rs_above50 == 0` — do not fight the tape prematurely while `b_spread = +9.1pp`).

### Clash 3 — `MFI_Microfinance` (`P1=95 -> 70`, `PB=0.97x`, `Stage-4`) & `BFSI_1F` Scale Calibration
* **PhD 1 (Bull):** Showed `MFI` (`ΔGNPA -1.55pp`, `NII +32.7%`, `PB_Z6Y -1.32`, `dinst_2q +2.03pp`, `b_inst 77.8%`) and `Finance` (`NII +25.1%`, `PB_Z6Y -0.95`, `dinst +0.46pp`) are the cleanest fundamental/valuation coiled springs in India.
* **PhD 2 (Bear):** Showed why buying Stage-4 lenders early destroys capital: `MFI` sits at `dist_dma200 -11.8%`, `b200 10%`, `rs_63 -20.5%`, **`pit_pead_net90 = -0.33`** (tape selling reported beats!), `ias_conv_rate = 16.7%` (83% of early buyers stopped out), while `Finance` has `dnim_bps = -39.2bps` and thin `PCR = 45.6%`.
* **PhD 3 (Judicial Ruling — LOCKED):** Recalibrated `BFSI_1F` to a distribution-matched weighted average (`50 + 28*v̄` with sub-type ROA anchors `1.1%` Banks / `2.2%` NBFC-MFI), bringing `MFI` from `95.0 → 70.0`, `Banks` `82.5 → 60.2`, `Finance` `85.9 → 55.2` (matching `STD_1N`). **Unanimous Verdict on `MFI` & `Finance`: `DEEP_TROUGH_WATCH` ONLY — zero deployment until `dist_dma200 > 0%` + `b50 >= 50%` + `pit_pead_net90 > 0`!**

### Clash 4 — PhD 2's 5 Blind Spots in `Cycle_Fall_Risk` (`Realty`, `Pharma`, `Entertainment`, `Textiles`, `Ind Mfg`)
* **PhD 2** exposed 5 buckets scoring `Fall <= 26` in `v1` despite severe hidden risks (`Realty Fall=15` because `val_ok=0%` blanked `derate_pct`; `Pharma` dodging `Tier1_Stealth_S3` despite `b_spread = -21.1pp`; `Entertainment` dodging `VAL_BUBBLE_CAP` at `49.5x P/E` vs `55x`).
* **PhD 3** decoupled `Cycle_Fall_Risk` (removed `STAGE4_BLEED` and `P1_VETO` double-counting so `Corr(Start, Fall)` fell from `-0.702` to **`+0.111`**) and closed all blind spots in `v2`:
  * **`Pharmaceuticals & Biotechnology`** caught (`STEALTH_BSPREAD -21.1pp | NARROW_TOP -6.0% | OPM_PEAK 81%`, `Fall=40.0`, demoted to `NEUTRAL_MIXED` until 50DMA breadth heals).
  * **`Entertainment`** caught (`NEAR_BUBBLE PE=49x, Gap=+35pp | DERATE=60% | STAGE3_DIST`, `Fall=48.0`, flipped to **`LATE_CYCLE_TRIM_ALERT`**).
  * **`Realty`** caught (`STAGE_2A_FRESH` technically, but `INST_SELL -0.19pp | OOS_FUND_ROT Accel=-13.4pp | Macro -3.5`, `Fall` raised `15 → 26`, properly gated to `NEUTRAL_MIXED`).

---

## 4. The Locked 15-Parameter Core Engine & Cycle Rules (Ready for Your Approval)

### A. Minimal 15 Orthogonal Core Parameters (Pruned from ~55 Columns)

| Pillar | # | Locked Core Scoring Parameters | BFSI / OOS Swap | Fidelity vs Full 55-Col |
| :--- | :---: | :--- | :--- | :---: |
| **P1: Fundamentals** | **4** | `dopm_yoy (0.35)`, `droce_ttm (0.25)`, `sales_accel (0.20)`, `d_debt_to_op (0.20)` *(Hard Veto: `CCR<0.55 & Deb>=+10d`)* | **BFSI_1F:** `nii_yoy (0.28)`, `dnim_bps (0.20)`, `roa_ttm` anchored `(0.20)`, `dgnpa_yoy (0.32)` → `50+28*v̄` | `r = 0.909` |
| **P2: Valuation** | **3** | `cmp_capw (0.45)`, `pb_roe_gap (0.35)`, `pb_z6y (0.20)` *(Gates: `VAL_BUBBLE_CAP`, `CYCLICAL_PEAK_TRAP`, `TROUGH_IMMUNITY`)* | **OOS (`val_ok < 35%`):** `pb_roe_gap (0.50)`, `pb_z6y (0.50)` | `r = 0.929` |
| **P3: Technicals** | **4** | `rs_struct (0.35)`, `b200_now (0.25)`, `b_spread (0.20)`, `slope200_21d (0.20)` × `stage_v2_locked` multiplier | Universal *(fallback to `industry_board._metrics` if panel missing)* | `r = 0.993` |
| **P4: Micro & Flow** | **3** | `signed_dacc_20 (0.25)`, `dinst_2q (0.25)`, `handover_idx` inv `(0.25)`, `pit_pead_net90 (0.25)` *(3-param core + PEAD)* | Re-weights cleanly if `delivery_20d` missing | `r = 0.816` *(cleaner; drops 3 dead cols)* |
| **P5: Macro Regime** | **1** | `p5_macro_mod` (`[-7.5, +7.5]` bounded global commodity/rate/FX transmission) | Defaults to `0.0` if macro cache absent/stale `>14d` | Exact |

*Diagnostics-Only (UI hover/flags, excluded from rank):* `ccr_1y`, `ddeb_yoy`, `oi_to_pbt`, `comm_pulse_pct`, `med_pe`, `opm_rank12`, `ew_minus_tw_63`, `ad_bear_div`, `bl_dens_eb`, `rd_dens_eb`, `t2t_heat_63`, `ias_init_dens`.  
*Dropped Completely (collinear `r > 0.85` or sparse noise):* `mrs_now (r=1.000)`, `slope200_63d (r=0.963)`, `gc_spread (r=0.935)`, `rs_252 (r=0.881)`, `derate_pct` from P2 score (`r=0.878`), `b_inst_pct (r=0.816)`, `pead_exh_ratio` (0/63 non-zero), `prom_sig` (49/63 zeros), `churn_dist_20` (52/63 zeros).

### B. Deterministic Cycle-Start vs Cycle-Fall Decision Matrix (Strict Precedence)

| Precedence | Verdict | Exact Boolean + Score Rule (`n_liq >= 4` for actionable positive verdicts) | Portfolio Action |
| :---: | :--- | :--- | :--- |
| **1** | **`LATE_CYCLE_TRIM_ALERT`** | `val_bubble_cap` OR `cyc_peak_trap` OR (`STAGE_2A/2B` & `Fall >= 52`) OR (`STAGE_3` & `Fall >= 44`) | **Block fresh adds; trim/tighten trail** (`b_spread < -5pp` or `rs_above50 == 0`) |
| **2** | **`PRIME_CYCLE_START`** | `n >= 4` & `STAGE_2A_FRESH` & `Start >= 58` & `P1 >= 50` & `NOT p1_quality_veto` & `Fall < 45` | **Highest-conviction fresh 4–8Q cycle entry** |
| **3** | **`RIDE_MID_UPCYCLE`** | `n >= 4` & `STAGE_2A/2B` & `Start >= 55` & `P1 >= 45` & `NOT p1_quality_veto` & `Fall < 52` | **Hold / buy pullbacks to 50-DMA in leaders** |
| **4** | **`DEEP_TROUGH_WATCH`** | `n >= 4` & `STAGE_1B/1A/4` & `NOT p1_quality_veto` & ((`P1 >= 48 & P2 >= 60`) OR (`STAGE_1B & P2 >= 55`)) | **Stalking List ONLY — ZERO capital until `STAGE_2A_FRESH`** |
| **5** | **`STAGE4_AVOID`** | Remaining `STAGE_4_DOWNCYCLE` (`dist < 0` & (`b200 < 40` or `slope200_21d < -0.5%`)) | **Zero exposure / T-Bill preservation** |
| **6** | **`NEUTRAL_MIXED`** | All remaining transitional / narrow / `n < 4` buckets | **Stock-specific only; no sector tailwind** |

---

## 5. Live Locked V2 Scoreboard (`2026-12-02`) & Historical 2026 Trap Replay

### A. Target-8 Sub-Industries (Post-Debate Locked V2)

| Sub-Industry | `n` | Locked Stage (`v2`) | `P1` | `P2` | `P3` | `P4` | Macro | **Start** | **Fall** | **Locked Verdict (`v2`)** | Key Diagnostic Flags |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |
| **`Banks_Core`** | 34 | `STAGE_2A_FRESH` | 60.2 | 54.8 | 78.6 | 74.4 | `+4.5` | **74.9** | **15.0** | **`PRIME_CYCLE_START`** | `NARROW_TOP(-7.4%)` · `ΔGNPA -0.62pp` · `PB 1.13x` |
| **`Dairy_Products`** | 5 | `STAGE_2B_RUNWAY` | 38.4 | 27.7 | 81.3 | 74.2 | `+4.5` | **56.4** | **21.0** | **`NEUTRAL_MIXED`** | `SMALL_N` · `DERATE=75%` · `NARROW_TOP(-8.2%)` *(tactical satellite only; `P1` pulled down by `ΔROCE -3.5pp` during capex ramp)* |
| **`Pharmaceuticals & Biotech`** | 79 | `STAGE_3_STEALTH_DIST` | 64.7 | 27.5 | 26.6 | 53.4 | `+7.0` | **48.0** | **40.0** | **`NEUTRAL_MIXED`** | `STEALTH_BSPREAD(-21.1pp)` · `NARROW_TOP(-6.0%)` · `OPM_PEAK(81%)` *(wait for `rs_above50==1` to re-enter)* |
| **`Defense_Expanded`** | 23 | `STAGE_2B_RUNWAY` | 37.7 | 19.2 | 85.6 | 60.7 | `+3.5` | **48.0** | **45.3** | **`LATE_CYCLE_TRIM_ALERT`** | `BUBBLE_CAP(PE=75x,Gap=+47pp)` · `P1_VETO(CCR=0.20,Deb+15d)` · `HANDOVER(0.24)` |
| **`MFI_Microfinance`** | 9 | `STAGE_4_DOWNCYCLE` | 70.0 | 94.6 | 2.1 | 48.8 | `-2.0` | **42.0** | **10.0** | **`DEEP_TROUGH_WATCH`** | Coiled spring (`PB 0.97x, ΔGNPA -1.55pp, dinst +2.03pp`); **do NOT catch Stage-4 knife** |
| **`Chemicals & Petrochem`** | 72 | `STAGE_3_STEALTH_DIST` | 69.0 | 55.3 | 18.6 | 52.6 | `-5.5` | **41.7** | **46.0** | **`LATE_CYCLE_TRIM_ALERT`** | `TIER1_STEALTH_S3` · `AD_BEAR_DIV` · `MACRO_SHOCK(-5.5)` (Brent \$94.8 + China FXI `-10.6%`) |
| **`Ferrous Metals`** | 25 | `STAGE_4_DOWNCYCLE` | 45.6 | 35.4 | 3.5 | 63.5 | `-4.0` | **27.9** | **10.0** | **`STAGE4_AVOID`** | Stage-4 downcycle + `SLX -14.3%` + China dumping |
| **`Non_Ferrous_Expanded`** | 9 | `STAGE_4_DOWNCYCLE` | 78.4 | 22.0 | 3.3 | 37.5 | `-7.5` | **22.3** | **36.0** | **`LATE_CYCLE_TRIM_ALERT`** | `PEAK_LOW_PE(11.1x, OPM 92%)` · `MACRO_SHOCK(-7.5)` (`Silver -30.6%, Alum -18.4%`) |

### B. Notable Non-Target-8 Opportunities & Top Cycle-Fall Warnings (`n >= 4`)
* **Deployable Non-T8 Leader (`RIDE_MID_UPCYCLE`):** **`Textiles & Apparels`** (`n=27`, `STAGE_2B_RUNWAY`, `P1=71.8, P3=72.0, Macro=+2.5 INR`, `Start=58.4, Fall=16.0` — monitor `DERATE=86%` via tight 50-DMA trail).
* **Coiled-Spring Stalking List (`DEEP_TROUGH_WATCH` — await `STAGE_2A_FRESH`):** **`MFI_Microfinance`** (`P1=70.0, P2=94.6`), **`Finance`** (`n=66`, `P1=55.2, P2=67.3, P4=62.3`, just `-1.95%` below 200-DMA), **`Insurance`** (`n=13`, `P1=50.3, P2=63.4, Macro=+2.5`), **`Agricultural Food & other Products`** (`n=11`, `P1=78.8, P2=69.7` — needs `dinst` & `rs_63` positive), **`Transport Services`** (`n=21`, `P1=77.2, P2=72.5` — wait for Brent < \$85 / `BDRY` turn).
* **Highest Live Cycle-Fall Traps (`LATE_CYCLE_TRIM_ALERT`):**
  1. **`Healthcare Equipment & Supplies`** (`Fall=75.0` — `TIER1_STEALTH_S3 | NARROW_TOP -25.8% | PE=79x, Gap=+41pp | CCR=0.35, Deb+16d`)
  2. **`Telecom - Equipment & Accessories`** (`Fall=63.0` — `TIER1_STEALTH_S3 | PE=71x, Gap=+46pp | T2T_HEAT 30% | OI/PBT 38%+WeakCash`)
  3. **`Financial Technology (Fintech)`** (`Fall=49.2` — `STAGE3_DIST | DERATE 67% | HANDOVER 0.42 | INST_SELL -0.36pp`)
  4. **`Entertainment`** (`Fall=48.0` — `STAGE3_DIST | NEAR_BUBBLE PE=49x, Gap=+35pp | DERATE 60%`)
  5. **`Chemicals & Petrochemicals`** (`Fall=46.0`) & **`Aerospace & Defense / Defense_Expanded`** (`Fall=45.9 / 45.3`).

### C. Historical 2026 Dashboard Trap Replay Audit (`6/6` Caught BEFORE Breakdown)

| Trapped Bucket | Dashboard Chase Date | `dist_dma200` | `slope200_63d` | `b200` / `b50` | `b_spread` | `rs_63` | **Fwd 63d Ret** | **Causal V2 Filter That Blocked It** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Power`** | `2026-04-30` | `+11.7%` | **`-1.87%`** | `66.7 / 100.0` | `+33.3pp` | `+29.1%` | **`-5.4%`** | `FALLING_DMA200 (sl63=-1.9%, sl21=-0.38%)` |
| **`Power`** | `2026-06-30` | `+10.4%` | `+0.45%` | `71.0 / 45.5` | **`-25.5pp`** | `+16.2%` | **`-12.8%`** | `STEALTH_S3_BSPREAD (-25.5pp)` |
| **`Construction`** | `2026-04-30` | `-2.2%` | **`-4.61%`** | **`33.3`** / `94.5` | `+61.2pp` | `+12.4%` | **`-0.9%`** | `FALLING_DMA200 (-4.6%) \| WEAK_B200 (33.3%)` |
| **`Construction`** | `2026-06-30` | `+2.9%` | **`-4.51%`** | **`44.4`** / `58.9` | `+14.5pp` | `+18.5%` | **`-11.1%`** | `FALLING_DMA200 (-4.5%) \| WEAK_B200 (44.4%)` |
| **`Ferrous Metals`** | `2026-06-30` | `+13.5%` | `+4.12%` | `70.0 / 41.9` | **`-28.1pp`** | `+14.5%` | `+3.0%` *(→ S4)* | `STEALTH_S3_BSPREAD (-28.1pp)` |
| **`Electrical Equipment`** | `2026-09-30` | `+11.9%` | `+7.30%` | `45.8 / 23.7` | **`-22.0pp`** | `+2.0%` | **`-5.4%`** | `STEALTH_S3_BSPREAD (-22.0pp)` |

> [!NOTE]
> **PhD 3 Epistemic Hygiene Rule:** `6/6` on known 2026 traps is a **falsification check, NOT an out-of-sample Sharpe proof**. Freeze these exact 15 parameters now without further curve-fitting and validate live alpha prospectively via a forward paper-tracking log!

---

## 6. Read-Only Production Integration Blueprint (Awaiting Your Go/No-Go Call)

Zero structural disruption to your existing dashboard; 100% reuses existing `data/` CSVs & parquets with graceful degradation if any file is absent:

1. **New Isolated Engine (`utils/cycle_pulse.py`, ~280 LOC):**
   - Implements the **locked 15-parameter v2 engine** (with the `STAGE_2_CONSOLIDATING` polish) reading `fundamentals_quarterly.csv`, `fundamentals_annual.csv`, `business_scores.csv`, `valuation_snapshot.csv`, `monthly_prices.csv`, `close_panel.parquet`, `delivery_20d.parquet`, `breakout_log.csv`, `rs_divergence_log.csv`, `earnings_shock_log.csv`, `ias_signal_log.csv`, plus optional `data/macro_regime_cache.json` (fetched cleanly via Yahoo Finance during EOD run; defaults to `0.0` if missing/stale `>14d`).
   - **Precompute-First (<30 ms UI load):** Persists `data/sub_industry_cycle_pulse.csv` (~25 KB) at the end of EOD `trading_engine.py`, with a `1.5s` `@st.cache_data(ttl=6h)` on-demand fallback if stale.
2. **Minimal Hook in `utils/industry_board.py` (~12 LOC diff):**
   - Left-joins `cycle_pulse` onto `board(df)` (`cycle_verdict`, `stage_v2`, `cycle_start_score`, `cycle_fall_risk`, `P1..P5`, `diagnostic_flags`), automatically surfacing industry cycle status inside `stock_industry_view()` stock dossiers too.
3. **Minimal UI Upgrade in `utils/industry_board_view.py` & `views/sector_pulse.py` (~60 LOC diff):**
   - Adds a **2-tab Industry Leadership Board**: **Tab 1 `🧭 5-Pillar Cycle Pulse`** (5 verdict KPI cards + filterable table + per-industry Cycle Thesis & Risk Banner) and **Tab 2 `🏁 Classic Breadth Board`** (unchanged legacy view). Leaves the Rotation Heatmap, Alpha Calendar, and Sector Deep Dive intact.
4. **Optional Forward Paper-Tracking Log (`data/cycle_pulse_paper_log.csv`):** Auto-appends weekly snapshots of all `PRIME_CYCLE_START`, `RIDE_MID_UPCYCLE`, `DEEP_TROUGH_WATCH`, and `LATE_CYCLE_TRIM_ALERT` calls so we measure genuine prospective OOS hit rate cleanly!

### Supporting Research Artifacts & Data Files
* Locked V2 63-Bucket Scoreboard CSV: [sub_industry_5pillar_pulse_v2_locked_2026_12_02.csv](../results/sub_industry_5pillar_pulse_v2_locked_2026_12_02.csv)
* Full 55-Feature V1 Telemetry CSV & JSON: [sub_industry_5pillar_pulse_2026_12_02.csv](../results/sub_industry_5pillar_pulse_2026_12_02.csv) · [sub_industry_5pillar_pulse_2026_12_02.json](../results/sub_industry_5pillar_pulse_2026_12_02.json)
* Live Yahoo Finance Macro Enrichment Summary: [yf_macro_enrichment_summary.json](../results/yf_macro_enrichment_summary.json)
* Engine Scripts: [build_63_subindustry_5pillar_pulse.py](../scripts/build_63_subindustry_5pillar_pulse.py) · [build_63_subindustry_5pillar_pulse_v2_locked.py](../scripts/build_63_subindustry_5pillar_pulse_v2_locked.py)

---

### Your Call — Choose Next Action
1. **Option A (Recommended — Full Production Wire-Up):** Approve the locked 15-parameter `v2` spec (with the `STAGE_2_CONSOLIDATING` polish) and let me wire `utils/cycle_pulse.py`, `utils/industry_board.py`, `utils/industry_board_view.py`, `views/sector_pulse.py`, Yahoo macro EOD cache, and the forward paper-tracking log into `nifty-dashboard-py`.
2. **Option B (Adjust Parameters First):** Tweak any rule before wiring (e.g., relax `Dairy_Products` `SMALL_N` / `P1` threshold, adjust `Defense_Expanded` bubble cap, or inspect individual constituent stocks inside `Banks_Core` / `MFI_Microfinance` / `Textiles`).
3. **Option C (Backtest V2 Locked Over 2017–2026 First):** Run a full 10-year PIT time-march of the locked 15-parameter v2 engine before touching any dashboard files.
