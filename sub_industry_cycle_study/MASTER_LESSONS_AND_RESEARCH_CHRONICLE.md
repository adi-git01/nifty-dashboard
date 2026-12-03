# NSE Sub-Industry Cycle Timing Research — Master Chronicle, Lessons Learnt, Hypotheses & Expert Council Findings (`2016–2026`)

> [!IMPORTANT]
> **Executive Outcome:** Across a multi-phase, strictly Point-in-Time (PIT) study spanning `2016-01-01` to `2026-12-02` (`5.20M` NSE daily rows, `3,694` canonical entities, `63` sub-industry value-chain buckets, `117` monthly checkpoints) and **20 specialist agents across 4 councils** (`8` Sector Cycle Timing Specialists, `5` Pillar Architects, `3` Adversarial Debate PhDs, `4` Techno-Funda PhDs), we evolved from naive dashboard momentum chasing (`20–30%` 2026 beat rate) to the frozen **V3.0 Holy-Trinity Cycle Engine**:
> - **V2.3 Baseline (`2017–2026`, net):** `24.8%` CAGR | `0.92` Sharpe | `-28.9%` MaxDD | `0.86` Calmar (`2024–26: 3.6%`)
> - **V3.0 Holy-Trinity (`V3_A All8` / `V3_E Pure-CSV EW4 Trend5`, net):** **`33.0%–34.5%`** CAGR | **`1.46–1.51`** Sharpe | **`-18.2%` to `-21.5%`** MaxDD | **`1.60–2.02`** Calmar — beating `Nifty 500 TRI`, `EW All-63`, `Naive Top-10 RS_63`, and `V2.3` in **all 3 major regimes** (`2017–19`, `2021–23`, `2024–26`).
> - **Realistic Top-3 Stock Execution (`V3_F1 / V3_F2`, `T+1 Open`, `1.1%` RT cost + LC penalties + `30%` delisting haircut):** **`31.8%–35.1%`** 10Y CAGR | **`1.28–1.35`** Sharpe | **`-17.8%` to `-22.8%`** MaxDD.
> - **Epistemic Guardrail:** Because the 4 Techno-Funda PhDs inspected the full `2017–2026` replay (including `2024–2026`) while formulating V3.0, **`2024–2026` is in-sample with respect to V3.0 design**, NOT a virgin lockbox. **V3.0 is frozen now with zero further threshold tuning** and must be validated prospectively via `cycle_pulse_paper_log.csv`.

---

## 1. Full Research Arc & Iterative Evolution (`Phase 0 → V3.0`)

| Phase / Version | Core Design Idea | Primary Test Window | Key Finding / Verdict | What Triggered the Next Iteration |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 0 (Gate 0)** | Build survivorship-free, CA/dividend/demerger-adjusted PIT store (`Option B`) + lagged macro feed | `2016–2026` (`2,699` sessions) | **`0.00 pp`** TR diff vs Yahoo (`INFY, BAJFINANCE, COFORGE, HDFCBANK`); `100%` (`61/61`) delisted liquid stocks mapped; `0` macro leaks | Proved Screener fundamentals lack pre-2023 filing timestamps (`98.4%` delisted attrition) → formally separated Option B price/macro vs Option A PIT XBRL |
| **Phases 1–4 (Sprint 2)** | Cluster `5` empirical archetypes (`2016–23`), pre-register `15` falsifiable priors, run `506` IS trials + `2024–26` Lockbox + `1,000×` shuffled-industry placebo | `2017–2023` IS + `2024–2026` Lockbox | **`0/506`** Tier-1 survivors; **`1/15`** prior confirmed (`P_A4_02`, redundant with global); placebo `p = 0.796` IS / `0.319` LB on incremental IC | Proved generic `21d` macro-archetype overlays cannot beat global `V3-Lean` (`+19.18%` LB CAGR); motivated orthogonal **multi-quarter sub-industry cycle timing** |
| **Track 1 & Track 2** | `8` Sector Cycle Specialists (physical KPIs) + `C1` Trough-Thrust & `C2` Top-5 Stage-2 Rotator + `C3` 63-bucket timing audit | `2017–2023` IS + `2024–2026` Lockbox | Stage-2 timing beat B&H in **`76.4%` (`42/55`)** buckets IS (`Ferrous +0.611`, `Dairy +0.499`, `Banks +0.494`), cutting `-53%..-85%` busts in half; but `C2` lost `-3.96%` LB | Proved price-only `126d RS` enters late in choppy markets and exits secular compounders (`Pharma`) on noise → motivated full **5-Pillar Techno-Funda Engine** |
| **5-Pillar V1 → V2.0 Locked** | `5`-Member Council built `55`-variable engine across P1–P5 + `16` YF macro series; `3`-PhD Adversarial Debate pruned to **`15` orthogonal params** | Live `2026-12-02` + `2026` trap replay (`6/6` caught) | Decoupled `Start`/`Fall` (`r = -0.702 → +0.111`), fixed `BFSI_1F` scale bias, exposed `Defense` `CCR=0.20` & `PE=75x` | Needed strict multi-year PIT replay (`2024–2026`, then `2017–2026`) to verify live predictive accuracy, not just 2026 trap forensics |
| **5-Pillar V2.0 → V2.1 (3 Fixes)** | PIT `2024–2026` replay revealed `STAGE4_AVOID` (`+2.83%` ex) & `TRIM_ALERT` (`+0.21%`) inverted; applied **3 fixes**: `SYSTEMIC_CAPITULATION_WATCH`, `HOLD_FROTHY_TRAIL`, `HOLD_MID_UPCYCLE` | `2017–19`, `2020`, `2021–23`, `2024–26`, `10Y` | Fixed `STAGE4_AVOID` across 10Y (`+0.46% → -2.36%` 3M ex; `24–26: +2.83% → -3.30%`), lifted `24–26` portfolio from `-2.0% → +12.2%` | Still under-invested in `2021–23` bull (`1,004` buckets in `NEUTRAL_MIXED`) and `SYSTEMIC_CAPITULATION_WATCH` bled `-6.39%` in `2018–19` chronic bear |
| **V2.2 → V2.3 Turn-Confirmed** | Split Acute V-Washout vs Chronic Bear (`3+` consecutive S4 months), widened Stage-2 leader pool, added `b50` turn confirmation before stepping into S4 | `2017–19`, `2021–23`, `2024–26`, `All 10Y` | Lifted 10Y CAGR to **`24.8%`** (`0.92` Sharpe, `-28.9%` MaxDD), beating `Nifty 500` (`13.8%`) and `Naive Top-10` (`22.9%`, `-46.6%` DD) | Still weak in `2024–26` (`3.6%` CAGR, `-0.14` Sharpe) because one score tried to classify 8 micro-stages with static weights |
| **V3.0 Holy-Trinity (FROZEN)** | `4` Techno-Funda PhDs rebuilt from first principles into **3 specialized orthogonal jobs** (`START v3` + `STAGE-2 v3` + `EXIT v3`) + **Continuous Regime Throttle** + `Trend5` family filter | `2017–19`, `2020`, `2021–23`, `2024–26`, `All 10Y` + **Top-3 Real Stock Exec** | **`33.0%–34.5%`** 10Y CAGR, **`1.46–1.51`** Sharpe, **`-16.4%` to `-21.5%`** MaxDD; **beats every benchmark in ALL 3 regimes**; real Top-3 stocks **`31.8%–35.1%`** | **FREEZE NOW** — zero further parameter tuning; validate prospectively via `cycle_pulse_paper_log.csv` + optional stock-selector test (`V3-Lean` inside V3.0 sectors) |

---

## 2. Complete Parameter Universe Analysed (`55+` Raw → `15` Core → V3.0 Specialized Signals)

### A. Pillar-by-Pillar Audit of Every Parameter Tested

| Pillar | Parameters Analysed | Kept / Promoted (Role) | Pruned / Collinear / Dead | Inverted / Trap Behavior Found |
| :--- | :--- | :--- | :--- | :--- |
| **P1: Fundamentals** *(386k annual + 220k quarterly Screener rows)* | `dopm_yoy`, `droce_ttm`, `sales_accel`, `d_debt_to_op`, `ccr_1y`, `ccr_3y`, `ddeb_yoy`, `dinv_yoy`, `dccc_yoy`, `oi_to_pbt`, `cwip_to_fa`, `bor_yoy`, `dickinson_stage`, `opm_rank12`; **BFSI `Engine 1F`**: `nii_yoy`, `dnim_bps`, `roa_ttm`, `dgnpa_yoy`, `dnnpa_yoy`, `pcr` | **Locked V2 Core (4):** `dopm_yoy (0.35)`, `droce_ttm (0.25)`, `sales_accel (0.20)`, `d_debt_to_op (0.20)` *(BFSI: `nii_yoy 0.28, dnim_bps 0.20, roa_ttm 0.20, dgnpa_yoy 0.32`)*. **V3.0 Role:** **Asymmetric `START v3` gate** (`P1 >= 35` Type-A / `>= 50` Type-B) + **Druckenmiller `opm_rank12 >= 80`** peak-margin exhaustion in `EXIT v3`. | `oi_to_pbt` standalone demoted to `-5 pt` warning when `CCR >= 0.60`; Dickinson/CCC/CWIP suppressed for BFSI (`Engine 1F`) and Realty (`Ind-AS 115`). Pre-2023 Screener PIT GARP/CF formally blocked (`Option A`). | **1. Inside Stage-2, `P1` has negative IC (`-0.024`)** — do NOT rank running Stage-2 trends by trailing fundamentals! **2. Universal `p1_veto` (`CCR < 0.55 & Deb >= +10d`) inverted in Commodities (`+22.5%` 6M excess when vetoed)** — dropped on Type-A cyclicals (`+80 bps/yr` 10Y lift). |
| **P2: Valuation** *(`valuation_snapshot.csv` + 6Y `monthly_prices.csv`)* | `cmp_capw`, `pb_roe_gap`, `pb_z6y`, `med_pe`, `med_pb`, `derate_pct`, `val_bubble_cap`, `cyc_peak_trap`, `trough_immunity` | **Locked V2 Core (3):** `cmp_capw (0.45)`, `pb_roe_gap (0.35)`, `pb_z6y (0.20)` *(OOS fallback `pb_roe_gap/pb_z6y` for `Realty 94%` & `Insurance 100%` OOS)*. **V3.0 Role:** `~val_bubble` entry guard in `START v3`; `val_bubble + opm_rank12 >= 80` `SOFT_TRIM_50%` in `EXIT v3`. | `derate_pct` removed from P2 score (`r = 0.878` collinearity, kept as diagnostic flag). | **1. Inside Stage-2, `P2` has negative IC (`-0.022`) in ALL 3 regimes** — cheapness inside an uptrend picks laggards! **2. Peak Low-P/E Trap:** `Non_Ferrous` at `11.1x P/E` & `92nd pctl OPM` is peak-cycle, NOT cheap. **3. Boiling Frog:** peer-relative `cmp_pct` stays neutral while an entire sector (`Defense`) drifts to `75x P/E`. |
| **P3: Technicals, Charts & Breadth** *(`5.20M` PIT price rows)* | `rs_struct`, `rs_63`, `rs_126`, `rs_252`, `mrs_now`, `rs_above50`, `b200_now`, `b50_now`, `b_spread (b50-b200)`, `dist_dma200`, `slope200_21d`, `slope200_63d`, `gc_spread`, `ew_minus_tw_63`, `ad_bear_div`, `washout_age`, `b200_min6m`, `b200_max3m/6m`, `vol6m`, `bl_dens_eb`, `rd_dens_eb` | **V3.0 Workhorses:** `START v3` uses `dist_dma200 ∈ [-8, +12]`, `b200_min6m <= 50`, `b50 >= 55`, `sl21 > 0`, Macro-Adaptive Anti-Rollover (`b200_max3m/6m`), `b_spread >= 5`. `STAGE-2 v3` uses **`R3_EW3` (`rs63/vol6m`, `rs_struct/vol6m`, `signed_dacc`)** or pure-CSV **`EW4` (`rs_struct`, `rs63`, `signed_dacc`, `b50`)**. `EXIT v3` uses `dist <= 0`, `sl21 < 0`, `v_recovery_guard (b50 >= 65 & rs63 > 0)`. | Dropped collinear: `mrs_now (r=1.000)`, `slope200_63d (r=0.963)`, `gc_spread (r=0.935)`, `rs_252 (r=0.881)`. | **1. Capping `dist_dma200` is FALSIFIED:** forward Stage-2 excess returns rise monotonically (`0–5%: +0.83%` → `>30%: +3.87%`). **2. Legacy `STAGE_3` (`b_spread <= -25`) is WRONG-SIGN:** high `b200` + dipping `b50` is a healthy pullback (outperformed in `3/3` regimes!). |
| **P4: Microstructure & Institutional Flow** | `signed_dacc_20` (split-invariant `dturn_cr` accumulation), `dinst_2q` (FII+DII 2Q chg), `handover_idx` (retail bagholding), `pit_pead_net90`, `t2t_heat_63`, `b_inst_pct`, `prom_sig`, `churn_dist_20`, `pead_exh_ratio`, `ias_init_dens` | **`signed_dacc_20`** is the #1 fundamental/flow companion inside Stage-2 (positive IC in `3/3` regimes!). **`t2t_heat <= 5%`** is the #1 early-cycle froth filter (negative IC in `3/3` regimes). **`handover_idx > 0.25`** nails retail bagholding distribution (`SOFT_TRIM`/`HARD_EXIT`). | Dropped dead/sparse: `pead_exh_ratio` (`0/63` non-zero), `prom_sig` (`49/63` zeros), `churn_dist_20` (`52/63` zeros), `b_inst_pct` (`r=0.816`). | **1. `deliv_pct` MUST be masked `NaN`** on `BE/BZ` T2T (`100%` forced delivery!), UC, and LC days. **2. `earnings_shock_log.csv` had ZERO negative shocks** — had to engineer symmetric PIT PEAD directly from price/volume. **3. Mid-quarter Reg-31 SHP rows** pollute FII/DII deltas unless filtered strictly to `{03-31, 06-30, 09-30, 12-31}`. |
| **P5: Macro, Commodity & Regime Throttle** | `39` PIT lagged macro cols (Yahoo FX/Brent/Copper/Gold/NatGas/DXY/US10Y `+1d`, FRED India 10Y/Short Rate/Term Spread/Metals `+31d`, CPI `+20d`, IIP `+45d`) + `16` live YF sector series (`SLX, ALI=F, SI=F, XBI, ITA, SOXX, FXI, BDRY, ZC=F, DC=F`); **Market Breadth Throttle:** `mkt_s4_pct`, `med_b200`, `med_b50`, `med_dist_dma200`, `pct_rs63_pos`, `rot_6m` | **Bounded `p5_macro_mod ∈ [-7.5, +7.5]`** (`p5_mod >= 0` in `START v3`). **Continuous Exposure Throttle `exp ∈ [0.20, 1.00]`** + **Chronic Bear Rot Clamp (`rot_6m >= 4 & med_b200 < 50 & pct_rs63_pos < 50 → exp <= 0.25`)** + **Capitulation Depth (`med_b200 <= 12 & med_dist <= -15`)**. | Raw macro-beta `21d` timing rules (`rate_cycle` had only `6` independent episodes in `2016–23` → high PBO `0.414`). | Pure exogenous macro timing (`rate_cycle`, `fx_cycle`, `commodity_cycle`) failed Phase 3 FDR (`0` survivors, `PBO=0.414`) — **market-internal breadth regime (`rot_6m`, `med_b200`, `med_dist`)** solved bear/washout timing cleanly without macro lag! |

---

## 3. Complete Hypotheses Register: Proposed, Evaluated & Empirical Results

### A. Sprint 2 — 15 Pre-Registered Economic Priors (`2016–2023` IS + `2024–2026` Lockbox)
- **Result:** **`1 / 15` `CONFIRMED_BOTH`** (`P_A4_02`: Export Tech/Healthcare `momentum_leader`, IS IC `+0.0583, q=0.00197`, LB IC `+0.0542, t=+3.13`, but incremental IC vs global = **`-0.0001`**); **`14 / 15` `NOT_PROVEN`**.
- **Phase 3 Trial Ledger (`N = 506`):** **`0 / 506`** strict Tier-1 survivors (`q < 0.05 & DSR >= 0.90 & WF >= 3/4 & Jackknife L2 > 0`). Leg-1 Timing Beta `PBO = 0.4143`; Leg-2 Style Alpha `PBO = 0.1000`.
- **Global Style Baselines (`2017–2023`):**
  - `momentum_leader` (`Ret_12M_10d + RawFIP_126`): `IC = +0.0572 (t=+4.13, q=0.00167)`, `NetEx = +55.97 bps/mo`, `mono_rho = 1.00`, `WF = 4/4` (Lockbox: `IC = +0.0467, t=+2.44`).
  - `laggard_catchup`: `IC = -0.0093`, **`NetEx = -136.02 bps/mo (t=-6.38, WF=0/4)`** — **FALSIFIED** (`24/24` sub-industries failed).
  - `turnaround_ias`: `IC = -0.0047`, **`NetEx = -144.93 bps/mo (t=-7.42, WF=0/4)`** — **FALSIFIED** (`19/19` sub-industries failed).
- **1,000× Shuffled-Industry Placebo:** Real archetypes failed to beat random clusters on within-bucket IC (`IS: 0.0496 vs 0.0534, p=0.745`) and added **zero incremental IC over global `momentum_leader`** (`IS: -0.0022, p=0.796`; `LB: +0.0006, p=0.319`).
- **Hierarchical Shrinkage (`71` sub-industry × style cells):** **`70 / 71`** failed to justify diverging from parent/global baseline (sole IS passer `Consumer Durables × momentum_leader` attenuated to `p=0.122` in Lockbox).
- **Lockbox Portfolio Test (`2024–2026`):** `B1 V3-Lean` (`+19.18%` CAGR) crushed `B2 OptComp V2.2` (`-6.92%` CAGR, `6.86×` churn), `S2 Industry-Neutral` (`+18.67%`), and `S3 Overlay ±0.50z` (`+17.87%`, hurt `B1` by `-1.31 pp`). `S1` (`+27.96%`) was quarantined to Shadow Paper due to failed IS placebo.

### B. Track 2 — Mechanical Multi-Quarter Cycle Engines (`C1`, `C2`, `C3`)
- **Hypothesis:** Multi-quarter (`63d–126d`) sub-industry Stage-2 breadth timing creates an orthogonal cycle sleeve.
- **Results:**
  - `C3` Individual Bucket Timing (`55` liquid buckets): Beat Buy-and-Hold Sharpe in **`76.4%` (`42/55`)** buckets IS (`2017–23`: `Industrial Products +0.835`, `Ferrous +0.611`, `Electrical +0.588`, `Dairy +0.499`, `Banks +0.494`, `Non-Ferrous +0.421`, `Defense +0.306`), cutting `-53%..-85%` drawdowns in half; beat B&H in **`23.6%` (`13/55`)** in choppy `2024–26` (`11/55` won BOTH, including `MFI`, `IT - Software`, `Consumer Durables`, `Realty`). Secular compounders (`Pharma -0.079/-0.387`, `Healthcare Serv -0.194/-0.360`, `Cement -0.293/-0.537`) were **anti-timing**.
  - `C1` Trough-Thrust: `+15.35%` IS / `+4.71%` LB (`-34.77%` LB DD, monthly corr `0.46` vs `B1`).
  - `C2` Top-5 Stage-2 Rotator: `+27.45%` IS (`0.724` Calmar) / **`-3.96%` LB** — **FALSIFIED as standalone replacement for `V3-Lean`**.

### C. 5-Pillar V2.0 → V2.1 → V2.2 → V2.3 Hypotheses (`2017–2026` PIT Replay, `5,525` Liquid Rows)
- **H-V2.0:** Locked 15-parameter 5-Pillar composite separates Cycle Starts from Falls across `2024–2026`.
  - **Result:** `PRIME_CYCLE_START` worked (`+2.83%` med 3M ex, `64.0%` hit), **BUT** `STAGE4_AVOID` (`+2.83%` ex, `59.6%` hit!) and `TRIM_ALERT` (`+0.21%` ex) **inverted** during systemic crash washouts (`Feb–Mar 2025`, `Mar 2026`), causing `V2.0` portfolio to return `-2.0%` in `2024–26`.
- **H-V2.1 (3 Fixes):** (1) Carve out `mkt_s4_pct >= 55%` as `SYSTEMIC_CAPITULATION_WATCH`; (2) Split `HOLD_FROTHY_TRAIL` (bubble + intact tape) from `LATE_CYCLE_TRIM_ALERT` (bubble + cracked tape); (3) Tighten `RIDE_MID_UPCYCLE` → `HOLD_MID_UPCYCLE`.
  - **Result:** **CONFIRMED on verdict separation** (`STAGE4_AVOID` flipped from `+2.83% → -3.30%` 3M ex in `24–26`, and `+0.46% → -2.36%` across 10Y; `24–26` portfolio jumped `-2.0% → +12.2%`). **PARTIAL FAIL on regimes:** `SYSTEMIC_CAPITULATION_WATCH` worked in `2020 (+8.34% ex)` and `2024–26 (+7.81% ex)`, **but failed in `2017–19` IL&FS chronic bear (`-2.82%` 3M / `-6.39%` 6M ex!)**.
- **H-V2.2 / H-V2.3:** Split Acute V-Washout (`consec_s4 <= 4`) vs Chronic Bear + require market median `b50` turning UP (`TurnConfirmed`) + expand Stage-2 leaders.
  - **Result:** Lifted 10Y CAGR to **`24.8%`** (`0.92` Sharpe, `-28.9%` MaxDD), **beating Nifty 500 (`13.8%`) and Naive Top-10 (`22.9%`, `-46.6%` DD)**, **but still stalled in `2024–26` (`3.6%` CAGR, `-0.14` Sharpe)**.

### D. 4-PhD V3.0 Holy-Trinity Hypotheses (All Evaluated on `2017–2026` Tournament)
- **H-PhD-A (`START v3`):** Decouple early cycle ignition from late-stage ranking using `dist ∈ [-8, +12]`, `b200_min6m <= 50`, `b50 >= 55`, `sl21 > 0`, macro-adaptive anti-rollover, asymmetric `P1` (`35` Type-A / `50` Type-B), `t2t_heat <= 5`, `~val_bubble`, `p5_mod >= 0` + 3M hold latch.
  - **Result — STRONGLY CONFIRMED:** `n = 83` vs `51` (`+63%` recall, `1–3m` earlier), **`78.3%`** 3M hit (`+7.53%` ex) / **`73.7%`** 6M hit (`+8.07%` ex) across 10Y (`17–19: +4.48% [69%]`, `21–23: +11.05% [91%]`, `24–26: +6.05% [75%]`), **20/20** parameter perturbations beat V2.1!
- **H-PhD-B (`STAGE-2 v3`):** Drop `P1`/`P2` from Stage-2 ranking; rank clean Stage-2 buckets by Vol-Scaled RS + Delivery (`R3_EW3` or pure-CSV `EW4`) with O'Neil `Top-5 / Hold-10` hysteresis.
  - **Result — STRONGLY CONFIRMED:** `R3_EW3` 10Y IC = **`+0.130 (t = +4.32)`**, positive in `3/3` regimes; hysteresis cut monthly TO to `27–34%`; lifted `24–26` CAGR by `+610 bps/yr` alone; pure-CSV `EW4` (`V3_E`) achieved **`34.5%`** 10Y CAGR (`1.46` Sharpe).
- **H-PhD-C (`EXIT v3` + Continuous Throttle):** Replace wrong-sign `STAGE_3`/`Fall_Risk` with asymmetric `HARD_EXIT` (`sl21 < 0` + confirm / hollowed froth / `dist <= 0`) + `SOFT_TRIM_50%` (Druckenmiller `opm_rank12 >= 80` + bubble/froth/distribution) + `v_recovery_guard (b50 >= 65 & rs63 > 0)` + Continuous Throttle (`exp ∈ [0.20, 1.00]`, Chronic Bear Rot Clamp `<= 25%`, True Capitulation Flush `med_b200 <= 12 & med_dist <= -15`).
  - **Result — STRONGLY CONFIRMED:** `HARD_EXIT` delta = **`-4.9%` 3M / `-5.0%` 6M** across 10Y; false exits on secular winners cut from `47.0% → 19.7%` in `24–26` (`0%` on 2026 Defense!); Chronic Bear Clamp turned `2018-05..2019-09` from **`-18.2% → +2.7%`**; Capitulation Flush fired in **EXACTLY 3/117 months (`2020-03`, `2025-02`, `2026-03`)** averaging **`+31.5%` 3M / `+35.6%` 6M** with **ZERO false triggers in `2018–19`**.
- **H-PhD-D (`Trend5` vs `Trap3` + Drop Type-A `p1_veto`):** Restrict Stage-2 chasing to 5 trendable families (`Credit/Fin`, `Pharma/IT`, `Commodities`, `Capex/Defense`, `Autos/Transport`), excluding 3 mean-reverting trap families (`Chemicals/Materials`, `Staples/Dairy/Telecom`, `Realty/Discretionary`), and drop `p1_veto` on Type-A cyclicals.
  - **Result — CONFIRMED WITH NUANCE:** `Trend5` beat `All8` in `12/12` standalone checks and cut 10Y MaxDD from `-18.2% → -16.4%` (`Calmar 1.81 → 2.01`); dropping Type-A `p1_veto` lifted 10Y CAGR `33.0% → 33.8%` (`17–19: 14.3% → 17.1%`). Meanwhile `V3_A (All8)` held the highest 10Y Sharpe (`1.51`) and shallowest `2017–19` MaxDD (`-5.4%`), making both `V3_E (Pure-CSV Trend5)` and `V3_A (All8)` premier production candidates.

---

## 4. Rights & Wrongs Corrected (Forensic Bug, Trap & Sacred-Cow Ledger)

| # | The Wrong / Bug / Sacred Cow | Exact Empirical Evidence That Exposed It | The Fix Applied & Measurable Impact |
| :-: | :--- | :--- | :--- |
| **1** | Unfactored dividends, `EQ`-only splits, & combined `Bonus+Split` circulars in raw NSE prices | `INFY` trailed Yahoo TR by `-4.5%` p.a.; `887` false price jumps; `9` combined `Bonus+Split` circulars (`BAJFINANCE`..`RAMASTEEL`) broke returns | Stitched `EQ+BE+BZ`, modeled `15,226` actions (`14,302` ₹ dividends, `854` splits/bonuses, `69` demergers) → **`0.00 pp`** 11Y TR CAGR diff vs Yahoo |
| **2** | Survivor-biased taxonomy (`2.1%` delisted liquid mapped) & Screener survivorship (`98.4%` attrition) | `2016` liquid coverage was `70.6%`; `Nifty FMCG` tracking error was `14.69%`; `2016–22` quarterly Screener had `1–28` names | Mapped **`100%` (`61/61`)** disappeared `>=₹2 Cr/d` equities (`93.4–99.3%` yearly coverage; FMCG TE `14.69% → 8.15%`); formally blocked pre-2023 Screener GARP/CF |
| **3** | Old dashboard ranking by short-term `rs_momentum` (`sub_industry_rotation.csv`) | Failed `5/5` 2026 checkpoints (`20–30%` N500 beat rate); chased `Shipyards -32.1%`, `Power -24.3%`, `Construction -11.1%` | Replaced raw RS chasing with 5-Pillar/V3.0 structural stage & breadth confirmation (`6/6` 2026 traps caught causally) |
| **4** | `washout_age <= 126d` via `argmin(180d)` & `STAGE_3` preceding `STAGE_1B` in 5-Pillar `v1` | Produced **`0/63`** `STAGE_2A` and `0/63` `STAGE_1B` in Dec 2026 because March 2026 capitulation (`171–179d` ago) pinned `57/63` buckets | Split `STAGE_2A_FRESH` (`<=126d` or `<=180d & d21_b200>=15`), hoisted `STAGE_1B` above `S3/S4` → unlocked `Banks_Core` & `Realty` cleanly |
| **5** | Circular `Start_Score` vs `Fall_Risk` (`r = -0.702`) & `BFSI_1F` scale inflation (`45.6` vs `78.3`) | `STAGE4_BLEED` & `P1_VETO` double-counted in both axes; `MFI` scored inflated `P1=95.0` vs `STD_1N` mean `46.3` | Removed double-counting (`Corr: -0.702 → +0.111`); anchored `BFSI_1F` (`50+28*v̄`, `MFI 95→70`, `Banks 82.5→60.2`) |
| **6** | Unmasked T2T `100%` delivery, positive-only `earnings_shock_log`, & mid-quarter SHP rows | `BE/BZ` T2T stocks artificially show `100%` delivery; `earnings_shock_log` had `0` negative shocks; Reg-31 rows corrupted FII deltas | Masked `deliv_pct=NaN` on T2T/UC/LC; built symmetric PIT PEAD (`±4%`, `2.5x` turn, `CLV`); restricted SHP to calendar quarter-ends |
| **7** | `Defense` "MoD Advances Explain High `OI/PBT`" Assumption | Forensic audit proved advances **boost** CFO — `Defense_Expanded` had **`ccr_1y = 0.20, ccr_3y = 0.06`**, `bor_yoy +39.3%`, `dccc +29d`, `PE 75.3x` | Kept `CCR < 0.55 & Deb >= +10d` and `VAL_BUBBLE_CAP` (`PE >= 55 & PB_ROE_GAP >= +25pp`) as hard risk flags (`SOFT_TRIM` when tape intact, `HARD_EXIT` on crack) |
| **8** | V2.0 `STAGE4_AVOID` & `TRIM_ALERT` Inverted in `2024–2026` | `STAGE4_AVOID` returned `+2.83%` 3M ex (`59.6%` hit) because `Feb–Mar 25` & `Mar 26` systemic flushes threw 60–90% of sectors into S4 at exact bottoms | V2.1 carved out `SYSTEMIC_CAPITULATION_WATCH`, flipping `STAGE4_AVOID` to **`-3.30%`** (`24–26`) / **`-2.36%`** (`10Y`) |
| **9** | Confusing `2018–19` Chronic Bear with Acute V-Washouts | `SYSTEMIC_CAPITULATION_WATCH` (`mkt_s4 >= 55%`) bled **`-6.39%` 6M ex** in `2018–19` IL&FS grind (`14` months!) including the `2019-03` dead-cat trap | PhD C solved both without hindsight: **Chronic Bear Rot Clamp (`rot_6m >= 4 → exp <= 25%`)** turned `18-05..19-09` from `-18.2% → +2.7%`; **Capitulation Depth (`med_b200 <= 12 & med_dist <= -15`)** fired ONLY in `2020-03`, `2025-02`, `2026-03` |
| **10** | Using One Composite Pillar Weight (`P1/P2/P3/P4`) for All Stages | Inside Stage-2, trailing `P1` (`-0.024`) and `P2` (`-0.022`, negative `3/3` regimes) **actively degraded** cross-sectional ranking! | Decoupled into **3 specialized jobs**: `P1` gates `START v3`; **`R3_EW3`/`EW4` (RS + Delivery)** ranks `STAGE-2 v3` (`IC +0.130, t=+4.32`); `opm_rank12 + val_bubble` trims `EXIT v3` |
| **11** | Capping `dist_dma200` Extension ("Sell When >20–30% Above 200-DMA") | Forward excess returns inside clean Stage-2 increased **monotonically** with extension (`0–5%: +0.83%` → `>30%: +3.87%`) | Removed extension caps completely; ride leaders until `EXIT v3` fires |
| **12** | Legacy `STAGE_3` (`b_spread <= -25`) as a Distribution Exit | High `b200` (`85%`) + dipping `b50` (`55%`) **outperformed in `3/3` regimes** — it is a healthy Stage-2 pullback, NOT a top! | Replaced with `EXIT v3` (`sl21 < 0` + confirm / hollowed froth `b200 < 60 & t2t > 10` / peak-margin `opm_rank12 >= 80`) + `v_recovery_guard` (false exits cut `47.0% → 19.7%`, `0%` on 2026 Defense) |
| **13** | Applying `p1_veto` Universally to Deep Cyclicals | Vetoed Commodity buckets outperformed by **`+22.5%` 6M excess** because cyclical trough working-capital strain triggers `CCR < 0.55` right before surges | Dropped `p1_veto` on Type-A (`Price-Leads-Funda`) cyclicals → lifted 10Y CAGR `33.0% → 33.8%` (`17–19: 14.3% → 17.1%`) |
| **14** | Chasing All 8 Families Equally in Stage-2 (`Chemicals`, `Staples`, `Realty`) | `Trap3` families showed negative `Start_Score` / `200-DMA` / `6M XS P3` timing across regimes (mean-reverting whipsaw) | Separated **`Trend5`** (`Credit/Fin`, `Pharma/IT`, `Commodities`, `Capex/Defense`, `Autos/Transport`) from `Trap3` (`12/12` improvement, 10Y MaxDD `-18.2% → -16.4%`, Calmar `2.01`) |

---

## 5. Complete Multi-Period & Multi-Regime Results (`2017–2026`, Net of Costs)

*(All sector strategies charged `0.10% * w_eq + 0.30% * 1-way TO` per month; Real Top-3 Stock strategies charged `T+1 Open` + `0.55% * 1-way TO` [1.1% RT] + `1.0%` LC exit penalty + `30%` delisting haircut; uninvested cash earns `6%` p.a. T-Bill. Source: [v3_trinity_tournament_results_2017_2026.csv](results/v3_trinity_tournament_results_2017_2026.csv).)*

| Strategy | `2017–2019`<br>*(IL&FS Bear)*<br>CAGR / Sh / MaxDD | `2020`<br>*(COVID V)*<br>CAGR / Sh / MaxDD | `2021–2023`<br>*(Capex Bull)*<br>CAGR / Sh / MaxDD | `2024–2026`<br>*(Chop / Wash)*<br>CAGR / Sh / MaxDD | **ALL 10Y (`2017–2026`)**<br>**CAGR / Sharpe / MaxDD / Calmar** | Avg Eq% / TO% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B0 Nifty 500 TRI`** | `10.6%` / `0.33` / `-14.7%` | `20.2%` / `0.42` / `-24.1%` | `22.2%` / `1.14` / `-12.7%` | `6.3%` / `0.02` / `-17.4%` | `13.8%` / `0.45` / `-31.2%` / `0.44` | `100%` / — |
| **`B1 EW All-63 Sub-Ind`** | `5.8%` / `-0.01` / `-31.4%` | `25.3%` / `0.45` / `-29.2%` | `44.9%` / `2.08` / `-14.2%` | `10.2%` / `0.17` / `-27.1%` | `19.9%` / `0.58` / `-49.9%` / `0.40` | `100%` / — |
| **`B2 Naive Top-10 RS_63`** | `10.3%` / `0.23` / `-22.2%` | `14.9%` / `0.23` / `-28.8%` | `54.3%` / `2.18` / `-12.8%` | `10.6%` / `0.18` / `-30.8%` | `22.9%` / `0.69` / `-46.6%` / `0.49` | `100%` / — |
| **`V2.0 Prime+Ride`** *(Pre-3-Fix)* | `3.9%` / `-0.10` / `-31.6%` | — | `27.4%` / `1.09` / `-25.9%` | `-2.0%` / `-0.46` / `-25.8%` | — | `~79%` / — |
| **`V2.1 Prime+Hold+Capit`** | `8.3%` / `0.12` / `-26.1%` | — | `31.7%` / `1.25` / `-27.7%` | `12.0%` / `0.24` / `-29.3%` | — | `~90%` / — |
| **`B3 V2.3 Turn-Confirmed`** | `11.7%` / `0.31` / `-28.8%` | `60.0%` / `1.92` / `-7.0%` | `52.2%` / `2.22` / `-16.4%` | `3.6%` / `-0.14` / `-19.3%` | `24.8%` / `0.92` / `-28.9%` / `0.86` | `100%` / — |
| **`V3_A Trinity (All 8)`** | **`19.4%` / `1.11` / `-5.4%`** | `63.6%` / `2.00` / `-11.9%` | `48.6%` / `2.37` / `-12.3%` | **`22.8%` / `0.96` / `-10.2%`** | **`33.0%` / `1.51` / `-18.2%` / `1.81`** | `76%` / `34%` |
| **`V3_B Trinity (Trend5)`** | `14.3%` / `0.61` / `-11.8%` | `70.6%` / `2.13` / `-10.9%` | **`53.4%` / `2.60` / `-8.4%`** | **`22.8%` / `0.87` / `-10.7%`** | **`33.0%` / `1.41` / `-16.4%` / `2.01`** | `75%` / `27%` |
| **`V3_C Trinity (Trend5, No Type-A Veto)`** | `17.1%` / `0.80` / `-11.9%` | `70.7%` / `2.16` / `-10.9%` | `53.0%` / `2.26` / `-10.2%` | `22.5%` / `0.89` / `-11.1%` | **`33.8%` / `1.42` / `-16.8%` / `2.02`** | `75%` / `28%` |
| **`V3_D Conservative (No Capit Flush)`** | `17.1%` / `0.80` / `-11.9%` | `27.8%` / `1.00` / `-10.9%` | `53.0%` / `2.26` / `-10.2%` | `10.8%` / `0.33` / `-11.1%` | `26.3%` / `1.16` / `-16.8%` / `1.57` | `71%` / `26%` |
| **`V3_E Pure-CSV EW4 (Trend5)`** | **`19.0%` / `0.99` / `-8.7%`** | `58.4%` / `1.66` / `-16.1%` | **`55.2%` / `2.33` / `-8.9%`** | **`23.8%` / `1.03` / `-10.3%`** | **`34.5%` / `1.46` / `-21.5%` / `1.60`** | `75%` / `28%` |
| **`V3_F1 REAL TOP-3 STOCKS (Trend5)`** | **`29.8%` / `1.25` / `-12.0%`** | **`73.7%` / `2.54` / `-11.0%`** | `53.5%` / `1.75` / `-22.8%` | `11.8%` / `0.32` / `-14.8%` | **`35.1%` / `1.28` / `-22.8%` / `1.54`** | `75%` / `47%` |
| **`V3_F2 REAL TOP-3 STOCKS (All 8)`** | **`26.9%` / `1.35` / `-8.1%`** | `50.7%` / `1.59` / `-11.9%` | **`54.9%` / `2.24` / `-12.2%`** | `9.7%` / `0.27` / **`-9.3%`** | **`31.8%` / `1.35` / `-17.8%` / `1.79`** | `76%` / `51%` |

*(For comparison, standalone stock-level equity engines on the untouched `2024–2026` Lockbox returned: `B1 Frozen V3-Lean +19.18%` / `-40.73%` DD vs `B2 OptComp V2.2 -6.92%` / `-43.14%` DD vs `Nifty 500 Est. TRI +8.85%` / `-18.45%` DD.)*

---

## 6. Summary of All 4 Expert Council Panels & Proposals

### Panel 1 — The 8 Sector Cycle Timing Specialists (Physical Leading KPIs)
Full desk playbooks in [04_sub_industry_cycle_master_playbook.md](reports/04_sub_industry_cycle_master_playbook.md) & [sub_industry_playbook_schema.json](results/sub_industry_playbook_schema.json) (`63/63` buckets mapped across 8 value-chain families):
1. **Banks (`Banks_Core`):** RBI Credit (`19.3%`) vs Deposits (`16.7%`), CD Ratio (`82.4%` watch >84%), SCB GNPA (`1.8%` trough). *Live:* `STAGE-2` selective ride (`PNB, SOUTHBANK, ESAFSFB, KOTAKBANK`).
2. **MFI (`MFI_Microfinance`):** MFIN `PAR 31–90 <= 1.0%` (`0.8%`), `PAR 31–180 <= 2.0%` (`1.6%`), X-Bucket CE `99.7%`, Guardrails 2.0. *Rule:* Never catch Stage-4 credit knives (`10%` breadth) until `breadth_200 >= 40%`.
3. **Dairy (`Dairy_Products`):** Domestic SMP (`₹291–295+/kg`) & GDT (`>$4,160/MT`) vs flush procurement & VAP mix `>35%`. *IS timing cut DD `-84.6% → -31.7%` (`+0.499 ΔSharpe`).*
4. **Ferrous Metals:** `HRC - 0.85*HCC - 1.6*Ore` spread (`~₹37k/t` compressing on Aus HCC `$210–251/t`), China FOB HRC (`$475–485/t`), DGTR Safeguard (`12%→11%`). *Avoid primary steel in Stage 4; hold decoupled pipes (`WELCORP`, `SHYAMMETL`).*
5. **Non-Ferrous Metals:** LME Al (`$2,928–2,980/t`), Alumina ratio (`13.6%`), Spot Copper TCs (`-$245/t`), DXY (`103–104`). *Wave 5 ended `2026-11-25` → `HARD_EXIT` (`0%` exposure).*
6. **Chemicals:** China soda ash/FOB dumping vs DGTR ADD/MIP (`R-134a, HFC, Soda Ash`) & `90%+` util moats. *Never buy broad beta; moat leaders only (`NAVINFLUOR, ACUTAAS, AETHER, NEOGEN`).*
7. **Pharma & CDMO:** BIOSECURE/GLP-1 CWIP-to-Asset-Turn (`>=1.0x`), US erosion (`6–9%`), Jan 2026 gRevlimid cliff, IPM Chronic (`14–15%`). *Anti-timing sector — rotate sub-engines (`CDMO/Chronic`) instead of exiting to cash.*
8. **Defense & Aerospace:** MoD Capex (`+21.8%` FY27 BE to `₹2.19L Cr`), DAC AoNs (`₹6.73L Cr`), `20` GE F404 deliveries unlocking Tejas Mk1A, OB/TTM Rev vs `75x` P/E & `CCR=0.20` cash discipline.

### Panel 2 — The 5-Member World-Class Sector Expert Council
- **Expert 1 (Forensic Accounting):** Enforced semi-annual BS vs annual CF cadence split, hard `Engine 1F` BFSI routing, `Ind-AS 115` Realty routing, and forensic `CCR < 0.55 & ΔDebtorDays >= +10d` check.
- **Expert 2 (Valuation Cycle):** Built OOS Fallback (`Realty`/`Insurance`), `VAL_BUBBLE_CAP` (boiling-frog shield), `CYCLICAL_PEAK_TRAP` (`PE <= 15 & OPM >= 75th pctl`), and `TROUGH_IMMUNITY`.
- **Expert 3 (MTF Chart & Breadth):** Proved genuine `STAGE_2A` (`+4.82%` 63d ex, `60.7%` hit) vs dead-cat traps (`+0.62%`), and proved extended leaders (`dist >= +30%`) should NOT be sold on extension alone.
- **Expert 4 (Microstructure & Flow):** Built split-invariant `signed_dacc_20` (masked on T2T/UC/LC), symmetric PIT PEAD, calendar quarter-end SHP filter, and `Handover_Idx` retail-bagholding detector.
- **Expert 5 (Macro Economist):** Defined 9 family-specific pillar weight vectors + `[-7.5, +7.5]` bounded global macro transmission modifiers backed by 16 live Yahoo Finance series.

### Panel 3 — The 3-PhD Adversarial Debate
- Exposed and fixed `v1`'s `0/63` Stage-2A/1B mechanical bugs (`washout_age` 180d pin + `STAGE_3` precedence), demolished the `Defense` advance excuse (`ccr_3y = 0.06`), recalibrated `BFSI_1F` scale parity, pruned 55 → 15 orthogonal variables (`r = 0.91–0.99`), decoupled `Start` vs `Fall` (`r = +0.111`), and closed 5 `Fall_Risk` blind spots (`Pharma, Entertainment, Realty, Textiles, Ind Mfg`).

### Panel 4 — The 4 Techno-Funda PhD Specialists (Architects of V3.0 Holy-Trinity)
- **PhD A (`START v3`):** Built the `+63%` higher-recall early ignition engine (`78.3%` 3M hit / `+7.53%` ex, `20/20` perturbation stability) with 3-month hold latch.
- **PhD B (`STAGE-2 v3`):** Proved `P1/P2` hurt Stage-2 ranking, built `R3_EW3` (`IC +0.130, t=+4.32`) and zero-vol pure-CSV `EW4` + O'Neil `Top-5 / Hold-10` hysteresis.
- **PhD C (`EXIT v3` + Continuous Throttle):** Built asymmetric `HARD_EXIT` / `SOFT_TRIM_50%` (Druckenmiller peak-margin + `v_recovery_guard`) and solved the `2018–19` chronic bear vs acute V-washout paradox via Continuous Exposure Throttle (`rot_6m` clamp + `med_b200 <= 12 & med_dist <= -15` capitulation depth).
- **PhD D (Capital-Cycle & Anti-Overfit Judge):** Separated `Trend5` vs `Trap3`, caught the Commodities `p1_veto` inversion (`+22.5%` 6M ex), and enforced the strict freeze & prospective paper-tracking rule.

---

## 7. Ten Non-Negotiable Lessons Learnt

1. **One composite score cannot solve Start, Stage-2, and Exit simultaneously.** Fundamentals (`P1`) and froth filters (`t2t_heat <= 5`) add huge value at **Cycle Start**; Vol-Scaled RS + Delivery (`EW4`/`R3_EW3`) dominate **Stage-2 Persistence**; Peak-Margin Exhaustion (`opm_rank12 >= 80`) + Slope Rollover (`sl21 < 0`) govern **Cycle Exit**.
2. **Never sell clean Stage-2 winners just because they are extended or expensive.** `dist_dma200` has monotonically rising forward returns; `P2` valuation has negative IC inside Stage-2 across all 3 regimes. Trail them until tape/flow actually cracks (`EXIT v3`).
3. **High `b200` with dipping `b50` (`b_spread <= -25`) is a Stage-2 pullback, not distribution.** Always require slope rollover (`sl21 < 0`) + confirmation, protected by `v_recovery_guard (b50 >= 65 & rs63 > 0)`.
4. **Chronic bears (`2018–19`) and acute systemic washouts (`2020-03`, `2025-02`, `2026-03`) are opposite regimes.** A simple `mkt_s4 >= 55%` switch fails in 2018–19; you MUST pair a persistence rot clamp (`rot_6m >= 4 → exp <= 25%`) with true capitulation depth (`med_b200 <= 12 & med_dist <= -15`).
5. **Market-internal breadth regime beats lagged exogenous macro regimes.** Exogenous rate/FX/commodity timing suffered `PBO = 0.414` (`0` FDR survivors); internal breadth throttle worked cleanly across all 10 years.
6. **Industry families have genuinely different physics.** `Trend5` (`Credit/Fin`, `Pharma/IT`, `Commodities`, `Capex/Defense`, `Autos/Transport`) trend cleanly; `Trap3` (`Chemicals`, `Staples/Dairy/Telecom`, `Realty/Discretionary`) mean-revert and whipsaw Stage-2 chasers; Type-A cyclicals (`Price-Leads-Funda`) invert under `p1_veto` and require lower `P1 >= 35` ignition gates than Type-B (`>= 50`).
7. **Microstructure hygiene matters as much as alpha design.** Unmasked T2T `100%` delivery, unfactored dividends/bonuses, positive-only earnings-shock logs, and mid-quarter Reg-31 SHP filings silently poison quant signals.
8. **Global `V3-Lean` remains unmatched for raw stock-level cross-sectional ranking** (`+19.18%` untouched Lockbox CAGR vs `-6.92%` `OptComp V2.2`). Naive `126d-RS` Top-3 stock picking inside V3.0 sectors lagged the EW sector basket in `2024–26` (`11.8%` vs `22.8%`) due to `47–51%` turnover — proving **sector timing (`V3.0`) + low-turnover quality-momentum stock selection (`V3-Lean` / Top-5)** is the natural next synergy.
9. **Simplicity survives friction.** Pure-CSV `EW4` (`V3_E`, zero `vol6m`) beat or matched the heavier `vol6m` variant (`34.5%` 10Y CAGR, `1.46` Sharpe, `28%` monthly TO).
10. **Epistemic honesty is mandatory.** `2024–2026` was untouched for Phases 1–4 (`V3-Lean` / Sprint 2), **but visible during V2.1 → V3.0 iteration**. Treat V3.0 `2017–2026` metrics as in-sample development results, freeze V3.0 with zero further tuning, and prove live edge prospectively in `cycle_pulse_paper_log.csv`.

---

## 8. Live `2026-12-02` V3.0 Posture & Production Proposals

### Live `2026-12-02` V3.0 Snapshot
- **Market Regime Throttle:** `mkt_s4 = 28.6%`, `med_b200 = 43.6%`, `med_b50 = 44.0%`, `pct_rs63 > 0 = 17.9%` → **`68%` Target Equity Exposure** (`32%` in `6%` T-Bill cash).
- **Top-5 Clean `Trend5` Stage-2 Leaders (`EW4` Ranked):**
  1. **`Banks_Core`** (`ew4 0.89`, `b200 75%`, `b50 75%`, `dacc +0.28`) — *`PNB, ESAFSFB, SOUTHBANK`*
  2. **`Defense_Expanded`** (`ew4 0.86`, `b200 68%`, `b50 77%`; note `Aerospace & Defense` is `SOFT_TRIM_50%` on `handover > 0.25`) — *`SIGMAADV, UNIMECH, CYIENTDLM`*
  3. **`Pharmaceuticals & Biotechnology`** (`ew4 0.83`, `b200 75%`, `b50 54%`, `dacc +0.11`) — *`AHCL, INDSWFTLAB, SYNCOMF`*
  4. **`Auto Components`** (`ew4 0.79`, `b200 61%`, `b50 56%`, `dacc +0.11`) — *`MENONBE, SSWL, SANSERA`*
  5. **`Capital Markets`** (`ew4 0.73`, `b200 64%`, `b50 63%`, `dacc +0.07`) — *`GCSL, SMCGLOBAL, MOTILALOFS`*
  *(Non-Trend5 satellite standout: **`Dairy_Products`** `ew4 0.94`, `b200 80%`, `b50 80%`.)*
- **Target-8 `HARD_EXIT` (`0%` Exposure):** **`Non_Ferrous_Expanded`** (`dist -4.7%`), **`Ferrous Metals`** (`dist -0.9%`), **`MFI_Microfinance`** (`dist -11.8%`).

### Concrete Production Proposals (Pending User Go-Ahead — Dashboard Untouched)
1. **Proposal 1 — Wire Frozen V3.0 (`V3_E Pure-CSV EW4 Trend5` or `V3_A All8`) into `nifty-dashboard-py`:**
   - Add standalone `utils/cycle_pulse.py` implementing frozen `START v3`, `STAGE-2 v3` (`EW4` + `Top-5/Hold-10` hysteresis), `EXIT v3` (`HARD_EXIT` / `SOFT_TRIM_50%` + `v_recovery_guard`), and Continuous Market Throttle %, writing `data/sub_industry_cycle_pulse.csv` at EOD (`<30 ms` UI load).
   - Left-join cleanly into `utils/industry_board.py`, surface a 2-tab view in `utils/industry_board_view.py` & `views/sector_pulse.py` (Tab 1: `V3.0 Holy-Trinity Cycle Pulse`, Tab 2: Classic Breadth Board), and auto-append weekly prospective snapshots to `data/cycle_pulse_paper_log.csv`.
2. **Proposal 2 — Intra-Sector Stock-Selector Upgrade Test (Keep V3.0 Sector Rules Frozen):**
   - Test replacing raw `126d-RS` Top-3 stock selection inside V3.0 sectors with **`V3-Lean` (`50% Ret_12M_10d + 50% RawFIP_126`, Top-4/5 stocks + wide rank-buffer hysteresis)** to close the `2024–26` stock-execution gap (`11.8%` → `~20%+`) and cut stock turnover from `47–51%` down to `<25%`.
3. **Proposal 3 — Option A Future Unlock (If Paid PIT XBRL Feed Is Acquired):**
   - Re-test blocked fundamental styles (`GARP`, `Value`, `Margin Inflection`, `Dickinson Cash-Flow Patterns`) strictly out-of-sample with true filing-date timestamps.

---

### 5-Line Executive Cheat Sheet
- **Verdict:** **V3.0 Holy-Trinity (`START v3` + `STAGE-2 v3` + `EXIT v3` + Continuous Throttle)** solves every failure mode of V1–V2.3 (`33.0%–34.5%` 10Y CAGR, `1.46–1.51` Sharpe, `-16.4%..-21.5%` MaxDD; real Top-3 stocks `31.8%–35.1%`) — **freeze now without further tuning**.
- **Best Play:** Deploy **`V3_E Pure-CSV EW4 (Trend5)`** (or **`V3_A All8`**) with **O'Neil `Top-5 / Hold-10` hysteresis** alongside frozen **`B1 V3-Lean`** core equity.
- **Entry:** `START v3` early ignition (`3M hold latch`, `78.3%` 10Y 3M hit) OR Top-5 `CLEAN_STAGE2` at live **`68%` target equity throttle** (`Banks_Core`, `Defense_Expanded`, `Pharma`, `Auto Components`, `Capital Markets`).
- **Hard Stop:** `EXIT v3 HARD_EXIT` (`dist_dma200 <= 0`, unguarded `sl21 < 0` + confirm, or hollowed froth) + `SOFT_TRIM_50%` on peak-margin (`opm_rank12 >= 80`) / `handover > 0.25`; stay `0%` on `Non_Ferrous`, `Ferrous`, `MFI`.
- **Base / CF Target:** Prospective live audit via `cycle_pulse_paper_log.csv` targeting **`20%–28%` real-money CAGR / `>1.1` Sharpe / `<20%` MaxDD** once paired with low-turnover `V3-Lean` stock selection inside V3.0 sectors.
