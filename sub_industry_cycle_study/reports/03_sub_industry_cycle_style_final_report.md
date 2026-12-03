# NSE Sub-Industry Cycle & Style Study (2016–2026): Final Empirical Verdict

> [!IMPORTANT]
> **Headline Result — Scientifically Null Incremental Edge Over Global `V3-Lean` Momentum:**
> Across `506` Phase 3 trials (`2016–2023`, `PHASE3_HASH = 856790c1b0c2faed`), **zero (`0/506`)** archetype timing or style rules clear every statistical multiple-testing gate (`BH-FDR q < 0.05`, `DSR >= 0.90`, `WF >= 3/4`, `Leave-Top-2 Jackknife > 0`). On a `1,000×` shuffled-industry-label placebo, grouping stocks into real economic archetypes fails to outperform random clusters on within-bucket Rank IC (`IS 2017–2023`: real `+0.0496` vs random `+0.0534`, `p = 0.745`) and adds **zero incremental IC over global `momentum_leader`** (`IS`: `-0.0022, p = 0.796`; `Lockbox 2024–2026`: `+0.0006, p = 0.319`). **Keep frozen `V3-Lean` (`B1`) as the live core equity engine; do NOT replace it with macro sector timing or `OptComp V2.2` (`B2`, `-6.92%` Lockbox CAGR).**

---

## Executive Comparison: Single-Shot `2024-01-01` to `2026-12-02` Lockbox (`725` Sessions)

All portfolios executed from untouched out-of-sample data under identical realistic NSE execution constraints (`100 bps` base RT cost + ADV-scaled impact up to `5%` 20d median turnover cap, `T+1 Open` fills, upper-circuit entry skips, lower-circuit exit deferrals up to `+150 bps`, `BE/BZ` T2T entry block, `-30%` permanent delisting haircut, `80%` EPI during VIX pauses, `6%` idle T-Bill yield; starting NAV `₹1.00 Cr`).

| Portfolio | Total Return | Net CAGR | Excess vs Nifty 500 TRI | Ann. Vol | Sharpe (`Rf=6%`) | Sortino (`Rf=6%`) | Max DD | Calmar | Ulcer Index | One-Way Turnover | End NAV | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`B1` Frozen `V3-Lean`** (4×12) | `+65.55%` | **`+19.18%`** | **`+10.32%`** | `26.30%` | `0.501` | `0.634` | `-40.73%` | `0.471` | `21.31` | `3.73×/yr` | **`₹1.6555 Cr`** | **KEEP LIVE CORE** |
| **`B2` `OptComp V2.2`** (Causal 15-slot) | `-18.61%` | **`-6.92%`** | `-15.77%` | `19.95%` | `-0.648` | `-0.694` | `-43.14%` | `-0.160` | `32.57` | `6.86×/yr` | `₹0.8139 Cr` | **REJECTED** (MA50/stop whipsaw) |
| **`S1` Phase 3 Tier-2 Playbook** | `+103.05%` | **`+27.96%`** | **`+19.10%`** | `26.07%` | **`0.842`** | **`1.103`** | **`-32.58%`** | `0.858` | `17.43` | `4.31×/yr` | `₹2.0305 Cr` | **SHADOW PAPER ONLY** (failed IS placebo) |
| **`S2` Industry-Neutral `V3-Lean`** (Max 3/Arch) | `+63.54%` | `+18.67%` | `+9.82%` | `26.32%` | `0.482` | `0.602` | `-39.72%` | `0.470` | `20.51` | `3.68×/yr` | `₹1.6354 Cr` | **DOES NOT BEAT `B1`** |
| **`S3` `V3-Lean` + Phase 3 Overlay (`±0.50z`)** | `+60.39%` | `+17.87%` | `+9.02%` | `25.89%` | `0.459` | `0.595` | `-41.43%` | `0.431` | `21.98` | `3.81×/yr` | `₹1.6039 Cr` | **HURTS `B1` (`-1.31 pp`)** |
| **`Nifty 500 Est. TRI`** (Benchmark) | `+27.60%` | `+8.85%` | `0.00%` | `14.65%` | `0.195` | `0.250` | `-18.45%` | `0.480` | `6.27` | `0.00×/yr` | `₹1.2760 Cr` | Benchmark |

**Execution Telemetry (`2024–2026`):** `B1` triggered `1` UC entry skip and `8` LC exit deferrals; `B2` triggered `5` UC skips and `5` LC deferrals; `S1`/`S3` triggered `1` UC skip and `8` LC deferrals each; `S2` triggered `1` UC skip and `10` LC deferrals.

---

## Deliverable 1: Gate 0 PIT Data-Health & Scope Summary

The study ran under **Option B (`Price, Microstructure, PIT Taxonomy & Macro Drivers`)** because existing repository fundamentals lack filing timestamps (`1–28` symbols/yr in `2016–2022` and `98.4%` delisted attrition). **Option A fundamental styles (`GARP`, `Value`, `Margin Inflection`, `Dickinson Cash-Flow Patterns`) remain formally blocked** until a paid point-in-time XBRL feed is acquired.

- **Price & Corporate-Action Ledger ([phase0_data_health_report.md](./01_phase0_data_health_report.md)):** `5,201,085` NSE CM daily rows across `3,694` canonical `entity_id`s (`3,274` operating equities) with `15,226` audited corporate actions; 11-year TR CAGR matched Yahoo `auto_adjust=True` within `0.00–0.12 pp` (`0` lookahead macro leaks across FRED `+31d`, CPI `+20d`, IIP `+45d`, Yahoo FX/commodities `+1d`).
- **Frozen Empirical Archetypes & Pre-Registered Priors ([sprint2_phase1_2_archetypes_and_priors.md](./02_sprint2_phase1_2_archetypes_and_priors.md)):** Clustered strictly on `2016–2023` covariance & ex-COVID macro betas (`ARCHETYPE_HASH = 20fec8beadc83cf1`, `ARI = 0.1979`, `NMI = 0.4771`, minimum `>= 10` liquid names across `96/96` months in every archetype):
  1. `A1_BFSI_Credit` (BFSI & Fintech credit carve-out)
  2. `A2_Commodities_Deep_Cyclicals` (Ferrous/Non-Ferrous Metals, Mining, Oil, Shipping/Infra upstream)
  3. `A3_Capex_Infra_Discretionary` (Capital Goods, Autos, Construction, Durables, Realty, Power)
  4. `A4_Export_Tech_Healthcare` (IT, Pharma, Chemicals, Food/Agro Exports, Healthcare)
  5. `A5_Domestic_Staples_Telecom` (FMCG, Beverages, Cigarettes, Telecom, Printing)

---

## Deliverable 2: Playbook Verification — Why Zero Rules Clear Every Gate (and Why `S1` Is Quarantined)

### Phase 3 In-Sample (`2017–2023`, `83` Monthly Rebalances, `N_trials = 506`)
- **CSCV Probability of Backtest Overfitting (`8` blocks, `70` splits):**
  - **Leg 1 (Timing Beta):** **`PBO = 0.4143`** (high overfitting likelihood — `41.4%` of IS top-ranked timing rules fall below median OOS!). Zero timing rules cleared `q < 0.05`; `best = A1_BFSI_Credit` during `TIGHTENING_FLAT` (`+230.3 bps/mo`, `t = +2.75, q = 0.0537`, only `14` months across `2` episodes).
  - **Leg 2 (Within-Archetype Style Alpha):** **`PBO = 0.1000`**, driven entirely by **`momentum_leader` (`Ret_12M_10d + RawFIP_126`)** beating `laggard_catchup` and `turnaround_ias` everywhere.
- **Strict Tier-1 Survivors (`q < 0.05` AND `DSR >= 0.90` AND `WF >= 3/4` AND `Jackknife L2 > 0`):** **`0 / 506`**.
- **Global Baselines (`ALL_STOCKS`, `2017–2023` & `2024–2026`):**
  - Global `momentum_leader` (`2017–2023`): `IC = +0.0572` (`nw_t = +4.13`, `q = 0.00167`), `NetEx = +55.97 bps/mo` (`nw_t = +2.83`), monotonicity **`mono_rho = 1.00`**, `WF = 4/4`, `Jackknife L2 = +31.86 bps/mo`. In Lockbox `2024–2026`: `IC = +0.0467` (`nw_t = +2.44, p = 0.0148`), `NetEx = +23.37 bps/mo`.
  - Global `laggard_catchup` (`2017–2023`): `IC = -0.0093` (`t = -0.66`), **`NetEx = -136.02 bps/mo`** (`t = -6.38, WF = 0/4`).
  - Global `turnaround_ias` (`2017–2023`): `IC = -0.0047` (`t = -0.45`), **`NetEx = -144.93 bps/mo`** (`t = -7.42, WF = 0/4`).

### 1,000× Shuffled-Industry-Label Placebo Test (`IS` & `Lockbox`)

| Period | Metric | Real Archetypes | 1,000× Random Shuffle Mean / P95 | Empirical `p`-value | Conclusion |
|---|---|---:|---:|---:|---|
| **`IS 2017–2023`** | Mean Within-Bucket `momentum_leader` IC | `0.0496` | `0.0534` (mean) | **`0.745`** | **Random buckets beat real archetypes** |
| **`IS 2017–2023`** | Incremental `IC_within - IC_global` | `-0.0022` | `-0.0005` (mean) | **`0.796`** | **Zero incremental ranking edge** |
| **`IS 2017–2023`** | Max Timing-Beta Active Sharpe | `0.839` | `0.989` (P95) | **`0.303`** | **Noise cannot beat 95th pct random** |
| **`Lockbox 2024–2026`** | Mean Within-Bucket `momentum_leader` IC | `0.0583` | `0.0457` (mean) | `0.035` | Held level IC in OOS |
| **`Lockbox 2024–2026`** | Incremental `IC_within - IC_global` | `+0.0006` | `-0.0001` (mean) | **`0.319`** | **Still ZERO edge over global ranking** |
| **`Lockbox 2024–2026`** | Max Timing-Beta Active Sharpe | `1.346` | `1.355` (P95) | **`0.055`** | **Fails `p < 0.05` placebo threshold** |

### Why `S1` Returned `+27.96%` in Lockbox Yet Cannot Be Promoted as a Proven Rule
While `S1` outperformed `B1` (`+27.96%` vs `+19.18%` CAGR, MaxDD `-32.58%` vs `-40.73%`), we **reject** claiming `S1` as a validated industry-timing edge for four forensic reasons:
1. Tilting `B1` explicitly by those same Tier-2 rules (`S3`, `+0.50z`) **degraded CAGR (`+17.87%` vs `+19.18%`)** and worsened MaxDD (`-41.43%`), while neutralizing archetype caps (`S2`) also slightly lagged (`+18.67%`).
2. Inside `B1`'s `589` simulated Lockbox trades (`b1_trade_log_overlay_test`), `within_z` showed non-significant rank correlation (`rho = +0.0242, p = 0.566`, skewed by right-tail winners `+14.02%` vs `+1.68%`), and `favored_overlay` vs `neutral_overlay` (`+10.55%` across `441` trades vs `-3.47%` across `147` trades, only `1` disfavored trade) largely reflected broad `A3`/`A4` market leadership during `2024–2026`.
3. Every `momentum_leader` Tier-2 bucket had **`inc_vs_global_ic <= +0.0003` (`-0.0001` to `-0.0062` IS)**: global `Ret_12M_10d + RawFIP` already ranks stocks almost identically within sectors.
4. Until paid PIT XBRL allows fundamental `GARP`/`Value` conditioning (Option A), `S1` (`top-36` narrower hysteresis on `A3/A4` ex-downcycle + `A1` risk-off) is placed strictly in **Shadow Paper Tracking** alongside `B1`.

---

## Deliverable 3: Complete Scorecard & Explicit Failures Ledger

### A. 15 Pre-Registered Priors Scorecard ([prior_scorecard_final.csv](../results/prior_scorecard_final.csv))
**Result:** **`1 / 15` `CONFIRMED_BOTH`** (`P_A4_02`, whose incremental IC vs global was `-0.0001`), **`14 / 15` `NOT_PROVEN`**.

| Prior | Archetype | Leg & Style | Exp | IS Months | IS IC | IS NetEx (`bps/mo`) | IS `q_bh` | IS WF | LB Months | LB IC | LB NetEx (`bps/mo`) | LB `nw_t` | LB Inc vs Global IC | Final Status |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `P_A1_01` | `A1_BFSI_Credit` | Timing Beta (`EAS & CALM`) | `+` | `29` | — | `-25.85` | `0.8923` | `1/4` | `9` | — | `-9.91` | `-0.28` | — | `NOT_PROVEN` |
| `P_A1_02` | `A1_BFSI_Credit` | `momentum_leader` (`TIGHT/OFF`) | `+` | `35` | `+0.0984` | `+115.60` | `0.0731` | `3/4` | `25` | `+0.0366` | `-24.84` | `+2.47` | `+0.0007` | `NOT_PROVEN` (net negative OOS) |
| `P_A1_03` | `A1_BFSI_Credit` | `laggard_catchup` (`EAS & CALM`) | `+` | `29` | `-0.0593` | `-202.33` | `0.3596` | `0/4` | `9` | `-0.0270` | `-121.15` | `-0.77` | `0.0000` | `NOT_PROVEN` (reversed) |
| `P_A2_01` | `A2_Commodities` | Timing Beta (`CMD_UP`) | `+` | `35` | — | `+74.92` | `0.7829` | `1/4` | `7` | — | `+428.03` | `+2.02` | — | `NOT_PROVEN` (failed IS) |
| `P_A2_02` | `A2_Commodities` | `turnaround_ias` (`!= CMD_DN`) | `+` | `59` | `+0.0104` | `-111.93` | `0.8658` | `2/4` | `34` | `+0.0070` | `-103.13` | `+0.28` | `-0.0037` | `NOT_PROVEN` (net negative) |
| `P_A2_03` | `A2_Commodities` | `momentum_leader` (`CMD_DN`) | `-` | `14` | `-0.0680` | `-217.16` | `0.5733` | `0/4` | `1` | `-0.0639` | `-299.17` | `0.00` | `+0.0307` | `NOT_PROVEN` (underpowered) |
| `P_A3_01` | `A3_Capex_Infra` | Timing Beta (`CMD_DN & !OFF`) | `+` | `7` | — | `+14.81` | `0.9053` | `0/4` | `1` | — | `-620.42` | `0.00` | — | `NOT_PROVEN` (underpowered) |
| `P_A3_02` | `A3_Capex_Infra` | `momentum_leader` (`!OFF`) | `+` | `55` | `+0.0308` | `+28.11` | `0.1746` | `3/4` | `18` | `+0.0692` | `+95.37` | `+2.57` | `+0.0003` | `NOT_PROVEN` (IS `q > 0.05`) |
| `P_A3_03` | `A3_Capex_Infra` | `laggard_catchup` (`RISK_OFF`) | `-` | `28` | `-0.0481` | `-137.36` | `0.3360` | `0/4` | `17` | `+0.0148` | `-24.89` | `+0.42` | `0.0000` | `NOT_PROVEN` (flipped OOS) |
| `P_A4_01` | `A4_Export_Tech` | Timing Beta (`INR_DEP/OFF`) | `+` | `41` | — | `+35.84` | `0.7449` | `2/4` | `23` | — | `-35.79` | `-0.44` | — | `NOT_PROVEN` (negative OOS) |
| **`P_A4_02`** | **`A4_Export_Tech`** | **`momentum_leader` (`ALL`)** | **`+`** | `83` | **`+0.0583`** | **`+81.52`** | **`0.00197`** | **`3/4`** | `35` | **`+0.0542`** | **`+26.92`** | **`+3.13`** | **`-0.0001`** | **`CONFIRMED_BOTH`** *(redundant w/ global)* |
| `P_A4_03` | `A4_Export_Tech` | `turnaround_ias` (`INR_DEP`) | `+` | `28` | `+0.0002` | `-97.82` | `0.9913` | `0/4` | `15` | `+0.0105` | `-80.17` | `+0.54` | `+0.0012` | `NOT_PROVEN` |
| `P_A5_01` | `A5_Staples_Tel` | Timing Beta (`OFF/TIGHT`) | `+` | `35` | — | `+36.18` | `0.8047` | `1/4` | `25` | — | `+1.82` | `+0.02` | — | `NOT_PROVEN` |
| `P_A5_02` | `A5_Staples_Tel` | Timing Beta (`CALM & CMD_UP`) | `-` | `17` | — | `+87.08` | `0.6987` | `1/4` | `2` | — | `+84.32` | `0.00` | — | `NOT_PROVEN` (wrong sign) |
| `P_A5_03` | `A5_Staples_Tel` | `laggard_catchup` (`ALL`) | `+` | `48` | `+0.0250` | `-15.39` | `0.7454` | `1/4` | `29` | `+0.0151` | `+62.27` | `+0.23` | `0.0000` | `NOT_PROVEN` |

### B. Explicit List of Sub-Industries Failing the Null or Pooled Baseline (`2017–2023` Shrinkage Ledger)

From `71` liquid sub-industry × style cells tested ([sub_industry_shrinkage_ledger.csv](../results/sub_industry_shrinkage_ledger.csv)), **`70 / 71` fail to justify diverging** from their parent archetype / pooled baseline (`valid_months >= 48` AND `q_bh < 0.05` AND `|diff_vs_parent_t| >= 1.96`):

- **1 Sub-Industry Justified IS (`70 / 71` Failed):** `Consumer Durables × momentum_leader` (`83m`, raw IC `+0.1011`, shrunk IC `+0.0836`, `q = 0.00197`, `diff_vs_parent_t = +2.569`, IS net excess `+97.02 bps/mo`) — **however in Lockbox `2024–2026` (`35m`)**, its IC attenuated to `+0.0426` (`nw_t = +1.55, p = 0.122, inc_ic = +0.0025`, net excess `+61.52 bps/mo`), trailing statistical significance in OOS.
- **26 Sub-Industries Failing Inside `momentum_leader` vs Parent / Global (`0.0572` Global IC):**
  - *Negative/Reversed `momentum_leader` ICs (`failed null & baseline`):* **`Personal Products`** (`-0.1298, t=-2.18, NetEx=-181.8 bps`), **`Cement & Cement Products`** (`-0.0679, t=-1.96, NetEx=-82.3 bps`), **`Realty`** (`-0.0335, NetEx=-170.8 bps`), **`Other Construction Materials`** (`-0.0293, NetEx=-90.9 bps`), **`Petroleum Products`** (`-0.0177`), **`Auto Components`** (`-0.0159, diff_t=-2.32`), **`Healthcare Services`** (`-0.0037`).
  - *Statistically Indistinguishable from Null (`q >= 0.05` or `nw_t < 1.96`):* `Fertilizers & Agrochemicals` (`+0.0010`), `Power` (`+0.0066`), `Transport Services` (`+0.0262`), `Capital Markets` (`+0.0246`), `Textiles & Apparels` (`+0.0283`), `Construction` (`+0.0288`), `Pharmaceuticals & Biotechnology` (`+0.0322, q=0.297`), `Leisure Services` (`+0.0328`), `IT - Services` (`+0.0353`), `Ferrous Metals` (`+0.0401`), `Food Products` (`+0.0403`), `IT - Software` (`+0.0507, q=0.377`), `Unclassified (Historical)` (`+0.0556`), `Automobiles` (`+0.0693`), `Finance` (`+0.0767, q=0.072`), `Electrical Equipment` (`+0.0860, q=0.102`), `Industrial Manufacturing` (`+0.0849, q=0.163`), `Industrial Products` (`+0.0931, q=0.064`). *(Note: `Banks` `+0.1052, q=0.008` and `Chemicals & Petrochemicals` `+0.0900, q=0.020` beat null but do not significantly diverge from their parent archetypes: `diff_t = +0.97` and `+1.12`.)*
- **All `24 / 24` Sub-Industries Tested Under `laggard_catchup` Failed:** `23` failed `q < 0.05` (`Ferrous Metals` `-0.0728`, `IT - Software` `-0.0674`, `Consumer Durables` `-0.0592`, etc.); the sole `q < 0.05` case (`Healthcare Services`, `IC = +0.1854, q = 0.0089`) failed both the power gate (`26m < 48m`) and cost gate (**net excess `-53.84 bps/mo`**).
- **All `19 / 19` Sub-Industries Tested Under `turnaround_ias` Failed:** Zero cells passed `q < 0.05` (`12/19` had negative net excess return `-85.9` to `-442.6 bps/mo`, worst `Industrial Products -442.6 bps/mo`, `Chemicals -239.6 bps/mo`).

---

## Deliverable 4: Live Forward Paper-Tracking Protocol Starting `2026-12-03`

Logged identically in [forward_paper_protocol.json](../results/forward_paper_protocol.json) and [forward_paper_tracking_log.csv](../results/forward_paper_tracking_log.csv) from latest PIT close **`2026-12-02`**:

- **Live Causal Macro State (`2026-12-02` Close → `2026-12-03` Open Execution):**
  - `rate_cycle`: `EASING_STEEPENING` · `commodity_cycle`: `COMMODITY_RANGE` · `fx_cycle`: `INR_APPRECIATION` · `macro_risk_cycle`: `NORMAL_EXPANSION`
  - `India VIX`: `16.10` (`< 25.0` pause) · `Nifty 500 vs 200-DMA`: `ABOVE`
  - **Eligible V3 Universe (`493` names):** `A3` = `233`, `A4` = `151`, `A1` = `64`, `A0` = `18`, `A2` = `16`, `A5` = `11`.

| Rank | `B1` Frozen `V3-Lean` Live (`₹ Cr/d`) | Archetype | `V3 Score Z` | `S3` Overlay Shadow (`±0.50z`) | `S3` Archetype |
|---:|---|---|---:|---|---|
| 1 | `CUPID` (`₹288.6 Cr`) | `A4_Export_Tech` | `2.874` | `CUPID` (`A4`) | Favored (`+0.50z`) |
| 2 | `SIGMAADV` (`₹17.3 Cr`) | `A3_Capex_Infra` | `2.578` | `SIGMAADV` (`A3`) | Favored (`+0.50z`) |
| 3 | `SHREEJISPG` (`₹61.9 Cr`) | `A3_Capex_Infra` | `2.485` | `SHREEJISPG` (`A3`) | Favored (`+0.50z`) |
| 4 | `SANSERA` (`₹88.6 Cr`) | `A3_Capex_Infra` | `2.121` | `SANSERA` (`A3`) | Favored (`+0.50z`) |
| 5 | `NEOGEN` (`₹23.9 Cr`) | `A4_Export_Tech` | `1.918` | `NEOGEN` (`A4`) | Favored (`+0.50z`) |
| 6 | `GHCLTEXTIL` (`₹8.6 Cr`) | `A3_Capex_Infra` | `1.786` | `GHCLTEXTIL` (`A3`) | Favored (`+0.50z`) |
| 7 | `SHILPAMED` (`₹63.7 Cr`) | `A4_Export_Tech` | `1.772` | `SHILPAMED` (`A4`) | Favored (`+0.50z`) |
| 8 | `SETL` (`₹13.5 Cr`) | `A3_Capex_Infra` | `1.769` | `SETL` (`A3`) | Favored (`+0.50z`) |
| 9 | `TFCILTD` (`₹145.3 Cr`) | `A1_BFSI_Credit` | `1.746` | `LAURUSLABS` (`A4`) | Favored (`+0.50z`) |
| 10 | `GCSL` (`₹21.0 Cr`) | `A1_BFSI_Credit` | `1.712` | `KRISHANA` (`A4`) | Favored (`+0.50z`) |
| 11 | `LAURUSLABS` (`₹550.8 Cr`) | `A4_Export_Tech` | `1.649` | `LENSKART` (`A3`) | Favored (`+0.50z`) |
| 12 | `WELCORP` (`₹211.1 Cr`) | `A2_Commodities` | `1.584` | `CPPLUS` (`A3`) | Favored (`+0.50z`) |

**Forward Audit Rule (`2026-12-03` onward):** Track 4 staggered tranches every 5 NSE sessions (`B1 Live` vs `S1 Shadow` vs `S3 Shadow` vs `Nifty 500 Est. TRI`). `S1`/`S3` stays non-live unless it beats `B1` net of NSE costs across `>= 12` forward months AND Option A PIT XBRL becomes available to unlock fundamental `GARP`/`Value` testing.

---

### 5-Line Executive Cheat Sheet

- **Verdict:** **INDUSTRY TIMING ADDS NO VERIFIED EDGE OVER `V3-LEAN` (`0/506` Tier-1 IS survivors; `1,000×` placebo `p = 0.796` IS / `0.319` Lockbox on incremental IC)** — keep frozen **`B1 V3-Lean`** (`+19.18%` Lockbox CAGR) as production core; retire **`B2 OptComp V2.2`** (`-6.92%` CAGR).
- **Best Play:** **Deploy `B1 Frozen V3-Lean` Live + Shadow-Track `S1` (`2026-12-03` Start)** — `B1` enters `CUPID, SIGMAADV, SHREEJISPG, SANSERA, NEOGEN, GHCLTEXTIL, SHILPAMED, SETL, TFCILTD, GCSL, LAURUSLABS, WELCORP` at `2026-12-03` Open.
- **Entry:** **4-tranche staggered `T+1 Open` (`100 bps` RT + `<=5%` ADV cap, `VIX < 25` confirmed at `16.1`)** — Tranche 0 opens `2026-12-03`; skip any entry locked at upper circuit or BE/BZ.
- **Hard Stop:** **Hysteresis Rank > `54` (`V3-Lean`) or `India VIX >= 30.25` Crisis Liquidation (`B1` Lockbox MaxDD `-40.73%`)** — NEVER switch to tight `MA50` / `8–15%` stops (`B2` churned `6.86×/yr` into `-43.14%` DD).
- **Base / CF Target:** **Beat `Nifty 500 Est. TRI` (`+8.85%` Lockbox CAGR) by `+8% to +10% p.a.` net (`B1` realized `+10.32%` excess; `S1` shadow `+19.10%` pending `12m` live audit & Option A XBRL unlock).**
