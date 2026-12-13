# SPRINT 2 — PHASES 1 & 2: FROZEN ECONOMIC ARCHETYPES & PRE-REGISTERED FALSIFIABLE PRIORS

> [!IMPORTANT]
> **TEMPORAL LOCK & ZERO-PEEKING GUARANTEE:**  
> - **2024–2026 Lockbox:** **UNTOUCHED.** All clustering, covariance matrices, macro betas, liquidity counts, and independent cycle episode counts were computed strictly on **`2016-01-01` to `2023-12-31`** (`96` months; `assert max_date <= 2023-12-31`).  
> - **Zero Backtest Peeking:** **Zero** factor returns, Rank ICs, or Sharpe ratios were computed or viewed before locking these archetypes and priors.  
> - **Frozen Rule Hashes:** `ARCHETYPE_HASH = 20fec8beadc83cf1` · `SPEC_HASH = d22370b2b7d187ec` · `PRIORS_HASH = 8dd2442e3e98718d`

---

## 1. Frozen Economic Archetypes (`2016–2023` Empirical Clustering)

Non-BFSI operating equities (`>= ₹2 Cr/d` 20D median turnover) were clustered via Ward hierarchical clustering on a **50% ex-COVID return correlation distance + 50% COVID-controlled macro-beta distance** (`beta_nifty500`, `beta_iip`, `beta_rate_chg`, `beta_brent`, `beta_metals`, `beta_inr_usd`, `ann_vol`), with BFSI carved out separately per the spec (`A1_BFSI_Credit`) and `'Unclassified (Historical)'` isolated as a non-economic control bucket (`A0`). **Every economic archetype satisfies `min >= 10` (`>= 8` required) liquid names across all `96/96` months of `2016–2023`:**

| Archetype ID & Economic Label | # Sub-Inds | Monthly Liquid Count (`2016–2023`, 96m): Min / P10 / Med / Max | Key Macro-Beta Centroid Signatures (COVID-Controlled OLS) | Core Member Sub-Industries |
|---|---:|---|---|---|
| **`A1_BFSI_Credit`**<br>BFSI: Credit, Banks, Insurance & Capital Markets | 5 | **`51` / `71.5` / `86.0` / `138`** | Market β `1.14`, Rate-Chg β `-0.030`, Vol `29.9%` | `Banks`, `Finance`, `Capital Markets`, `Insurance`, `Financial Technology (Fintech)` |
| **`A2_Commodities_Deep_Cyclicals`**<br>Deep Cyclicals, Metals & Upstream Energy | 7 | **`18` / `25.0` / `43.5` / `76`** | **Highest Market β `1.57`**, **Brent β `+0.300`**, Metals β `+0.062`, **Vol `35.1%`** | `Ferrous Metals`, `Non - Ferrous Metals`, `Diversified Metals`, `Oil`, `Consumable Fuels`, `Paper, Forest & Jute Products`, `Telecom - Equipment & Accessories` |
| **`A3_Capex_Infra_Discretionary`**<br>Domestic Capex, Infra & Discretionary Cyclicals | 22 | **`132` / `157.5` / `233.0` / `545`** | High Market β `1.34`, **Strongest FX Hurt β `-2.24`**, **Negative Metals β `-0.035`** (input users), Vol `28.5%` | `Construction`, `Electrical Equipment`, `Industrial Manufacturing`, `Industrial Products`, `Aerospace & Defense`, `Cement`, `Realty`, `Automobiles`, `Auto Components`, `Vehicles`, `Power`, `Petroleum Products`, `Retailing`, `Consumer Durables`, `Textiles`, `Leisure`, `Transport Infra/Services`, `Media`, `Diversified` |
| **`A4_Export_Tech_Healthcare`**<br>Export Tech, Pharma & Specialty Chemicals | 15 | **`97` / `119.5` / `167.5` / `367`** | **Low Market β `1.06`**, **Positive IIP β `+0.040`**, Metals β `+0.074`, mild FX β `-1.28`, Vol `28.9%` | `IT - Software`, `IT - Services`, `Pharmaceuticals & Biotechnology`, `Healthcare Services`, `Healthcare Equipment`, `Chemicals & Petrochemicals`, `Fertilizers & Agrochemicals`, `Food Products`, `Ag Food Products`, `Personal Products`, `Gas`, `Minerals & Mining`, `Metals & Minerals Trading`, `Commercial Services`, `Entertainment` |
| **`A5_Domestic_Staples_Telecom`**<br>Domestic Staples, Tobacco & Telecom Defensives | 8 | **`10` / `12.5` / `18.0` / `34`** | Market β `1.07`, **Positive Rate-Chg β `+0.009`**, **Least FX hurt `-0.80`**, Metals β `-0.262` | `Diversified FMCG`, `Cigarettes & Tobacco Products`, `Beverages`, `Household Products`, `Telecom - Services`, `IT - Hardware`, `Printing & Publication`, `Other Utilities` |
| **`A0_Unclassified`** *(Control)* | 1 | `1` / `5.0` / `15.5` / `57` | Control bucket for unmapped small historical names | `Unclassified (Historical)` |

- **Empirical Agreement vs. Official NSE Macro-Sectors (`2016–2023`):** `ARI = 0.1979`, `NMI = 0.4771`, Non-BFSI `Silhouette = 0.115` — empirical co-movement & macro-beta clustering regroups several sub-industries across official NSE boundaries (e.g., `Petroleum Products` & `Power` co-move more closely with `A3` domestic capex/infra than upstream `Oil` in `A2`, while export-oriented `IT`, `Pharma`, and `Chemicals` co-cluster in `A4`).

---

## 2. Locked Option B Style Definitions & Exogenous Cycle-State Indicators

### A. Locked Factors (`SPEC_HASH = d22370b2b7d187ec`)
Standardized via causal winsorized Gaussian rank (`norm.ppf(rank / (n + 1))`) **within each bucket** on each rebalance date (strictly requiring `>= 8` eligible operating equities: `med_turn_20d >= ₹2 Cr/d`, `close >= ₹20`, `vol_63d >= 12%`, `lock_frac_63d <= 10%`, `rho1_63d <= 0.35`, excluding `BE`/`BZ` T2T at entry):
1. **`timing_beta_leg`:** Excess Total Return (`TR`) of equal-weighted / liquidity-weighted archetype or sub-industry vs. `Nifty 500 Est. TRI`, conditioned solely on lagged `t-1` exogenous cycle state.
2. **`momentum_leader`:** `0.50 * Z_within(Ret_12M_10d) + 0.50 * Z_within(RawFIP_126)` (plus secondary comparison vs. `OptComp V2.2` `6M RS` / `CompRS`).
3. **`laggard_catchup`:** `-Z_within(Ret_63d_skip5d)` gated on primary uptrend (`Ret_12M_10d > 0` and `Close > 200-DMA`).
4. **`turnaround_ias`:** `0.50 * Z_within(log1p(Vol_20d / Vol_63d) * Signed_CLV_20d) + 0.50 * Z_within(RS_21d - RS_63d)`, gated on `52W Drawdown <= -15%` and `RS_21d > -40%`.
- **Formally Blocked Pending PIT XBRL Feed (Option A):** `GARP`, `Value`, `Margin Inflection`, `Dickinson Cash-Flow Pattern`.

### B. Observable Exogenous Cycle Indicators & Independent Episodes (`2016–2023`, 96 Months)
| Exogenous Cycle Variable | Strictly Causal `t-1` Rule | Independent Persistent Episodes (`>= 2m`) | Month Counts (`2016–2023`) |
|---|---|---:|---|
| **`rate_cycle`** | `d6_short_rate <= -0.25pp` OR `term_spread >= 1.25pp` → `EASING_STEEPENING`; `d6_short_rate >= +0.25pp` OR `term_spread <= 0.35pp` → `TIGHTENING_FLAT` | **`6`** episodes *(low cycle power!)* | `EASING_STEEPENING`: `71`, `TIGHTENING_FLAT`: `20`, `NEUTRAL_RATES`: `5` |
| **`commodity_cycle`** | Equal-wt 6M % chg of Brent + Copper/Alum/Iron Ore: `>= +10%` → `UPCYCLE`; `<= -10%` → `DOWNCYCLE`; else `RANGE` | **`17`** episodes | `RANGE`: `42`, `UPCYCLE`: `40`, `DOWNCYCLE`: `14` |
| **`fx_cycle`** | 6M % chg INR/USD: `>= +2.5%` → `INR_DEPRECIATION`; `<= -1.5%` → `INR_APPRECIATION`; else `INR_STABLE` | **`16`** episodes | `STABLE`: `50`, `DEPRECIATION`: `28`, `APPRECIATION`: `18` |
| **`macro_risk_cycle`** | Trailing 252d India VIX pctile `vp` & Nifty 500 vs 200-DMA: `vp >= 75` OR `<= 200DMA` → `RISK_OFF_STRESS`; `vp <= 45` & `> 200DMA` → `RISK_ON_CALM` | **`20`** episodes | `RISK_ON_CALM`: `43`, `RISK_OFF_STRESS`: `34`, `NORMAL_EXPANSION`: `19` |

*(Note how honest pre-test telemetry already flags that `rate_cycle` only has `6` persistent episodes in `2016–2023`, so timing conclusions tied to rates must clear stringent power/FDR hurdles in Phase 3!)*

---

## 3. Pre-Registered Falsifiable Priors (`PRIORS_HASH = 8dd2442e3e98718d`)

All `15` priors (`3` per economic archetype) contain **zero named stocks and zero named historical years/periods**:

| Prior ID | Archetype | Leg | Style | Observable Cycle-State Condition | Expected Sign | Economic Mechanism (Falsifiable Hypothesis) |
|---|---|---|---|---|---|---|
| **`P_A1_01`** | `A1_BFSI_Credit` | Timing Beta | `timing_beta_leg` | `rate_cycle == EASING_STEEPENING AND macro_risk_cycle == RISK_ON_CALM` | **`+`** | Declining short-term funding rates combined with a steeper yield curve and benign credit-risk appetite expand net interest spreads and lower credit-cost expectations for banks/NBFCs. |
| **`P_A1_02`** | `A1_BFSI_Credit` | Within Alpha | `momentum_leader` | `rate_cycle == TIGHTENING_FLAT OR macro_risk_cycle == RISK_OFF_STRESS` | **`+`** | Under rising funding costs or stress, deposit-franchise quality diverges; institutional capital concentrates into smooth-momentum winners (`Ret_12M_10d + RawFIP`) over weaker lenders. |
| **`P_A1_03`** | `A1_BFSI_Credit` | Within Alpha | `laggard_catchup` | `macro_risk_cycle == RISK_ON_CALM AND rate_cycle == EASING_STEEPENING` | **`+`** | When systemic credit stress subsides and funding eases, credit-spread compression lifts pulled-back lenders in intact uptrends as valuation dispersion narrows. |
| **`P_A2_01`** | `A2_Commodities_Deep_Cyclicals` | Timing Beta | `timing_beta_leg` | `commodity_cycle == COMMODITY_UPCYCLE` | **`+`** | Rising global metal and energy realizations pass through rapidly to fixed-cost upstream producers via operating leverage; reverses in downcycles. |
| **`P_A2_02`** | `A2_Commodities_Deep_Cyclicals` | Within Alpha | `turnaround_ias` | `commodity_cycle != COMMODITY_DOWNCYCLE` | **`+`** | Deep cyclical troughs generate volume-climax accumulation in beaten-down producers before 12M trailing returns flip positive, favoring volume/RS velocity inflection over lagging trend. |
| **`P_A2_03`** | `A2_Commodities_Deep_Cyclicals` | Within Alpha | `momentum_leader` | `commodity_cycle == COMMODITY_DOWNCYCLE` | **`-`** | Sharp commodity downturns trigger inventory write-downs and mean-reversion unwinds in late-cycle 12M winners, flattening or inverting trailing momentum inside deep cyclicals. |
| **`P_A3_01`** | `A3_Capex_Infra_Discretionary` | Timing Beta | `timing_beta_leg` | `commodity_cycle == COMMODITY_DOWNCYCLE AND macro_risk_cycle != RISK_OFF_STRESS` | **`+`** | Convertors in manufacturing, construction, and autos are net raw-material users; falling commodity input prices expand gross margins when domestic demand is intact. |
| **`P_A3_02`** | `A3_Capex_Infra_Discretionary` | Within Alpha | `momentum_leader` | `macro_risk_cycle IN {NORMAL_EXPANSION, RISK_ON_CALM}` | **`+`** | Multi-year order-book visibility and capex commissioning create persistent earnings revisions, rewarding high-FIP steady momentum leaders during expansions. |
| **`P_A3_03`** | `A3_Capex_Infra_Discretionary` | Within Alpha | `laggard_catchup` | `macro_risk_cycle == RISK_OFF_STRESS` | **`-`** | Short-term pullback buyers in high-beta domestic cyclicals face falling-knife risk during volatility spikes and working-capital tightening. |
| **`P_A4_01`** | `A4_Export_Tech_Healthcare` | Timing Beta | `timing_beta_leg` | `fx_cycle == INR_DEPRECIATION OR macro_risk_cycle == RISK_OFF_STRESS` | **`+`** | USD export revenues act as a margin tailwind on INR depreciation while cash-rich export balance sheets outperform defensively during domestic risk-off stress. |
| **`P_A4_02`** | `A4_Export_Tech_Healthcare` | Within Alpha | `momentum_leader` | `ALL_REGIMES` (unconditional & `fx_cycle == INR_DEPRECIATION`) | **`+`** | Specialty IP, regulatory approvals, and multi-year deal ramps drive sticky drift, letting smooth momentum separate share gainers from commoditized exporters. |
| **`P_A4_03`** | `A4_Export_Tech_Healthcare` | Within Alpha | `turnaround_ias` | `fx_cycle == INR_DEPRECIATION` | **`+`** | De-rated export/specialty-chemical franchises stabilizing off 52W lows experience FX-assisted margin inflections captured early by delivery/RS velocity. |
| **`P_A5_01`** | `A5_Domestic_Staples_Telecom` | Timing Beta | `timing_beta_leg` | `macro_risk_cycle == RISK_OFF_STRESS OR rate_cycle == TIGHTENING_FLAT` | **`+`** | Inelastic daily-necessity demand and recurring subscriptions insulate cash flows during tightening/stress, driving defensive timing outperformance. |
| **`P_A5_02`** | `A5_Domestic_Staples_Telecom` | Timing Beta | `timing_beta_leg` | `macro_risk_cycle == RISK_ON_CALM AND commodity_cycle == COMMODITY_UPCYCLE` | **`-`** | Agricultural/packaging cost inflation paired with risk-on rotation toward high-beta cyclicals causes staples to lag the broad market index. |
| **`P_A5_03`** | `A5_Domestic_Staples_Telecom` | Within Alpha | `laggard_catchup` | `ALL_REGIMES` (tightly correlated defensive oligopoly) | **`+`** | Inside low-dispersion consumer oligopolies, short-term 3M relative overshoots mean-revert back toward peer trend, favoring laggard catch-up over chasing. |

---

## 4. Approval Gate Before Phase 3

**Execution is PAUSED here prior to Phase 3.**  
Once you approve (or request edits to) these **5 Frozen Economic Archetypes** and **15 Pre-Registered Priors**, Sprint 2 will unlock:
- **Phase 3 (`2016–2023` Purged Walk-Forward Only):** Decomposed **Sub-Industry Timing Beta** vs. **Within-Industry Cross-Sectional Alpha**, **Hierarchical Shrinkage (`sub-industry -> archetype -> global`)**, full **Trial Ledger**, **Spearman Rank IC**, **Deflated Sharpe Ratio (DSR)**, **PBO**, **Benjamini-Hochberg FDR (< 5%)**, and **Leave-One-Stock-Out (Jackknife)** stress tests.
- **Phase 4 (Single-Shot `2024–2026` Lockbox Evaluation):** Direct net-of-friction portfolio simulation against frozen **`V3-Lean`** and causal **`OptComp V2.2`** (both standalone and as an overlay ranking `V3-Lean`'s trade log) + **`1,000`-iteration shuffled-industry-label placebo** + **Prior Scorecard** + **Live Forward Paper-Tracking Protocol**.
