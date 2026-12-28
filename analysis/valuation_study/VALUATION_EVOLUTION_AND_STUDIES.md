# Valuation Studies & Engine Evolution Log (v5.0 → v6.1)

**Repository:** `nifty-dashboard` (`origin/main`)  
**Period Covered:** Pre-registered 9-Year Out-of-Sample Study (`Sep 2017 – Dec 2026`) + Dec 2026 Council Audit, Nifty 500 Model A Study, Valuation v6.0 → v6.1 Overhaul, and Multi-Cap Time-March Validation.  
**Purpose:** Single comprehensive record of **what was done**, **why it was done**, **what exact logic/math was used**, and **what empirical effect it had** on accuracy, stability, and live stocks.

---

## Executive Timeline & Commit Ledger

| Phase | Commit | What Was Done | Core Problem Solved | Headline Empirical Effect |
|---|---|---|---|---|
| **1. Locked 9Y Baseline Study** | `9569b83c` | 8,236 blind forecasts across 1,425 NSE companies (`2017–2026`); 19 exit-multiple/cycle variants + Report 11 & 12 scans | Diagnosed why v5.0 fair value missed 1Y price by **57.9%–64%** despite forecasting business earnings accurately | Proved business path works (**`r = 0.52`** at 3Y; **`+117%`** above bull vs **`+2%`** below bear) while mean-reverting P/E fails; identified `rich` half give-back (`28.0%` 1Y / **`52.8%`** 3Y miss), cap-scaled 80% bands (`86–92%` coverage), Smooth-Leader Core (`Sharpe 1.35`), and B2B Volume (`10/10` yrs+). |
| **2. 5-Expert PhD, M&A & Red Team Audit** | *(analysis)* | Convened Empirical Asset Pricing, M&A DCF MD, Reflexivity/Stage, Econometrics/ML, and Red Team CRO to test training a split EPS vs PE model | Prevented overfitting point terminal P/E or contaminating DCF with Stage 2 / Stage 3–4 chart states | Established **3 orthogonal layers** (Technicals/Sector · Valuation v6 · Read-Only Model A), exposed inverted lead-lag physics (`EPS +175% → P/E −44%`), and locked **5 Red Team Kill Criteria**. |
| **3. Valuation v6.0 + Smooth Core + B2B Vol** | `a2af2d7a` / `8ed3ecdb` | Stripped `HARD_EXIT` multiple cuts, added `solve_implied_cap_years`, `compute_incremental_roic`, lifted high-ROE BFSI P/B cap (`5.5×→7.5×`), shifted P5 rating weights, shipped `smooth_core.py` & `b2b_volume.py` | Fixed pro-cyclical bottom-slashing (`HEROMOTOCO`, `ICICIBANK`), rigid 5Y CAP/5.5× ceilings (`BEL`, `HAL`, `BAJFINANCE`), and added orthogonal Report 11 & 12 scanners | `63/63` tests green; live Smooth Core (`161` clean hits) & B2B Vol (`35` runs). **Live audit caught 2 bugs in v6.0:** hard `1.15× sector_med` (`20×`) peak cap + upward-expander auto-cyclical misclassification slashed `97` stocks by `−75.3%` median (`MANORAMA ₹490`, `POWERINDIA ₹3,361`). |
| **4. Nifty 500 Model A Study & Read-Only Card** | `a2af2d7a` / `556df1e6` | Pre-registered 5-DOF L2 Ridge (`Δln EBIT`) on 384 Nifty 500 ex-BFSI stocks (`2,585` stock-years, purged WF + 5-fold sub-industry Group CV) + Read-Only UI/MCP card with JSON disk cache | Tested whether low-DOF statistical shrinkage beats naive trailing EBIT extrapolation without polluting DCF | **Model A beat naive growth decisively:** 1Y WF IC **`+0.111 (5/6)`** vs **`−0.106 (2/6)`**; 2Y WF IC **`+0.151 (4/4)`** vs **`−0.148 (1/4)`**. All 3 point-target exit-multiple variants **KILLED** on 2021–26 Nifty 500. Dict + SHA-256 JSON cache cut cold build **`109.4s → 8.9s`** and warm load to **`0.056s–0.283s`**. |
| **5. Visual UX Redesign** | `76962b24` | Replaced cramped 6-col `...` tiles & flat tables in `valuation_view.py` with Executive Summary Banner, Horizontal CMP-vs-Envelope Gauge, 4 KPI cards, Business-Path Fan Chart, and Model A 5-Driver Waterfall | Eliminated truncated numbers (`SELL/AV...`, `iROI...`) and made CMP position, EPS trajectory, and Model A fade drivers readable in 3 seconds | `11/11` live visual builder tests passing on `MANORAMA`, `HEROMOTOCO`, `HDFCBANK`; zero `...` clipping. |
| **6. Valuation v6.1 Half Give-Back & 16-Stock Time-March** | `5ac215ab` | Removed arbitrary `20×` hard cap; adopted locked OOS **`rich` half give-back `m0·(E0/E_base)^0.5`** + `SD_RICH×CAP_F`; added downturn gate to auto-cyclical classifier; ran 16-stock multi-cap PIT time-march & rebuilt `1,596`-stock snapshot | Fixed the `−75%` double-slash on upward margin expanders (`MANORAMA`, `POWERINDIA`, `GVT&D`) while keeping true boom-bust cyclicals protected | 16-stock PIT time-march 1Y median miss cut **`95.1% → 15.3%`**, P95 tail blowup **`372.8% → 145.1%`**, 80% band hit **`96.8%`**. Live `MANORAMA` fixed **`₹490 → ₹1,527 (P56)`**, `POWERINDIA` **`₹3,361 → ₹20,753 (P76)`**; `SELL/AVOID · INDICATIVE` across 1,596 stocks dropped **`63 → 14`**, median CMP percentile **`54`**. |

---

## Phase 1 — The Locked 9-Year Baseline Valuation Study (`9569b83c`)

*Source files:* `analysis/valuation_study/REPORT.md`, `PREREG.md`, `reports/01`–`12`, `results/exit_multiple/LOCKED_primary.txt`, `pipeline/exitpe/agents/multiple/formula.py`.

### What Was Done & Why
Before changing a single formula in `utils/valuation.py`, the repository ran a pre-registered, strictly blind out-of-sample backtest of the existing v5.0 valuation engine across **8,236 forecasts on 1,425 NSE companies** (`Sep 2017 – Dec 2026`, `18,814` multi-horizon locked rows split by company hash and future date `Sep 2022 – Sep 2025`). The goal was to separate **business forecasting error (`Δln EPS`)** from **multiple/perception error (`Δln PE`)**.

### Core Empirical Findings
1. **The engine read the business accurately — and business delivery drove 3Y returns:**
   - Median realized business fundamentals landed within **`+0.1%` (1Y)**, **`−2.3%` (2Y)**, and **`−3.8%` (3Y)** of forecast.
   - Over 3 years, earnings-to-price correlation reached **`r = 0.52`**: stocks beating the **Bull** earnings path returned **`+117%` median** vs **`+2%`** for those falling below **Bear**.
2. **The v5.0 exit multiple caused 73–88% of the price miss:**
   - v5.0 aggressively mean-reverted `spot_mult` toward backward-looking 5Y own/peer medians (`0.27–0.30` log points below spot), capped `bull_m ≤ 0.98 × spot_mult`, capped BFSI terminal P/B at `5.5×`, forced a rigid 5Y Competitive Advantage Period (`CAP`), and applied pro-cyclical `HARD_EXIT` haircuts (`−8%` to `−14%` and `bear_m ≤ 0.85 × spot_mult`).
   - Result on locked **New Companies × New Dates (`n = 1,307` at 1Y):**
     - **v5.0 Engine as-is:** **`57.9%`** 1Y miss (`64%` overall; `134%` commodities, `118%` cyclicals), **`0/5`** dates won vs flat price, upside rank correlation **`−0.02 to +0.04`** (zero 1Y Buy/Sell ranking skill), and its 80% interval held only **`34–42%`** of outcomes.
     - **Zero-parameter `Price Unchanged`:** **`26.4%`** 1Y miss (won **`4/5`** dates).
3. **19 fitted exit-multiple & cycle models failed — only `keep_spot`, `rich` half give-back, and cap-scaled bands survived:**
   - All 8 fitted exit-multiple regressions and all 11 pre-specified cycle rules (`B1–U1`) lost to `Price Unchanged`. Tuning stars collapsed OOS: `START_v3` (`+12.6% → −0.5%`), `SOFT_TRIM` (`−5% → +7.9%` wrong sign), `core_sue` (`+0.13 → +0.03`).
   - **Locked OOS Comparison (`LOCKED_primary.txt`, New Companies × New Dates):**

| Variant | 6M Miss | 1Y Miss | 2Y Miss | 3Y Miss | 1Y Bias | 2Y Bias | 3Y Dates Won vs Flat | Sector Cycles 2Y Miss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Old Engine (v5.0) | 55.3% | 57.9% | 74.9% | 69.5% | +30.8% | +18.6% | 0/2 | 67.0% |
| `Price Unchanged` (Null) | 20.7% | 26.4% | 44.9% | 59.5% | +5.9% | +13.9% | — | 44.4% |
| `Price +12%/yr` | 21.3% | 28.5% | 47.1% | 54.4% | −5.4% | −9.2% | 2/2 | 38.7% |
| Keep Today's Multiple (`m0`) | 22.8% | 29.9% | 53.2% | 65.3% | −7.4% | −13.2% | 1/2 | 42.7% |
| **`rich` Half Give-Back (`m0·(E0/E_base)^0.5`)** | **21.3%** | **28.0%** | **46.9%** | **52.8%** | **−0.7%** | **+0.1%** | **2/2** | **39.2%** |

   - **Cap-scaled 80% log-normal bands** (`SD_KEEP` / `SD_RICH` × `CAP_F`: Large `0.75`, Mid `0.92`, Small/Micro `1.21`) held **`86–92%`** of locked outcomes (vs `42%` for v5.0).
4. **Three non-valuation signals held up cleanly out-of-sample:**
   - **Continuous Sector Strength** (`12M RS + breadth`, gated on `mkt_b200 ≥ 28%`): **`+0.10` 1Y IC on `13/14` locked dates** (`+7.7%` 1Y / `+13.3%` 2Y top quintile).
   - **Report 11 — Smooth-Leader Core Score** (Trend Efficiency `+9.1%`, Residual Momentum `+9.6%`, Dist from 3Y High `+4.0% / 0.73×` crash, 50d CLV `+2.9% / 0.65×` crash, Days Since 52WH `−4.7%` stale, Cash Conversion `CFO/PAT +4.9%`): **`+13.4%` excess, Sharpe `1.35`, Max DD `−25%`** (vs V3B `−30%`).
   - **Report 12 — Back-to-Back Institutional Volume** (2–4 consecutive `≥2×` vol up-days with `CLV ≥ 0.50`, `>200D`, within `10%` of 52WH, run `<25%`, sweet spot `4–8×`): **`+2.1%` 3M (`10/10` yrs+)** and **`+3.3%` 3M (`9/10` yrs+)** — whereas `<200D` relief rallies lost `−5.3%` (`1/10`), `>20×` operator spikes lost `−2.9%` (`2/10`), and lone 1-day spikes lost `−0.9%` (`0/10`).

---

## Phase 2 — 5-Expert PhD, M&A DCF & Adversarial Red Team Council Audit

### Why It Was Done
To rigorously answer: *"Should we train a statistical fit on known data to predict business (`EPS`) and perception (`PE`) separately across stock × industry tailwind, cyclicality, earnings velocity, and Stage 2 vs Stage 3/4?"*

### Key Logic & Findings Across All 5 Experts
1. **Inverted Lead-Lag Physics (`Δln P = Δln EPS + Δln PE`):**
   - Markets front-run EPS by **1–2 quarters** (`k = −1` lag `r = +0.32` across cycles; Sugar `+0.42`, Defence `+0.43`, Metals `+0.62`), then turn negative after results print (`k = +2..+4`: `−0.06` to `−0.12`).
   - Top-quintile 1Y EPS growers posted **EPS `+175%`**, **Price `+58%`**, and **P/E `−44%`**. Every trailing earnings-velocity metric **negatively** predicted next-1Y exit P/E (`core_sue −0.15`, `core_accel −0.19`, `run-rate −0.27`).
   - Therefore, rewarding high trailing earnings velocity with a higher terminal P/E violates empirical arithmetic — while `rich` half give-back (`m0 · (E0/E_base)^0.5`) works precisely because it absorbs negative $\text{Cov}(\Delta \ln E, \Delta \ln M)$.
2. **Microscopic Effective Sample Size (`N_eff`) & Data Traps:**
   - Across `Sep 2017–Dec 2026`, horizon overlap and cross-sectional correlation collapse 8,236 rows into only **`T_indep ≈ 9` (1Y)**, **`~3` (3Y)**, and **`N_eff_cycle ≈ 8–15`** (~1 full Indian macro cycle: 2017 top → Jun 2020 Covid trough → 2021–24 DII/SIP liquidity shift).
   - Pipeline traps audited: (a) `README.md:41` warns the 2022–26 locked set is now spent; (b) survivorship bias hides delisted Stage-4 traps; (c) pre-2024 annual pseudo-quarters vs post-2024 real quarterlies + 25–28% NSE filing gap in Dec 2022–Jun 2023; (d) `build_engine.py:14` ticker-hash split leaked same-conglomerate/same-industry peers across train and test.
3. **4-Quadrant Archetype × Stage Behavior Matrix:**
   - **Cyclical × Early Stage 2:** *Cyclical Inversion Law* — trough EPS produces optically high P/E (`TATASTEEL` `29.9×` in Sep 2020 → `+251%`); P/E compresses as EPS arrives.
   - **Cyclical × Stage 3/4:** *Peak-EPS Value Trap* — optically cheap 3–8× P/E (`BALRAMCHIN` `6.8×` in Sep 2017 → old engine applied `30.2×` → `₹898` target vs `₹172` → crashed `−55%` to `₹76`; `TATASTEEL` `3.3×` in 2022).
   - **Compounder × Stage 2:** Expanding Competitive Advantage Period (`BEL` `13×→55×`, `HAL` `11×→41×`, `BAJFINANCE` 2017–20) — rigid 5Y CAP & `5.5×` P/B caps systematically undervalued leaders by `49–53%`.
   - **Compounder × Stage 3/4:** Time correction (`BAJFINANCE` 2021–24: EPS 3×, P/E `103×→31×`, price flat) vs structural ROE/cash crack (`INDUSINDBK`).
4. **Red Team Circularity Warning & 5 Non-Negotiable Kill Criteria:**
   - **Never fold chart Stage or `HARD_EXIT` into DCF fair value:** `valuation.py`'s old `HARD_EXIT` cuts slashed `HEROMOTOCO` to `15.4×` right at its Mar 2025 bottom (`₹3,681 → ₹5,710`, `+55%`) and flagged `ICICIBANK` in 7 of 9 Septembers while it rose 6 of 7.
   - **5 Kill Criteria** for any trained valuation tweak: (1) beat `Price Unchanged` miss on `≥ 4/5` dates; (2) `ln(FV/P) → 1Y ret` rank IC `≥ +0.05` on `≥ 75%` of dates; (3) `≥ +0.03` partial IC orthogonal to V3B & Sector RS without hurting washout bottoms; (4) `≤ 3–5` global DOF, equal-sector weighted, `t ≥ 3.0` (`PBO < 0.20`); (5) consistent sign in both 2017–21 and 2022–26 with lower P95 cyclical blowup and `75–85%` 80%-band coverage.

---

## Phase 3 — Valuation v6.0 Overhaul & Orthogonal Scanners (`a2af2d7a`, `8ed3ecdb`)

### What Was Done & With What Logic
1. **M&A Structural Helpers (`utils/capital_cycle.py`):**
   - Added `solve_implied_cap_years()` (bisects `0–20y` Competitive Advantage Period implied by `spot_pe`).
   - Added `compute_incremental_roic()` (3-year `ΔNOPAT / ΔIC_op`, PIT-safe).
   - Lifted `bfsi_terminal_pb()` ceiling from `5.50×` to **`7.50×`** when sustainable `ROE ≥ 18%`.
2. **Engine Overhaul (`utils/valuation.py`):**
   - Stripped all pro-cyclical chart-stage multiple haircuts (`HARD_EXIT` `w_own = 0.25` slash, `−14% / −8% / −5% / +6%` V3-Cycle modifiers, `bear_m ≤ 0.85× spot`, `bull_m ≤ 0.98× spot`).
   - Replaced backward-looking 5Y multiple reversion with `spot_mult` + cap-scaled 80% log-bands (`CAP_F`: Large `0.75`, Mid `0.92`, Small `1.21`).
   - Added `business_path` dict, `EXTREME` (`P50/CMP > 4×` or `< 0.25×`) quality warning, and backward-compatible `summary_row()` columns (`hist_base_mult`, `implied_cap_yrs`, `iroic_3y`, `cyclical_peak_guard`).
3. **Stock Rating P5 Alignment (`utils/stock_rating.py`):**
   - Shifted P5 (`valuation`) internal weights from `(s_fv 0.45, s_eg 0.35, s_cf 0.20)` to **`(s_fv 0.25, s_eg 0.45, s_cf 0.30)`** + bounded `±8 pt` ROIC-vs-WACC bonus so strong compounders aren't punished for `P50` sitting near CMP.
4. **Orthogonal Technical Engines (`utils/smooth_core.py`, `utils/b2b_volume.py`, `technicals_view.py`, `agent_tools.py`, `dashboard_mcp.py`):**
   - Built Report 11 **Smooth-Leader Core** (`✨ Smooth-Leader Core` tab + MCP `scan_type="smooth_core"` — `161` clean live hits led by `LAURUSLABS 99.3`, `DIVISLAB 99.1`, `SAILIFE 98.2`, `GLENMARK 95.0`, `SANSERA 92.2`).
   - Built Report 12 **Back-to-Back Institutional Volume** (`📊 Back-to-Back Vol` tab + MCP `scan_type="b2b_volume"` — `35` 2–4d runs with `VADILALIND`, `POLYMED`, `HONASA`, `JUBLPHARMA` in the `4–8×` sweet spot).

### Honest Post-Mortem: Two Bugs Caught Live in v6.0
Auditing the refreshed `data/valuation_snapshot.csv` (`8ed3ecdb`) and walking through **`MANORAMA`** exposed two severe bugs in v6.0:
1. **Upward-Expander Misclassification:** The auto-cyclical rule (`5Y OPM range ≥ 10pp`) fired on stocks whose margins only expanded *upward* with zero down-years (`MANORAMA` OPM `14% → 26.8%`, worst 5Y PAT `+25%`), throwing them into `COMMODITY` alongside Steel/Oil peers (`17.4×`).
2. **Hard `1.15 × sector_med` (`20×`) Peak-Margin Cap Double-Slashed Fair Value:** Because `COMMODITY` *already* normalizes earnings down to 7Y mid-cycle OPM, ALSO capping exit P/E at `1.15 × sector_med` double-cut fair value across **`97` stocks** by a **median `−75.3%`** (`−54.0%` median multiple cut) — crushing `MANORAMA` (`₹1,651 → ₹490`, `−70%`), `POWERINDIA` (`₹30,700 → ₹3,361`, `−89%`), and `GVT&D` (`₹4,048 → ₹316`, `−92%`).

*(Both bugs were immediately resolved in Phase 6 / v6.1 below.)*

---

## Phase 4 — Pre-Registered Nifty 500 Study: Model A (`Δln EBIT`) & Read-Only Card (`a2af2d7a`, `556df1e6`)

*Source files:* `research/nifty500_model_a_study.py`, `research/nifty500_model_a_results.md`, `utils/model_a_benchmark.py`, `data/cache/model_a_bundle.json`.

### What Was Done & With What Logic
- **Universe:** Strictly **Nifty 500 ex-BFSI** (`data/nifty500_list.csv` — `384` unique tickers, `2,585` stock-years, FY2016–FY2025, PIT 92-day lag evaluated Sep 30).
- **Leak-Proof Splits:** (1) Expanding Purged Walk-Forward (`fy_train <= fy_val - h - 1`, full embargo) and (2) 5-Fold Sub-Industry (`sector_granular`) Group CV (eliminates ticker-hash conglomerate leakage).
- **Model A (5-DOF Cross-Sectionally Demeaned L2 Ridge, `lam = 50.0`):**
  1. `g_firm`: trailing 3Y EBIT CAGR (clipped `[-0.40, +0.60]`)
  2. `g_ind`: leave-one-out sub-industry median `g_firm`
  3. `z_cyc`: cyclical 5Y OPM z-position `(OPM − Med_5Y) / max(IQR_5Y, 2pp) · I(is_cyc)`
  4. `cfo_pat`: 3Y `sum(CFO) / sum(PAT)` (clipped `[-0.5, 2.5]`)
  5. `capg_spr`: 1Y `Fixed Assets + CWIP` growth minus sub-industry median

### Measured Effect on Nifty 500
1. **Model A Business-Path Shrinkage (`Δln EBIT`) — Clear Out-of-Sample Edge:**

| Horizon | Raw Firm Growth (WF IC / Dates+ / R²) | 50/50 Firm+Ind Shrink | **Model A 5-DOF Ridge** | GroupCV IC / R² |
|---|---|---|---|---|
| **1Y** (`2020–25`, n=2,001) | `−0.106` / `2/6` / `−0.455` | `−0.089` / `2/6` / `−0.199` | **`+0.111` / `5/6` / `+0.008`** | **`+0.107` / `+0.014`** |
| **2Y** (`2021–24`, n=1,345) | `−0.148` / `1/4` / `−1.040` | `−0.144` / `1/4` / `−0.450` | **`+0.151` / `4/4` / `+0.022`** | **`+0.163` / `+0.031`** |

   - **Every learned standardized sign matched economic theory:** `g_firm` (`−0.050` 1Y / `−0.095` 2Y — spike mean-reversion), `z_cyc` (`−0.014 / −0.039` — peak-margin fade), `g_ind` (`+0.006 / +0.010` — industry tailwind), `cfo_pat` (`+0.013 / +0.004` — cash backing), `capg_spr` (`+0.028 / +0.036` — capacity expansion ahead of peers).
2. **Exit-Multiple Give-Back Test (`2021–2026` Monthly Prices vs Red Team 5 Kill Criteria):**
   - **ALL 3 point-target variants KILLED** (`m0_spot` 1Y miss `32.7%` IC `−0.037`; `rich_0.50` 1Y `31.1%` IC `−0.037` / 2Y `50.9%` vs `54.3%` RW but IC `−0.061`; `archetype_gamma` 1Y `31.1%` IC `−0.108`). Therefore, **zero fitted weights were injected into `utils/valuation.py`.**
3. **Productionized as Read-Only Second Opinion (`556df1e6`):**
   - Shipped `utils/model_a_benchmark.py` (never imports or mutates `utils/valuation.py`), wired into `valuation_view.py` and MCP `get_stock_dossier()`.
   - Replaced inner pandas DataFrame slicing with pure-Python dict lookups + atomic CRLF-normalized SHA-256 JSON disk cache (`data/cache/model_a_bundle.json`, `506 KB`), cutting cold rebuild **`109.38s → 8.91s`** (12.3× faster) and warm disk load to **`0.056s–0.283s`** (`<5 ms` in-memory).

---

## Phase 5 — Visually Intuitive Valuation UX Redesign (`76962b24`)

*Source file:* `utils/valuation_view.py`.

### What Was Done & Why
The initial v6.0 screen had 6 cramped `st.metric` tiles truncating text (`SELL/AV...`, `CYCLICAL ...`, `iROI...`) and flat grey tables for EPS checkpoints and Model A drivers. We replaced them with 4 pure, unit-testable visual builders:
1. **`_executive_summary_html()`:** Full-text status pills (zero `...`), auto-generated 1-sentence plain-English takeaway, and a **Horizontal CMP-vs-Envelope Gauge** (`Bear P10 ━━ Base P50 ━━ Bull P90` with a colored `● CMP (P#)` marker pin).
2. **4 Spacious KPI Cards:** `Market Prices In` (with delivered growth, gap, & `CAP` years), `Scenario Median (P50)`, `3Y Base CAGR at CMP`, and `Multiple & ROIC (iROIC vs WACC)`.
3. **`_business_path_chart()`:** Interactive Plotly fan chart (`Current TTM → Y1 → Y2 → Y3`) with shaded emerald Bull & rose Bear bands around indigo Base + dotted `Current TTM` line, paired with a compact `Y1 vs TTM (%)` checkpoint table.
4. **`_model_a_header_html()` + `_model_a_drivers_chart()`:** Colored signal banner (`🟠 Peak-Cycle Fade Risk` / `🟢 Mean-Reversion / Capex Uplift` / `🟡 Aligned`) with Model A vs Naive 2Y EBIT bars + interactive **5-Driver Diverging Horizontal Waterfall** (green right `+pp`, red left `−pp`, visible immediately without opening an expander).

---

## Phase 6 — Valuation v6.1 Half Give-Back & 16-Stock Multi-Cap Time-March (`5ac215ab`)

*Source files:* `utils/valuation.py`, `utils/valuation_view.py`, `research/time_march_v6_validation.py`, `research/time_march_v61_results.md`, `data/valuation_snapshot.csv`.

### What Was Done & With What Logic
1. **Downturn-Gated Auto-Cyclical Classifier (`utils/valuation.py`):**
   - `INDUSTRIAL → COMMODITY` now requires an **actual prior downturn** (`worst 5Y PAT ≤ −25%` OR `max peak-to-trough OPM drop ≥ 5.0 pp`) in addition to `5Y OPM range ≥ 10pp` or `CV > 0.25`. Pure upward margin expanders (`MANORAMA`) stay on `INDUSTRIAL`, while true boom-bust cyclicals stay on `COMMODITY`.
2. **Removed Arbitrary `20×` (`1.15 × sector_med`) Hard Cap → Adopted Locked OOS `rich` Half Give-Back (`formula.py`):**
   $$m_{\text{base}} = m_0 \cdot \text{clip}\!\left(\frac{E_0}{E_{\text{base,weighted}}},\; 0.25,\; 2.50\right)^{0.5}$$
   - Uses `SD_RICH = (0.32, 0.50, 0.75, 0.75) × CAP_F` for the 80% log-normal band.
   - `cyclical_peak_guard` stays strictly an informational pill (`⚠️ Peak-Margin Watch (Mid-Cycle EPS)`) — zero double-slashing!

### Measured Empirical Effect
1. **16-Stock Multi-Cap, Multi-Industry PIT Time-March (`Sep 2021 – Sep 2025`, 31 blind 1Y forecasts):**

| Variant | Median 1Y Miss | P95 Tail Blowup | Median Bias | 80% Band Hit Rate |
|---|---:|---:|---:|---:|
| **v6.1 Rich Half Give-Back (no 20× cap)** | **15.3%** | **145.1%** | +12.8% | **96.8%** |
| Historical Anchor Only (old v5 style) | 95.1% | 372.8% | +95.1% | — |
| Price Unchanged (Null) | 13.0% | 107.1% | — | — |

   - **By Archetype (v6.1 vs Old v5):** Compounders **`5.3%`** vs `58.6%` · BFSI **`8.9%`** vs `22.5%` (beat `Price Unchanged` `9.3%`) · Auto/Capex **`13.3%`** vs `30.6%` (beat `Price Unchanged` `36.6%`) · Defence **`26.9%`** vs `174.1%` · Margin Expanders **`83.1%`** vs `238.0%`.

2. **Live Before (`v6.0 Hard 20× Cap`) vs After (`v6.1 Rich Half Give-Back`):**

| Stock | CMP ₹ | Old v6.0 (`20×` Cap) | **New v6.1 (`Rich` Half Give-Back)** | New 80% Band (`P10–P90`) |
|---|---:|---|---|---|
| `MANORAMA` | ₹1,651 | `COMMODITY` · ₹490 (`20.0×`) | **`INDUSTRIAL` · ₹1,527 (`32.2×` vs `38.0×` spot)** | ₹535 – ₹4,094 (`P56`) |
| `POWERINDIA` | ₹30,700 | `COMMODITY` · ₹3,361 (`25.8×`) | **`COMMODITY` · ₹20,753** | ₹9,876 – ₹40,506 (`P76`) |
| `GVT&D` | ₹4,048 | `COMMODITY` · ₹316 (`32.1×`) | **`COMMODITY` · ₹1,112** | ₹379 – ₹6,874 (`P72`) |
| `BALRAMCHIN` | ₹647 | `INDUSTRIAL` · ₹733 (`36.8×`) | **`INDUSTRIAL` · ₹619 (`31.3×`)** | ₹228 – ₹1,528 (`P54`) |
| `TATASTEEL` | ₹158 | `COMMODITY` · ₹114 (`15.3×`) | **`COMMODITY` · ₹127 (`17.1×`)** | ₹63 – ₹410 (`P64`) |
| `HEROMOTOCO` | ₹5,230 | `INDUSTRIAL` · ₹7,308 (`22.2×`) | **`INDUSTRIAL` · ₹6,394 (`18.9×`)** | ₹4,076 – ₹9,776 (`P25`) |
| `BAJFINANCE` | ₹1,075 | `BFSI` · ₹1,206 (`5.5×`) | **`BFSI` · ₹1,037 (`4.7×`)** | ₹616 – ₹1,668 (`P54`) |

3. **Full NSE Universe Snapshot (`data/valuation_snapshot.csv`, `as_of: 2026-12-24`):**
   - `1,596` stocks rebuilt in **`50s`** (`1,282 OK`, `295 OUT OF SCOPE`, `19 NO DATA`, **`0 ERROR`**).
   - `SELL/AVOID · INDICATIVE` dropped **`63 → 14`**; `STRONG SELL/AVOID · INDICATIVE` dropped **`28 → 9`**; median CMP percentile settled cleanly at **`54`** (`INDUSTRIAL: 718`, `COMMODITY: 467`, `BFSI: 97`).
   - All **`43 / 43`** valuation, PIT, audit, cockpit, and Model A regression tests pass.

---

## Phase 7 — Production Architecture & Operator Playbook

### Clean 3-Layer Separation (Never Mix!)
1. **Technicals & Sector Layer** (`utils/smooth_core.py`, `utils/b2b_volume.py`, `utils/dma50_hugger.py`, `utils/v3_cycle.py`) → **WHEN to buy & HOW BIG to size**.
2. **Valuation v6.1** (`utils/valuation.py`, `utils/capital_cycle.py`, `utils/valuation_view.py`) → **WHAT growth/CAP is priced in, WHERE CMP sits in the 80% half-giveback envelope, and WHAT quarterly Bear/Base/Bull EPS must deliver to keep holding**.
3. **Model A Benchmark** (`utils/model_a_benchmark.py`, read-only) → **IS trailing 3Y EBIT growth sustainable, peaking (`🟠 Peak-Cycle Fade Risk`), or rebounding (`🟢 Capex/Mean-Reversion Uplift`)?**

### Decision Matrix
| Chart / Sector | Valuation v6.1 Expectations | Model A Read | Action |
|---|---|---|---|
| **Stage 2 + `CLEAN_STAGE2`** | Modest bar + `iROIC > WACC` | **🟡 Aligned** or **🟢 Capex Uplift** | **💎 Core Position** — enter on Cockpit/50D pullback or B2B vol; hold while quarterly EPS tracks Base→Bull |
| **Stage 2 + `CLEAN_STAGE2`** | High bar / stretched multiple | **🟠 Peak-Cycle Fade Risk** | **🚀 Momentum Trade Only** — ride trend, honor tight Swing Stop / 50D, never average down |
| **Stage 1 / Base (near 200D)** | Trough EPS / modest bar | **🟢 Uplift** *(Capex + CFO backed)* | **👀 Early-Cycle Watchlist** — wait for Stage-2 / 50D reclaim or B2B Vol before buying |
| **Stage 3/4 or `HARD_EXIT`** | Optically cheap P/E or Trap Guardrail | **🟠 Fade Risk** or weak cash | **❌ Avoid** — classic peak-EPS value trap |

### Guardrails for Any Future Valuation Research
- **Never re-introduce arbitrary terminal P/E caps or chart-stage (`HARD_EXIT`) cuts inside DCF.**
- **Treat `2022–2026` as spent (`README.md:41`):** any future statistical model must be pre-registered (SHA-256 frozen), group-clustered by `(sub_industry, business_house)` with purged & embargoed walk-forward splits, capped at `≤ 5` DOF, and pass all **5 Red Team Kill Criteria** on genuinely unseen future cohorts before touching `utils/valuation.py`.
