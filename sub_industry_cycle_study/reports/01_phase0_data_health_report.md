# PHASE 0 / GATE 0: POINT-IN-TIME DATA HEALTH & KNOWN DEFECTS REPORT
**Study:** NSE Sub-Industry Cycle & Style Study (`2016-01-01` to `2026-12-02`)  
**Initial Audit:** `2026-12-03` ([phase0_pit_audit.py](../results/phase0_pit_audit.py))  
**Option B Remediated Store & Re-Audit:** `2026-12-03` ([phase0_option_b_verify.py](../scripts/phase0_option_b_verify.py) · [phase0_option_b_results.json](../results/phase0_option_b_results.json))

---

## PART A — OPTION B REMEDIATION & UPDATED GATE 0 SIGN-OFF (**🟢 PASS FOR OPTION B SCOPE**)

Following your **"Option B first"** decision, we built a dedicated, strictly Point-in-Time (PIT) Parquet research store under [`scratch/sub_industry_pit_store/`](../results) (leaving production `repo_live` untouched and executing **zero** Phase 1–4 modeling or lockbox tests).

### 1. Option B Gate 0 Remediation Scorecard (Before vs. After)

| Remediation Area | Initial Gate 0 | **Option B Remediated State** | Exact Quantitative Verification |
|---|---|---|---|
| **1. PIT Price, Series Continuity & Operating Filter** | `EQ`-only splits created `887` false jumps | **🟢 PASS** ([pit_prices_2016_2026.parquet](../results/pit_prices_2016_2026.parquet)) | `5,201,085` stitched `EQ+BE+BZ` rows across `3,694` canonical entities (`2,702` symbol-rename overlaps resolved); `is_t2t = True` flags historical `BE`/`BZ` restrictions; `-RE`/ETFs/debt funds cleanly flagged (`is_operating_equity = False`). |
| **2. Corporate Actions, Dividends & Demergers** | `14,610` dividends & `70` demergers unfactored; `-4.5` to `-8.0 pp/yr` vs Kite/YF | **🟢 PASS** ([ca_audit_ledger.parquet](../results/ca_audit_ledger.parquet)) | `15,226` total actions modeled (`14,302` parsed ₹ dividends + `854` split/bonus/combined fixes + `69` demergers + `1` NSE prev_close patch). Caught & fixed **all 9 combined `Bonus + Split` circulars** (`RAMASTEEL`..`BAJFINANCE`). **`0.00 pp`** 11-year TR CAGR diff vs Yahoo on `INFY`, `BAJFINANCE`, `COFORGE`, `HDFCBANK`! Only `2` remaining jumps across 5.2M rows (`RSSOFTWARE` 2021-11-08, `SAGARDEEP` 2022-08-10 — both genuine normal `+20%` moves across skipped thin bars). |
| **3. Delisted & Historical Industry Taxonomy** | **`2.1%`** disappeared liquid mapped (`4/190`); 2016 coverage `70.6%` | **🟢 PASS** ([pit_taxonomy.parquet](../results/pit_taxonomy.parquet)) | **`100.0%` (`61/61`)** of disappeared `>= ₹2 Cr/d` operating equities mapped; **yearly liquid coverage `93.4%–99.3%`** across `2016–2026` (`3,274` entities); unmapped small names retained under `'Unclassified (Historical)'`. **`27` sub-industries** meet `>= 8` liquid median names in `2016–2023` (`>= 8` rule cleanly guides archetype clustering!). |
| **4. Rebuilt Sector Indices vs NSE Est. TRI** | FMCG `3.2%` CAGR / `14.69%` TE; Energy `14.05%` TE | **🟢 PASS** ([pit_indices_2016_2026.parquet](../results/pit_indices_2016_2026.parquet)) | With Total Return + fixed FMCG/delisted map: `Nifty IT` `13.07%` vs `13.26%` (`0.940` corr), `Nifty FMCG` TE **`14.69% → 8.15%`** (corr **`0.876`**), `Nifty Energy` TE **`14.05% → 8.03%`** (corr **`0.933`**). |
| **5. Publication-Lagged Exogenous Macro Drivers** | Zero macro / commodity / FX / yield drivers | **🟢 PASS** ([pit_macro_daily_2016_2026.parquet](../results/pit_macro_daily_2016_2026.parquet)) | `2,699` NSE sessions × `39` cols; **`0` lookahead leaks** (`effective_date <= trade_date` verified): Yahoo FX/Brent/Copper/Gold/NatGas/DXY/US10Y (`+1d` shift, `100%` 2016–2026); FRED India 10Y G-Sec, Policy/Short Rate, Term Spread, Copper/Alum/Iron Ore (`+31d`, `100%` 2016–2026); FRED India IIP (`+45d` to `2023-04-28`, honest `NaN` later); FRED India CPI (`+20d` to `2025-06-04`); `market_context` (`+1d` from `2019-10`). |

---

### 2. Multi-Year Total-Return Verification (`2016-01-01` → `2026-12-02`) vs. Yahoo Finance `auto_adjust=True`

| Symbol | PIT Price-Return CAGR | **PIT Total-Return CAGR (w/ Parsed Dividends)** | Yahoo Finance `auto_adjust=True` CAGR | Diff (`TR - YF`) |
|---|---:|---:|---:|---:|
| **`INFY`** | `6.99%` | **`10.12%`** | `10.12%` | **`0.00 pp`** |
| **`BAJFINANCE`** *(w/ 2016 Bonus+Split fix)* | `30.17%` | **`30.63%`** | `30.63%` | **`0.00 pp`** |
| **`COFORGE`** | `30.21%` | **`31.93%`** | `31.93%` | **`0.00 pp`** |
| **`HDFCBANK`** | `11.09%` | **`12.11%`** | `12.11%` | **`0.00 pp`** |
| **`RELIANCE`** | `17.57%` | **`18.16%`** | `18.12%` | **`+0.04 pp`** |
| **`TCS`** | `6.97%` | **`9.46%`** | `9.56%` | `-0.10 pp` |
| **`ITC`** *(w/ Hotels demerger)* | `3.59%` | **`7.26%`** | `7.14%` | `+0.12 pp` |

---

### 3. Remediated 8-Sector Index Reconciliation (`2016–2026`, `2,694` Sessions, Total Return)

| NSE Index | Entities | NSE PR CAGR | NSE Est. TRI CAGR | Rebuilt `TW_TR` CAGR | Rebuilt `EW_TR` CAGR | Corr (`TW_TR` vs. TRI) | Ann. TE (`TW_TR` vs. TRI) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Nifty Pharma** | 113 | `9.29%` | `10.01%` | `12.22%` | `19.48%` | `0.951` | **`6.00%`** |
| **Nifty Auto** | 115 | `12.88%` | `14.07%` | `15.18%` | `21.32%` | `0.956` | **`6.95%`** |
| **Nifty IT** | 121 | `10.81%` | `13.26%` | **`13.07%`** | `20.82%` | `0.940` | **`7.34%`** |
| **Nifty Energy** | 81 | `14.85%` | `17.73%` | `16.18%` | `23.25%` | `0.933` | **`8.03%`** *(down from 14.05%)* |
| **Nifty FMCG** | 141 | `9.11%` | `10.94%` | `12.42%` | `18.26%` | `0.876` | **`8.15%`** *(down from 14.69%)* |
| **Nifty Metal** | 71 | `19.68%` | `23.72%` | `29.26%` | `36.24%` | `0.960` | `9.66%` |
| **Nifty Bank** | 45 | `13.76%` | `14.50%` | `9.44%` | `8.80%` | `0.914` | `10.30%` *(includes delisted/merged banks & PSBs)* |
| **Nifty Realty** | 65 | `17.90%` | `18.39%` | `15.03%` | `18.29%` | `0.938` | `11.42%` |

*(Residual tracking error reflects broad equal/turnover-weighted sector universes vs. concentrated 10–20 stock free-float NSE headline indices.)*

---

### 4. Explicit Option B Scope Boundaries (Strictly Honored in Sprint 2)
Because we selected **Option B** over a paid PIT XBRL database:
1. **Styles TESTABLE cleanly (Zero Look-Ahead & Survivorship-Free):**
   - **Sub-Industry Timing Beta** (macro-cycle conditioned archetype/sub-industry over/underweight)
   - **Within-Industry Momentum Leader** (intra-industry z-scored `Ret_12M_10d`, `RawFIP_126`, `6M RS`, `CompRS`)
   - **Within-Industry Laggard Catch-Up** (low-percentile 1M–3M pullbacks inside strong uptrending sub-industries / 12M leaders)
   - **Within-Industry Turnaround / IAS** (`liq_from_low` + RS velocity + delivery/volume absorption shocks, evaluated *sans* hindsight thresholds)
   - **V3-Lean Trade-Log Overlay & Causal OptComp V2.2 Comparison**
2. **Styles FORMALLY MARKED BLOCKED PENDING PIT XBRL FEED (`Option A`):**
   - **Fundamental GARP / Value (`PE`, `PB`, `EV/EBITDA`), Margin Inflection, & Dickinson Cash-Flow (`CFO/CFI/CFF`) Staging** (`2016–2023` Screener data lacks filing timestamps, drops `98.4%` of disappeared liquid stocks, and has only `1–28` quarterly names pre-2023). Note: where annual cash flows are absent pre-2023 for delisted firms, we will **not** substitute survivor-biased Screener data; any fundamental screen check will be isolated strictly to post-filing-safe robustness or deferred to Option A.
3. **Remaining Low/Medium Proxy Constraints:**
   - **Historical ASM/GSM (`2016–2025`):** Modeled via `is_t2t` (`BE`/`BZ` series status in raw bhavcopies) + daily `inferred_uc`/`inferred_lc` + `2026-12-02` `surveillance.csv`.
   - **2023 NSE Reclassification Caveat:** Taxonomy covers `93%–99%` of operating liquid entities including `100%` of the `61` delisted liquid names, mapped to canonical NSE Basic Industry buckets without circular 2016–2023 splitting; `1,000`-run shuffled-label placebo in Phase 4 will explicitly test whether the static taxonomy itself or true time-invariant economic grouping carries alpha.

---

### 5. Parquet Research Store Inventory (`scratch/sub_industry_pit_store/`)
- `pit_prices_2016_2026.parquet` (`307.2 MB`, `5,201,085` rows × `3,694` canonical entities)
- `ca_audit_ledger.parquet` (`15,226` verified CA/dividend/demerger/stitch records)
- `pit_taxonomy.parquet` (`3,274` operating entities across `61` buckets)
- `pit_indices_2016_2026.parquet` (`264,165` rows × `183` NSE indices w/ estimated TRI)
- `pit_macro_daily_2016_2026.parquet` (`2,699` NSE sessions × `39` strictly lagged macro/commodity/FX columns)

**🟢 GATE 0 (OPTION B) PASSED — Execution remains HALTED before Sprint 2 (Phases 1–4).**  
**Please approve Gate 0 Option B Sign-Off so I can proceed to Sprint 2 — Phase 1 (Temporal Lock `2024–2026` + Pre-Registering Economic Priors & Style Definitions for your approval before running any backtests).**

---
<details>
<summary>PART B — INITIAL UN-REMEDIATED AUDIT (Historical Baseline Prior to Option B Fixes)</summary>

- Initially failed on unfactored dividends (`INFY` `-4.5%` gap), `9` combined bonus+split rows, `2.1%` delisted taxonomy coverage, `Nifty FMCG` `14.69%` TE, and `0` exogenous macro drivers. All Option-B-addressable items above are now resolved in Part A.
- Full initial JSON preserved at [phase0_audit_results.json](../results/phase0_audit_results.json).
</details>
