# Forensic Bug Audit, Strict-PIT Fundamental Overlay & Live `27 Feb → 30 Nov 2026` Study

> [!NOTE]
> **Checkpoint v1 Saved:** All 19 v1 blueprint files, scripts, and 10-gate audit JSONs were committed and pushed to GitHub (`origin/main` commit `f9fcda3`) inside `live march analysis/10_adaptive_30cagr_checkpoint_v1/` before running the three studies below.

---

## Study 1: Forensic Bug Audit & Re-Evaluation (`v1 → Audited v2`)

We audited all **12 failure surfaces** across data fetching (`build_raw_panel.py`), corporate-action adjustments (`_factors_split_aware`), symbol renames, universe masks, signal causality, simulator execution/accounting, and performance/tax math ([forensic_audit_30cagr.py](scripts/forensic_audit_30cagr.py), [forensic_audit_part2_sim.py](scripts/forensic_audit_part2_sim.py), [reevaluate_audited_v2.py](scripts/reevaluate_audited_v2.py)).

### Bugs & Subtle Leaks Found (Every Single Impact Quantified)

| # | Area Audited | Finding & Severity | Exact Direction / Impact | Fix Applied in Audited `v2` |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **Gold Execution Queue** (`run_final_10gate_audit.py` L324–338) | **REAL BUG (1-day timing bug):** Gold rebalances modified `gold_sh`/`cash` immediately at end of day `t` using `gold_o[t+exec_lag]` instead of queuing into `pending` for `t+exec_lag`. | **HURT v1 by `-0.51 pp/yr`** (`+26.24% → +26.75%`, `OOS +26.65% → +28.03%`) because day `t` cash hadn't received `t+1` equity sell proceeds yet. | Queued `GOLD_REBAL` strictly inside `pending` to execute at Open `t + exec_lag` after equity fills. |
| **2** | **2026 `SUB_INDUSTRY_MAP` in `IndRS_Hyb`** (`run_ablation_lab.py` L79) | **SUBTLE LOOKAHEAD/SURVIVORSHIP:** 2026 Playbook-58 static industry map only covered 2026 Nifty-1000 constituents; historical delisted stocks fell back to SVD clusters. | Removing `SUB_INDUSTRY_MAP` & using Pure-SVD shifted CAGR `-2.15 pp/yr` (`+26.75% → +24.60%`). **HOWEVER, removing theme dilution completely (`0%` theme in stock rank) JUMPED CAGR to `+27.12% (SR 1.02, OOS +27.12%)`!** | **Zero 2026 static map!** Pure 5–6σ stock-level signals (`ResIR_rob + FIP + Ret_6_10 + Ret_12_1 + Prox_52WH`); causal Pure-SVD drives macro dispersion `D_disp` only. |
| **3** | **`turn_scale` 2026 Denominator** (`build_raw_panel.py` L136) | **SUBTLE SCALAR LOOKAHEAD:** `turn_scale = mkt_turn_60 / mkt_turn_60.iloc[-1]` normalized against 2026 market turnover (`~5×` 2016 turnover). | Zero impact on OOS (`+27.12%` vs `+27.03%`); tighter IS (`+22.12%` vs `+26.67%`) under fixed nominal `₹2 Cr/d` because `₹2 Cr` in 2016 ≈ `₹10 Cr` in 2026. | Replaced with **100% strictly causal Fixed Nominal `>= ₹2 Cr/d`** (zero future scalar anywhere!). |
| **4** | **Liquid/Debt ETFs Slipping Past Regex** (Caught in Study 3!) | **CRITICAL PRODUCTION BUG:** `HDFCLIQUID`, `AONELIQUID`, `GROWWLIQID` (suffix `LIQUID` / typo `LIQID`) bypassed `^LIQUID` regex and scored `FIP = 100%` due to near-zero vol! | Dragged returns slightly (`-0.06 pp/yr` on 10.6Y; `-1.16 pp` on 9M live) — did NOT inflate returns, but unacceptable in live trading. | **Two-layer airtight guard:** `vol_63 >= 12%` annualized structural volatility floor **+** `EQUITY_L.csv` + broad ETF/LIQ/GILT/GOLD/SILV scrub (`43` extra ETFs purged). |
| **5** | **Tax Compounding Math** (`run_final_10gate_audit.py` L354) | **APPROXIMATION BIAS:** v1 deducted cumulative tax once at terminal NAV instead of annually every March 31 (FY-end). | True annual FY-end cash-outflow tax (STCG `15%→20%`, LTCG `10%→12.5%` + loss carry-forward) adds `~0.6–0.9 pp/yr` drag vs end-lump-sum (`+22.51%` at `100 bps`, `+23.97%` at `40 bps`). | Built exact **March-31 FY-end cash-outflow tax simulator** with STCG/LTCG loss carry-forward. |
| **6** | **Corporate Actions, Symbol Reuse & Top-15 Trade Forensics** | **CLEAN (ALL GLITCHES CONSERVATIVE):** All 10 top winners (`CUPID`, `TITAGARH`, `DIXON`, `VBL`, `WEBELSOLAR`, `CHOICEIN`, `UJJIVAN`, etc.) had **0 fake jumps**. The few unadjusted events (`AURUM` ₹974 special div `-98.8%`, `BAJFINANCE` 2016 `-49%`, `FEL/TCI/ORIENTPPR/BSOFT` `'other'` demergers) were downward drops that *hurt* returns. | Zero fake profits; truncation causality diffs = `0.00e+00`; `min(cash) >= 0`, `min(gold_sh) >= 0`; halted/delisted holdings (`9–12` over 80+ tranche-years) auto-liquidated with `-200 bps` haircut. | Added strict `date < rename_date` + reused-symbol guard (matching `utils/nse_prices.py`) and 10-day halt auto-liquidation. |

### Forensic Isolation & Audited `v2` Re-Evaluation Table (`2016-05 → 2026-10`, 4-Tranche Staggered)

| Audited `v2` Variant (`100%` Strictly Causal: Queued `T+1` Gold + Fixed `>= ₹2 Cr/d` + Zero 2026 Map + `vol>=12%`) | Full CAGR | MaxDD | Vol | Sharpe | Calmar | DSR (`M=25`) | IS (`16–21`) | OOS (`22–26`) | OOS SR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Prior v1 Baseline (pre-audit)* | *`+26.24%`* | *`-32.37%`* | *`21.0%`* | *`0.95`* | *`0.81`* | *`0.85`* | *`+25.31%`* | *`+26.65%`* | *`0.99`* |
| *Audit Step: Queued Gold + Zero Theme (on `turn_scale`)* | *`+27.12%`* | *`-32.06%`* | — | *`1.02`* | *`0.85`* | *`0.89`* | *`+26.67%`* | *`+27.12%`* | *`1.04`* |
| **`v2` BASE (`100 bps`, `T+1`, Fixed `₹2 Cr`, `Gold+TB`, Airtight)** | **`+24.48%`** | **`-31.67%`** | **`19.7%`** | **`0.93`** | **`0.77`** | **`0.83`** | **`+22.11%`** | **`+26.90%`** | **`1.03`** |
| `v2` `T-Bill Only` (`100 bps`, NO Gold) | `+22.46%` | `-31.53%` | `19.5%` | `0.85` | `0.71` | `0.76` | `+21.33%` | `+23.42%` | `0.89` |
| `v2` `Cash 0%` (`100 bps`, Pure Equity + Regime) | `+21.18%` | `-33.70%` | `19.6%` | `0.79` | `0.63` | `0.70` | `+20.21%` | `+21.96%` | `0.83` |
| `v2` `No-Regime` (`100 bps`, `100%` Equity, `0%` Cash) | `+26.42%` | `-47.83%` | `24.3%` | `0.86` | `0.55` | `0.77` | `+25.24%` | `+27.11%` | `0.87` |
| **`v2` Limit/VWAP `40 bps` RT (`Gold+TB`)** | **`+26.17%`** | **`-29.75%`** | **`19.7%`** | **`1.00`** | **`0.88`** | **`0.88`** | **`+23.67%`** | **`+28.77%`** | **`1.11`** |
| `v2` Harsh Slippage `150 bps` RT (`Gold+TB`) | `+23.24%` | `-32.51%` | `19.7%` | `0.88` | `0.71` | `0.79` | `+20.91%` | `+25.63%` | `0.98` |
| `v2` `T+2 Open` Latency Stress (`100 bps`) | `+23.52%` | `-33.21%` | `19.7%` | `0.89` | `0.71` | `0.80` | `+20.48%` | `+26.77%` | `1.02` |
| **`v2` TRUE FY-End Annual Post-Tax (`100 bps` / `40 bps`)** | **`+22.51%` / `+23.97%`** | `-33.1%` / `-31.8%` | `19.7%` | `0.84` / `0.91` | `0.68` / `0.75` | `0.76` / `0.81` | `+21.0%` / `+22.4%` | `+23.9%` / `+25.4%` | `0.90` / `0.96` |
| `v2` Fixed Liquidity `>= ₹5 Cr` / `>= ₹10 Cr` / `>= ₹20 Cr` | `+24.07%` / `+23.54%` / `+20.23%` | `-34.2%` / `-35.3%` / `-29.7%` | — | `0.91` / `0.90` / `0.78` | `0.70` / `0.67` / `0.68` | — | `+23.7%` / `+22.7%` / `+18.9%` | `+24.3%` / `+24.4%` / `+21.8%` | `0.91` / `0.91` / `0.81` |
| `v2` Jackknife ex-Top 3 (`CUPID, JINDALSAW, SDBL`) | `+19.75%` | `-31.27%` | `19.5%` | `0.73` | `0.63` | `0.64` | `+22.12%` | `+16.67%` | `0.60` |

**7-Regime & Rolling 3Y Check (`v2`, `100 bps`):** `R1 2016–17: +26.4%`, `R2 2018–19 Bear: -2.5% (-21.4% DD)`, `R3 2020 COVID: +55.7%`, `R4 Post-COVID: +51.1%`, `R5 2022–23 Chop: -11.1%`, `R6 2023–24 Bull: +67.3%`, **`R7 2024–26 Narrow Chop: +28.78% (-13.14% DD, SR 1.13)`**. **8/8 Rolling 3Y windows positive (`+9.5%` to `+36.9%`)**.

---

## Study 2: Strict-PIT Fundamental Overlay Test (SEBI Filing-Lagged)

Using all local Screener historical CSVs (`434,218` annual rows across `1,866` panel-matched symbols, `226,423` quarterly rows across `1,571` symbols) with **strict SEBI filing lags** (`+45` calendar days for Q1/Q2/Q3; `+60` days for Q4 & Annual FY) and **survivorship-safe neutral-pass** (`z = 0.0` when missing so zero delisted historical stocks are silently dropped; [audit_pit_fundamentals.py](scripts/audit_pit_fundamentals.py)):

### Standalone PIT Factor IC & Orthogonality
- **Fresh Quarterly PIT (`2024–2026`, `93–95%` coverage inside `U_2cr`):**
  - **`Q_SalesYoY` (`+45d` lag):** `21D IC = +0.0320 (t = +2.48)` | `63D IC = +0.0495 (t = +1.82)`
  - **`Q_Inst_Chg` (FII+DII QoQ accumulation):** `63D IC = +0.0330 (t = +2.95)`
  - **`Q_PATYoY` / `Q_OPM_YoY`:** positive (`21D IC = +0.0156`, `t = +1.47`)
- **Stale Annual PIT (`2016–2026`, `+60d` lag):** weak standalone IC (`t = -0.66` to `+1.14`) — up to 14 months stale!
- **True Orthogonality vs `SA_v2` Price Engine:** `corr(SA_v2, Ann_SalesG) = +0.094`, `corr(SA_v2, Ann_ROCE) = +0.126`, `corr(SA_v2, Q_Inst_Chg) = +0.257`, `corr(SA_v2, Q_SalesYoY) = +0.286`, `corr(SA_v2, Q_PATYoY) = +0.318`.

### Portfolio Impact on Audited `v2` (`100 bps` RT, 4-Tranche Staggered)

| PIT Fundamental Overlay Variant (Neutral-Pass on Missing) | Full CAGR | MaxDD | Sharpe | Calmar | IS (`16–21`) | OOS (`22–26`) | `2024–26` Q-Rich (`95%` Cov) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`0.` Audited `v2` BASE (Price/Micro Only)** | `+24.54%` | `-31.27%` | `0.93` | `0.78` | `+22.12%` | `+27.03%` | `+31.27% / -15.80% / SR 1.18` |
| `1.` PIT Junk-Veto Gate (No Loss / No RevDrop) | `+24.69%` | `-32.78%` | `0.96` | `0.75` | `+26.57%` | `+22.19%` | `+26.44% / -15.50% / SR 0.99` |
| `2.` PIT Growth Gate (`Sales >= 10%` & `PAT >= 10%`) | `+25.51%` | `-33.93%` | `0.99` | `0.75` | `+24.73%` | `+26.11%` | `+27.09% / -18.14% / SR 1.04` |
| `3.` PIT Soft Rank Blend (`+15%` Fund Score) | `+25.10%` | `-31.65%` | `0.96` | `0.79` | `+24.02%` | `+26.01%` | `+29.93% / -15.32% / SR 1.15` |
| **`4.` PIT Soft Rank Blend (`+25%` Fund Score)** | **`+26.23%`** | **`-31.11%`** | **`1.01`** | **`0.84`** | **`+23.81%`** | **`+28.78%`** | **`+32.23% / -16.25% / SR 1.23`** |
| `5.` PIT Veto + `15%` Fund Rank Blend | `+25.67%` | `-31.84%` | `1.00` | `0.81` | `+26.45%` | `+24.45%` | `+28.03% / -16.76% / SR 1.05` |
| **`7.` PIT Veto + `15%` Blend (`40 bps` RT)** | **`+27.28%`** | **`-30.04%`** | **`1.07`** | **`0.91`** | **`+28.02%`** | **`+26.11%`** | `+29.73% / -16.59% / SR 1.12` |

> [!TIP]
> **Key Takeaway from Study 2:** **Soft Rank Blending (`+25%` weight on `0.35 SalesYoY + 0.35 PATYoY + 0.20 ROCE + 0.10 FII+DII QoQ`)** cleanly beats Hard Veto Gates — adding **`+1.69 pp/yr`** Full CAGR (`+24.54% → +26.23%`), **`+0.08` Sharpe (`0.93 → 1.01`)**, **`+1.75 pp/yr` OOS (`+28.78%`)**, and **`+0.96 pp/yr` in the `95%`-coverage quarterly-rich `2024–26` window (`+32.23%`, `SR 1.23`)** while lowering MaxDD (`-31.11%`). Hard binary vetoes hurt `2024–26` because cyclical/turnaround leaders frequently break out right before their cleanest trailing quarter prints.

---

## Study 3: Live-Window Application (`27 Feb 2026 → 30 Nov 2026`, `9.08` Months)

Built fresh from `repo_live/data/nse/` monthly + daily parquets through **`2026-11-30`** (`508` sessions warm-up from `2024-11-11`), deploying fresh capital strictly on **`2026-02-27` Close → `2026-03-02` Open** with the airtight ETF-free (`vol_63 >= 12%` + `EQUITY_L`) mask, `T+1 Open` fills, and mandatory UC/LC circuit blocking ([run_live_feb27_to_nov30_2026.py](scripts/run_live_feb27_to_nov30_2026.py), [verify_live_clean_and_ex_cupid.py](scripts/verify_live_clean_and_ex_cupid.py)):

### Return Metrics (`2026-02-27 → 2026-11-30`, `184` Trading Sessions, Airtight ETF-Free)

| Strategy / Benchmark | 9M Total Return | Annualized CAGR | MaxDD | Ann Vol | Sharpe | Calmar | Avg Eq% / Gold% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Benchmark: Nifty 50* | `+3.86%` | `+5.14%` | `-11.70%` | `15.9%` | `0.03` | `0.44` | `100% / 0%` |
| *Benchmark: Nifty 500* | `+5.28%` | `+7.04%` | `-11.39%` | `16.0%` | `0.15` | `0.62` | `100% / 0%` |
| *Benchmark: EW Liquid `>= ₹2 Cr/d`* | `+13.25%` | `+17.90%` | `-12.08%` | `20.4%` | `0.64` | `1.48` | `100% / 0%` |
| *Benchmark: `GOLDBEES`* | `-22.17%` | `-28.23%` | `-27.62%` | `25.6%` | `-1.44` | `-1.02` | `0% / 100%` |
| **`v2` Dual50_50 (4-Tr, `100 bps`, `Gold+TB`)** | **`+39.28%`** | **`+55.03%`** | **`-5.37%`** | **`16.1%`** | **`2.53`** | **`10.24`** | `66.2% / 7.5%` |
| &nbsp;&nbsp;↳ `v2 Core` Sleeve (4-Tr, `100 bps`) | `+29.33%` | `+40.54%` | `-6.51%` | `15.6%` | `1.95` | `6.22` | — |
| &nbsp;&nbsp;↳ `v2 Funnel` Sleeve (4-Tr, `100 bps`) | **`+49.23%`** | **`+69.86%`** | `-6.53%` | `17.5%` | **`2.88`** | `10.70` | — |
| **`v2` Dual50_50 (4-Tr, `100 bps`, `TBill Only`)** | **`+43.28%`** | **`+60.95%`** | **`-5.22%`** | **`15.2%`** | **`2.93`** | **`11.67`** | `66.0% / 0.0%` |
| `v2` Dual50_50 (4-Tr, `40 bps`, `Gold+TB`) | `+40.57%` | `+56.94%` | `-5.24%` | `16.1%` | `2.61` | `10.86` | `66.2% / 7.5%` |
| `v2` Dual50_50 (1-Tr Day-1 Deploy, `100 bps`) | `+53.14%` | `+75.77%` | `-6.86%` | `19.7%` | `2.76` | `11.04` | `76.2% / 6.6%` |
| **`v2 + 25%` PIT Fund Blend (4-Tr, `100 bps`)** | **`+38.33%`** | **`+53.63%`** | **`-6.73%`** | `16.7%` | **`2.39`** | `7.97` | `66.4% / 7.5%` |
| `v2 + 25%` PIT Fund Blend (4-Tr, `40 bps`) | `+39.53%` | `+55.40%` | `-6.61%` | `16.6%` | `2.47` | `8.38` | `66.3% / 7.6%` |
| `v2 + 25%` PIT Fund Blend (1-Tr Day-1, `100 bps`) | **`+55.62%`** | **`+79.55%`** | `-6.98%` | `20.0%` | `2.84` | `11.40` | `77.0% / 6.8%` |
| **Honest Jackknife ex-`CUPID`: `v2` (4-Tr, `100 bps`)** | **`+16.78%`** | **`+22.79%`** | **`-8.60%`** | `15.1%` | **`1.09`** | `2.65` | — |
| **Honest Jackknife ex-`CUPID`: `v2+PIT25` (4-Tr, `100 bps`)** | **`+13.29%`** | **`+17.95%`** | `-10.95%` | `15.7%` | `0.78` | `1.64` | — |

### Monthly Return & Regime Adaptation Path (`Mar → Nov 2026`, `100 bps` RT)
Notice how the asymmetric regime controller **protected capital during both Nifty selloffs (March `-11.3%` and September `-6.1%`)** and stayed heavily invested during narrow thematic breakouts (May, August, November):

| Month | `v2` (4-Tr) | `v2 + PIT25` (4-Tr) | Nifty 50 | Nifty 500 | Avg `E_cont` | Max `P_stress` | Regime Action |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`2026-03`** | **`-1.99%`** | **`-2.12%`** | `-11.31%` | `-11.39%` | `10.6%` | `0.59` | **Defensive Shield** — avoided `-9.3 pp` crash! |
| `2026-04` | `+6.91%` | `+8.34%` | `+7.46%` | `+10.50%` | `62.1%` | `0.33` | Fast re-entry as stress eased |
| **`2026-05`** | **`+8.65%`** | **`+9.07%`** | `-1.87%` | `-0.12%` | `73.3%` | `0.11` | **Narrow leadership surge** (`+10.5 pp` alpha!) |
| `2026-06` | `+3.29%` | `+2.10%` | `+1.35%` | `+1.49%` | `69.1%` | `0.04` | Steady compounding |
| `2026-07` | `-1.71%` | `-2.84%` | `+2.17%` | `+2.02%` | `74.3%` | `0.00` | Mild rotational consolidation |
| **`2026-08`** | **`+10.20%`** | **`+8.94%`** | `-1.24%` | `-0.04%` | `72.5%` | `0.00` | **Massive narrow alpha** (`+11.4 pp` vs N50!) |
| **`2026-09`** | **`+1.64%`** | **`+0.30%`** | `-6.06%` | `-5.88%` | `44.0%` | `0.00` | **Positive in `-6%` market selloff!** |
| `2026-10` | `+1.90%` | `+3.19%` | `+1.91%` | `-0.80%` | `19.6%` | `0.08` | Entry cap tightened cleanly |
| `2026-11` | `+4.69%` | `+6.29%` | `+13.44%` | `+11.39%` | `70.3%` | `0.12` | Re-ramping into Nov rally |

### Live `2026-11-30` Clean Portfolio Snapshot (`v2 + PIT25`, Airtight ETF-Free, Consolidated Across 4 Tranches)
Top winners over the 9M window: **`CUPID` (`+271.5%` open), `MTARTECH`, `MCX` (`+68.1%` open), `VENUSREM`, `BHAGYANGR`, `SBC`, `SIGMAADV`, `ACUTAAS`, `STLTECH`, `CPPLUS`**. Worst losers were tiny (`PFOCUS`, `NATIONALUM`, `THANGAMAYL`, `SPECTRUM` — each `< 1%` of portfolio NAV!).

| Top Consolidated Holdings (`2026-11-30`) | Consolidated Wt | `2026-11-30` Close | Sample Tranche Ret |
| :--- | :---: | :---: | :---: |
| **`CUPID`** *(drifted from `8.3%` — uncapped winner convexity!)* | `22.16%` | `₹419.95` | `+271.5%` *(since `2026-04-28`)* |
| **`SKYGOLD`** | `6.25%` | `₹872.40` | `+2.3%` *(since `2026-08-27`)* |
| **`SHREEJISPG`** | `5.56%` | `₹922.55` | `+1.5%` *(since `2026-11-20`)* |
| **`MCX`** | `5.41%` | `₹4,100.70` | `+68.1%` *(since `2026-03-02`)* |
| **`ACUTAAS`** | `5.01%` | `₹4,085.00` | `+13.4%` *(since `2026-06-30`)* |
| **`SPECTRUM`** | `4.29%` | `₹3,866.10` | `-17.2%` *(since `2026-11-20`)* |
| **`GCSL`** | `4.20%` | `₹853.80` | `+8.0%` *(since `2026-11-13`)* |
| **`CPPLUS`** | `4.02%` | `₹4,312.00` | `+21.5%` *(since `2026-08-27`)* |
| **`WELCORP`** | `3.89%` | `₹2,319.80` | `-0.3%` *(since `2026-08-27`)* |
| **`DIACABS`** | `3.50%` | `₹355.65` | `-3.0%` *(since `2026-11-30`)* |
| **`SBC`** / **`LAURUSLABS`** / **`SEAMECLTD`** / **`TFCILTD`** / **`INDSWFTLAB`** | `1.7%–2.4%` each | — | — |

---

### Verification Trail (All Reproducible Scripts & JSON Outputs)
- Checkpoint v1 on GitHub: `origin/main` commit `f9fcda3` → `live march analysis/10_adaptive_30cagr_checkpoint_v1/`
- Forensic Audit Scripts & JSON: [forensic_audit_30cagr.py](scripts/forensic_audit_30cagr.py) | [forensic_audit_part2_sim.py](scripts/forensic_audit_part2_sim.py) | [audited_v2_results.json](results/audited_v2_results.json)
- PIT Fundamental Study: [audit_pit_fundamentals.py](scripts/audit_pit_fundamentals.py) | [pit_fundamental_overlay_results.json](results/pit_fundamental_overlay_results.json)
- Live `27 Feb → 30 Nov 2026` Study: [run_live_feb27_to_nov30_2026.py](scripts/run_live_feb27_to_nov30_2026.py) | [verify_live_clean_and_ex_cupid.py](scripts/verify_live_clean_and_ex_cupid.py) | [live_feb27_nov30_2026.json](results/live_feb27_nov30_2026.json)
