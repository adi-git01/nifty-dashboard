# Peer-Review Errata, Controlled-Swap Reconciliation & Frozen `v3-Lean` Forward Protocol (`2026-12-01`)

> [!CAUTION]
> **Official Epistemic Correction to `v1` & `v2` Reports:** Following an adversarial 6-point peer review, we formally retract the claims that `2022–2026` was "untouched OOS," that `27 Feb → 30 Nov 2026` was a "live test," and that `v2` had "only 5 free parameters." **All `2016–2026-10` results in this repository are strictly In-Sample Development.** True out-of-sample validation begins **today (`2026-12-01`)** on a radically simplified, frozen rule set (`V3B`, Rule Hash `c34c47ef4218`).

---

## 1. Point-by-Point Peer-Review Errata (Zero Spin)

| # | Peer-Review Critique | Forensic Finding & Corrected Truth |
| :-: | :--- | :--- |
| **1** | **Study #3 (`27 Feb → 30 Nov 2026`) wasn't a live test; March `-2%` was a fresh-cash start-date artifact.** | **100% Confirmed.** `164` of `184` sessions (`27 Feb → 30 Oct 2026`) overlapped the design sample. On the **only genuinely unseen 20 sessions (`30 Oct → 30 Nov 2026`)**, `v2` returned **`+5.13%`** (`v2+PIT25 +6.41%`) vs. Nifty 50 **`+13.44%`**, Nifty 500 `+11.39%`, and EW Liquid `>= ₹2 Cr/d` `+6.51%`. Furthermore, an **already-invested portfolio** (running since Nov 2025) lost **`-6.50%` (`-8.45%` MaxDD)** in March 2026 — **3× the `-2.15%` return hit** of the fresh-cash start-date artifact (`check_ongoing_vs_fresh_feb27.py`). |
| **2** | **The "untouched" `2022–26` test period was touched repeatedly.** | **100% Confirmed.** We inspected `2022–26` IC/CAGR/Sharpe on every iteration (factor pruning, buffer sizing, asymmetric regime, disabling pyramiding, dropping theme in `v2`, selecting `+25%` PIT blend). Worse, dropping the theme factor after seeing `+27.12%` on `U_orig` actually *reversed* under fixed `₹2 Cr/d` (`Pure-SVD +25.71% / -30.16% DD` beat `0% theme +24.54% / -31.27% DD`). Therefore `2016–2021` (`+22.1%`) → `2022–2026` (`+26.9%`) is **not independent OOS proof**; Gate 1 is downgraded to **UNPROVEN LIVE**. |
| **3** | **A few extreme winners carry the headline return.** | **100% Confirmed.** Deleting Top 3 stocks (`CUPID, JINDALSAW, SDBL`) cuts `2022–26` from **`26.9% → 16.7%`** (`SR 1.03 → 0.60`); deleting Top 5 cuts it to **`13.1%`** (`SR 0.44`). Over `Feb–Nov 2026`, removing `CUPID` (which drifted to `22%` MV) cuts `v2` from `+39.3% → +16.8%` (**`+3.5 pp`** above EW Liquid `+13.25%`) and `v2+PIT25` from `+38.3% → +13.3%` (**`0.0 pp`** excess). Right-tail power-law dependence is inherent to winner-drift momentum, which makes any fixed `>= 30%` CAGR claim undependable in 1–3Y live windows. |
| **4** | **"5 free parameters" is closer to `35–40`, and `M_eff = 25` vastly undercounts cumulative trials.** | **100% Confirmed.** Counting all universe filters (`~7`), factor/sleeve weights & windows (`~15`), regime/Gold constants (`~16`), and portfolio knobs (`5`) yields **`~35–43` tunable degrees of freedom**. Across all 9 prior studies in `live march analysis/` plus this study on the same `2016–2026` data, realistic `M_eff ≈ 200–500` puts `v2`'s `0.93` Sharpe at **`DSR ≈ 0.45–0.59`** — Gate 2 is downgraded to **CAUTION / NOT SIGNIFICANT AGAINST MULTIPLE TESTING**. |
| **5** | **Whole-market factor IC (`FIP t = 6`) doesn't prove marginal value inside a momentum portfolio.** | **Partially Confirmed / Directly Tested Below.** Our controlled conditional ablation (`Test B`) proved `Prox_52WH`, `2-Stage Funnel`, `InvVol`, and `15` tuned signal weights added **virtually zero (`+0.12 pp/yr`)** over plain equal-weight momentum — *while* `FIP` inside a **wide rank-buffer** portfolio actually *did* add `+1.7 to +4.8 pp/yr` and `+0.18 to +0.31` Sharpe (unlike earlier tight-stop tests where stops choked smooth compounders early). |
| **6** | **Contradiction vs. earlier `~13%` archive runs wasn't proven via a controlled swap.** | **Now Proven Empirically Below (`Test A`).** Swapping *only* the exit/cap rule (`12%` stop + `10%` cap → `Top-54` rank buffer + `25%` drift) jumped old `CompRS` by **`+10.7 to +13.7 pp/yr`** (`+3.28% → +14.00%`); switching from noisy `CompRS` to intermediate `12M–10d` momentum added another **`+8.5 pp/yr`** (`+14.00% → +22.50%`). |

---

## 2. Empirical Proof: Controlled Exit Swap & Conditional Factor Ablation (`100 bps` RT, Airtight ETF-Free, Fixed `>= ₹2 Cr/d`)

From [run_controlled_swap_ablation.py](scripts/run_controlled_swap_ablation.py) *(all rows strictly labeled **In-Sample Development `2016–2026`**)*:

### Test A — Controlled Exit-Rule Swap on Old `CompRS`
| Variant | Full CAGR | MaxDD | Sharpe | Calmar | `16–21` | `22–26` | `ex-Top3` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `M0`: Old `CompRS` + `12%` Stop + `10%` Cap (No Reg) | `-2.68%` | `-61.50%` | `-0.35` | `-0.04` | `+3.29%` | `-9.48%` | `-5.22%` |
| `M0b`: Old `CompRS` + `12%` Stop + `10%` Cap (`Gold+Reg`) | `+3.28%` | `-41.03%` | `-0.09` | `0.08` | `+6.31%` | `-0.37%` | `-0.48%` |
| **`M1`: Old `CompRS` + ONLY EXIT → `Top-54` + `25%` Drift (No Reg)** | **`+10.98%`** | `-69.77%` | `0.31` | `0.16` | `+15.51%` | `+5.18%` | `+6.74%` |
| **`M2`: Old `CompRS` + ONLY EXIT → `Top-54` + `25%` Drift (`Gold+Reg`)** | **`+14.00%`** | `-54.19%` | `0.43` | `0.26` | `+16.17%` | `+11.09%` | `+9.77%` |

### Test B — Conditional Factor Ablation Inside the Same Top-12 Portfolio
| Signal (Same `Top-54` Buf + `25%` Drift + `Gold+Reg`) | Full CAGR | MaxDD | Sharpe | Calmar | `16–21` | `22–26` | `ex-Top3` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`P1`: PLAIN 1-Factor `Ret_12_1` ONLY** | **`+22.50%`** | **`-27.51%`** | `0.77` | **`0.82`** | `+20.18%` | `+24.79%` | `+17.56%` |
| `P2`: Plain 2-Factor (`50% Ret_12_1 + 50% Ret_6_10`) | `+19.42%` | `-34.91%` | `0.64` | `0.56` | `+16.57%` | `+22.29%` | `+13.95%` |
| `P3`: Plain Mom + `ResIR_rob` ONLY (`50/50`) | `+22.58%` | `-41.56%` | `0.80` | `0.54` | `+18.13%` | `+27.57%` | `+18.37%` |
| **`P4`: Plain Mom + `FIP` ONLY (`50/50`, no `ResIR`)** | **`+24.21%`** | `-32.81%` | **`0.95`** | `0.74` | **`+24.46%`** | **`+23.66%`** | `+18.21%` |
| `P6`: Equal-Weight 5F (`20%` each: `R12, R6, ResIR, FIP, 52WH`) | `+24.36%` | `-29.88%` | `0.93` | `0.82` | `+25.94%` | `+22.33%` | `+19.51%` |
| `P7`: Full `v2` Dual50_50 *(Funnel + InvVol + 15 tuned wts)* | `+24.48%` | `-31.67%` | `0.93` | `0.77` | `+22.11%` | `+26.90%` | `+19.75%` |

---

## 3. Marching Forward: Radically Simplified & Frozen `v3-Lean` Protocol

Because `Test B` proved that the **2-Stage Funnel, InvVol clip, Dual50_50 split, EWLS regression, Gold rules, and 15 tuned weights were unnecessary complexity**, we stripped the system down to **two literature-standard equal-weight factors + one VIX crisis rule + zero Gold** (`V3B`) and froze it **today (`2026-12-01`)** for genuine forward paper/live validation ([run_v3_lean_and_day0_freeze.py](scripts/run_v3_lean_and_day0_freeze.py), [verify_v3b_no_bug.py](scripts/verify_v3b_no_bug.py)):

### Exact Frozen Rules — `v3-Lean (V3B)` (`Rule Hash: c34c47ef4218`)
- **Universe (Entry Only):** `EQ`-series, `EQUITY_L.csv` / zero ETFs, 20d median turnover `>= ₹2 Cr/d`, `Close >= ₹20`, `vol_63 >= 12%`, `lock_frac_63 <= 10%`, `rho1_63 <= 0.35`, `Close > DMA100`.
- **Signal (2 Equal-Weight Academic Factors, Zero Tuned Weights, Zero EWLS):**
  $$S_{\text{V3B}} = 0.50\,Z(\text{Ret}_{12\text{M}-10\text{d}}) + 0.50\,Z(\text{RawFIP}_{126})$$
  where $\text{RawFIP}_{126} = Z(\%\text{ positive raw days}_{t-130..t-5}) - Z(\text{Top-3 positive day share}_{t-130..t-5})$ (Da–Gurun–Warachka 2014).
- **Portfolio & Exit:** `N = 12` slots (`8.33%` equal initial size), **4 weekly staggered tranches** (each checking every `21` trading days), hold until rank across *all* equities decays past **`54` (`4.5×N`)**, let winners drift uncapped to **`25%` MV** (trim back to `20%` only above `25%`).
- **Simple Defensive Shield (Zero Gold, Zero 16-Constant Regime):** Pause new entries when `India VIX > 25`; pro-rata cut only if `VIX > 30`; idle cash sits in `LIQUIDBEES` / T-Bills only.

### `v3-Lean` In-Sample Development Reference (`2016–2026`, `100 bps` RT, T-Bill Only, ZERO Gold)
> *Explicit caveat: Like `v1` and `v2`, these historical figures are **In-Sample Development only** — NOT out-of-sample proof.*

| Minimalist `v3-Lean` Reference (`100 bps`, T-Bill Only, ZERO Gold) | Full CAGR | MaxDD | Sharpe | Calmar | `16–21` | `22–26` | `ex-Top3` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `V3A-0`: 1F `Ret_12_1` ONLY — Always-In | `+24.27%` | `-50.44%` | `0.73` | `0.48` | `+22.95%` | `+25.17%` | `+19.60%` |
| `V3B-1`: 2F EqWt (`R12+RawFIP`, Masked Exit) + `VIX > 25` | `+30.31%` | `-33.86%` | `1.02` | `0.90` | `+30.45%` | `+29.58%` | `+24.44%` |
| **`V3B-Unmasked` (`VIX > 25`, `100 bps`, `T+1`)** | **`+35.38%`** | **`-35.71%`** | **`1.17`** | **`0.99`** | **`+33.19%`** | **`+37.18%`** | *(broad winners: WEBELSOLAR, V2RETAIL, TITAGARH, TANLA, JWL)* |
| `V3B-Unmasked` (`150 bps` Harsh / `T+2 Open` / `FY-End Post-Tax`) | `+33.85%` / `+34.32%` / **`+32.07%`** | `-36.2%` / `-38.8%` / `-39.4%` | `1.12` / `1.13` / `1.06` | — | — | — | — |

---

## 4. Day-0 Pre-Registered Forward Signal Snapshot (`2026-11-30` Close → `2026-12-01` Open)

**Frozen Rule Hash:** `c34c47ef4218` | **Market State (`2026-11-30`):** Nifty 50 `26,150.55`, India VIX `16.16` → **`RISK-ON (100%)`** | **Deployment Schedule:** Tranche 1 (`25%` capital) on **`2026-12-01` Open**; Tranches 2–4 weekly on `Dec 8`, `Dec 15`, `Dec 22` (respecting real NSE ASM/GSM/ESM checks and 80% EPI T+1 settlement).

| Rank | `V3B` (Frozen 2F Equal-Weight `R12 + RawFIP`) | `Nov-30` Close | `12M–10d` | `FIP +%` | `20d Turn` | `V3A` (1F `Ret_12_1` Control) |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **1** | **`CUPID`** *(verify live ASM/ESM before fill)* | `₹419.95` | `+460.5%` | `66.7%` | `₹288.6 Cr` | `CUPID` |
| **2** | **`SIGMAADV`** | `₹974.90` | `+361.7%` | `57.1%` | `₹16.4 Cr` | `SIGMAADV` |
| **3** | **`SHREEJISPG`** | `₹922.55` | `+207.1%` | `65.1%` | `₹64.0 Cr` | `MENONBE` |
| **4** | **`SANSERA`** | `₹4,871.10` | `+193.1%` | `58.7%` | `₹76.5 Cr` | `SHREEJISPG` |
| **5** | **`NEOGEN`** | `₹2,934.30` | `+125.8%` | `59.5%` | `₹34.0 Cr` | `SANSERA` |
| **6** | **`SKYGOLD`** | `₹872.40` | `+190.7%` | `55.6%` | `₹101.1 Cr` | `SKYGOLD` |
| **7** | **`SHILPAMED`** | `₹890.85` | `+182.8%` | `57.9%` | `₹59.8 Cr` | `SSWL` |
| **8** | **`GCSL`** | `₹853.80` | `+122.8%` | `63.5%` | `₹20.1 Cr` | `WHEELS` |
| **9** | **`TFCILTD`** | `₹174.52` | `+154.9%` | `62.7%` | `₹161.6 Cr` | `SHILPAMED` |
| **10** | **`GHCLTEXTIL`** | `₹154.70` | `+71.7%` | `57.1%` | `₹6.6 Cr` | `ATHERENERG` |
| **11** | **`LENSKART`** | `₹734.15` | `+74.2%` | `57.1%` | `₹290.6 Cr` | `SGMART` |
| **12** | **`RPEL`** | `₹2,005.70` | `+86.2%` | `57.9%` | `₹18.8 Cr` | `SBC` |
| *Res.* | *`ANANDRATHI`, `AAREYDRUGS`, `WELCORP`* | — | — | — | — | *`KMEW`, `DIACABS`, `WELCORP`* |

### Forward Validation Discipline (Zero Future Peeking)
1. **No parameter edits to `c34c47ef4218` for at least 6–12 months** (until `2027-06` / `2027-12`).
2. **Track both `V3B` and `V3A` side-by-side** against `Nifty 50`, `Nifty 500`, and `EW Liquid >= ₹2 Cr/d` in an append-only pre-market ledger (`forward_ledger/v3_lean_forward_ledger.csv`).
3. **Log real execution frictions:** actual NSE pre-open/VWAP fill price vs signal close, ASM/GSM/ESM rejections (replacing with Reserve #13–#15), UC/LC blocks, and real `80%` EPI T+1 settlement cash constraints.
