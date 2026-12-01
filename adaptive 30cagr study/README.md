# Adaptive 30% CAGR NSE Equity System — Complete Research & Forensic Audit

This folder archives the complete raw-material research, 4-expert institutional council synthesis, 10-gate adversarial statistical verification, 12-point forensic bug audit (`v1 → v2`), strict SEBI-lagged Point-In-Time (PIT) fundamental overlay test, and live-window application (`27 Feb 2026 → 30 Nov 2026`) on survivorship-free NSE data (`2015-04 → 2026-11`).

## Master Reports

1. **[Institutional Blueprint & 10-Gate Adversarial Audit (v1)](adaptive_30cagr_system_blueprint.md)**
   - Synthesis of the 4-expert institutional council (HFT Stat-Arb Microstructure Quant, Ace Concentrated Compounder PM, Macro-Regime & Volatility Architect, Adversarial PhD Statistician).
   - Non-overlapping IS (`2016–2021`) vs. OOS (`2022–2026`) Newey-West HAC factor discovery (`FIP t = +6.05`, `ResIR_rob t = +5.63`, `Prox_52WH t = +4.67`, `Ret_12_1 t = +4.26`; pruned `SDIA t = -0.77`, `CompRS OOS t = +0.60`).
   - Full 10-gate adversarial scorecard (IS/OOS, DSR, Jackknife ex-Top 3/5, LOCO, 14-point $\pm 20\%$ Parameter Plateau, `T+2 Open` latency, `₹2/5/10/20 Cr` liquidity ladder, defensive attribution, and honest `>= 30%` CAGR corridor).

2. **[Forensic Bug Audit (`v1 → v2`), Strict-PIT Fundamental Overlay & Live `27 Feb → 30 Nov 2026` Study](adaptive_30cagr_audit_pit_and_live_2026_report.md)**
   - **Study 1 (12-Point Forensic Audit & Strictly Causal `v2`):** Queued `T+1 Open` Gold execution, zero 2026 static `SUB_INDUSTRY_MAP`, zero 2026 `turn_scale` scalar (fixed nominal `>= ₹2 Cr/d`), airtight `vol_63 >= 12%` + `EQUITY_L.csv` ETF scrub (`43` Liquid/Debt ETFs purged), and exact March-31 FY-end cash-outflow Indian STCG/LTCG tax compounding.
   - **Study 2 (Strict-PIT Fundamental Overlay):** SEBI filing-lagged (`+45d` Q1–Q3 / `+60d` Q4 & FY), survivorship-safe neutral-pass fundamental blend (`+25%` weight on `0.35 SalesYoY + 0.35 PATYoY + 0.20 ROCE + 0.10 FII+DII QoQ`).
   - **Study 3 (Live Window `27 Feb → 30 Nov 2026`):** Airtight ETF-free 9.08-month live application vs. Nifty 50 / Nifty 500 / EW Liquid / GOLDBEES, monthly regime telemetry, consolidated `2026-11-30` portfolio holdings, and honest ex-`CUPID` Jackknife.

## Headline Verified Metrics Summary

| System / Window | Horizon | Pre-Tax CAGR (`100 bps`) | Pre-Tax CAGR (`40 bps`) | MaxDD | Sharpe | OOS / Benchmark Comparison |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Benchmark: Nifty 50 / Nifty 500** | `2016–2026` | `+10.77%` / `+12.07%` | — | `-38.4%` | `0.36` / `0.43` | OOS (`2022–26`): `+5.73%` / `+7.86%` |
| **Audited `v2` Dual50_50 (100% Causal, Airtight)** | `2016–2026` | **`+24.48%`** *(Post-Tax `+22.51%`)* | **`+26.17%`** *(Post-Tax `+23.97%`)* | **`-31.67%`** | **`0.93`** (`1.00` @ 40b) | IS `+22.11%` → **OOS `+26.90%` (`SR 1.03`)** |
| **`v2` + `25%` PIT Soft Fundamental Blend** | `2016–2026` | **`+26.23%`** | **`+27.28%`** *(w/ veto+15%)* | **`-31.11%`** | **`1.01`** (`1.07` @ 40b) | **OOS `+28.78%`**, `2024–26` **`+32.23%` (`SR 1.23`)** |
| **Live Window: `v2` Dual50_50 (4-Tr, Airtight)** | `27 Feb–30 Nov 2026` | **`+39.28%`** (`+55.03%` Ann) | **`+40.57%`** (`+56.94%` Ann) | **`-5.37%`** | **`2.53`** | vs Nifty 50 `+3.86%` (`-11.7%` DD); ex-`CUPID` **`+16.78%`** |
| **Live Window: `v2 + 25%` PIT Blend (4-Tr)** | `27 Feb–30 Nov 2026` | **`+38.33%`** (`+53.63%` Ann) | **`+39.53%`** (`+55.40%` Ann) | **`-6.73%`** | **`2.39`** | 1-Tranche Day-1 Deploy: **`+55.62%`** (`+79.55%` Ann) |

## Reproducible Scripts (`scripts/`)

- [audit_pit_fundamentals.py](scripts/audit_pit_fundamentals.py)
- [audit_raw_store.py](scripts/audit_raw_store.py)
- [build_raw_panel.py](scripts/build_raw_panel.py)
- [check_offsets.py](scripts/check_offsets.py)
- [debug_diff.py](scripts/debug_diff.py)
- [diagnose_phase_swing.py](scripts/diagnose_phase_swing.py)
- [diagnose_signal_curve.py](scripts/diagnose_signal_curve.py)
- [forensic_audit_30cagr.py](scripts/forensic_audit_30cagr.py)
- [forensic_audit_part2_sim.py](scripts/forensic_audit_part2_sim.py)
- [isolate_diff.py](scripts/isolate_diff.py)
- [reevaluate_audited_v2.py](scripts/reevaluate_audited_v2.py)
- [run_ablation_lab.py](scripts/run_ablation_lab.py)
- [run_final_10gate_audit.py](scripts/run_final_10gate_audit.py)
- [run_flagship_and_adversarial_audit.py](scripts/run_flagship_and_adversarial_audit.py)
- [run_live_feb27_to_nov30_2026.py](scripts/run_live_feb27_to_nov30_2026.py)
- [run_pure_signal_lab.py](scripts/run_pure_signal_lab.py)
- [test_asymmetric_engine.py](scripts/test_asymmetric_engine.py)
- [verify_gold_cupid_splits.py](scripts/verify_gold_cupid_splits.py)
- [verify_live_clean_and_ex_cupid.py](scripts/verify_live_clean_and_ex_cupid.py)

## Structured Result Artifacts (`results/`)

- [ablation_results.json](results/ablation_results.json)
- [audited_v2_results.json](results/audited_v2_results.json)
- [factor_audit_is_oos.json](results/factor_audit_is_oos.json)
- [final_10gate_audit.json](results/final_10gate_audit.json)
- [flagship_adversarial_audit.json](results/flagship_adversarial_audit.json)
- [forensic_audit_results.json](results/forensic_audit_results.json)
- [live_feb27_nov30_2026.json](results/live_feb27_nov30_2026.json)
- [pit_fundamental_overlay_results.json](results/pit_fundamental_overlay_results.json)

> *Note: The 1.0 GB intermediate binary `raw_11y_panel.pkl` is excluded from git and can be regenerated deterministically from raw NSE bhavcopy parquets via `scripts/build_raw_panel.py`.*
