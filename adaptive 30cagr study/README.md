# Adaptive 30% CAGR NSE Equity System — Complete Research, Forensic Audit & Frozen Forward Protocol

> [!CAUTION]
> **Read [PEER_REVIEW_ERRATA_AND_V3_LEAN.md](PEER_REVIEW_ERRATA_AND_V3_LEAN.md) First.**
> Following a 6-point adversarial peer review, all `2016–2026-10` backtests (`v1`, `v2`, and `v3-Lean`) are formally classified as **In-Sample Development** (not "untouched OOS"), and `27 Feb → 30 Oct 2026` is reclassified as a **design-overlapping historical replay** (with only the 20 sessions of November 2026 unseen: `+5.13%` / `+6.41%` vs. Nifty 50 `+13.44%`). True forward validation begins **2026-12-01** under frozen rule hash `c34c47ef4218` in [forward_ledger/v3_lean_forward_ledger.csv](forward_ledger/v3_lean_forward_ledger.csv).

## Master Documents (Read in Order)

1. **[Peer-Review Errata, Controlled-Swap Proof & Frozen `v3-Lean` Forward Protocol](PEER_REVIEW_ERRATA_AND_V3_LEAN.md)** *(Latest — Authoritative)*
   - Point-by-point correction of all 6 peer-review findings (touched `2022–26` split, already-invested March `-6.50% / -8.45%` DD vs fresh-cash artifact, unseen `Nov 2026`, `~35–40` true `v2` parameters & honest `DSR ≈ 0.45–0.59`, `CUPID`/Top-3 concentration).
   - Controlled Exit-Rule Swap (`Test A`: `+10.7 to +13.7 pp/yr` from wide rank-buffer + `25%` drift alone) and Conditional Factor Ablation (`Test B`: plain `Ret_12_1` captures `92%` of `v2`; `Funnel + InvVol + 15 tuned weights` added only `+0.12 pp/yr`).
   - Frozen **`v3-Lean` (`V3B`: `50% Ret_12_1 + 50% RawFIP_126`, `VIX > 25` T-Bill shield, zero Gold, zero EWLS, zero Funnel)** + Day-0 pre-registered picks for `2026-12-01`.
2. **[Forensic Bug Audit (`v1 → v2`), Strict-PIT Fundamental Overlay & Feb–Nov 2026 Replay](adaptive_30cagr_audit_pit_and_live_2026_report.md)** *(Historical record — see Errata for corrected framing)*
3. **[Institutional Blueprint & 10-Gate Audit (`v1`)](adaptive_30cagr_system_blueprint.md)** *(Initial council architecture — superseded by Errata & `v3-Lean`)*

## Frozen Forward Paper-Trade Ledger (`2026-12-01` Onward)

- **[forward_ledger/v3_lean_forward_ledger.csv](forward_ledger/v3_lean_forward_ledger.csv)** — Append-only Day-0 pre-registered Tranche-1 orders (`Rule Hash: c34c47ef4218`) for both `V3B` (`50% Ret_12_1 + 50% RawFIP_126`) and `V3A` (`100% Ret_12_1` control).
- **[results/v3_lean_day0_frozen_20261201.json](results/v3_lean_day0_frozen_20261201.json)** — Full Day-0 snapshot & in-sample development benchmarks.

## Reproducible Scripts (`scripts/`)

- [audit_pit_fundamentals.py](scripts/audit_pit_fundamentals.py)
- [audit_raw_store.py](scripts/audit_raw_store.py)
- [audit_unseen_nov2026.py](scripts/audit_unseen_nov2026.py)
- [build_raw_panel.py](scripts/build_raw_panel.py)
- [check_offsets.py](scripts/check_offsets.py)
- [check_ongoing_vs_fresh_feb27.py](scripts/check_ongoing_vs_fresh_feb27.py)
- [debug_diff.py](scripts/debug_diff.py)
- [diagnose_phase_swing.py](scripts/diagnose_phase_swing.py)
- [diagnose_signal_curve.py](scripts/diagnose_signal_curve.py)
- [forensic_audit_30cagr.py](scripts/forensic_audit_30cagr.py)
- [forensic_audit_part2_sim.py](scripts/forensic_audit_part2_sim.py)
- [isolate_diff.py](scripts/isolate_diff.py)
- [reevaluate_audited_v2.py](scripts/reevaluate_audited_v2.py)
- [run_ablation_lab.py](scripts/run_ablation_lab.py)
- [run_controlled_swap_ablation.py](scripts/run_controlled_swap_ablation.py)
- [run_final_10gate_audit.py](scripts/run_final_10gate_audit.py)
- [run_flagship_and_adversarial_audit.py](scripts/run_flagship_and_adversarial_audit.py)
- [run_live_feb27_to_nov30_2026.py](scripts/run_live_feb27_to_nov30_2026.py)
- [run_pure_signal_lab.py](scripts/run_pure_signal_lab.py)
- [run_v3_lean_and_day0_freeze.py](scripts/run_v3_lean_and_day0_freeze.py)
- [test_asymmetric_engine.py](scripts/test_asymmetric_engine.py)
- [verify_gold_cupid_splits.py](scripts/verify_gold_cupid_splits.py)
- [verify_live_clean_and_ex_cupid.py](scripts/verify_live_clean_and_ex_cupid.py)
- [verify_v3b_no_bug.py](scripts/verify_v3b_no_bug.py)

## Structured Result Artifacts (`results/`)

- [ablation_results.json](results/ablation_results.json)
- [audited_v2_results.json](results/audited_v2_results.json)
- [factor_audit_is_oos.json](results/factor_audit_is_oos.json)
- [final_10gate_audit.json](results/final_10gate_audit.json)
- [flagship_adversarial_audit.json](results/flagship_adversarial_audit.json)
- [forensic_audit_results.json](results/forensic_audit_results.json)
- [live_feb27_nov30_2026.json](results/live_feb27_nov30_2026.json)
- [pit_fundamental_overlay_results.json](results/pit_fundamental_overlay_results.json)
- [v3_lean_day0_frozen_20261201.json](results/v3_lean_day0_frozen_20261201.json)

> *Note: The 1.0 GB intermediate binary `raw_11y_panel.pkl` is excluded from git and regenerates deterministically via `scripts/build_raw_panel.py`.*
