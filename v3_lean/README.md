# ⚡ V3-Lean Momentum System (`Rule Hash: c35c7fe16dc4`)

Frozen, strictly-forward 2-factor NSE equity momentum protocol running live inside the 4th banner tab of **Trend Scanner** (`⚡ V3-Lean`) from **Day-0 `2026-11-30` close → `2026-12-01` Open**.

## Visual ELI5 Field Guide (PDF)
- **[V3_Lean_Visual_ELI5_Guide_2026-12-02.pdf](./V3_Lean_Visual_ELI5_Guide_2026-12-02.pdf)** — 4-page visual guide covering:
  1. **ELI5 Analogy & Evolution Proof:** Why wide exits (`Top-54` + `25%` drift) drove `+10.7 pp/yr` while stripping `~40` knobs down to `2` equal-weight academic factors.
  2. **5-Step Recipe & Real NSE Proof:** Live 126-session comparison of smooth climber `SHREEJISPG` (`65.1%` green days) vs spiky rocket `MENONBE` (`50.0%` green days), plus the 4-week staggered bus and drift diagrams.
  3. **Complete 16-Parameter Reference:** Every frozen filter, signal, sizing, exit, VIX brake, and execution friction rule decoded with zero black boxes.
  4. **Honest Caveats & Permanent Name Shortlist:** Power-law winner concentration, VIX crash-brake limits, ASM Stage I small-cap tail risk, and permanent naming candidates (`STRIDE-12`, `CADENCE`, `DRIFT-12`, `SMOOTH-12`, `MARATHON`, `GLIDE-12`).

## Production Code & Live Forward Ledger
- Engine: [`utils/v3_lean.py`](../utils/v3_lean.py)
- Dashboard Tab UI: [`utils/v3_lean_view.py`](../utils/v3_lean_view.py) (4th tab in [`views/trend_scanner.py`](../views/trend_scanner.py))
- Automated EOD Step: [`scripts/eod_pipeline.py`](../scripts/eod_pipeline.py) (`v3_lean_portfolio`)
- Live Forward Data: [`data/v3_lean_equity_curve.csv`](../data/v3_lean_equity_curve.csv), [`data/v3_lean_trade_log.csv`](../data/v3_lean_trade_log.csv), [`data/v3_lean_snapshot.json`](../data/v3_lean_snapshot.json)
- Peer-Review Errata & Controlled-Swap Proof: [`adaptive 30cagr study/PEER_REVIEW_ERRATA_AND_V3_LEAN.md`](../adaptive%2030cagr%20study/PEER_REVIEW_ERRATA_AND_V3_LEAN.md)
