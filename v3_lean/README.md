# ⚡ V3-Lean Momentum System (`Rule Hash: c35c7fe16dc4`)

Frozen, strictly-forward 2-factor NSE equity momentum protocol running live inside the 4th banner tab of **Trend Scanner** (`⚡ V3-Lean`) from **Day-0 `2026-11-30` close → `2026-12-01` Open**.

## Visual Field Guides & Dossiers (PDFs)
- **[V3_Lean_Visual_ELI5_Guide_2026-12-02.pdf](./V3_Lean_Visual_ELI5_Guide_2026-12-02.pdf)** — 4-page visual ELI5 guide (evolution proof, real NSE `SHREEJISPG` vs `MENONBE` Frog-in-the-Pan proof, 16-parameter glossary, caveats, and permanent naming shortlist).
- **[Portfolio_24_V3Lean_PhD_Council_Analysis_2026-12-01.pdf](./Portfolio_24_V3Lean_PhD_Council_Analysis_2026-12-01.pdf)** — 7-page 24-holding portfolio audit & 3-sleeve restructuring blueprint (`50%` V3-Lean / `44%` Core / `6%` Low-Vol Ballast).
- **[COFORGE_Business_Dossier_2026-12-02.pdf](./COFORGE_Business_Dossier_2026-12-02.pdf)** — 4-page Institutional Business & Signal Dossier (`3–0 WAIT FOR TRIGGER`, 5Y/6Q cash-flow & FII block audit, stops/targets, 3-scenario tree).
- **[MEDANTA_Business_Dossier_2026-12-02.pdf](./MEDANTA_Business_Dossier_2026-12-02.pdf)** — 4-page Institutional Business & Signal Dossier (`2–1 STAGED BUY CAPPED`, capex-absorption → Sep26 25% OPM inflection, MF block handoff, stops/targets, 3-scenario tree).

## Production Code & Live Forward Ledger
- Engine: [`utils/v3_lean.py`](../utils/v3_lean.py)
- Dashboard Tab UI: [`utils/v3_lean_view.py`](../utils/v3_lean_view.py) (4th tab in [`views/trend_scanner.py`](../views/trend_scanner.py))
- Automated EOD Step: [`scripts/eod_pipeline.py`](../scripts/eod_pipeline.py) (`v3_lean_portfolio`)
- Live Forward Data: [`data/v3_lean_equity_curve.csv`](../data/v3_lean_equity_curve.csv), [`data/v3_lean_trade_log.csv`](../data/v3_lean_trade_log.csv), [`data/v3_lean_snapshot.json`](../data/v3_lean_snapshot.json)
- Peer-Review Errata & Controlled-Swap Proof: [`adaptive 30cagr study/PEER_REVIEW_ERRATA_AND_V3_LEAN.md`](../adaptive%2030cagr%20study/PEER_REVIEW_ERRATA_AND_V3_LEAN.md)
